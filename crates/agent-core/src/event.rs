//! 事件总线契约与可观测性基座（INF-03 · M0 最高优先）。
//!
//! 事件是 EVAL 与 OPS 的唯一数据源。**事后补埋点等于重写**，因此本模块必须在 M0 定型。
//!
//! 硬约束：
//! - 事件结构带 `schema_version` 并向后兼容（新增字段必须 `#[serde(default)]`）。
//! - 发布永不阻塞主流程：订阅者慢/断开不得影响生产者；丢弃策略必须可观测。
//! - 全链路 ID 串联：trace → turn → task → step → tool_call → sub_agent。
//! - 敏感字段统一脱敏（由 [`Redactor`] 在出口执行）。
//! - 文档/图片类事件只记录元数据与 token 成本，**不记录原文**（合规）。

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ids::{EventId, StepId, TaskId, TraceId, TurnId};

/// 当前事件 schema 版本。破坏性变更必须递增，并提供旧日志读取路径（XC-05）。
pub const EVENT_SCHEMA_VERSION: u16 = 1;

/// 事件种类。新增种类属于兼容变更（消费方必须容忍未知种类）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    TurnStarted,
    IntentResolved,
    CognitiveTaskRun,
    ContextAssembled,
    ContextCompacted,
    LlmRequestStarted,
    /// 流式增量。**默认不落盘**（量大且含原文），仅用于实时 UI。
    LlmDelta,
    LlmRequestFinished,
    ToolCallStarted,
    ToolCallFinished,
    ToolRestarted,
    ConnectorCalled,
    DocumentParsed,
    PermissionAsked,
    PermissionDecided,
    MemoryWritten,
    MemoryRetrieved,
    KnowledgeRetrieved,
    SkillLoaded,
    SubAgentDelegated,
    TaskStateChanged,
    TurnFinished,
    Error,
    /// 预留扩展位。消费方必须容忍未知种类，不得 panic。
    #[serde(untagged)]
    Other(String),
}

impl EventKind {
    /// 是否允许落盘。`LlmDelta` 默认不落盘（体积与隐私风险）。
    pub fn persistable(&self) -> bool {
        !matches!(self, EventKind::LlmDelta)
    }
}

/// 全链路 ID 上下文。构造事件时从当前 span 继承。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventContext {
    pub trace_id: Option<TraceId>,
    pub turn_id: Option<TurnId>,
    pub task_id: Option<TaskId>,
    pub step_id: Option<StepId>,
    /// 工具调用 ID（provider 分配的 call id）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// 子 Agent ID（多智能体场景）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sub_agent_id: Option<String>,
}

/// 统一事件。所有模块只发这个结构。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentEvent {
    pub schema_version: u16,
    pub event_id: EventId,
    /// Unix 毫秒时间戳。
    pub ts_ms: i64,
    pub kind: EventKind,
    #[serde(flatten)]
    pub ctx: EventContext,
    /// 事件负载。已脱敏。
    pub payload: Value,
}

impl AgentEvent {
    pub fn new(kind: EventKind, ctx: EventContext, payload: Value, now_ms: i64) -> Self {
        Self {
            schema_version: EVENT_SCHEMA_VERSION,
            event_id: EventId::new(),
            ts_ms: now_ms,
            kind,
            ctx,
            payload,
        }
    }

    pub fn builder(kind: EventKind) -> EventBuilder {
        EventBuilder {
            kind,
            ctx: EventContext::default(),
            payload: Value::Null,
        }
    }
}

/// 事件构造器。强制要求时间戳由注入的时钟提供，保证可复现。
#[derive(Debug)]
pub struct EventBuilder {
    kind: EventKind,
    ctx: EventContext,
    payload: Value,
}

impl EventBuilder {
    pub fn trace(mut self, id: TraceId) -> Self {
        self.ctx.trace_id = Some(id);
        self
    }

    pub fn turn(mut self, id: TurnId) -> Self {
        self.ctx.turn_id = Some(id);
        self
    }

    pub fn task(mut self, id: TaskId) -> Self {
        self.ctx.task_id = Some(id);
        self
    }

    pub fn step(mut self, id: StepId) -> Self {
        self.ctx.step_id = Some(id);
        self
    }

    pub fn tool_call(mut self, id: impl Into<String>) -> Self {
        self.ctx.tool_call_id = Some(id.into());
        self
    }

    pub fn sub_agent(mut self, id: impl Into<String>) -> Self {
        self.ctx.sub_agent_id = Some(id.into());
        self
    }

    pub fn payload(mut self, payload: impl Serialize) -> Self {
        self.payload = serde_json::to_value(payload).unwrap_or(Value::Null);
        self
    }

    pub fn build(self, now_ms: i64) -> AgentEvent {
        AgentEvent::new(self.kind, self.ctx, self.payload, now_ms)
    }
}

/// 脱敏器契约（CFG-03 的实现）。在事件与日志的统一出口执行。
pub trait Redactor: Send + Sync {
    /// 对 JSON 值就地脱敏。
    fn redact_value(&self, value: &mut Value);
    /// 对字符串脱敏（用于日志行）。
    fn redact_str(&self, s: &str) -> String;
}

/// 事件发布端。**必须非阻塞**：实现不得在 `emit` 中等待订阅者。
pub trait EventSink: Send + Sync {
    /// 发布事件。丢弃时必须自行计数/告警，不得阻塞调用方。
    fn emit(&self, event: AgentEvent);

    /// 便捷方法：构造并发布。
    fn publish(&self, builder: EventBuilder, now_ms: i64) {
        self.emit(builder.build(now_ms));
    }
}

/// 事件订阅端。供 EVAL 聚合、OPS 归档、CLI 实时展示使用。
#[async_trait::async_trait]
pub trait EventSubscriber: Send + Sync {
    /// 处理一条事件。实现应尽快返回；重活请自行投递到后台队列。
    async fn on_event(&self, event: &AgentEvent);
}

/// 丢弃计数（可观测性：背压丢弃必须可见）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DropReason {
    /// 订阅者过慢，有界通道满。
    SlowSubscriber,
    /// 无订阅者。
    NoSubscriber,
    /// 事件种类被配置为不落盘/不转发。
    Filtered,
    /// 脱敏或序列化失败。
    SerializationFailed,
}

/// 事件总线统计。EVAL/OPS 用它判断埋点是否可靠。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventBusStats {
    pub emitted: u64,
    pub dropped: u64,
    pub subscribers: u64,
}

/// 空实现：用于测试与「关闭埋点」场景。
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopSink;

impl EventSink for NoopSink {
    fn emit(&self, _event: AgentEvent) {}
}

/// 丢弃回调：让丢弃可观测（计数 + 告警），而不是静默。
pub type DropHandler = Arc<dyn Fn(DropReason, &AgentEvent) + Send + Sync>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_serializes_with_flattened_context() {
        let ev = AgentEvent::builder(EventKind::ToolCallStarted)
            .trace(TraceId::new())
            .turn(TurnId::new())
            .tool_call("call_1")
            .payload(serde_json::json!({"tool": "read_file"}))
            .build(1_700_000_000_000);

        let v = serde_json::to_value(&ev).expect("ser");
        assert_eq!(v["schema_version"], 1);
        assert_eq!(v["kind"], "tool_call_started");
        assert_eq!(v["tool_call_id"], "call_1");
        assert!(v.get("trace_id").is_some(), "context 应被 flatten");
        assert!(v.get("ctx").is_none(), "不应出现嵌套 ctx");

        let back: AgentEvent = serde_json::from_value(v).expect("de");
        assert_eq!(back, ev);
    }

    #[test]
    fn unknown_event_kind_is_tolerated() {
        let raw = serde_json::json!({
            "schema_version": 1,
            "event_id": EventId::new().to_string(),
            "ts_ms": 1,
            "kind": "some_future_kind",
            "payload": {}
        });
        let ev: AgentEvent = serde_json::from_value(raw).expect("旧消费方不得因未知种类失败");
        assert_eq!(ev.kind, EventKind::Other("some_future_kind".into()));
    }

    #[test]
    fn delta_is_not_persistable() {
        assert!(!EventKind::LlmDelta.persistable());
        assert!(EventKind::LlmRequestFinished.persistable());
    }
}
