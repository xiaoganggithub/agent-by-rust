//! 事件发布与负载结构（INF-03）。
//!
//! 运行时是事件的主要生产者：所有状态迁移、请求、工具、权限、成本都留痕。
//! 负载结构在此集中定义，保证「事件可完整重放」与「字段稳定」。

use std::sync::Arc;

use agent_core::capabilities::{ParamDecision, ThinkingConfig};
use agent_core::error::AgentError;
use agent_core::event::{AgentEvent, EventContext, EventKind, EventSink, Redactor};
use agent_core::ids::Clock;
use agent_core::message::{FinishReason, Usage};
use agent_core::pricing::PriceTier;
use agent_core::task::{StopReason, TaskState};
use serde::Serialize;
use serde_json::Value;

use crate::cost::BudgetViolation;
use crate::params::ParamLayer;
use crate::state::{LoopPhase, LoopState};

/// 自定义事件种类（agent-core 未预定义的扩展位；消费方必须容忍未知种类）。
pub const EVT_LOOP_STATE_CHANGED: &str = "loop_state_changed";
pub const EVT_STEP_STARTED: &str = "step_started";
pub const EVT_STEP_FINISHED: &str = "step_finished";
pub const EVT_LLM_RETRY_SCHEDULED: &str = "llm_retry_scheduled";
pub const EVT_APPROVAL_RESOLVED: &str = "approval_resolved";
pub const EVT_TOOL_LOOP_DETECTED: &str = "tool_loop_detected";
pub const EVT_PRICING_MISSING: &str = "cost_pricing_missing";

/// 构造扩展事件种类。
pub fn custom_kind(name: &str) -> EventKind {
    EventKind::Other(name.to_string())
}

/// 事件发布器：统一注入时钟与脱敏器，保证时间戳可复现、敏感字段在出口脱敏。
#[derive(Clone)]
pub struct EventPublisher {
    sink: Arc<dyn EventSink>,
    clock: Arc<dyn Clock>,
    redactor: Option<Arc<dyn Redactor>>,
}

impl std::fmt::Debug for EventPublisher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EventPublisher")
            .field("redacted", &self.redactor.is_some())
            .finish_non_exhaustive()
    }
}

impl EventPublisher {
    pub fn new(sink: Arc<dyn EventSink>, clock: Arc<dyn Clock>) -> Self {
        Self {
            sink,
            clock,
            redactor: None,
        }
    }

    pub fn with_redactor(mut self, redactor: Arc<dyn Redactor>) -> Self {
        self.redactor = Some(redactor);
        self
    }

    pub fn now_ms(&self) -> i64 {
        self.clock.now_ms()
    }

    pub fn sink(&self) -> &Arc<dyn EventSink> {
        &self.sink
    }

    /// 发布一条事件。序列化失败不阻塞主流程（负载退化为 `null`）。
    pub fn emit(&self, kind: EventKind, ctx: &EventContext, payload: impl Serialize) {
        let mut value = serde_json::to_value(payload).unwrap_or(Value::Null);
        if let Some(r) = &self.redactor {
            r.redact_value(&mut value);
        }
        let event = AgentEvent::new(kind, ctx.clone(), value, self.clock.now_ms());
        self.sink.emit(event);
    }
}

// ── 负载结构 ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize)]
pub struct TurnStartedPayload {
    pub turn_index: u32,
    pub model: String,
    pub purpose: String,
    pub input_preview: String,
    pub input_chars: usize,
    pub history_messages: usize,
    pub tools: Vec<String>,
    pub budget: agent_core::task::Budget,
}

#[derive(Debug, Clone, Serialize)]
pub struct TurnFinishedPayload {
    pub stop_reason: StopReason,
    pub steps: u32,
    pub duration_ms: i64,
    pub final_answer_chars: usize,
    pub cost_micro_cny: u64,
    pub tokens: u64,
    pub error_code: Option<String>,
    pub error_message: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TaskStateChangedPayload {
    pub from: TaskState,
    pub to: TaskState,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LoopStateChangedPayload {
    pub from: LoopState,
    pub to: LoopState,
    pub phase: Option<LoopPhase>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StepStartedPayload {
    pub index: u32,
    pub kind: agent_core::task::StepKind,
    pub tool_name: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StepFinishedPayload {
    pub index: u32,
    pub kind: agent_core::task::StepKind,
    pub duration_ms: i64,
    pub ok: bool,
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ContextAssembledPayload {
    pub messages: usize,
    pub tools: Vec<String>,
    pub estimated_tokens: usize,
    pub prefix_fingerprint: String,
    pub compacted: bool,
    pub dropped: Vec<agent_core::traits::context::DroppedItem>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LlmRequestStartedPayload {
    pub model: String,
    pub provider: String,
    pub purpose: String,
    pub stream: bool,
    pub thinking: ThinkingConfig,
    pub tool_choice: String,
    pub tools: Vec<String>,
    pub message_count: usize,
    pub estimated_input_tokens: usize,
    pub prefix_fingerprint: String,
    /// 参数过滤留痕（REQ-05 核心）：不落盘则评测无法解释「为什么调参没效果」。
    pub param_decisions: Vec<ParamDecision>,
    /// 参数来源层（解析链）。
    pub param_sources: std::collections::BTreeMap<String, ParamLayer>,
    /// 历史 `reasoning_content` 回传校验结果（LLM-04）。
    pub reasoning_roundtrip_ok: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct LlmRequestFinishedPayload {
    pub model: String,
    pub purpose: String,
    pub finish_reason: FinishReason,
    pub usage: Usage,
    pub attempts: u32,
    pub duration_ms: i64,
    pub tool_calls: Vec<String>,
    pub has_reasoning_content: bool,
    pub answer_chars: usize,
    pub param_decisions: Vec<ParamDecision>,
    pub adapter_param_decisions: Vec<ParamDecision>,
    pub cost_micro_cny: u64,
    pub price_tier: PriceTier,
    pub pricing_missing: bool,
    pub request_id: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LlmRetryPayload {
    pub attempt: u32,
    pub max_attempts: u32,
    pub delay_ms: u64,
    pub error_code: String,
    pub error_message: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolCallStartedPayload {
    pub tool: String,
    pub call_id: String,
    pub side_effect: String,
    pub risk: String,
    pub arguments_preview: String,
    pub parallel: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolCallFinishedPayload {
    pub tool: String,
    pub call_id: String,
    pub executed: bool,
    pub is_error: bool,
    pub truncated: bool,
    pub content_chars: usize,
    pub duration_ms: i64,
    pub surcharge_micro_cny: u64,
    pub artifacts: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct PermissionDecidedPayload {
    pub tool: String,
    pub call_id: String,
    pub decision: String,
    pub source: String,
    pub reason: String,
    pub rule_id: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PermissionAskedPayload {
    pub tool: String,
    pub call_id: String,
    pub approval_id: String,
    pub side_effect: String,
    pub risk: String,
    pub arguments_preview: String,
    pub reason: String,
    pub allow_session_grant: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ApprovalResolvedPayload {
    pub tool: String,
    pub call_id: String,
    pub approval_id: String,
    pub outcome: String,
    pub feedback: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolLoopDetectedPayload {
    pub tool: String,
    pub signature: String,
    pub repeats: u32,
    pub limit: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct ErrorPayload {
    pub code: String,
    pub sub_code: String,
    pub message: String,
    pub retryable: bool,
    pub scope: String,
}

impl ErrorPayload {
    pub fn from_error(err: &AgentError, scope: impl Into<String>) -> Self {
        Self {
            code: err.code().to_string(),
            sub_code: err.sub_code(),
            message: err.user_message(),
            retryable: err.retryable(),
            scope: scope.into(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BudgetExceededPayload {
    pub violation: BudgetViolation,
    pub message: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct PricingMissingPayload {
    pub model: String,
    pub date: String,
    pub usage: Usage,
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::ids::FixedClock;
    use std::sync::Mutex;

    #[derive(Debug, Default)]
    struct VecSink(Mutex<Vec<AgentEvent>>);

    impl EventSink for VecSink {
        fn emit(&self, event: AgentEvent) {
            if let Ok(mut g) = self.0.lock() {
                g.push(event);
            }
        }
    }

    struct UpperRedactor;
    impl Redactor for UpperRedactor {
        fn redact_value(&self, value: &mut Value) {
            // 真实脱敏器必须递归处理对象/数组，否则嵌套 payload 会漏脱敏。
            match value {
                Value::String(s) => *value = Value::String(s.replace("secret", "***")),
                Value::Object(map) => {
                    for v in map.values_mut() {
                        self.redact_value(v);
                    }
                }
                Value::Array(items) => {
                    for v in items.iter_mut() {
                        self.redact_value(v);
                    }
                }
                _ => {}
            }
        }
        fn redact_str(&self, s: &str) -> String {
            s.replace("secret", "***")
        }
    }

    #[test]
    fn emit_uses_injected_clock_and_context() {
        let sink = Arc::new(VecSink::default());
        let pub_ = EventPublisher::new(sink.clone(), Arc::new(FixedClock::new(42)));
        let mut ctx = EventContext::default();
        ctx.tool_call_id = Some("call_1".into());
        pub_.emit(
            EventKind::ToolCallStarted,
            &ctx,
            ToolCallStartedPayload {
                tool: "read_file".into(),
                call_id: "call_1".into(),
                side_effect: "read_local".into(),
                risk: "low".into(),
                arguments_preview: "{}".into(),
                parallel: false,
            },
        );
        let events = sink.0.lock().expect("lock").clone();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].ts_ms, 42);
        assert_eq!(events[0].ctx.tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(events[0].payload["tool"], "read_file");
    }

    #[test]
    fn redactor_is_applied_at_the_exit() {
        let sink = Arc::new(VecSink::default());
        let pub_ = EventPublisher::new(sink.clone(), Arc::new(FixedClock::new(1)))
            .with_redactor(Arc::new(UpperRedactor));
        pub_.emit(
            EventKind::Error,
            &EventContext::default(),
            serde_json::json!({"message": "my secret key"}),
        );
        let events = sink.0.lock().expect("lock").clone();
        assert_eq!(events[0].payload["message"], "my *** key");
    }

    #[test]
    fn custom_kinds_roundtrip_as_other() {
        let kind = custom_kind(EVT_LOOP_STATE_CHANGED);
        let v = serde_json::to_value(&kind).expect("ser");
        assert_eq!(v, "loop_state_changed");
        let back: EventKind = serde_json::from_value(v).expect("de");
        assert_eq!(back, kind);
    }
}
