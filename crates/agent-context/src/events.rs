//! CTX-07：上下文事件负载与发布。
//!
//! 事件是 EVAL/OPS 的唯一数据源，因此组装与压缩必须留痕：
//! - `ContextAssembled`：`prefix_fingerprint`、估算 token、dropped 汇总、是否破坏历史；
//! - `ContextCompacted`：压缩前后 token、丢弃明细、回收单元数、是否回滚。
//!
//! 文档/图片类事件只记录元数据与 token 成本，**不记录原文**（合规）。

use agent_core::event::{AgentEvent, EventContext, EventKind, EventSink};
use agent_core::traits::context::DroppedItem;
use serde::{Deserialize, Serialize};

/// `ContextAssembled` 事件负载。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ContextAssembledPayload {
    /// 稳定前缀指纹（sha256）。
    pub prefix_fingerprint: String,
    /// 估算输入 token（消息 + 工具定义）。
    pub estimated_tokens: usize,
    pub message_count: usize,
    pub tool_count: usize,
    /// 是否发生过压缩。
    pub compacted: bool,
    /// 历史是否被改写（压缩 / 文档降级会破坏前缀缓存，必须可观测）。
    pub history_mutated: bool,
    pub document_refs: usize,
    pub input_limit: usize,
    pub soft_limit: usize,
    /// 丢弃明细。
    pub dropped: Vec<DroppedItem>,
    /// 丢弃 token 合计。
    pub dropped_tokens: usize,
}

/// `ContextCompacted` 事件负载。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ContextCompactedPayload {
    pub tokens_before: usize,
    pub tokens_after: usize,
    pub target_tokens: usize,
    pub units_dropped: usize,
    pub rolled_back: bool,
    pub dropped: Vec<DroppedItem>,
}

impl ContextAssembledPayload {
    /// 丢弃 token 合计。
    pub fn dropped_tokens(&self) -> usize {
        self.dropped.iter().map(|d| d.tokens).sum()
    }
}

/// 当前 Unix 毫秒时间戳。
pub fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}

/// 发布 `ContextAssembled` 事件。
pub fn emit_assembled(
    sink: &dyn EventSink,
    ctx: EventContext,
    payload: &ContextAssembledPayload,
    now_ms: i64,
) {
    let event = AgentEvent::builder(EventKind::ContextAssembled)
        .payload(payload)
        .build(now_ms);
    sink.emit(AgentEvent { ctx, ..event });
}

/// 发布 `ContextCompacted` 事件。
pub fn emit_compacted(
    sink: &dyn EventSink,
    ctx: EventContext,
    payload: &ContextCompactedPayload,
    now_ms: i64,
) {
    let event = AgentEvent::builder(EventKind::ContextCompacted)
        .payload(payload)
        .build(now_ms);
    sink.emit(AgentEvent { ctx, ..event });
}
