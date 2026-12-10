//! 事件负载（INF-03 / LLM-07）。
//!
//! 适配器只发三类事件：
//! - `LlmRequestStarted`：请求前（含参数过滤留痕、strict 降级、reasoning 回传风险）；
//! - `LlmRequestFinished`：请求后（含 usage、缓存命中率、成本、耗时、参数留痕）；
//! - `LlmDelta`：**默认不发**（不落盘），仅当 `DeepSeekConfig::emit_delta_events` 打开。
//!
//! 发布永不阻塞：`EventSink::emit` 由实现保证非阻塞。

use serde::Serialize;

use agent_core::capabilities::{ParamDecision, ThinkingConfig};
use agent_core::event::{AgentEvent, EventBuilder, EventContext, EventKind, EventSink};
use agent_core::ids::Clock;
use agent_core::message::{FinishReason, Usage};
use agent_core::traits::llm::RequestMetadata;

use crate::usage::{CacheMetrics, CostReport};

/// provider 标识。
pub const PROVIDER: &str = "deepseek";

/// `LlmRequestStarted` 负载。
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LlmRequestStartedPayload {
    pub provider: &'static str,
    pub model: String,
    pub purpose: String,
    pub stream: bool,
    pub message_count: usize,
    pub tool_count: usize,
    /// 最终思考配置（可能被能力矩阵强制关闭）。
    pub thinking: ThinkingConfig,
    /// 参数过滤留痕（**必须落盘**，否则评测无法解释「调参为何无效」）。
    pub param_decisions: Vec<ParamDecision>,
    pub strict_applied: bool,
    pub strict_downgrade: Option<String>,
    pub roundtrip_reasoning: bool,
    /// 缺 `reasoning_content` 的历史 assistant 消息下标（LLM-04 风险）。
    pub reasoning_issue_indexes: Vec<usize>,
    pub schema_note_count: usize,
    pub estimated_input_tokens: usize,
}

/// 请求结局。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Ok,
    Error,
    Cancelled,
}

/// `LlmRequestFinished` 负载。
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LlmRequestFinishedPayload {
    pub provider: &'static str,
    pub model: String,
    pub purpose: String,
    pub stream: bool,
    pub outcome: Outcome,
    /// 单调时钟耗时（毫秒）。
    pub duration_ms: i64,
    pub usage: Usage,
    /// 缓存命中率指标（LLM-07 单独出指标）。
    pub cache: CacheMetrics,
    pub cost: CostReport,
    pub finish_reason: Option<FinishReason>,
    pub request_id: Option<String>,
    pub param_decisions: Vec<ParamDecision>,
    pub strict_applied: bool,
    pub strict_downgrade: Option<String>,
    /// 失败时的细分错误码与可重试性（便于 EVAL 聚合）。
    pub error_code: Option<String>,
    pub error_retryable: Option<bool>,
}

/// `LlmDelta` 负载（默认不发）。
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LlmDeltaPayload {
    pub provider: &'static str,
    pub model: String,
    pub purpose: String,
    /// `text` / `reasoning` / `tool_call`。
    pub delta_kind: &'static str,
    pub text: String,
}

/// 由请求元数据构造事件上下文（全链路 ID）。
pub fn event_context(md: &RequestMetadata) -> EventContext {
    EventContext {
        trace_id: md.trace_id,
        turn_id: md.turn_id,
        task_id: md.task_id,
        step_id: md.step_id,
        tool_call_id: None,
        sub_agent_id: None,
    }
}

/// 构造事件（时间戳由注入的时钟提供，保证可复现）。
pub fn build_event(
    kind: EventKind,
    ids: &EventContext,
    payload: impl Serialize,
    now_ms: i64,
) -> AgentEvent {
    let mut b: EventBuilder = AgentEvent::builder(kind).payload(payload);
    if let Some(id) = ids.trace_id {
        b = b.trace(id);
    }
    if let Some(id) = ids.turn_id {
        b = b.turn(id);
    }
    if let Some(id) = ids.task_id {
        b = b.task(id);
    }
    if let Some(id) = ids.step_id {
        b = b.step(id);
    }
    if let Some(id) = &ids.tool_call_id {
        b = b.tool_call(id.clone());
    }
    if let Some(id) = &ids.sub_agent_id {
        b = b.sub_agent(id.clone());
    }
    b.build(now_ms)
}

/// 发布 `LlmRequestStarted`。
pub fn emit_started(
    sink: &dyn EventSink,
    clock: &dyn Clock,
    ids: &EventContext,
    payload: LlmRequestStartedPayload,
) {
    sink.emit(build_event(
        EventKind::LlmRequestStarted,
        ids,
        payload,
        clock.now_ms(),
    ));
}

/// 发布 `LlmRequestFinished`。
pub fn emit_finished(
    sink: &dyn EventSink,
    clock: &dyn Clock,
    ids: &EventContext,
    payload: LlmRequestFinishedPayload,
) {
    sink.emit(build_event(
        EventKind::LlmRequestFinished,
        ids,
        payload,
        clock.now_ms(),
    ));
}

/// 发布 `LlmDelta`（调用方负责判断是否开启）。
pub fn emit_delta(
    sink: &dyn EventSink,
    clock: &dyn Clock,
    ids: &EventContext,
    payload: LlmDeltaPayload,
) {
    sink.emit(build_event(
        EventKind::LlmDelta,
        ids,
        payload,
        clock.now_ms(),
    ));
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use agent_core::ParamDropReason;
    use agent_core::event::NoopSink;
    use agent_core::ids::{FixedClock, TraceId};

    #[test]
    fn event_context_carries_trace_ids() {
        let md = RequestMetadata {
            trace_id: Some(TraceId::new()),
            purpose: "agent_step".into(),
            ..Default::default()
        };
        let ctx = event_context(&md);
        assert!(ctx.trace_id.is_some());
        assert!(ctx.tool_call_id.is_none());
    }

    #[test]
    fn started_event_serializes_param_decisions() {
        let sink = NoopSink;
        let clock = FixedClock::new(1_700_000_000_000);
        let ids = EventContext::default();
        let payload = LlmRequestStartedPayload {
            provider: PROVIDER,
            model: "deepseek-flash".into(),
            purpose: "agent_step".into(),
            stream: false,
            message_count: 2,
            tool_count: 1,
            thinking: ThinkingConfig::default(),
            param_decisions: vec![ParamDecision::dropped(
                "temperature",
                Some(agent_core::ParamValue::Float(0.7)),
                ParamDropReason::IgnoredWhenThinking,
            )],
            strict_applied: false,
            strict_downgrade: Some("未请求 strict".into()),
            roundtrip_reasoning: true,
            reasoning_issue_indexes: vec![1],
            schema_note_count: 0,
            estimated_input_tokens: 42,
        };
        let ev = build_event(
            EventKind::LlmRequestStarted,
            &ids,
            payload.clone(),
            clock.now_ms(),
        );
        let v = serde_json::to_value(&ev).unwrap();
        assert_eq!(v["kind"], "llm_request_started");
        assert_eq!(v["payload"]["param_decisions"][0]["param"], "temperature");
        assert_eq!(
            v["payload"]["param_decisions"][0]["drop_reason"],
            "ignored_when_thinking"
        );
        assert_eq!(v["ts_ms"], 1_700_000_000_000i64);
        // 不 panic 即可（NoopSink）
        emit_started(&sink, &clock, &ids, payload);
    }

    #[test]
    fn finished_payload_includes_cache_and_cost() {
        let payload = LlmRequestFinishedPayload {
            provider: PROVIDER,
            model: "deepseek-flash".into(),
            purpose: "agent_step".into(),
            stream: true,
            outcome: Outcome::Ok,
            duration_ms: 12,
            usage: Usage {
                prompt_tokens: 100,
                completion_tokens: 10,
                prompt_cache_hit_tokens: 90,
                prompt_cache_miss_tokens: 10,
                reasoning_tokens: 5,
            },
            cache: crate::usage::cache_metrics(
                &Usage {
                    prompt_tokens: 100,
                    completion_tokens: 10,
                    prompt_cache_hit_tokens: 90,
                    prompt_cache_miss_tokens: 10,
                    reasoning_tokens: 5,
                },
                64,
            ),
            cost: CostReport {
                date: "2026-12-09".into(),
                tier: agent_core::PriceTier::Peak,
                token_cost_micro_cny: Some(1_000),
                pricing_found: true,
            },
            finish_reason: Some(FinishReason::Stop),
            request_id: Some("req_1".into()),
            param_decisions: Vec::new(),
            strict_applied: false,
            strict_downgrade: None,
            error_code: None,
            error_retryable: None,
        };
        let v = serde_json::to_value(&payload).unwrap();
        assert_eq!(v["cache"]["hit_ratio_bps"], 9_000);
        assert_eq!(v["cost"]["token_cost_micro_cny"], 1_000);
        assert_eq!(v["outcome"], "ok");
    }
}
