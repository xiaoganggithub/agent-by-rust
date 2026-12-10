//! 工具事件埋点（INF-03）。
//!
//! 每个工具调用发 `ToolCallStarted` / `ToolCallFinished`（含耗时、截断标记、错误码）；
//! 幂等工具重试前发 `ToolRestarted`。
//!
//! 隐私：事件**不记录参数原文**，只记录参数键与字节数（PERM-06/12）。

use agent_core::event::{AgentEvent, EventContext, EventKind, EventSink};
use agent_core::ids::{Clock, SystemClock};
use agent_core::traits::tool::{
    RiskLevel, SideEffect, ToolContext, ToolOutput, ToolSource, ToolSpec,
};
use serde::Serialize;
use serde_json::Value;

/// `ToolCallStarted` 负载。
#[derive(Debug, Clone, Serialize)]
pub struct ToolCallStartedPayload {
    pub tool: String,
    pub source: ToolSource,
    pub version: String,
    pub side_effect: SideEffect,
    pub risk: RiskLevel,
    pub attempt: u32,
    /// 参数键（不含取值）。
    pub arg_keys: Vec<String>,
    pub args_bytes: usize,
}

/// `ToolCallFinished` 负载。
#[derive(Debug, Clone, Serialize)]
pub struct ToolCallFinishedPayload {
    pub tool: String,
    pub attempt: u32,
    pub elapsed_ms: u64,
    pub truncated: bool,
    pub is_error: bool,
    /// 失败时的一级错误码（`AgentError::code()`）。
    pub error_code: Option<String>,
    /// 失败时的细分错误码。
    pub error_sub_code: Option<String>,
    pub output_chars: usize,
    pub artifacts: usize,
}

/// `ToolRestarted` 负载（重试前发；TOOL-04 的进程级重启留 M2）。
#[derive(Debug, Clone, Serialize)]
pub struct ToolRestartedPayload {
    pub tool: String,
    /// 即将开始的尝试序号。
    pub next_attempt: u32,
    pub reason: String,
    pub backoff_ms: u64,
}

fn event_ctx(ctx: &ToolContext, call_id: Option<&str>) -> EventContext {
    let mut ids = ctx.ids.clone();
    if let Some(id) = call_id {
        ids.tool_call_id = Some(id.to_string());
    }
    ids
}

fn publish(ctx: &ToolContext, ids: EventContext, kind: EventKind, payload: Value) {
    let now_ms = SystemClock.now_ms();
    ctx.events.emit(AgentEvent::new(kind, ids, payload, now_ms));
}

/// 发 `ToolCallStarted`。
pub fn emit_started(
    ctx: &ToolContext,
    call_id: Option<&str>,
    spec: &ToolSpec,
    args: &Value,
    attempt: u32,
) {
    let payload = ToolCallStartedPayload {
        tool: spec.name.clone(),
        source: spec.source.clone(),
        version: spec.version.clone(),
        side_effect: spec.side_effect,
        risk: spec.risk,
        attempt,
        arg_keys: args
            .as_object()
            .map(|o| o.keys().cloned().collect())
            .unwrap_or_default(),
        args_bytes: args.to_string().len(),
    };
    let value = serde_json::to_value(&payload).unwrap_or(Value::Null);
    publish(
        ctx,
        event_ctx(ctx, call_id),
        EventKind::ToolCallStarted,
        value,
    );
}

/// 发 `ToolCallFinished`（成功或失败都发）。
pub fn emit_finished(
    ctx: &ToolContext,
    call_id: Option<&str>,
    spec: &ToolSpec,
    attempt: u32,
    elapsed_ms: u64,
    output: Option<&ToolOutput>,
    error: Option<&agent_core::error::AgentError>,
) {
    let payload = ToolCallFinishedPayload {
        tool: spec.name.clone(),
        attempt,
        elapsed_ms,
        truncated: output.map(|o| o.truncated).unwrap_or(false),
        is_error: output.map(|o| o.is_error).unwrap_or(true),
        error_code: error.map(|e| e.code().to_string()),
        error_sub_code: error.map(|e| e.sub_code()),
        output_chars: output.map(|o| o.content.chars().count()).unwrap_or(0),
        artifacts: output.map(|o| o.artifacts.len()).unwrap_or(0),
    };
    let value = serde_json::to_value(&payload).unwrap_or(Value::Null);
    publish(
        ctx,
        event_ctx(ctx, call_id),
        EventKind::ToolCallFinished,
        value,
    );
}

/// 发 `ToolRestarted`（仅幂等工具重试前）。
pub fn emit_restarted(
    ctx: &ToolContext,
    call_id: Option<&str>,
    spec: &ToolSpec,
    next_attempt: u32,
    reason: &str,
    backoff_ms: u64,
) {
    let payload = ToolRestartedPayload {
        tool: spec.name.clone(),
        next_attempt,
        reason: reason.to_string(),
        backoff_ms,
    };
    let value = serde_json::to_value(&payload).unwrap_or(Value::Null);
    publish(
        ctx,
        event_ctx(ctx, call_id),
        EventKind::ToolRestarted,
        value,
    );
}

/// 事件录制器（测试与本地诊断用；非阻塞语义由 `Mutex<Vec>` 保证）。
#[derive(Debug, Default)]
pub struct RecordingSink {
    events: std::sync::Mutex<Vec<AgentEvent>>,
}

impl RecordingSink {
    pub fn new() -> Self {
        Self::default()
    }

    /// 已录制事件（克隆）。
    pub fn events(&self) -> Vec<AgentEvent> {
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// 指定种类的事件。
    pub fn of_kind(&self, kind: &EventKind) -> Vec<AgentEvent> {
        self.events()
            .into_iter()
            .filter(|e| &e.kind == kind)
            .collect()
    }

    pub fn len(&self) -> usize {
        self.events.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl EventSink for RecordingSink {
    fn emit(&self, event: AgentEvent) {
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::CancelToken;
    use agent_core::traits::tool::read_only_spec;
    use std::sync::Arc;

    fn ctx_with(sink: Arc<RecordingSink>) -> ToolContext {
        ToolContext {
            cancel: CancelToken::new(),
            events: sink,
            ids: EventContext::default(),
            workspace_root: std::path::PathBuf::from("/tmp"),
            allowed_paths: vec![],
            allow_network: false,
            deadline_ms: None,
        }
    }

    #[test]
    fn started_and_finished_events_carry_required_fields() {
        let sink = Arc::new(RecordingSink::new());
        let ctx = ctx_with(sink.clone());
        let spec = read_only_spec("read_file", "read");
        let args = serde_json::json!({"path": "a.txt", "limit": 10});

        emit_started(&ctx, Some("call_1"), &spec, &args, 1);
        let out = ToolOutput::ok("hello").truncated(true);
        emit_finished(&ctx, Some("call_1"), &spec, 1, 12, Some(&out), None);

        let started = sink.of_kind(&EventKind::ToolCallStarted);
        assert_eq!(started.len(), 1);
        assert_eq!(started[0].ctx.tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(started[0].payload["tool"], "read_file");
        assert_eq!(started[0].payload["attempt"], 1);
        let keys = started[0].payload["arg_keys"].as_array().expect("keys");
        assert_eq!(keys.len(), 2);
        assert!(
            started[0].payload.get("path").is_none(),
            "事件不得记录参数原文"
        );

        let finished = sink.of_kind(&EventKind::ToolCallFinished);
        assert_eq!(finished.len(), 1);
        assert_eq!(finished[0].payload["elapsed_ms"], 12);
        assert_eq!(finished[0].payload["truncated"], true);
        assert_eq!(finished[0].payload["is_error"], false);
        assert!(finished[0].payload["error_code"].is_null());
    }

    #[test]
    fn failure_event_carries_error_code() {
        let sink = Arc::new(RecordingSink::new());
        let ctx = ctx_with(sink.clone());
        let spec = read_only_spec("read_file", "read");
        let err = agent_core::error::AgentError::timeout("tool:read_file", 100);
        emit_finished(&ctx, None, &spec, 2, 100, None, Some(&err));

        let finished = sink.of_kind(&EventKind::ToolCallFinished);
        assert_eq!(finished[0].payload["error_code"], "timeout");
        assert_eq!(finished[0].payload["is_error"], true);
        assert_eq!(finished[0].payload["attempt"], 2);
    }

    #[test]
    fn restarted_event_is_emitted_with_backoff() {
        let sink = Arc::new(RecordingSink::new());
        let ctx = ctx_with(sink.clone());
        let spec = read_only_spec("read_file", "read");
        emit_restarted(&ctx, Some("c"), &spec, 2, "timeout", 200);
        let restarted = sink.of_kind(&EventKind::ToolRestarted);
        assert_eq!(restarted.len(), 1);
        assert_eq!(restarted[0].payload["next_attempt"], 2);
        assert_eq!(restarted[0].payload["backoff_ms"], 200);
    }
}
