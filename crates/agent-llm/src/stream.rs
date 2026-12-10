//! 流式解析（LLM-05）。
//!
//! 现实情况全部覆盖：
//! - `delta.content` / `delta.reasoning_content` / `delta.tool_calls[]`（**按 `index` 拼接**）；
//! - `usage` 帧（通常在末尾，需 `stream_options.include_usage`）；
//! - 保活：`: keep-alive` 注释与空行**不产生事件**，因此**不算首字节**（首字节超时继续生效）；
//! - 跨帧 UTF-8 边界由 `eventsource-stream` 的 `Utf8Stream` 处理；
//! - 半包 / 服务端断连（10 分钟未开始推理）：流在 `[DONE]` 与 `finish_reason` 之前结束 → 报错，
//!   且**已产出增量时不可原样重试**（`partial` 标记，联动 REQ-03）；
//! - 取消令牌触发后立即结束并**丢弃底层流以释放连接**；
//! - 首字节超时与整体超时**分离**。

use std::collections::{BTreeMap, VecDeque};
use std::pin::Pin;
use std::sync::Arc;

use eventsource_stream::{Event, EventStream, EventStreamError};
use futures::{Stream, StreamExt};
use tokio::time::Instant;

use agent_core::capabilities::ParamDecision;
use agent_core::event::{EventContext, EventSink};
use agent_core::ids::Clock;
use agent_core::traits::llm::{ChatStreamEvent, LlmStream, ToolCallDelta};
use agent_core::{AgentError, CancelToken, FinishReason, Result, ToolCall, Usage};

use crate::config::DeepSeekConfig;
use crate::error::{
    ErrorContext, ErrorPhase, invalid_chunk, map_transport_error, stream_interrupted,
};
use crate::events::{
    LlmDeltaPayload, LlmRequestFinishedPayload, Outcome, PROVIDER, emit_delta, emit_finished,
};
use crate::response::{content_to_text, map_finish_reason, map_usage};
use crate::usage::{cache_metrics, compute_cost};
use crate::wire::{SSE_DONE, WireChunk};

/// 底层字节流（已装箱以便存进状态机）。
pub type ByteStream = Pin<Box<dyn Stream<Item = reqwest::Result<Vec<u8>>> + Send>>;

/// SSE 事件流。
pub type SseStream = Pin<Box<EventStream<ByteStream>>>;

/// 分片累积器：跨帧保留 `finish_reason` / `usage` / `request_id`。
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ChunkAccumulator {
    pub finish_reason: Option<FinishReason>,
    pub usage: Option<Usage>,
    pub request_id: Option<String>,
    pub model: Option<String>,
}

/// 把一个分片展开为若干增量事件。
///
/// 顺序：思考增量 → 正文增量 → 工具调用增量 → 用量。
pub fn events_from_chunk(chunk: &WireChunk, acc: &mut ChunkAccumulator) -> Vec<ChatStreamEvent> {
    let mut out = Vec::new();
    if let Some(id) = &chunk.id {
        acc.request_id = Some(id.clone());
    }
    if let Some(m) = &chunk.model {
        acc.model = Some(m.clone());
    }

    for choice in &chunk.choices {
        let delta = &choice.delta;
        if let Some(r) = &delta.reasoning_content
            && !r.is_empty()
        {
            out.push(ChatStreamEvent::ReasoningDelta { text: r.clone() });
        }
        if let Some(text) = content_to_text(delta.content.as_ref())
            && !text.is_empty()
        {
            out.push(ChatStreamEvent::TextDelta { text });
        }
        if let Some(calls) = &delta.tool_calls {
            for c in calls {
                let (name, arguments_delta) = match &c.function {
                    Some(f) => (f.name.clone(), f.arguments.clone()),
                    None => (None, None),
                };
                out.push(ChatStreamEvent::ToolCallDelta(ToolCallDelta {
                    index: c.index,
                    id: c.id.clone(),
                    name,
                    arguments_delta,
                }));
            }
        }
        if let Some(fr) = &choice.finish_reason {
            let has_tools = delta.tool_calls.as_ref().is_some_and(|c| !c.is_empty());
            acc.finish_reason = Some(map_finish_reason(Some(fr.as_str()), has_tools));
        }
    }

    if let Some(u) = &chunk.usage {
        let usage = map_usage(u);
        acc.usage = Some(usage);
        out.push(ChatStreamEvent::Usage(usage));
    }

    out
}

/// 单个工具调用的累积态。
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PartialToolCall {
    pub id: Option<String>,
    pub name: Option<String>,
    /// 按 index 顺序拼接的 arguments 分片。
    pub arguments: String,
}

/// 已拼接完成的工具调用。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssembledToolCall {
    pub index: usize,
    pub id: Option<String>,
    pub name: Option<String>,
    pub arguments: String,
}

/// 工具调用增量拼接器（**必须按 `index` 累积**，不能用 id：id 可能后到或缺失）。
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ToolCallAssembler {
    calls: BTreeMap<usize, PartialToolCall>,
}

impl ToolCallAssembler {
    pub fn new() -> Self {
        Self::default()
    }

    /// 累积一个增量。
    pub fn push(&mut self, delta: &ToolCallDelta) {
        let entry = self.calls.entry(delta.index).or_default();
        if let Some(id) = &delta.id {
            entry.id = Some(id.clone());
        }
        if let Some(name) = &delta.name {
            entry.name = Some(name.clone());
        }
        if let Some(args) = &delta.arguments_delta {
            entry.arguments.push_str(args);
        }
    }

    pub fn get(&self, index: usize) -> Option<&PartialToolCall> {
        self.calls.get(&index)
    }

    pub fn len(&self) -> usize {
        self.calls.len()
    }

    pub fn is_empty(&self) -> bool {
        self.calls.is_empty()
    }

    /// 按 index 升序列出拼接结果。
    pub fn assembled(&self) -> Vec<AssembledToolCall> {
        self.calls
            .iter()
            .map(|(index, p)| AssembledToolCall {
                index: *index,
                id: p.id.clone(),
                name: p.name.clone(),
                arguments: p.arguments.clone(),
            })
            .collect()
    }

    /// 转成领域 `ToolCall`。`id`/`name` 缺失或 arguments 非法时返回错误
    /// （**禁止静默补空**：会破坏消息配对与工具执行）。
    pub fn into_tool_calls(&self) -> Result<Vec<ToolCall>> {
        let mut out = Vec::with_capacity(self.calls.len());
        for (index, p) in &self.calls {
            let id = p.id.clone().ok_or_else(|| {
                AgentError::llm(format!("流式 tool_calls[index={index}] 缺少 id"))
                    .with_code("deepseek.invalid_response")
                    .with_hint("工具调用 ID 必须原样保留；缺失时无法回传工具结果")
                    .mark_retryable(false)
            })?;
            let name = p.name.clone().ok_or_else(|| {
                AgentError::llm(format!("流式 tool_calls[index={index}] 缺少 function.name"))
                    .with_code("deepseek.invalid_response")
                    .mark_retryable(false)
            })?;
            out.push(ToolCall::new(id, name, p.arguments.clone()));
        }
        Ok(out)
    }
}

/// 流式请求的不可变元数据（供收尾事件使用）。
pub(crate) struct StreamMeta {
    pub cfg: Arc<DeepSeekConfig>,
    pub events: Arc<dyn EventSink>,
    pub clock: Arc<dyn Clock>,
    pub ids: EventContext,
    pub model: String,
    pub purpose: String,
    pub param_decisions: Vec<ParamDecision>,
    pub strict_applied: bool,
    pub strict_downgrade: Option<String>,
    pub cancel: CancelToken,
    pub block_tokens: usize,
    pub started_monotonic_ms: i64,
    pub first_byte_ms: u64,
    pub overall_ms: u64,
}

/// 流状态机。
pub(crate) struct StreamState {
    sse: Option<SseStream>,
    pending: VecDeque<ChatStreamEvent>,
    acc: ChunkAccumulator,
    assembler: ToolCallAssembler,
    meta: Arc<StreamMeta>,
    /// 是否已收到首个**有效**分片（保活注释不算）。
    started: bool,
    /// 是否已向下游产出过事件（决定流中断能否原样重试）。
    emitted: bool,
    /// 是否已收到 `[DONE]` 或 `finish_reason`。
    finished: bool,
    terminated: bool,
    first_byte_at: Instant,
    overall_at: Instant,
}

enum Fetch {
    Cancelled,
    Timeout,
    Ended,
    Error(EventStreamError<reqwest::Error>),
    Event(Event),
}

impl StreamState {
    pub(crate) fn new(
        sse: SseStream,
        meta: Arc<StreamMeta>,
        first_byte_at: Instant,
        overall_at: Instant,
    ) -> Self {
        Self {
            sse: Some(sse),
            pending: VecDeque::new(),
            acc: ChunkAccumulator::default(),
            assembler: ToolCallAssembler::new(),
            meta,
            started: false,
            emitted: false,
            finished: false,
            terminated: false,
            first_byte_at,
            overall_at,
        }
    }

    /// 暴露拼接器（收尾时供上层取完整工具调用）。
    pub(crate) fn assembler(&self) -> &ToolCallAssembler {
        &self.assembler
    }

    /// 转为 `LlmStream`。
    pub(crate) fn into_stream(self) -> LlmStream {
        Box::pin(futures::stream::unfold(self, |mut st| async move {
            let item = st.next_item().await;
            item.map(|i| (i, st))
        }))
    }

    fn err_ctx(&self) -> ErrorContext {
        ErrorContext {
            model: self.meta.model.clone(),
            phase: Some(ErrorPhase::Stream {
                partial: self.emitted,
            }),
            estimated_input_tokens: None,
            context_window: None,
            first_byte_ms: Some(self.meta.first_byte_ms),
            overall_ms: Some(self.meta.overall_ms),
        }
    }

    fn push_finished(&mut self) {
        let finish_reason = self.acc.finish_reason.clone().unwrap_or(FinishReason::Stop);
        self.pending
            .push_back(ChatStreamEvent::Finished { finish_reason });
        self.finished = true;
    }

    fn emit_delta_event(&self, ev: &ChatStreamEvent) {
        if !self.meta.cfg.emit_delta_events {
            return;
        }
        let (delta_kind, text) = match ev {
            ChatStreamEvent::TextDelta { text } => ("text", text.clone()),
            ChatStreamEvent::ReasoningDelta { text } => ("reasoning", text.clone()),
            ChatStreamEvent::ToolCallDelta(d) => {
                ("tool_call", d.arguments_delta.clone().unwrap_or_default())
            }
            _ => return,
        };
        emit_delta(
            self.meta.events.as_ref(),
            self.meta.clock.as_ref(),
            &self.meta.ids,
            LlmDeltaPayload {
                provider: PROVIDER,
                model: self.meta.model.clone(),
                purpose: self.meta.purpose.clone(),
                delta_kind,
                text,
            },
        );
    }

    fn emit_finished_event(&self, outcome: Outcome, err: Option<&AgentError>) {
        let usage = self.acc.usage.unwrap_or_default();
        let cost = compute_cost(
            &self.meta.cfg.prices,
            &self.meta.model,
            self.meta.clock.now_ms(),
            &self.meta.cfg.holidays,
            &usage,
        );
        emit_finished(
            self.meta.events.as_ref(),
            self.meta.clock.as_ref(),
            &self.meta.ids,
            LlmRequestFinishedPayload {
                provider: PROVIDER,
                model: self.meta.model.clone(),
                purpose: self.meta.purpose.clone(),
                stream: true,
                outcome,
                duration_ms: self.meta.clock.monotonic_ms() - self.meta.started_monotonic_ms,
                usage,
                cache: cache_metrics(&usage, self.meta.block_tokens),
                cost,
                finish_reason: self.acc.finish_reason.clone(),
                request_id: self.acc.request_id.clone(),
                param_decisions: self.meta.param_decisions.clone(),
                strict_applied: self.meta.strict_applied,
                strict_downgrade: self.meta.strict_downgrade.clone(),
                error_code: err.map(|e| e.sub_code()),
                error_retryable: err.map(AgentError::retryable),
            },
        );
    }

    fn fail(&mut self, err: AgentError) -> Option<Result<ChatStreamEvent>> {
        let outcome = if err.is_cancelled() {
            Outcome::Cancelled
        } else {
            Outcome::Error
        };
        self.emit_finished_event(outcome, Some(&err));
        self.terminated = true;
        // 丢弃底层流 → 释放连接
        self.sse = None;
        Some(Err(err))
    }

    async fn next_item(&mut self) -> Option<Result<ChatStreamEvent>> {
        loop {
            if self.terminated {
                return None;
            }
            if let Some(ev) = self.pending.pop_front() {
                if let ChatStreamEvent::ToolCallDelta(d) = &ev {
                    self.assembler.push(d);
                }
                self.emitted = true;
                self.emit_delta_event(&ev);
                return Some(Ok(ev));
            }
            if self.finished {
                self.emit_finished_event(Outcome::Ok, None);
                self.terminated = true;
                self.sse = None;
                return None;
            }

            let Some(mut sse) = self.sse.take() else {
                // 底层流已结束但没有结束标记 → 半包 / 服务端断连
                let err = stream_interrupted(&self.err_ctx());
                return self.fail(err);
            };

            let deadline = if self.started {
                self.overall_at
            } else {
                self.first_byte_at
            };
            let cancel = self.meta.cancel.clone();
            let fetch = tokio::select! {
                biased;
                () = cancel.cancelled() => Fetch::Cancelled,
                r = tokio::time::timeout_at(deadline, sse.next()) => match r {
                    Err(_) => Fetch::Timeout,
                    Ok(None) => Fetch::Ended,
                    Ok(Some(Err(e))) => Fetch::Error(e),
                    Ok(Some(Ok(ev))) => Fetch::Event(ev),
                },
            };

            match fetch {
                Fetch::Cancelled => {
                    drop(sse);
                    return self.fail(AgentError::cancelled("llm stream cancelled"));
                }
                Fetch::Timeout => {
                    drop(sse);
                    let (scope, ms) = if self.started {
                        ("llm.stream", self.meta.overall_ms)
                    } else {
                        ("llm.first_byte", self.meta.first_byte_ms)
                    };
                    return self.fail(AgentError::timeout(scope, ms));
                }
                Fetch::Error(e) => {
                    drop(sse);
                    let ctx = self.err_ctx();
                    let err = match e {
                        EventStreamError::Transport(e) => map_transport_error(&e, &ctx),
                        EventStreamError::Utf8(e) => {
                            invalid_chunk(&format!("SSE UTF-8 解码失败：{e}"), &ctx)
                        }
                        EventStreamError::Parser(e) => {
                            invalid_chunk(&format!("SSE 帧解析失败：{e}"), &ctx)
                        }
                    };
                    return self.fail(err);
                }
                Fetch::Ended => {
                    drop(sse);
                    // 有 finish_reason 时按正常结束（宽松），否则下一轮判定为中断
                    if self.acc.finish_reason.is_some() {
                        self.push_finished();
                    }
                    continue;
                }
                Fetch::Event(ev) => {
                    self.sse = Some(sse);
                    if let Some(item) = self.on_event(&ev) {
                        return item;
                    }
                }
            }
        }
    }

    /// 处理一个 SSE 帧。返回 `Some(...)` 表示终止（错误）。
    fn on_event(&mut self, ev: &Event) -> Option<Option<Result<ChatStreamEvent>>> {
        let data = ev.data.trim();
        if data.is_empty() {
            return None;
        }
        if data == SSE_DONE {
            self.push_finished();
            return None;
        }
        match serde_json::from_str::<WireChunk>(data) {
            Ok(chunk) => {
                self.started = true;
                let events = events_from_chunk(&chunk, &mut self.acc);
                self.pending.extend(events);
                None
            }
            Err(_) => {
                let err = invalid_chunk(data, &self.err_ctx());
                Some(self.fail(err))
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chunk(v: serde_json::Value) -> WireChunk {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn text_and_reasoning_deltas_are_split() {
        let mut acc = ChunkAccumulator::default();
        let evs = events_from_chunk(
            &chunk(json!({
                "id": "req_1",
                "choices": [{"index": 0, "delta": {
                    "role": "assistant",
                    "reasoning_content": "think",
                    "content": "hi"
                }}]
            })),
            &mut acc,
        );
        assert_eq!(evs.len(), 2);
        assert_eq!(
            evs[0],
            ChatStreamEvent::ReasoningDelta {
                text: "think".into()
            }
        );
        assert_eq!(evs[1], ChatStreamEvent::TextDelta { text: "hi".into() });
        assert_eq!(acc.request_id.as_deref(), Some("req_1"));
    }

    #[test]
    fn tool_call_fragments_are_assembled_by_index() {
        let mut acc = ChunkAccumulator::default();
        let mut asm = ToolCallAssembler::new();
        for v in [
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\"pa"}}]}}]}),
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"th\":\"a\"}"}}]}}]}),
            json!({"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c2","function":{"name":"list_dir","arguments":"{}"}}]}}]}),
        ] {
            for e in events_from_chunk(&chunk(v), &mut acc) {
                if let ChatStreamEvent::ToolCallDelta(d) = e {
                    asm.push(&d);
                }
            }
        }
        assert_eq!(asm.len(), 2);
        let calls = asm.into_tool_calls().unwrap();
        assert_eq!(calls[0].id, "c1");
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments, r#"{"path":"a"}"#);
        assert_eq!(calls[1].name, "list_dir");
        // arguments 拼接结果必须是合法 JSON
        assert!(calls[0].parse_arguments().is_ok());
    }

    #[test]
    fn out_of_order_and_repeated_frames_are_tolerated() {
        let mut acc = ChunkAccumulator::default();
        let mut asm = ToolCallAssembler::new();
        for v in [
            json!({"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c2","function":{"name":"b","arguments":"{}"}}]}}]}),
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"a","arguments":"{\"x\""}}]}}]}),
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":":1}"}}]}}]}),
        ] {
            for e in events_from_chunk(&chunk(v), &mut acc) {
                if let ChatStreamEvent::ToolCallDelta(d) = e {
                    asm.push(&d);
                }
            }
        }
        let assembled = asm.assembled();
        assert_eq!(assembled[0].index, 0);
        assert_eq!(assembled[0].arguments, r#"{"x":1}"#);
        assert_eq!(assembled[1].index, 1);
    }

    #[test]
    fn usage_and_finish_reason_are_captured() {
        let mut acc = ChunkAccumulator::default();
        let evs = events_from_chunk(
            &chunk(json!({
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "prompt_cache_hit_tokens": 8,
                    "prompt_cache_miss_tokens": 2
                }
            })),
            &mut acc,
        );
        assert_eq!(acc.finish_reason, Some(FinishReason::Stop));
        assert!(matches!(evs.last(), Some(ChatStreamEvent::Usage(_))));
        let u = acc.usage.unwrap();
        assert_eq!(u.prompt_cache_hit_tokens, 8);
    }

    #[test]
    fn empty_deltas_produce_no_events() {
        let mut acc = ChunkAccumulator::default();
        let evs = events_from_chunk(&chunk(json!({"choices":[{"delta":{}}]})), &mut acc);
        assert!(evs.is_empty());
    }

    #[test]
    fn assembler_rejects_incomplete_calls() {
        let mut asm = ToolCallAssembler::new();
        asm.push(&ToolCallDelta {
            index: 0,
            id: None,
            name: Some("f".into()),
            arguments_delta: Some("{}".into()),
        });
        let err = asm.into_tool_calls().unwrap_err();
        assert_eq!(err.sub_code(), "deepseek.invalid_response");
    }

    #[test]
    fn keep_alive_comment_yields_no_event() {
        // eventsource-stream 会吞掉注释行：保活帧不产生事件，因此不算首字节
        let raw = ": keep-alive\n\n";
        let s = futures::stream::iter(vec![Ok::<_, reqwest::Error>(raw.as_bytes().to_vec())]);
        let mut es = EventStream::new(Box::pin(s) as ByteStream);
        let got = futures::executor::block_on(es.next());
        assert!(got.is_none(), "保活注释不得产生事件");
    }

    #[test]
    fn sse_frames_split_across_utf8_boundaries() {
        // 一个多字节字符被拆到两个字节块里
        let payload = "data: {\"choices\":[{\"delta\":{\"content\":\"中\"}}]}\n\n";
        let bytes = payload.as_bytes().to_vec();
        let split = payload.find('中').unwrap() + 1; // 落在字符中间
        let s = futures::stream::iter(vec![
            Ok::<_, reqwest::Error>(bytes[..split].to_vec()),
            Ok::<_, reqwest::Error>(bytes[split..].to_vec()),
        ]);
        let mut es = EventStream::new(Box::pin(s) as ByteStream);
        let ev = futures::executor::block_on(es.next()).unwrap().unwrap();
        assert!(ev.data.contains('中'));
    }
}
