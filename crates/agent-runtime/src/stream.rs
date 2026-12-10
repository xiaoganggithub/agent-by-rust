//! 流式响应组装（LOOP-05）。
//!
//! 把 `ChatStreamEvent` 增量拼成完整消息：正文、思考内容、按 `index` 拼接的工具调用。
//! 取消由调用方通过 `CancelToken::run_with_deadline` 包裹本 future 完成，
//! 被丢弃的流必须在 `Drop` 中释放连接。

use std::collections::BTreeMap;

use agent_core::error::Result;
use agent_core::event::{EventContext, EventKind};
use agent_core::message::{ContentPart, FinishReason, Message, ToolCall, Usage};
use agent_core::traits::llm::{ChatStreamEvent, LlmStream, ToolCallDelta};
use futures::StreamExt;

use crate::events::EventPublisher;

/// 组装结果。
#[derive(Debug, Clone, PartialEq)]
pub struct AssembledStream {
    pub message: Message,
    pub usage: Usage,
    pub finish_reason: FinishReason,
}

#[derive(Debug, Default)]
struct PartialCall {
    id: Option<String>,
    name: Option<String>,
    arguments: String,
}

/// 消费整个流并组装。
///
/// - `emit_deltas`：是否转发 `LlmDelta` 事件（该种类默认不落盘，仅供实时 UI）。
pub async fn collect_stream(
    mut stream: LlmStream,
    events: &EventPublisher,
    ctx: &EventContext,
    emit_deltas: bool,
) -> Result<AssembledStream> {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut calls: BTreeMap<usize, PartialCall> = BTreeMap::new();
    let mut usage = Usage::default();
    let mut finish: Option<FinishReason> = None;

    while let Some(item) = stream.next().await {
        match item? {
            ChatStreamEvent::TextDelta { text: t } => {
                if emit_deltas && !t.is_empty() {
                    events.emit(
                        EventKind::LlmDelta,
                        ctx,
                        serde_json::json!({"channel": "text", "text": t}),
                    );
                }
                text.push_str(&t);
            }
            ChatStreamEvent::ReasoningDelta { text: t } => {
                if emit_deltas && !t.is_empty() {
                    events.emit(
                        EventKind::LlmDelta,
                        ctx,
                        serde_json::json!({"channel": "reasoning", "text": t}),
                    );
                }
                reasoning.push_str(&t);
            }
            ChatStreamEvent::ToolCallDelta(delta) => apply_delta(&mut calls, delta),
            ChatStreamEvent::Usage(u) => usage.merge(u),
            ChatStreamEvent::Finished { finish_reason } => finish = Some(finish_reason),
        }
    }

    let tool_calls: Vec<ToolCall> = calls
        .into_iter()
        .map(|(index, p)| ToolCall {
            id: p.id.unwrap_or_else(|| format!("call_{index}")),
            name: p.name.unwrap_or_default(),
            arguments: p.arguments,
        })
        .collect();

    let mut message = Message::assistant_tool_calls(
        tool_calls,
        if reasoning.is_empty() {
            None
        } else {
            Some(reasoning)
        },
    );
    if !text.is_empty() {
        message.content.push(ContentPart::Text { text });
    }

    Ok(AssembledStream {
        message,
        usage,
        finish_reason: finish
            .unwrap_or_else(|| FinishReason::Other("stream_ended_without_finish".into())),
    })
}

fn apply_delta(calls: &mut BTreeMap<usize, PartialCall>, delta: ToolCallDelta) {
    let entry = calls.entry(delta.index).or_default();
    if let Some(id) = delta.id {
        entry.id = Some(id);
    }
    if let Some(name) = delta.name {
        entry.name = Some(name);
    }
    if let Some(args) = delta.arguments_delta {
        entry.arguments.push_str(&args);
    }
}

/// 便捷构造：把事件序列变成流（测试与回放用）。
pub fn stream_from_events(events: Vec<ChatStreamEvent>) -> LlmStream {
    Box::pin(futures::stream::iter(
        events
            .into_iter()
            .map(Ok::<_, agent_core::error::AgentError>),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::event::NoopSink;
    use agent_core::ids::FixedClock;
    use agent_core::message::Role;
    use std::sync::Arc;

    fn publisher() -> EventPublisher {
        EventPublisher::new(Arc::new(NoopSink), Arc::new(FixedClock::new(0)))
    }

    #[tokio::test]
    async fn assembles_text_reasoning_and_tool_calls() {
        let s = stream_from_events(vec![
            ChatStreamEvent::ReasoningDelta {
                text: "think ".into(),
            },
            ChatStreamEvent::ReasoningDelta {
                text: "more".into(),
            },
            ChatStreamEvent::TextDelta {
                text: "hello".into(),
            },
            ChatStreamEvent::ToolCallDelta(ToolCallDelta {
                index: 0,
                id: Some("c1".into()),
                name: Some("read_file".into()),
                arguments_delta: Some("{\"pa".into()),
            }),
            ChatStreamEvent::ToolCallDelta(ToolCallDelta {
                index: 0,
                id: None,
                name: None,
                arguments_delta: Some("th\":\"a\"}".into()),
            }),
            ChatStreamEvent::ToolCallDelta(ToolCallDelta {
                index: 1,
                id: Some("c2".into()),
                name: Some("list_dir".into()),
                arguments_delta: Some("{}".into()),
            }),
            ChatStreamEvent::Usage(Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                ..Default::default()
            }),
            ChatStreamEvent::Finished {
                finish_reason: FinishReason::ToolCalls,
            },
        ]);
        let out = collect_stream(s, &publisher(), &EventContext::default(), false)
            .await
            .expect("collect");
        assert_eq!(out.message.role, Role::Assistant);
        assert_eq!(out.message.text_content(), "hello");
        assert_eq!(out.message.reasoning_content.as_deref(), Some("think more"));
        assert_eq!(out.message.tool_calls.len(), 2);
        assert_eq!(out.message.tool_calls[0].arguments, "{\"path\":\"a\"}");
        assert_eq!(out.message.tool_calls[1].name, "list_dir");
        assert_eq!(out.usage.prompt_tokens, 10);
        assert_eq!(out.finish_reason, FinishReason::ToolCalls);
    }

    #[tokio::test]
    async fn missing_finish_frame_is_explicit() {
        let s = stream_from_events(vec![ChatStreamEvent::TextDelta { text: "x".into() }]);
        let out = collect_stream(s, &publisher(), &EventContext::default(), false)
            .await
            .expect("collect");
        assert_eq!(
            out.finish_reason,
            FinishReason::Other("stream_ended_without_finish".into())
        );
    }

    #[tokio::test]
    async fn stream_error_propagates() {
        let s: LlmStream = Box::pin(futures::stream::iter(vec![Err(
            agent_core::error::AgentError::llm("boom"),
        )]));
        let err = collect_stream(s, &publisher(), &EventContext::default(), false)
            .await
            .expect_err("should fail");
        assert_eq!(err.code(), "llm");
    }

    #[tokio::test]
    async fn deltas_are_emitted_when_enabled() {
        use std::sync::Mutex;
        #[derive(Debug, Default)]
        struct Sink(Mutex<Vec<agent_core::event::AgentEvent>>);
        impl agent_core::event::EventSink for Sink {
            fn emit(&self, e: agent_core::event::AgentEvent) {
                if let Ok(mut g) = self.0.lock() {
                    g.push(e);
                }
            }
        }
        let sink = Arc::new(Sink::default());
        let pub_ = EventPublisher::new(sink.clone(), Arc::new(FixedClock::new(0)));
        let s = stream_from_events(vec![ChatStreamEvent::TextDelta { text: "hi".into() }]);
        collect_stream(s, &pub_, &EventContext::default(), true)
            .await
            .expect("collect");
        let events = sink.0.lock().expect("lock").clone();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].kind, EventKind::LlmDelta);
    }
}
