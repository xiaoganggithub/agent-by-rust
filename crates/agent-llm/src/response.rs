//! 响应解析：DeepSeek 线协议 → 领域模型（LLM-03 / LLM-06）。

use serde_json::Value;

use agent_core::{AgentError, ContentPart, FinishReason, Message, Result, Role, ToolCall, Usage};

use crate::wire::{WireResponse, WireResponseFunction, WireResponseToolCall, WireUsage};

/// 解析后的非流式响应。
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedResponse {
    pub model: String,
    pub message: Message,
    pub usage: Usage,
    pub finish_reason: FinishReason,
    pub request_id: Option<String>,
}

/// 解析非流式响应体。
///
/// `requested_model` 用于 provider 未回传 model 字段时兜底（禁止留空）。
pub fn parse_response(wire: &WireResponse, requested_model: &str) -> Result<ParsedResponse> {
    let choice = wire.choices.first().ok_or_else(|| {
        AgentError::llm(format!(
            "DeepSeek 响应没有 choices（model={requested_model}）"
        ))
        .with_code("deepseek.invalid_response")
        .with_hint("provider 协议可能已变更：核对官方文档（LLM-10）")
        .mark_retryable(false)
    })?;

    let mut message = Message::text(Role::Assistant, "");
    message.content = match content_to_text(choice.message.content.as_ref()) {
        Some(text) if !text.is_empty() => vec![ContentPart::Text { text }],
        _ => Vec::new(),
    };
    message.reasoning_content = choice.message.reasoning_content.clone();
    if let Some(calls) = &choice.message.tool_calls {
        message.tool_calls = map_tool_calls(calls)?;
    }

    let usage = wire.usage.as_ref().map(map_usage).unwrap_or_default();
    let finish_reason = map_finish_reason(
        choice.finish_reason.as_deref(),
        !message.tool_calls.is_empty(),
    );

    Ok(ParsedResponse {
        model: wire
            .model
            .clone()
            .unwrap_or_else(|| requested_model.to_string()),
        message,
        usage,
        finish_reason,
        request_id: wire.id.clone(),
    })
}

/// 内容 → 文本。string 直接取；分片数组拼接 `text`；null → `None`。
pub fn content_to_text(v: Option<&Value>) -> Option<String> {
    match v {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(|t| t.as_str()) {
                    out.push_str(t);
                }
            }
            Some(out)
        }
        Some(other) => Some(other.to_string()),
    }
}

/// 工具调用映射。`id` 与 `name` 缺失会破坏消息配对，必须报错而非静默补空。
pub fn map_tool_calls(calls: &[WireResponseToolCall]) -> Result<Vec<ToolCall>> {
    let mut out = Vec::with_capacity(calls.len());
    for (i, c) in calls.iter().enumerate() {
        let id = c.id.clone().ok_or_else(|| {
            AgentError::llm(format!("DeepSeek tool_calls[{i}] 缺少 id"))
                .with_code("deepseek.invalid_response")
                .with_hint("工具调用 ID 必须原样保留以维持消息配对；缺失时无法回传工具结果")
                .mark_retryable(false)
        })?;
        let WireResponseFunction { name, arguments } = c.function.clone().unwrap_or_default();
        let name = name.ok_or_else(|| {
            AgentError::llm(format!("DeepSeek tool_calls[{i}] 缺少 function.name"))
                .with_code("deepseek.invalid_response")
                .mark_retryable(false)
        })?;
        out.push(ToolCall::new(
            id,
            name,
            arguments.unwrap_or_else(|| "{}".to_string()),
        ));
    }
    Ok(out)
}

/// `finish_reason` 映射。缺失时按「是否有工具调用」兜底（禁止留空）。
pub fn map_finish_reason(raw: Option<&str>, has_tool_calls: bool) -> FinishReason {
    match raw {
        Some("stop") => FinishReason::Stop,
        Some("length") => FinishReason::Length,
        Some("tool_calls") | Some("function_call") => FinishReason::ToolCalls,
        Some("content_filter") => FinishReason::ContentFilter,
        Some("insufficient_system_resource") => FinishReason::InsufficientSystemResource,
        Some(other) => FinishReason::Other(other.to_string()),
        None => {
            if has_tool_calls {
                FinishReason::ToolCalls
            } else {
                FinishReason::Stop
            }
        }
    }
}

/// provider usage → [`Usage`]（LLM-06）。
///
/// - `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` 分开保留（成本差 50 倍）；
/// - provider 未给 miss 时用 `prompt_tokens - hit` 兜底；
/// - 思考 token 取 `completion_tokens_details.reasoning_tokens`（含在 completion 内）。
pub fn map_usage(w: &WireUsage) -> Usage {
    let hit = w.prompt_cache_hit_tokens;
    let miss = if w.prompt_cache_miss_tokens > 0 {
        w.prompt_cache_miss_tokens
    } else {
        w.prompt_tokens.saturating_sub(hit)
    };
    Usage {
        prompt_tokens: w.prompt_tokens,
        completion_tokens: w.completion_tokens,
        prompt_cache_hit_tokens: hit,
        prompt_cache_miss_tokens: miss,
        reasoning_tokens: w
            .completion_tokens_details
            .as_ref()
            .map(|d| d.reasoning_tokens)
            .unwrap_or(0),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn plain_text_response_is_parsed() {
        let wire: WireResponse = serde_json::from_value(json!({
            "id": "req_1",
            "model": "deepseek-flash",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
        }))
        .unwrap();
        let p = parse_response(&wire, "deepseek-flash").unwrap();
        assert_eq!(p.message.text_content(), "hello");
        assert_eq!(p.finish_reason, FinishReason::Stop);
        assert_eq!(p.request_id.as_deref(), Some("req_1"));
        assert_eq!(p.usage.prompt_tokens, 10);
        assert_eq!(p.usage.prompt_cache_miss_tokens, 10);
    }

    #[test]
    fn reasoning_and_tool_calls_are_preserved() {
        let wire: WireResponse = serde_json::from_value(json!({
            "id": "req_2",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "reasoning_content": "let me read it",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{\"path\":\"a\"}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "prompt_cache_hit_tokens": 90,
                "prompt_cache_miss_tokens": 10,
                "completion_tokens_details": {"reasoning_tokens": 12}
            }
        }))
        .unwrap();
        let p = parse_response(&wire, "deepseek-flash").unwrap();
        assert_eq!(
            p.message.reasoning_content.as_deref(),
            Some("let me read it")
        );
        assert_eq!(p.message.tool_calls.len(), 1);
        assert_eq!(p.message.tool_calls[0].id, "call_1");
        assert_eq!(p.message.tool_calls[0].name, "read_file");
        assert_eq!(p.finish_reason, FinishReason::ToolCalls);
        assert_eq!(p.usage.prompt_cache_hit_tokens, 90);
        assert_eq!(p.usage.prompt_cache_miss_tokens, 10);
        assert_eq!(p.usage.reasoning_tokens, 12);
        assert!((p.usage.cache_hit_ratio() - 0.9).abs() < 1e-9);
        assert!(
            p.message.content.is_empty(),
            "content=null 不得产生空文本分片"
        );
    }

    #[test]
    fn missing_tool_call_id_is_an_error() {
        let wire: WireResponse = serde_json::from_value(json!({
            "choices": [{"message": {"tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]}}]
        }))
        .unwrap();
        let err = parse_response(&wire, "m").unwrap_err();
        assert_eq!(err.sub_code(), "deepseek.invalid_response");
        assert!(!err.retryable());
    }

    #[test]
    fn empty_choices_is_an_error_not_a_panic() {
        let wire: WireResponse = serde_json::from_value(json!({"choices": []})).unwrap();
        let err = parse_response(&wire, "m").unwrap_err();
        assert_eq!(err.sub_code(), "deepseek.invalid_response");
    }

    #[test]
    fn finish_reason_fallbacks() {
        assert_eq!(map_finish_reason(None, false), FinishReason::Stop);
        assert_eq!(map_finish_reason(None, true), FinishReason::ToolCalls);
        assert_eq!(
            map_finish_reason(Some("weird"), false),
            FinishReason::Other("weird".into())
        );
        assert_eq!(
            map_finish_reason(Some("insufficient_system_resource"), false),
            FinishReason::InsufficientSystemResource
        );
    }

    #[test]
    fn content_array_is_concatenated() {
        let v = json!([{"type":"text","text":"a"},{"type":"text","text":"b"}]);
        assert_eq!(content_to_text(Some(&v)).as_deref(), Some("ab"));
        assert_eq!(content_to_text(None), None);
        assert_eq!(content_to_text(Some(&Value::Null)), None);
    }

    #[test]
    fn usage_miss_falls_back_to_prompt_minus_hit() {
        let u = map_usage(&WireUsage {
            prompt_tokens: 100,
            prompt_cache_hit_tokens: 30,
            ..Default::default()
        });
        assert_eq!(u.prompt_cache_miss_tokens, 70);
    }
}
