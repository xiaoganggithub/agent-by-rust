//! SSE 流式响应脚本。
//!
//! 事实基线（附录 A.1）：DeepSeek 流式保活为 `: keep-alive` 注释行；服务端 10 分钟未开始
//! 推理会断连。因此脚本必须能表达：分片（content / reasoning_content / tool_calls 增量）、
//! keep-alive 注释、分片间隔、以及中途断连（由 [`crate::raw`] 负责）。
//!
//! 渲染结果是**纯文本**，与传输层解耦：既可一次性作为 wiremock 响应体，也可在
//! [`crate::raw::RawServer`] 中按分片逐个写出（带真实间隔）。

use agent_core::message::Usage;
use serde_json::{Value, json};

/// 一个 SSE 分片。
#[derive(Debug, Clone, PartialEq)]
pub enum SseChunk {
    /// `choices[0].delta.content` 增量。
    Content(String),
    /// `choices[0].delta.reasoning_content` 增量（思考模式默认开启）。
    Reasoning(String),
    /// `choices[0].delta.tool_calls[i]` 增量（`arguments` 为原始 JSON 片段）。
    ToolCall {
        index: u32,
        id: Option<String>,
        name: Option<String>,
        arguments: String,
    },
    /// 末尾 usage 块（DeepSeek 在最后一个 chunk 返回 usage）。
    Usage(Usage),
    /// `finish_reason`。
    Finish(Option<String>),
    /// `: keep-alive` 注释帧（保活）。
    KeepAlive,
    /// 自定义注释帧。
    Comment(String),
    /// 原样写入的 `data:` 行（已含 JSON）。
    Raw(String),
    /// 分片间隔（毫秒）。仅在流式传输时生效，渲染时忽略。
    Delay(u64),
    /// `data: [DONE]`。
    Done,
}

/// SSE 脚本：一串分片。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SseScript {
    chunks: Vec<SseChunk>,
}

impl SseScript {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_chunks(chunks: Vec<SseChunk>) -> Self {
        Self { chunks }
    }

    pub fn chunks(&self) -> &[SseChunk] {
        &self.chunks
    }

    pub fn push(mut self, chunk: SseChunk) -> Self {
        self.chunks.push(chunk);
        self
    }

    pub fn content(self, text: impl Into<String>) -> Self {
        self.push(SseChunk::Content(text.into()))
    }

    pub fn reasoning(self, text: impl Into<String>) -> Self {
        self.push(SseChunk::Reasoning(text.into()))
    }

    pub fn tool_call(
        self,
        index: u32,
        id: Option<&str>,
        name: Option<&str>,
        arguments: impl Into<String>,
    ) -> Self {
        self.push(SseChunk::ToolCall {
            index,
            id: id.map(str::to_string),
            name: name.map(str::to_string),
            arguments: arguments.into(),
        })
    }

    pub fn usage(self, usage: Usage) -> Self {
        self.push(SseChunk::Usage(usage))
    }

    pub fn finish(self, reason: Option<&str>) -> Self {
        self.push(SseChunk::Finish(reason.map(str::to_string)))
    }

    pub fn keep_alive(self) -> Self {
        self.push(SseChunk::KeepAlive)
    }

    pub fn comment(self, text: impl Into<String>) -> Self {
        self.push(SseChunk::Comment(text.into()))
    }

    pub fn raw(self, data: impl Into<String>) -> Self {
        self.push(SseChunk::Raw(data.into()))
    }

    pub fn delay_ms(self, ms: u64) -> Self {
        self.push(SseChunk::Delay(ms))
    }

    pub fn done(self) -> Self {
        self.push(SseChunk::Done)
    }

    /// 有效帧数量（不含 `Delay`）。
    pub fn frame_count(&self) -> usize {
        self.chunks
            .iter()
            .filter(|c| !matches!(c, SseChunk::Delay(_)))
            .count()
    }

    /// 渲染为完整 SSE 文本（忽略 `Delay`）。
    pub fn render(&self) -> String {
        let mut out = String::new();
        for chunk in &self.chunks {
            if let Some(frame) = render_chunk(chunk) {
                out.push_str(&frame);
            }
        }
        out
    }

    /// 便捷构造：一次完整的 Chat Completions 流。
    ///
    /// `tool_calls` 为 `(id, name, arguments_json)`，会被拆成「首帧带 id+name，后续帧带
    /// arguments 增量」以模拟真实的流式工具调用拼接。
    pub fn chat_completion(
        reasoning: &str,
        content: &str,
        tool_calls: &[(&str, &str, &str)],
        usage: Option<Usage>,
    ) -> Self {
        let mut s = Self::new();
        if !reasoning.is_empty() {
            for piece in split_keep_pieces(reasoning, 12) {
                s = s.reasoning(piece);
            }
        }
        if !content.is_empty() {
            for piece in split_keep_pieces(content, 12) {
                s = s.content(piece);
            }
        }
        for (idx, (id, name, args)) in tool_calls.iter().enumerate() {
            let index = idx as u32;
            s = s.tool_call(index, Some(id), Some(name), "");
            for piece in split_keep_pieces(args, 8) {
                s = s.tool_call(index, None, None, piece);
            }
        }
        let finish = if tool_calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        };
        s = s.finish(Some(finish));
        if let Some(u) = usage {
            s = s.usage(u);
        }
        s.done()
    }
}

fn split_keep_pieces(text: &str, size: usize) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let chars: Vec<char> = text.chars().collect();
    chars
        .chunks(size.max(1))
        .map(|c| c.iter().collect::<String>())
        .collect()
}

/// 把单个分片渲染为 SSE 帧文本。`Delay` 返回 `None`。
pub fn render_chunk(chunk: &SseChunk) -> Option<String> {
    match chunk {
        SseChunk::Delay(_) => None,
        SseChunk::KeepAlive => Some(": keep-alive\n\n".to_string()),
        SseChunk::Comment(text) => Some(format!(": {text}\n\n")),
        SseChunk::Raw(data) => Some(format!("data: {data}\n\n")),
        SseChunk::Done => Some("data: [DONE]\n\n".to_string()),
        other => Some(format!("data: {}\n\n", chunk_json(other))),
    }
}

fn chunk_json(chunk: &SseChunk) -> String {
    let delta = match chunk {
        SseChunk::Content(text) => json!({ "content": text }),
        SseChunk::Reasoning(text) => json!({ "reasoning_content": text }),
        SseChunk::ToolCall {
            index,
            id,
            name,
            arguments,
        } => {
            let mut call = json!({ "index": index, "type": "function" });
            if let Some(id) = id {
                call["id"] = Value::String(id.clone());
            }
            let mut func = json!({ "arguments": arguments });
            if let Some(name) = name {
                func["name"] = Value::String(name.clone());
            }
            call["function"] = func;
            json!({ "tool_calls": [call] })
        }
        _ => json!({}),
    };

    match chunk {
        SseChunk::Usage(usage) => json!({
            "id": "chatcmpl-testkit",
            "object": "chat.completion.chunk",
            "model": "deepseek-flash",
            "choices": [],
            "usage": usage,
        }),
        SseChunk::Finish(reason) => json!({
            "id": "chatcmpl-testkit",
            "object": "chat.completion.chunk",
            "model": "deepseek-flash",
            "choices": [{ "index": 0, "delta": {}, "finish_reason": reason }],
        }),
        _ => json!({
            "id": "chatcmpl-testkit",
            "object": "chat.completion.chunk",
            "model": "deepseek-flash",
            "choices": [{ "index": 0, "delta": delta, "finish_reason": null }],
        }),
    }
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delay_is_ignored_when_rendering() {
        let s = SseScript::new().delay_ms(50).content("hi").done();
        assert_eq!(s.frame_count(), 2);
        let rendered = s.render();
        assert!(!rendered.contains("delay"));
        assert!(rendered.contains("\"content\":\"hi\""));
        assert!(rendered.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn keep_alive_is_a_comment_frame() {
        let s = SseScript::new().keep_alive().content("a");
        let rendered = s.render();
        assert!(rendered.starts_with(": keep-alive\n\n"));
    }

    #[test]
    fn tool_call_deltas_carry_index_id_and_name() {
        let s = SseScript::new()
            .tool_call(0, Some("call_1"), Some("read_file"), "")
            .tool_call(0, None, None, "{\"path\":")
            .tool_call(0, None, None, "\"a.txt\"}");
        let rendered = s.render();
        assert!(rendered.contains("\"index\":0"));
        assert!(rendered.contains("\"id\":\"call_1\""));
        assert!(rendered.contains("\"name\":\"read_file\""));
        assert!(rendered.contains("{\\\"path\\\":"));
    }

    #[test]
    fn usage_chunk_has_no_choices() {
        let s = SseScript::new().usage(Usage {
            prompt_tokens: 10,
            completion_tokens: 2,
            prompt_cache_hit_tokens: 8,
            prompt_cache_miss_tokens: 2,
            reasoning_tokens: 1,
        });
        let rendered = s.render();
        assert!(rendered.contains("\"choices\":[]"));
        assert!(rendered.contains("\"prompt_cache_hit_tokens\":8"));
    }

    #[test]
    fn chat_completion_helper_produces_a_full_stream() {
        let s = SseScript::chat_completion(
            "think",
            "answer",
            &[("call_1", "read_file", "{\"path\":\"a\"}")],
            Some(Usage::default()),
        );
        let rendered = s.render();
        assert!(rendered.contains("reasoning_content"));
        assert!(rendered.contains("tool_calls"));
        assert!(rendered.contains("\"finish_reason\":\"tool_calls\""));
        assert!(rendered.contains("data: [DONE]"));
    }
}
