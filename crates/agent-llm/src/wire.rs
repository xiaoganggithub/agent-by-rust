//! DeepSeek Chat Completions 线协议类型（LLM-03）。
//!
//! 只覆盖 **Chat Completions** 表面（ADR-0001 D3=A）：不实现 Anthropic / Responses。
//!
//! 约定：
//! - 请求体字段顺序固定（`serde` 按声明顺序输出），便于快照测试发现协议漂移。
//! - 响应体一律用 `Option` + `#[serde(default)]`，provider 新增/缺失字段不得导致解析 panic。
//! - 未知字段不保留（Chat Completions 无扩展语义需求）；需要保留时由 `Message::metadata` 承载。

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Chat Completions 路径（相对 `base_url`）。
pub const CHAT_COMPLETIONS_PATH: &str = "/chat/completions";

/// SSE 流结束标记。
pub const SSE_DONE: &str = "[DONE]";

// ── 请求 ──────────────────────────────────────────────────────────────────

/// 请求体。`params` 用 `flatten` 承载经能力矩阵过滤后的采样参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireRequest {
    pub model: String,
    pub messages: Vec<WireMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<WireTool>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<WireToolChoice>,
    /// 思考开关。**必须显式发送**：provider 默认开启思考（附录 A.1）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<WireThinking>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    pub stream: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<WireStreamOptions>,
    /// provider 侧隔离键（内容安全 / KVCache / 调度隔离）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
    /// 过滤后的采样参数（temperature / top_p / max_tokens / ...）。
    #[serde(flatten)]
    pub params: BTreeMap<String, Value>,
}

/// 一条请求消息。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireMessage {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<WireContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<WireToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// **LLM-04**：携带 tools 时历史每条 assistant 消息都必须回传该字段，否则 400。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

/// 消息内容：纯文本用字符串，含图片/文档引用时用分片数组。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum WireContent {
    Text(String),
    Parts(Vec<WireContentPart>),
}

/// 内容分片。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WireContentPart {
    Text {
        text: String,
    },
    ImageUrl {
        image_url: WireImageUrl,
    },
    /// 文档引用（Files API 的 `file_id`）。
    ///
    /// 形状按 OpenAI 兼容约定取 `{"type":"file","file":{"file_id":...}}`；
    /// **未在官方文档核对**，接入真实账号前必须复核（见最终报告的契约缺口）。
    File {
        file: WireFileRef,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireImageUrl {
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireFileRef {
    pub file_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub purpose: Option<String>,
}

/// 请求里的工具调用（助手消息发起）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: WireFunctionCall,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireFunctionCall {
    pub name: String,
    /// **原始 JSON 字符串**，不做解析/重排（工具调用 ID 与参数必须原样回传）。
    pub arguments: String,
}

/// 工具定义。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireTool {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: WireToolFunction,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireToolFunction {
    pub name: String,
    pub description: String,
    pub parameters: Value,
    /// strict 为 Beta：需 `/beta` base_url 且**所有** function 同时开启（LLM-08）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

/// 工具选择策略。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum WireToolChoice {
    Mode(String),
    Function {
        #[serde(rename = "type")]
        kind: String,
        function: WireToolChoiceFunction,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireToolChoiceFunction {
    pub name: String,
}

/// 思考开关。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireThinking {
    #[serde(rename = "type")]
    pub kind: String,
}

impl WireThinking {
    pub const ENABLED: &'static str = "enabled";
    pub const DISABLED: &'static str = "disabled";
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireStreamOptions {
    /// 必须为 true，否则流式响应**没有** usage 帧（成本无法核算）。
    pub include_usage: bool,
}

// ── 响应（非流式）────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct WireResponse {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub choices: Vec<WireChoice>,
    #[serde(default)]
    pub usage: Option<WireUsage>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireChoice {
    #[serde(default)]
    pub index: usize,
    pub message: WireResponseMessage,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct WireResponseMessage {
    #[serde(default)]
    pub role: Option<String>,
    /// 允许 string / 分片数组 / null（provider 行为不一致时不得解析失败）。
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<WireResponseToolCall>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireResponseToolCall {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub function: Option<WireResponseFunction>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct WireResponseFunction {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub arguments: Option<String>,
}

// ── 响应（流式分片）──────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct WireChunk {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub choices: Vec<WireChunkChoice>,
    /// 通常只在最后一帧出现（需 `stream_options.include_usage`）。
    #[serde(default)]
    pub usage: Option<WireUsage>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct WireChunkChoice {
    #[serde(default)]
    pub index: usize,
    #[serde(default)]
    pub delta: WireDelta,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct WireDelta {
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<WireToolCallDelta>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireToolCallDelta {
    /// 拼接键。**必须按 index 累积 arguments**，不能用 id（id 可能后到或缺失）。
    #[serde(default)]
    pub index: usize,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub function: Option<WireResponseFunction>,
}

// ── 用量 ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct WireUsage {
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    /// 上下文硬盘缓存命中 token（LLM-06/07）。
    #[serde(default)]
    pub prompt_cache_hit_tokens: u64,
    #[serde(default)]
    pub prompt_cache_miss_tokens: u64,
    #[serde(default)]
    pub completion_tokens_details: Option<WireCompletionDetails>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct WireCompletionDetails {
    /// 思考消耗的输出 token（含在 `completion_tokens` 内）。
    #[serde(default)]
    pub reasoning_tokens: u64,
}

// ── 错误体 ───────────────────────────────────────────────────────────────

/// provider 错误体。字段全部可选：不同错误码的 body 形状不一致。
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct WireErrorBody {
    #[serde(default)]
    pub error: Option<WireError>,
    #[serde(default)]
    pub message: Option<String>,
    #[serde(default)]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct WireError {
    #[serde(default)]
    pub message: Option<String>,
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    /// 可能是字符串也可能是数字。
    #[serde(default)]
    pub code: Option<Value>,
    #[serde(default)]
    pub param: Option<String>,
}

impl WireErrorBody {
    /// 提取最可读的错误描述。
    pub fn message(&self) -> Option<String> {
        self.error
            .as_ref()
            .and_then(|e| e.message.clone())
            .or_else(|| self.message.clone())
            .or_else(|| self.detail.clone())
    }

    /// 提取 provider 错误码（字符串化）。
    pub fn code(&self) -> Option<String> {
        self.error.as_ref().and_then(|e| match &e.code {
            Some(Value::String(s)) => Some(s.clone()),
            Some(Value::Number(n)) => Some(n.to_string()),
            _ => None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_accepts_string_array_and_null() {
        let s: WireResponseMessage = serde_json::from_str(r#"{"content":"hi"}"#).unwrap();
        assert_eq!(s.content, Some(Value::String("hi".into())));
        let a: WireResponseMessage =
            serde_json::from_str(r#"{"content":[{"type":"text","text":"hi"}]}"#).unwrap();
        assert!(a.content.as_ref().is_some_and(|v| v.is_array()));
        let n: WireResponseMessage = serde_json::from_str(r#"{"content":null}"#).unwrap();
        assert_eq!(n.content, None);
    }

    #[test]
    fn error_body_tolerates_missing_fields() {
        let b: WireErrorBody = serde_json::from_str(r#"{"error":{"message":"boom"}}"#).unwrap();
        assert_eq!(b.message().as_deref(), Some("boom"));
        assert_eq!(b.code(), None);
        let b2: WireErrorBody = serde_json::from_str(r#"{"detail":"nope"}"#).unwrap();
        assert_eq!(b2.message().as_deref(), Some("nope"));
    }

    #[test]
    fn numeric_error_code_is_stringified() {
        let b: WireErrorBody =
            serde_json::from_str(r#"{"error":{"message":"x","code":402}}"#).unwrap();
        assert_eq!(b.code().as_deref(), Some("402"));
    }

    #[test]
    fn tool_call_delta_index_defaults_to_zero() {
        let d: WireToolCallDelta = serde_json::from_str(r#"{"id":"c1"}"#).unwrap();
        assert_eq!(d.index, 0);
    }
}
