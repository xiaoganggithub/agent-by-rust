//! provider 无关的消息模型（LLM-01）。
//!
//! 关键约束（DeepSeek 事实，2026-12-09 核对）：
//! - **携带 tools 时必须完整回传历史 `reasoning_content`，否则 provider 返回 400**。
//!   因此 [`Message::reasoning_content`] 是消息模型的一等字段，任何裁剪/压缩都必须保持配对
//!   （见 CTX-04、LLM-04）。
//! - 思考模式下 `temperature` / `presence_penalty` / `frequency_penalty` 传了不报错但不生效，
//!   因此参数必须经 [`crate::capabilities::ModelCapabilities`] 过滤并留痕。

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// 消息角色。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    User,
    Assistant,
    /// 工具结果消息。
    Tool,
}

/// 消息内容分片。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text {
        text: String,
    },
    /// 图片（仅部分模型支持，如 deepseek-flash）。`detail` 透传给 provider。
    Image {
        url: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    /// 已上传文件的引用（DeepSeek Files API 的 `file_id`）。
    ///
    /// **注意**：多轮历史中该文档内容会完整保留在上下文里；上下文超长时 provider 返回 400
    /// 且不会静默截断，因此必须由 CTX 做前置预算与引用降级（MM-01、CTX-02）。
    Document {
        file_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        purpose: Option<String>,
    },
}

/// 模型请求的工具调用。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// provider 分配的调用 ID，回传工具结果时必须原样带回。
    pub id: String,
    pub name: String,
    /// **原始 JSON 字符串**（可能是流式拼接结果，未必合法）。必须校验后再解析。
    pub arguments: String,
}

impl ToolCall {
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments: arguments.into(),
        }
    }

    /// 解析参数 JSON。失败时返回带上下文的错误（模型常产出非法 JSON，必须兜底）。
    pub fn parse_arguments(&self) -> crate::error::Result<serde_json::Value> {
        serde_json::from_str(&self.arguments).map_err(|e| {
            crate::error::AgentError::invalid_argument(
                format!("tool_calls[{}].arguments", self.name),
                format!("模型返回的工具参数不是合法 JSON：{e}"),
            )
        })
    }
}

/// 一条对话消息。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub content: Vec<ContentPart>,
    /// 助手消息发起的工具调用。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// 工具结果消息对应的调用 ID。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// 思考内容（reasoning_content）。
    ///
    /// **携带 tools 时必须完整回传历史值，否则 400**。裁剪历史时禁止丢弃带 tool_calls 的
    /// 助手消息上的该字段。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// 工具/函数名（部分 provider 需要）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// 扩展元数据（不发给 provider）。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

impl Message {
    fn empty(role: Role) -> Self {
        Self {
            role,
            content: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
            name: None,
            metadata: BTreeMap::new(),
        }
    }

    pub fn system(text: impl Into<String>) -> Self {
        Self::text(Role::System, text)
    }

    pub fn user(text: impl Into<String>) -> Self {
        Self::text(Role::User, text)
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self::text(Role::Assistant, text)
    }

    pub fn text(role: Role, text: impl Into<String>) -> Self {
        let mut m = Self::empty(role);
        m.content.push(ContentPart::Text { text: text.into() });
        m
    }

    /// 助手消息：含工具调用（可带思考内容）。
    pub fn assistant_tool_calls(
        tool_calls: Vec<ToolCall>,
        reasoning_content: Option<String>,
    ) -> Self {
        let mut m = Self::empty(Role::Assistant);
        m.tool_calls = tool_calls;
        m.reasoning_content = reasoning_content;
        m
    }

    /// 工具结果消息。
    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        let mut m = Self::text(Role::Tool, content);
        m.tool_call_id = Some(tool_call_id.into());
        m
    }

    /// 拼接所有文本分片。
    pub fn text_content(&self) -> String {
        self.content
            .iter()
            .filter_map(|p| match p {
                ContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("")
    }

    pub fn is_empty(&self) -> bool {
        self.content.is_empty() && self.tool_calls.is_empty()
    }

    /// 估算 token 数（粗略：CJK 约 1 token/字，其余约 4 字符/token）。
    ///
    /// 仅用于预算与压缩决策；精确核算以 provider 返回的 usage 为准。
    pub fn estimate_tokens(&self) -> usize {
        let mut chars = 0usize;
        for p in &self.content {
            match p {
                ContentPart::Text { text } => chars += text.chars().count(),
                // 图片/文档按占位估算，精确值由 MM 模块换算后回填 metadata
                ContentPart::Image { .. } => chars += 1_000,
                ContentPart::Document { .. } => chars += 4_000,
            }
        }
        for c in &self.tool_calls {
            chars += c.name.len() + c.arguments.len() + c.id.len();
        }
        if let Some(r) = &self.reasoning_content {
            chars += r.chars().count();
        }
        estimate_tokens_from_chars(&chars)
    }
}

/// 字符数 → token 估算。CJK 字符按 1 token，其余按 4 字符/token 的上界近似。
pub fn estimate_tokens_from_chars(chars: &usize) -> usize {
    chars.div_ceil(3)
}

/// token 用量。DeepSeek 会返回缓存命中/未命中 token，必须分开核算成本。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    /// 上下文硬盘缓存命中 token（命中价约为未命中的 1/50）。
    #[serde(default)]
    pub prompt_cache_hit_tokens: u64,
    #[serde(default)]
    pub prompt_cache_miss_tokens: u64,
    /// 思考消耗的输出 token（包含在 completion_tokens 内）。
    #[serde(default)]
    pub reasoning_tokens: u64,
}

impl Usage {
    pub fn total_tokens(&self) -> u64 {
        self.prompt_tokens + self.completion_tokens
    }

    /// 缓存命中率（0.0–1.0）。用于 LLM-07 命中率告警。
    pub fn cache_hit_ratio(&self) -> f64 {
        let total = self.prompt_cache_hit_tokens + self.prompt_cache_miss_tokens;
        if total == 0 {
            0.0
        } else {
            self.prompt_cache_hit_tokens as f64 / total as f64
        }
    }

    pub fn merge(&mut self, other: Usage) {
        self.prompt_tokens += other.prompt_tokens;
        self.completion_tokens += other.completion_tokens;
        self.prompt_cache_hit_tokens += other.prompt_cache_hit_tokens;
        self.prompt_cache_miss_tokens += other.prompt_cache_miss_tokens;
        self.reasoning_tokens += other.reasoning_tokens;
    }
}

/// 结束原因。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
    InsufficientSystemResource,
    #[serde(untagged)]
    Other(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_result_roundtrip() {
        let m = Message::tool_result("call_1", "ok");
        assert_eq!(m.role, Role::Tool);
        assert_eq!(m.tool_call_id.as_deref(), Some("call_1"));
        let v = serde_json::to_value(&m).expect("ser");
        assert_eq!(v["role"], "tool");
    }

    #[test]
    fn reasoning_content_survives_serialization() {
        let m = Message::assistant_tool_calls(
            vec![ToolCall::new("c1", "read_file", "{}")],
            Some("step 1: read the file".into()),
        );
        let v = serde_json::to_value(&m).expect("ser");
        assert_eq!(v["reasoning_content"], "step 1: read the file");
        let back: Message = serde_json::from_value(v).expect("de");
        assert_eq!(back, m);
    }

    #[test]
    fn invalid_tool_arguments_produce_actionable_error() {
        let c = ToolCall::new("c1", "read_file", "{not json");
        let err = c.parse_arguments().expect_err("should fail");
        assert_eq!(err.code(), "invalid_argument");
        assert!(err.user_message().contains("read_file"));
    }

    #[test]
    fn usage_cache_ratio_and_merge() {
        let mut u = Usage {
            prompt_tokens: 100,
            completion_tokens: 10,
            prompt_cache_hit_tokens: 90,
            prompt_cache_miss_tokens: 10,
            reasoning_tokens: 5,
        };
        assert!((u.cache_hit_ratio() - 0.9).abs() < 1e-9);
        u.merge(Usage {
            prompt_tokens: 10,
            prompt_cache_hit_tokens: 10,
            ..Default::default()
        });
        assert_eq!(u.prompt_tokens, 110);
        assert_eq!(u.prompt_cache_hit_tokens, 100);
        assert_eq!(Usage::default().cache_hit_ratio(), 0.0);
    }

    #[test]
    fn estimate_tokens_is_non_zero_for_text() {
        let m = Message::user("hello world");
        assert!(m.estimate_tokens() > 0);
    }
}
