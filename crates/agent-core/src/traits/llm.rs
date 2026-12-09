//! LLM 适配器契约（LLM-01/03/05）。
//!
//! 边界：
//! - 适配器只负责「provider 协议 ↔ 框架模型」的转换，**不做重试/限流/排队**（那是 REQ 的职责），
//!   **不做参数决策**（那是 [`crate::capabilities::filter_params`] 的职责）。
//! - 流式解析必须正确拼接 tool_calls 增量，并完整保留 `reasoning_content`。
//! - 携带 tools 时必须回传历史 `reasoning_content`（由适配器保证序列化，CTX 负责不裁剪它）。

use std::pin::Pin;

use futures::Stream;
use serde::{Deserialize, Serialize};

use crate::cancel::CancelToken;
use crate::capabilities::{ModelCapabilities, ParamDecision, ParamSet, ThinkingConfig};
use crate::error::Result;
use crate::ids::{StepId, TaskId, TraceId, TurnId};
use crate::message::{FinishReason, Message, Usage};
use crate::traits::tool::ToolSpec;

/// 流式响应。
pub type LlmStream = Pin<Box<dyn Stream<Item = Result<ChatStreamEvent>> + Send>>;

/// 工具选择策略。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    /// 指定必须调用的工具名。
    Function(String),
}

/// 请求元数据：全链路 ID + 用途 + 隔离键。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RequestMetadata {
    pub trace_id: Option<TraceId>,
    pub turn_id: Option<TurnId>,
    pub task_id: Option<TaskId>,
    pub step_id: Option<StepId>,
    /// 请求用途（如 `intent_classify` / `agent_step` / `summarize`），用于成本归因与参数档位。
    pub purpose: String,
    /// provider 侧隔离键（DeepSeek `user_id`：内容安全隔离、KVCache 隔离、调度隔离）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
}

/// 一次模型请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolSpec>,
    pub tool_choice: ToolChoice,
    /// 期望参数（未过滤）。适配器负责按能力矩阵过滤并回填 `param_decisions`。
    #[serde(default)]
    pub params: ParamSet,
    #[serde(default)]
    pub thinking: ThinkingConfig,
    pub stream: bool,
    #[serde(default)]
    pub metadata: RequestMetadata,
}

impl ChatRequest {
    pub fn new(model: impl Into<String>, messages: Vec<Message>) -> Self {
        Self {
            model: model.into(),
            messages,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            params: ParamSet::new(),
            thinking: ThinkingConfig::default(),
            stream: false,
            metadata: RequestMetadata::default(),
        }
    }

    pub fn with_tools(mut self, tools: Vec<ToolSpec>) -> Self {
        self.tools = tools;
        self
    }

    pub fn with_tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = choice;
        self
    }

    pub fn with_params(mut self, params: ParamSet) -> Self {
        self.params = params;
        self
    }

    pub fn with_thinking(mut self, thinking: ThinkingConfig) -> Self {
        self.thinking = thinking;
        self
    }

    pub fn streaming(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    pub fn with_metadata(mut self, metadata: RequestMetadata) -> Self {
        self.metadata = metadata;
        self
    }

    /// 是否携带工具（决定 `reasoning_content` 回传义务）。
    pub fn has_tools(&self) -> bool {
        !self.tools.is_empty()
    }

    /// 粗略估算输入 token（预算用；精确值以 usage 为准）。
    pub fn estimate_input_tokens(&self) -> usize {
        let msg: usize = self.messages.iter().map(|m| m.estimate_tokens()).sum();
        let tools: usize = self
            .tools
            .iter()
            .map(|t| t.name.len() + t.description.len() + t.parameters.to_string().len())
            .map(|c| crate::message::estimate_tokens_from_chars(&c))
            .sum();
        msg + tools
    }
}

/// 一次非流式响应。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatResponse {
    pub model: String,
    /// 助手消息（可能含 tool_calls 与 reasoning_content）。
    pub message: Message,
    pub usage: Usage,
    pub finish_reason: FinishReason,
    /// 参数过滤留痕（必须随事件落盘）。
    #[serde(default)]
    pub param_decisions: Vec<ParamDecision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
}

/// 流式增量事件。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChatStreamEvent {
    /// 正文增量。
    TextDelta { text: String },
    /// 思考增量（reasoning_content）。
    ReasoningDelta { text: String },
    /// 工具调用增量（按 index 拼接）。
    ToolCallDelta(ToolCallDelta),
    /// 用量（通常在流末尾）。
    Usage(Usage),
    /// 流正常结束。
    Finished { finish_reason: FinishReason },
}

/// 工具调用增量。`arguments_delta` 必须按 `index` 顺序拼接。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallDelta {
    pub index: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments_delta: Option<String>,
}

/// LLM 适配器。所有 provider 实现此 trait。
#[async_trait::async_trait]
pub trait LlmClient: Send + Sync {
    /// provider 标识（如 `deepseek`）。
    fn provider(&self) -> &str;

    /// 查询模型能力。未知模型返回 `None`，调用方必须显式处理（禁止静默降级）。
    fn capabilities(&self, model: &str) -> Option<std::sync::Arc<ModelCapabilities>>;

    /// 非流式补全。
    async fn complete(&self, request: ChatRequest, cancel: CancelToken) -> Result<ChatResponse>;

    /// 流式补全。取消令牌触发后必须尽快结束流并释放连接。
    fn stream(&self, request: ChatRequest, cancel: CancelToken) -> LlmStream;
}
