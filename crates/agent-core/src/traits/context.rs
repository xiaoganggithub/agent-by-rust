//! 上下文组装契约（CTX-01/02/03/07）。
//!
//! 三条硬约束：
//! 1. **缓存前缀稳定**：组装必须「稳定前缀在前、只追加不回改」。
//!    DeepSeek 上下文硬盘缓存按前缀匹配（从第 0 token 起、64 token 粒度），
//!    重排历史会让缓存全失效，成本约为命中的 50 倍（CTX-03）。
//! 2. **reasoning_content 不可裁剪**：带 tool_calls 的助手消息必须完整保留
//!    `reasoning_content`，否则 provider 返回 400（LLM-04、CTX-04）。
//! 3. **文档引用前置预算**：文档/图片内容会在多轮历史中完整保留，
//!    超长时 provider 返回 400 且**不静默截断**，必须前置预算与引用降级（MM-01、CTX-02）。

use serde::{Deserialize, Serialize};

use crate::cancel::CancelToken;
use crate::error::Result;
use crate::message::Message;
use crate::traits::tool::ToolSpec;

/// 上下文预算。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextBudget {
    /// 模型上下文窗口。
    pub context_window: usize,
    /// 为输出预留的 token（含思考 token）。
    pub reserved_output_tokens: usize,
    /// 软上限：超过即触发压缩（D15：不建议用满 1M）。
    pub soft_limit_tokens: usize,
}

impl ContextBudget {
    /// 可用于输入的 token 上限。
    pub fn input_limit(&self) -> usize {
        self.context_window
            .saturating_sub(self.reserved_output_tokens)
    }

    /// 是否已超过软上限。
    pub fn over_soft_limit(&self, input_tokens: usize) -> bool {
        input_tokens > self.soft_limit_tokens
    }

    /// 是否已超过硬上限（必须裁剪，否则请求会失败）。
    pub fn over_hard_limit(&self, input_tokens: usize) -> bool {
        input_tokens > self.input_limit()
    }
}

/// 检索片段（来自记忆或知识库）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Snippet {
    pub content: String,
    /// 来源标识（记忆 ID / 文档 chunk ID）。
    pub source: String,
    /// 相关性分数（0.0–1.0），用于排序与裁剪。
    pub score: f32,
    /// 引用信息（RAG-07 溯源）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub citation: Option<String>,
}

impl Snippet {
    pub fn estimate_tokens(&self) -> usize {
        crate::message::estimate_tokens_from_chars(&self.content.chars().count())
    }
}

/// 文档引用（DeepSeek Files API 的 file_id）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocumentRef {
    pub file_id: String,
    /// 估算 token（MM 模块换算后回填）。**必须**在组装前完成预算。
    pub estimated_tokens: usize,
    /// 解析用途（text_recognition / rich_layout_recognition / user_data）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub purpose: Option<String>,
}

/// 组装输入。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextInput {
    /// 系统提示词（**稳定前缀**，必须排在最前）。
    pub system_prompt: String,
    /// 已激活 Skill 的指令（按激活顺序追加）。
    #[serde(default)]
    pub skill_instructions: Vec<String>,
    /// 历史消息（按时间序，**只追加**）。
    pub history: Vec<Message>,
    /// 本轮用户输入。
    pub user_input: Option<Message>,
    /// 可用工具定义。
    #[serde(default)]
    pub tools: Vec<ToolSpec>,
    /// 记忆片段。
    #[serde(default)]
    pub memory_snippets: Vec<Snippet>,
    /// 知识片段。
    #[serde(default)]
    pub knowledge_snippets: Vec<Snippet>,
    /// 文档引用。
    #[serde(default)]
    pub documents: Vec<DocumentRef>,
    pub budget: ContextBudget,
}

/// 被丢弃的内容记录（可观测性：压缩必须留痕）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DroppedItem {
    /// 丢弃原因（`budget` / `dedup` / `low_score` / `document_downgrade`）。
    pub reason: String,
    /// 丢弃的 token 数。
    pub tokens: usize,
    /// 摘要（若做了摘要压缩）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

/// 组装结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssembledContext {
    /// 最终消息序列。
    pub messages: Vec<Message>,
    /// 最终工具定义。
    pub tools: Vec<ToolSpec>,
    /// 估算输入 token。
    pub estimated_tokens: usize,
    /// **稳定前缀指纹**：用于验证「只追加不回改」与缓存命中归因（CTX-03、LLM-07）。
    /// 计算方式：sha256(system_prompt + skill_instructions + 工具定义 JSON)。
    pub prefix_fingerprint: String,
    /// 本次组装丢弃了什么。
    #[serde(default)]
    pub dropped: Vec<DroppedItem>,
    /// 是否发生过压缩。
    pub compacted: bool,
}

/// 上下文组装器。
#[async_trait::async_trait]
pub trait ContextAssembler: Send + Sync {
    async fn assemble(&self, input: ContextInput, cancel: CancelToken) -> Result<AssembledContext>;
}

/// 上下文压缩器（CTX-04/05）。压缩**不得回写历史**（否则缓存失效）。
#[async_trait::async_trait]
pub trait ContextCompactor: Send + Sync {
    /// 在预算内压缩消息序列。返回压缩后的消息与丢弃记录。
    ///
    /// 硬约束：带 `tool_calls` 的助手消息必须保留其 `reasoning_content`；
    /// 工具调用与工具结果必须成对出现（否则 provider 报错）。
    async fn compact(
        &self,
        messages: Vec<Message>,
        budget: ContextBudget,
        cancel: CancelToken,
    ) -> Result<(Vec<Message>, Vec<DroppedItem>)>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_limits() {
        let b = ContextBudget {
            context_window: 1_000_000,
            reserved_output_tokens: 8_000,
            soft_limit_tokens: 200_000,
        };
        assert_eq!(b.input_limit(), 992_000);
        assert!(b.over_soft_limit(200_001));
        assert!(!b.over_soft_limit(200_000));
        assert!(b.over_hard_limit(992_001));
    }

    #[test]
    fn budget_is_saturating() {
        let b = ContextBudget {
            context_window: 100,
            reserved_output_tokens: 1_000,
            soft_limit_tokens: 50,
        };
        assert_eq!(b.input_limit(), 0);
    }

    #[test]
    fn snippet_token_estimate() {
        let s = Snippet {
            content: "hello world".into(),
            source: "mem_1".into(),
            score: 0.9,
            citation: None,
        };
        assert!(s.estimate_tokens() > 0);
    }
}
