//! CTX-02：Token 计量与预算分配。
//!
//! 预算公式：`输入上限 = context_window - reserved_output_tokens`，
//! 软上限触发压缩，硬上限必须**前置拦截**（provider 超长返回 400 且不静默截断）。
//!
//! 文档/图片 token 必须计入预算：
//! - 历史/本轮消息里的 `ContentPart::Document` / `Image` 默认按占位估算；
//!   MM 模块换算后的精确值通过 `metadata["estimated_tokens"]`（整条消息）与
//!   `metadata["document_tokens"]`（`{file_id: tokens}`）回填，本模块优先采用。
//! - 同一 `file_id` 多次引用按多次计费，因此按**引用次数**统计。

use std::collections::BTreeMap;

use agent_core::message::{ContentPart, Message, estimate_tokens_from_chars};
use agent_core::traits::context::{ContextBudget, DocumentRef, Snippet};
use agent_core::traits::tool::ToolSpec;
use serde::{Deserialize, Serialize};

use crate::segment::{ContextSegment, SegmentKind};

/// `Message::metadata` 中「整条消息精确 token」的键（MM 模块回填）。
pub const ESTIMATED_TOKENS_KEY: &str = "estimated_tokens";
/// `Message::metadata` 中「文档分片精确 token」的键，值为 `{file_id: tokens}`。
pub const DOCUMENT_TOKENS_KEY: &str = "document_tokens";
/// 未回填时单个文档分片的占位字符数（与 `agent_core::message` 保持一致）。
pub const DOCUMENT_PLACEHOLDER_CHARS: usize = 4_000;

/// 单条消息的 token 估算。
///
/// 优先级：
/// 1. `metadata["estimated_tokens"]`（MM 回填的整条消息精确值）；
/// 2. 结构化估算（与 `agent_core::message::Message::estimate_tokens` 一致），
///    但文档分片优先采用 `metadata["document_tokens"][file_id]`，
///    同一 `file_id` 多次引用按多次计。
pub fn message_tokens(message: &Message) -> usize {
    if let Some(tokens) = message
        .metadata
        .get(ESTIMATED_TOKENS_KEY)
        .and_then(serde_json::Value::as_u64)
    {
        return usize::try_from(tokens).unwrap_or(usize::MAX);
    }

    let doc_tokens = message
        .metadata
        .get(DOCUMENT_TOKENS_KEY)
        .and_then(serde_json::Value::as_object);
    let mut chars = 0usize;
    let mut extra_tokens = 0usize;
    for part in &message.content {
        match part {
            ContentPart::Text { text } => chars += text.chars().count(),
            ContentPart::Image { .. } => chars += 1_000,
            ContentPart::Document { file_id, .. } => {
                let exact = doc_tokens
                    .and_then(|map| map.get(file_id))
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok());
                match exact {
                    Some(tokens) => extra_tokens = extra_tokens.saturating_add(tokens),
                    None => chars += DOCUMENT_PLACEHOLDER_CHARS,
                }
            }
        }
    }
    for call in &message.tool_calls {
        chars += call.name.len() + call.arguments.len() + call.id.len();
    }
    if let Some(reasoning) = message.reasoning_content.as_ref() {
        chars += reasoning.chars().count();
    }
    extra_tokens.saturating_add(estimate_tokens_from_chars(&chars))
}

/// 结构化估算（忽略 MM 回填值），用于降级时拆分「文档 vs 其他内容」。
pub fn structural_tokens(message: &Message) -> usize {
    message.estimate_tokens()
}

/// 去掉全部文档分片后的结构化估算。
pub fn tokens_without_documents(message: &Message) -> usize {
    let mut clone = message.clone();
    clone
        .content
        .retain(|p| !matches!(p, ContentPart::Document { .. }));
    clone.metadata.remove(ESTIMATED_TOKENS_KEY);
    clone.metadata.remove(DOCUMENT_TOKENS_KEY);
    structural_tokens(&clone)
}

/// 消息序列 token 合计。
pub fn messages_tokens(messages: &[Message]) -> usize {
    messages.iter().map(message_tokens).sum()
}

/// 工具定义 token（工具定义会进入 prompt，必须计入输入预算）。
pub fn tool_tokens(tools: &[ToolSpec]) -> usize {
    tools
        .iter()
        .map(|t| {
            let json = serde_json::to_string(t).unwrap_or_default();
            estimate_tokens_from_chars(&json.chars().count())
        })
        .sum()
}

/// 片段 token。
pub fn snippet_tokens(snippet: &Snippet) -> usize {
    snippet.estimate_tokens()
}

/// 文档引用 token（由 MM 模块换算后回填）。
pub fn document_ref_tokens(doc: &DocumentRef) -> usize {
    doc.estimated_tokens
}

/// 消息内某个文档分片的 token：优先 `metadata["document_tokens"][file_id]`。
pub fn document_part_tokens(message: &Message, file_id: &str) -> usize {
    if let Some(tokens) = message
        .metadata
        .get(DOCUMENT_TOKENS_KEY)
        .and_then(|v| v.get(file_id))
        .and_then(serde_json::Value::as_u64)
    {
        return usize::try_from(tokens).unwrap_or(usize::MAX);
    }
    estimate_tokens_from_chars(&DOCUMENT_PLACEHOLDER_CHARS)
}

/// 统计消息序列中的文档引用**次数**（同一 file_id 多次引用按多次计）。
pub fn count_document_refs(messages: &[Message]) -> usize {
    messages
        .iter()
        .map(|m| {
            m.content
                .iter()
                .filter(|p| matches!(p, ContentPart::Document { .. }))
                .count()
        })
        .sum()
}

/// 统计消息序列中的图片引用次数。
pub fn count_image_refs(messages: &[Message]) -> usize {
    messages
        .iter()
        .map(|m| {
            m.content
                .iter()
                .filter(|p| matches!(p, ContentPart::Image { .. }))
                .count()
        })
        .sum()
}

/// 扣除「固定开销」（工具定义等不参与压缩的 token）后的消息级预算。
///
/// 压缩器只看消息序列，因此必须把固定开销从限额里扣掉，
/// 否则「消息压到软上限」但加上工具定义后仍然超硬上限。
pub fn derive_message_budget(budget: ContextBudget, fixed_tokens: usize) -> ContextBudget {
    ContextBudget {
        context_window: budget.context_window,
        reserved_output_tokens: budget.reserved_output_tokens.saturating_add(fixed_tokens),
        soft_limit_tokens: budget.soft_limit_tokens.saturating_sub(fixed_tokens),
    }
}

/// 预算报告（CTX-02 验收：请求前就知道会不会超）。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetReport {
    /// 输入 token 合计（消息 + 工具定义）。
    pub total_input_tokens: usize,
    /// 消息 token 合计。
    pub message_tokens: usize,
    /// 工具定义 token。
    pub tool_tokens: usize,
    pub system_tokens: usize,
    pub skill_tokens: usize,
    pub history_tokens: usize,
    pub snippet_tokens: usize,
    pub document_tokens: usize,
    pub user_tokens: usize,
    /// 文档引用次数（同一 file_id 多次引用按多次计）。
    pub document_refs: usize,
    pub input_limit: usize,
    pub soft_limit: usize,
    pub over_soft_limit: bool,
    pub over_hard_limit: bool,
}

impl BudgetReport {
    /// 由分段（CTX-01）与工具定义构造预算报告。
    pub fn from_segments(
        segments: &[ContextSegment],
        message_tokens: usize,
        tool_tokens: usize,
        document_refs: usize,
        budget: ContextBudget,
    ) -> Self {
        let mut by_kind: BTreeMap<SegmentKind, usize> = BTreeMap::new();
        for s in segments {
            *by_kind.entry(s.kind).or_insert(0) += s.token_count;
        }
        let get = |k: SegmentKind| by_kind.get(&k).copied().unwrap_or(0);
        let total = message_tokens.saturating_add(tool_tokens);
        Self {
            total_input_tokens: total,
            message_tokens,
            tool_tokens,
            system_tokens: get(SegmentKind::System),
            skill_tokens: get(SegmentKind::Skill),
            history_tokens: get(SegmentKind::History) + get(SegmentKind::ToolResult),
            snippet_tokens: get(SegmentKind::Memory) + get(SegmentKind::Knowledge),
            document_tokens: get(SegmentKind::Document),
            user_tokens: get(SegmentKind::User),
            document_refs,
            input_limit: budget.input_limit(),
            soft_limit: budget.soft_limit_tokens,
            over_soft_limit: budget.over_soft_limit(total),
            over_hard_limit: budget.over_hard_limit(total),
        }
    }
}
