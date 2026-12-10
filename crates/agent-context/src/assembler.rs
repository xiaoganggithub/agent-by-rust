//! CTX-03：缓存友好组装（稳定前缀在前、历史只追加）。
//!
//! 组装顺序（与 `docs/tasks/05-context-memory-knowledge.md` CTX-03 一致）：
//! `system(+skill 指令)` → 历史（只追加）→ 记忆片段 → 知识片段 → 文档引用 → 本轮用户输入。
//!
//! 三条硬约束在此落地：
//! 1. **前缀稳定**：历史原样追加、绝不重排或回改；`prefix_fingerprint` 覆盖
//!    `system_prompt + skill 指令 + 工具定义 JSON`，仅追加历史时指纹不变。
//! 2. **reasoning_content 不可裁剪**：压缩以原子单元为单位，带 `tool_calls` 的助手消息
//!    不会被拆开，其 `reasoning_content` 原样保留。
//! 3. **文档引用前置预算**：文档 token 计入预算；超预算先降级为 file_id 元数据引用并留痕，
//!    仍超硬上限则返回 [`AgentError::ContextOverflow`]（**禁止静默截断**）。

use std::collections::BTreeSet;
use std::sync::Arc;

use agent_core::cancel::CancelToken;
use agent_core::error::{AgentError, Result};
use agent_core::event::{EventContext, EventSink};
use agent_core::message::{ContentPart, Message, Role, estimate_tokens_from_chars};
use agent_core::traits::context::{
    AssembledContext, ContextAssembler, ContextCompactor, ContextInput, DocumentRef, DroppedItem,
    Snippet,
};
use agent_core::traits::tool::ToolSpec;
use serde::{Deserialize, Serialize};

use crate::budget::{
    DOCUMENT_TOKENS_KEY, ESTIMATED_TOKENS_KEY, count_document_refs, derive_message_budget,
    document_part_tokens, message_tokens, messages_tokens, tool_tokens,
};
use crate::compactor::{CompactionPolicy, RuleCompactor};
use crate::events::{
    ContextAssembledPayload, ContextCompactedPayload, emit_assembled, emit_compacted, now_ms,
};
use crate::fingerprint::prefix_fingerprint;
use crate::segment::{
    ContextSegment, PINNED_KEY, SEGMENT_KIND_KEY, SOURCE_REF_KEY, SegmentKind, TRUST_KEY, Trust,
    segments_from_messages,
};

/// 单次请求文档引用次数硬上限（MM-01：每请求最多 20 个文档）。
pub const MAX_DOCUMENTS_PER_REQUEST: usize = 20;

/// 组装器配置。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssemblerConfig {
    /// 压缩策略。
    pub policy: CompactionPolicy,
    /// 单次请求文档引用次数上限。
    pub max_documents: usize,
    /// 预算不足时允许把文档引用降级为元数据引用。
    pub enable_document_downgrade: bool,
    /// 预算不足时允许按 score 裁剪记忆/知识片段。
    pub enable_snippet_trim: bool,
}

impl Default for AssemblerConfig {
    fn default() -> Self {
        Self {
            policy: CompactionPolicy::default(),
            max_documents: MAX_DOCUMENTS_PER_REQUEST,
            enable_document_downgrade: true,
            enable_snippet_trim: true,
        }
    }
}

/// 默认上下文组装器。
pub struct DefaultContextAssembler {
    config: AssemblerConfig,
    compactor: Arc<dyn ContextCompactor>,
    sink: Option<Arc<dyn EventSink>>,
}

impl std::fmt::Debug for DefaultContextAssembler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DefaultContextAssembler")
            .field("config", &self.config)
            .field("has_sink", &self.sink.is_some())
            .finish()
    }
}

impl DefaultContextAssembler {
    pub fn new(config: AssemblerConfig, compactor: Arc<dyn ContextCompactor>) -> Self {
        Self {
            config,
            compactor,
            sink: None,
        }
    }

    /// 使用内置规则压缩器。
    pub fn with_rule_compactor(config: AssemblerConfig) -> Self {
        let compactor: Arc<dyn ContextCompactor> = Arc::new(RuleCompactor::new(config.policy));
        Self::new(config, compactor)
    }

    /// 挂载事件发布端（CTX-07）。
    pub fn with_sink(mut self, sink: Arc<dyn EventSink>) -> Self {
        self.sink = Some(sink);
        self
    }

    pub fn config(&self) -> &AssemblerConfig {
        &self.config
    }

    /// 组装（可指定事件上下文，用于串联 trace/turn/task ID）。
    #[allow(clippy::result_large_err)]
    pub async fn assemble_with(
        &self,
        input: ContextInput,
        cancel: CancelToken,
        ctx: EventContext,
    ) -> Result<AssembledContext> {
        if cancel.is_cancelled() {
            return Err(AgentError::cancelled("上下文组装被取消"));
        }

        let budget = input.budget;
        let tools_tokens = tool_tokens(&input.tools);

        // ── 前置硬限制：文档引用次数（同一 file_id 多次引用按多次计）──────────────
        let mut doc_refs = count_document_refs(&input.history);
        if let Some(user) = input.user_input.as_ref() {
            doc_refs += count_document_refs(std::slice::from_ref(user));
        }
        doc_refs += input.documents.len();
        if doc_refs > self.config.max_documents {
            return Err(AgentError::invalid_argument(
                "documents",
                format!(
                    "单次请求文档引用 {doc_refs} 次，超过上限 {}（MM-01）",
                    self.config.max_documents
                ),
            ));
        }

        let mut dropped: Vec<DroppedItem> = Vec::new();
        let mut compacted = false;
        let mut history_mutated = false;

        // ── 1. 稳定前缀：system + skill 指令（合并为一条 system 消息）───────────
        let mut messages: Vec<Message> = Vec::new();
        if let Some(system) = build_system_message(&input.system_prompt, &input.skill_instructions)
        {
            messages.push(system);
        }
        let history_start = messages.len();

        // ── 2. 历史：原样追加，不重排、不回改 ────────────────────────────────
        // 仅补充分段标记（metadata 不发给 provider），用于构成报告与压缩决策。
        for message in &input.history {
            let mut message = message.clone();
            if !message.metadata.contains_key(SEGMENT_KIND_KEY) {
                let kind = if message.role == Role::Tool {
                    SegmentKind::ToolResult
                } else {
                    SegmentKind::History
                };
                message
                    .metadata
                    .insert(SEGMENT_KIND_KEY.into(), kind.as_str().into());
            }
            messages.push(message);
        }
        let history_end = messages.len();

        // ── 3. 记忆 / 知识片段：去重 + 按预算裁剪（弹性）──────────────────────
        let fixed_tokens = messages_tokens(&messages)
            + document_message_tokens(&input.documents)
            + input.user_input.as_ref().map(message_tokens).unwrap_or(0)
            + tools_tokens;
        let snippet_budget = budget.soft_limit_tokens.saturating_sub(fixed_tokens);

        let (memory, memory_drops) = prepare_snippets(&input.memory_snippets);
        let (knowledge, knowledge_drops) = prepare_snippets(&input.knowledge_snippets);
        dropped.extend(memory_drops);
        dropped.extend(knowledge_drops);

        let (memory, knowledge) = if self.config.enable_snippet_trim {
            let (m, k, trims) = trim_snippets(memory, knowledge, snippet_budget);
            dropped.extend(trims);
            (m, k)
        } else {
            (memory, knowledge)
        };

        if let Some(block) = snippet_block(SegmentKind::Memory, "memory", &memory) {
            messages.push(block);
        }
        if let Some(block) = snippet_block(SegmentKind::Knowledge, "knowledge", &knowledge) {
            messages.push(block);
        }

        // ── 4. 文档引用（本轮附件，置于用户输入之前，保证用户输入始终最后）──────
        if let Some(doc_message) = build_document_message(&input.documents) {
            messages.push(doc_message);
        }

        // ── 5. 本轮用户输入（最后，且 pinned）────────────────────────────────
        if let Some(user) = input.user_input.clone() {
            let mut user = user;
            user.metadata
                .insert(SEGMENT_KIND_KEY.into(), SegmentKind::User.as_str().into());
            user.metadata.insert(PINNED_KEY.into(), true.into());
            user.metadata
                .insert(TRUST_KEY.into(), Trust::Trusted.as_str().into());
            messages.push(user);
        }

        // ── 6. 文档引用降级（超软上限时优先做：保留 file_id 引用优于整条丢弃）──────
        let message_budget = derive_message_budget(budget, tools_tokens);
        let mut total = messages_tokens(&messages).saturating_add(tools_tokens);

        if self.config.enable_document_downgrade && budget.over_soft_limit(total) {
            let (freed, drops, touched_history) = downgrade_documents(
                &mut messages,
                budget.soft_limit_tokens,
                tools_tokens,
                (history_start, history_end),
            );
            if freed > 0 {
                dropped.extend(drops);
                total = total.saturating_sub(freed);
                history_mutated |= touched_history;
            }
        }

        // ── 7. 预算：软上限触发压缩 ──────────────────────────────────────────
        if budget.over_soft_limit(total) {
            let before = messages_tokens(&messages);
            let (next, drops) = self
                .compactor
                .compact(
                    std::mem::take(&mut messages),
                    message_budget,
                    cancel.clone(),
                )
                .await?;
            let after = messages_tokens(&next);
            if !drops.is_empty() || after != before {
                compacted = true;
                history_mutated = true;
                dropped.extend(drops.iter().cloned());
                if let Some(sink) = self.sink.as_deref() {
                    emit_compacted(
                        sink,
                        ctx.clone(),
                        &ContextCompactedPayload {
                            tokens_before: before,
                            tokens_after: after,
                            target_tokens: message_budget.soft_limit_tokens,
                            units_dropped: drops.len(),
                            rolled_back: false,
                            dropped: drops,
                        },
                        now_ms(),
                    );
                }
            }
            messages = next;
            total = after.saturating_add(tools_tokens);
        }

        // ── 8. 仍超硬上限：再压一次；仍超则前置拦截（禁止静默截断）──────────────
        if budget.over_hard_limit(total) {
            let before = messages_tokens(&messages);
            let (next, drops) = self
                .compactor
                .compact(
                    std::mem::take(&mut messages),
                    message_budget,
                    cancel.clone(),
                )
                .await?;
            let after = messages_tokens(&next);
            if !drops.is_empty() || after != before {
                compacted = true;
                history_mutated = true;
                dropped.extend(drops.iter().cloned());
                if let Some(sink) = self.sink.as_deref() {
                    emit_compacted(
                        sink,
                        ctx.clone(),
                        &ContextCompactedPayload {
                            tokens_before: before,
                            tokens_after: after,
                            target_tokens: message_budget.input_limit(),
                            units_dropped: drops.len(),
                            rolled_back: false,
                            dropped: drops,
                        },
                        now_ms(),
                    );
                }
            }
            messages = next;
            total = after.saturating_add(tools_tokens);
        }

        if budget.over_hard_limit(total) {
            return Err(AgentError::ContextOverflow {
                needed: total,
                limit: budget.input_limit(),
            });
        }

        let fingerprint = prefix_fingerprint(
            &input.system_prompt,
            &input.skill_instructions,
            &input.tools,
        );

        if let Some(sink) = self.sink.as_deref() {
            emit_assembled(
                sink,
                ctx,
                &ContextAssembledPayload {
                    prefix_fingerprint: fingerprint.clone(),
                    estimated_tokens: total,
                    message_count: messages.len(),
                    tool_count: input.tools.len(),
                    compacted,
                    history_mutated,
                    document_refs: doc_refs,
                    input_limit: budget.input_limit(),
                    soft_limit: budget.soft_limit_tokens,
                    dropped: dropped.clone(),
                    dropped_tokens: dropped.iter().map(|d| d.tokens).sum(),
                },
                now_ms(),
            );
        }

        let _ = history_start;

        Ok(AssembledContext {
            messages,
            tools: input.tools,
            estimated_tokens: total,
            prefix_fingerprint: fingerprint,
            dropped,
            compacted,
        })
    }
}

#[async_trait::async_trait]
#[allow(clippy::result_large_err)]
impl ContextAssembler for DefaultContextAssembler {
    async fn assemble(&self, input: ContextInput, cancel: CancelToken) -> Result<AssembledContext> {
        self.assemble_with(input, cancel, EventContext::default())
            .await
    }
}

/// 导出上下文构成报告（CTX-01 验收）。
pub fn composition_report(
    messages: &[Message],
    created_at_ms: i64,
) -> crate::segment::CompositionReport {
    crate::segment::CompositionReport::from_segments(segments_from_messages(
        messages,
        created_at_ms,
    ))
}

/// 合并 system prompt 与 skill 指令为**一条** system 消息（稳定前缀）。
fn build_system_message(system_prompt: &str, skill_instructions: &[String]) -> Option<Message> {
    if system_prompt.is_empty() && skill_instructions.is_empty() {
        return None;
    }
    let mut text = system_prompt.to_owned();
    for skill in skill_instructions {
        if !text.is_empty() {
            text.push_str("\n\n");
        }
        text.push_str("<skill_instruction>\n");
        text.push_str(skill);
        text.push_str("\n</skill_instruction>");
    }
    let mut message = Message::system(text);
    message
        .metadata
        .insert(SEGMENT_KIND_KEY.into(), SegmentKind::System.as_str().into());
    message.metadata.insert(PINNED_KEY.into(), true.into());
    message
        .metadata
        .insert(TRUST_KEY.into(), Trust::Trusted.as_str().into());
    message.metadata.insert(
        SOURCE_REF_KEY.into(),
        format!(
            "system_prompt+skill_instructions({})",
            skill_instructions.len()
        )
        .into(),
    );
    Some(message)
}

/// 片段去重（完全相同内容只保留 score 最高的一条）。
fn prepare_snippets(snippets: &[Snippet]) -> (Vec<Snippet>, Vec<DroppedItem>) {
    let mut kept: Vec<Snippet> = Vec::new();
    let mut dropped: Vec<DroppedItem> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for snippet in snippets {
        if seen.insert(snippet.content.clone()) {
            kept.push(snippet.clone());
        } else {
            dropped.push(DroppedItem {
                reason: "dedup".into(),
                tokens: snippet.estimate_tokens(),
                summary: Some(format!("duplicate snippet source={}", snippet.source)),
            });
        }
    }
    (kept, dropped)
}

/// 渲染片段块文本。
fn snippet_block_text(kind: &str, snippets: &[Snippet]) -> String {
    let mut text = format!("<retrieved_context kind=\"{kind}\" trust=\"untrusted\">\n");
    for snippet in snippets {
        text.push_str(&format!(
            "[source={} score={:.2}",
            snippet.source, snippet.score
        ));
        if let Some(citation) = snippet.citation.as_ref() {
            text.push_str(&format!(" citation={citation}"));
        }
        text.push_str("]\n");
        text.push_str(&snippet.content);
        text.push('\n');
    }
    text.push_str("</retrieved_context>");
    text
}

fn snippet_block_tokens(kind: &str, snippets: &[Snippet]) -> usize {
    estimate_tokens_from_chars(&snippet_block_text(kind, snippets).chars().count())
}

/// 按 score 从低到高裁剪片段，直到两块合计不超过预算。
fn trim_snippets(
    mut memory: Vec<Snippet>,
    mut knowledge: Vec<Snippet>,
    budget_tokens: usize,
) -> (Vec<Snippet>, Vec<Snippet>, Vec<DroppedItem>) {
    let mut dropped: Vec<DroppedItem> = Vec::new();
    loop {
        let used =
            snippet_block_tokens("memory", &memory) + snippet_block_tokens("knowledge", &knowledge);
        if used <= budget_tokens {
            break;
        }
        let mem_worst = lowest_score_index(&memory);
        let know_worst = lowest_score_index(&knowledge);
        let target = match (mem_worst, know_worst) {
            (Some(i), Some(j)) => {
                if memory[i].score <= knowledge[j].score {
                    (true, i)
                } else {
                    (false, j)
                }
            }
            (Some(i), None) => (true, i),
            (None, Some(j)) => (false, j),
            (None, None) => break,
        };
        let removed = if target.0 {
            memory.remove(target.1)
        } else {
            knowledge.remove(target.1)
        };
        dropped.push(DroppedItem {
            reason: "low_score".into(),
            tokens: removed.estimate_tokens(),
            summary: Some(format!("snippet source={}", removed.source)),
        });
    }
    (memory, knowledge, dropped)
}

fn lowest_score_index(snippets: &[Snippet]) -> Option<usize> {
    snippets
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.score.total_cmp(&b.score))
        .map(|(i, _)| i)
}

fn snippet_block(kind: SegmentKind, label: &str, snippets: &[Snippet]) -> Option<Message> {
    if snippets.is_empty() {
        return None;
    }
    let mut message = Message::text(Role::User, snippet_block_text(label, snippets));
    message
        .metadata
        .insert(SEGMENT_KIND_KEY.into(), kind.as_str().into());
    message
        .metadata
        .insert(TRUST_KEY.into(), Trust::Untrusted.as_str().into());
    message.metadata.insert(SOURCE_REF_KEY.into(), label.into());
    Some(message)
}

/// 本轮文档引用消息（token 由 `DocumentRef::estimated_tokens` 精确回填）。
fn build_document_message(documents: &[DocumentRef]) -> Option<Message> {
    if documents.is_empty() {
        return None;
    }
    let mut message = Message {
        role: Role::User,
        content: Vec::new(),
        tool_calls: Vec::new(),
        tool_call_id: None,
        reasoning_content: None,
        name: None,
        metadata: std::collections::BTreeMap::new(),
    };
    let mut token_map = serde_json::Map::new();
    let mut total = 0usize;
    for doc in documents {
        message.content.push(ContentPart::Document {
            file_id: doc.file_id.clone(),
            purpose: doc.purpose.clone(),
        });
        token_map.insert(
            doc.file_id.clone(),
            serde_json::Value::from(doc.estimated_tokens),
        );
        total = total.saturating_add(doc.estimated_tokens);
    }
    message.metadata.insert(
        DOCUMENT_TOKENS_KEY.into(),
        serde_json::Value::Object(token_map),
    );
    message
        .metadata
        .insert(ESTIMATED_TOKENS_KEY.into(), serde_json::Value::from(total));
    message.metadata.insert(
        SEGMENT_KIND_KEY.into(),
        SegmentKind::Document.as_str().into(),
    );
    message
        .metadata
        .insert(TRUST_KEY.into(), Trust::Untrusted.as_str().into());
    message
        .metadata
        .insert(SOURCE_REF_KEY.into(), "documents".into());
    Some(message)
}

fn document_message_tokens(documents: &[DocumentRef]) -> usize {
    documents.iter().map(|d| d.estimated_tokens).sum()
}

/// 文档引用降级：把 `ContentPart::Document` 换成 file_id 元数据引用。
///
/// 从**最新**的引用开始降级（对前缀缓存破坏最小），直到回到目标以内或无可降级。
/// 返回（释放 token、丢弃记录、是否改动了历史消息）。
fn downgrade_documents(
    messages: &mut [Message],
    target_tokens: usize,
    tools_tokens: usize,
    history_range: (usize, usize),
) -> (usize, Vec<DroppedItem>, bool) {
    let mut locations: Vec<(usize, usize)> = Vec::new();
    for (mi, message) in messages.iter().enumerate() {
        for (pi, part) in message.content.iter().enumerate() {
            if matches!(part, ContentPart::Document { .. }) {
                locations.push((mi, pi));
            }
        }
    }
    let mut freed_total = 0usize;
    let mut dropped: Vec<DroppedItem> = Vec::new();
    let mut touched_history = false;

    // 顺序：历史中的文档（最老优先）→ 本轮文档（最新优先）。
    // 历史文档本就会被压缩波及，先降级可保留 file_id 引用；本轮文档最后降级，尽量保内容。
    let in_history = |mi: usize| mi >= history_range.0 && mi < history_range.1;
    let mut order: Vec<(usize, usize)> = locations
        .iter()
        .copied()
        .filter(|(mi, _)| in_history(*mi))
        .collect();
    let mut current_turn: Vec<(usize, usize)> = locations
        .iter()
        .copied()
        .filter(|(mi, _)| !in_history(*mi))
        .collect();
    current_turn.reverse();
    order.extend(current_turn);

    for (mi, pi) in order {
        let current = messages_tokens(messages).saturating_add(tools_tokens);
        if current <= target_tokens {
            break;
        }
        let is_history = in_history(mi);
        if let Some((freed, item)) = downgrade_document_part(&mut messages[mi], pi) {
            freed_total = freed_total.saturating_add(freed);
            dropped.push(item);
            touched_history |= is_history;
        }
    }
    (freed_total, dropped, touched_history)
}

/// 降级单个文档分片。返回（释放 token、丢弃记录）。
fn downgrade_document_part(
    message: &mut Message,
    part_index: usize,
) -> Option<(usize, DroppedItem)> {
    let (file_id, purpose) = match message.content.get(part_index)? {
        ContentPart::Document { file_id, purpose } => (file_id.clone(), purpose.clone()),
        _ => return None,
    };
    let before = message_tokens(message);
    let doc_parts = message
        .content
        .iter()
        .filter(|p| matches!(p, ContentPart::Document { .. }))
        .count();
    let other_tokens = crate::budget::tokens_without_documents(message);
    // 只有一条文档引用时，整条消息的估算基本都来自该文档；多条时按回填值/占位值归因。
    let old_part_tokens = if doc_parts <= 1 {
        before.saturating_sub(other_tokens)
    } else {
        document_part_tokens(message, &file_id).min(before.saturating_sub(other_tokens))
    };
    let reference = match purpose.as_ref() {
        Some(purpose) => {
            format!("[document_ref file_id={file_id} purpose={purpose} content=downgraded]")
        }
        None => format!("[document_ref file_id={file_id} content=downgraded]"),
    };
    let reference_tokens = estimate_tokens_from_chars(&reference.chars().count());
    message.content[part_index] = ContentPart::Text { text: reference };

    if let Some(map) = message
        .metadata
        .get_mut(DOCUMENT_TOKENS_KEY)
        .and_then(serde_json::Value::as_object_mut)
    {
        map.insert(file_id.clone(), serde_json::Value::from(reference_tokens));
    }
    if let Some(value) = message.metadata.get_mut(ESTIMATED_TOKENS_KEY) {
        if let Some(current) = value.as_u64() {
            let next = if doc_parts <= 1 {
                // 唯一文档被降级：整条消息的精确值回落为「其他内容 + 引用」
                u64::try_from(other_tokens.saturating_add(reference_tokens)).unwrap_or(u64::MAX)
            } else {
                current
                    .saturating_sub(u64::try_from(old_part_tokens).unwrap_or(u64::MAX))
                    .saturating_add(u64::try_from(reference_tokens).unwrap_or(0))
            };
            *value = serde_json::Value::from(next);
        }
    }

    let after = message_tokens(message);
    let freed = before.saturating_sub(after);
    Some((
        freed,
        DroppedItem {
            reason: "document_downgrade".into(),
            tokens: freed,
            summary: Some(format!("file_id={file_id} 降级为元数据引用")),
        },
    ))
}

/// 分段集合（供预算报告与测试使用）。
pub fn segments_of(messages: &[Message], created_at_ms: i64) -> Vec<ContextSegment> {
    segments_from_messages(messages, created_at_ms)
}

/// 工具定义 token（对外暴露，便于 runtime 做预算核对）。
pub fn tools_token_cost(tools: &[ToolSpec]) -> usize {
    tool_tokens(tools)
}
