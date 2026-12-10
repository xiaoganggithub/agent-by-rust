//! CTX-01：上下文分块模型。
//!
//! 把上下文变成「可计量、可排序、可裁剪」的对象集合：
//! 稳定前缀（System/Skill）→ 可回收历史（History/ToolResult）→ 本轮输入（Memory/Knowledge/Document/User）。
//!
//! 每个分段可追溯来源（`source_ref`）、带 `hash`（用于检测前缀变化）与 `trust`
//! （支撑 PERM-08 注入防御）；文档段记录 `file_id` 与引用次数。

use std::collections::BTreeMap;

use agent_core::message::{ContentPart, Message, Role};
use serde::{Deserialize, Serialize};

use crate::budget::message_tokens;
use crate::fingerprint::hash_hex;

/// 分段类别。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SegmentKind {
    /// 系统提示词（稳定前缀）。
    System,
    /// 已激活 Skill 指令（稳定前缀）。
    Skill,
    /// 任务目标 / pinned 约束。
    Task,
    /// 记忆片段。
    Memory,
    /// 知识片段。
    Knowledge,
    /// 历史消息。
    History,
    /// 工具结果。
    ToolResult,
    /// 文档/图片引用。
    Document,
    /// 本轮用户输入。
    User,
}

impl SegmentKind {
    /// 是否属于稳定前缀（禁止回收）。
    pub fn is_stable_prefix(self) -> bool {
        matches!(self, Self::System | Self::Skill)
    }

    /// `metadata` 中使用的稳定字符串。
    pub fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Skill => "skill",
            Self::Task => "task",
            Self::Memory => "memory",
            Self::Knowledge => "knowledge",
            Self::History => "history",
            Self::ToolResult => "tool_result",
            Self::Document => "document",
            Self::User => "user",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s {
            "system" => Self::System,
            "skill" => Self::Skill,
            "task" => Self::Task,
            "memory" => Self::Memory,
            "knowledge" => Self::Knowledge,
            "history" => Self::History,
            "tool_result" => Self::ToolResult,
            "document" => Self::Document,
            "user" => Self::User,
            _ => Self::History,
        }
    }
}

/// 可信度标记（PERM-08 注入防御）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Trust {
    /// 框架/用户产生。
    Trusted,
    /// 外部检索/工具回灌内容，必须隔离。
    Untrusted,
}

impl Trust {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Trusted => "trusted",
            Self::Untrusted => "untrusted",
        }
    }
}

/// `Message::metadata` 键约定。
pub const SEGMENT_KIND_KEY: &str = "segment";
/// 是否 pinned（pinned 段永不参与压缩）。
pub const PINNED_KEY: &str = "pinned";
/// 可信度标记。
pub const TRUST_KEY: &str = "trust";
/// 来源引用。
pub const SOURCE_REF_KEY: &str = "source_ref";

/// 一个上下文分段。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextSegment {
    pub id: String,
    pub kind: SegmentKind,
    /// 优先级（数值越小越优先保留）。
    pub priority: u8,
    /// 是否受保护（永不回收）。
    pub pinned: bool,
    pub token_count: usize,
    /// 来源引用（记忆 ID / 文档 file_id / 消息序号等）。
    pub source_ref: String,
    pub created_at_ms: i64,
    /// 内容 hash（用于检测前缀变化）。
    pub hash: String,
    pub trust: Trust,
    /// 对应最终消息序列中的下标。
    pub message_index: Option<usize>,
    /// 该段引用的文档 file_id（按引用次数重复）。
    pub document_refs: Vec<String>,
}

impl ContextSegment {
    /// 从一条消息派生分段。
    pub fn from_message(index: usize, message: &Message, created_at_ms: i64) -> Self {
        let kind = kind_of(message);
        let pinned = message
            .metadata
            .get(PINNED_KEY)
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(kind.is_stable_prefix());
        let trust = match message
            .metadata
            .get(TRUST_KEY)
            .and_then(serde_json::Value::as_str)
        {
            Some("untrusted") => Trust::Untrusted,
            _ => Trust::Trusted,
        };
        let source_ref = message
            .metadata
            .get(SOURCE_REF_KEY)
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| format!("message[{index}]"));
        let document_refs = message
            .content
            .iter()
            .filter_map(|p| match p {
                ContentPart::Document { file_id, .. } => Some(file_id.clone()),
                _ => None,
            })
            .collect();
        Self {
            id: format!("seg-{index}"),
            kind,
            priority: priority_of(kind, pinned),
            pinned,
            token_count: message_tokens(message),
            source_ref,
            created_at_ms,
            hash: hash_message(message),
            trust,
            message_index: Some(index),
            document_refs,
        }
    }
}

fn priority_of(kind: SegmentKind, pinned: bool) -> u8 {
    if pinned {
        return 0;
    }
    match kind {
        SegmentKind::System | SegmentKind::Skill => 0,
        SegmentKind::Task => 1,
        SegmentKind::User => 2,
        SegmentKind::Document => 3,
        SegmentKind::Memory | SegmentKind::Knowledge => 4,
        SegmentKind::ToolResult => 5,
        SegmentKind::History => 6,
    }
}

/// 推断消息的分段类别：优先 `metadata["segment"]`，否则按角色兜底。
pub fn kind_of(message: &Message) -> SegmentKind {
    if let Some(kind) = message
        .metadata
        .get(SEGMENT_KIND_KEY)
        .and_then(serde_json::Value::as_str)
    {
        return SegmentKind::from_str_lossy(kind);
    }
    if message
        .content
        .iter()
        .any(|p| matches!(p, ContentPart::Document { .. } | ContentPart::Image { .. }))
    {
        return SegmentKind::Document;
    }
    match message.role {
        Role::System => SegmentKind::System,
        Role::User => SegmentKind::User,
        Role::Assistant => SegmentKind::History,
        Role::Tool => SegmentKind::ToolResult,
    }
}

/// 消息内容 hash（sha256 hex）。
pub fn hash_message(message: &Message) -> String {
    let json = serde_json::to_string(message).unwrap_or_default();
    hash_hex(&[json.as_bytes()])
}

/// 从消息序列导出分段集合。
pub fn segments_from_messages(messages: &[Message], created_at_ms: i64) -> Vec<ContextSegment> {
    messages
        .iter()
        .enumerate()
        .map(|(i, m)| ContextSegment::from_message(i, m, created_at_ms))
        .collect()
}

/// 上下文构成报告（CTX-01 验收：任意时刻可导出各 kind token 占比、来源、可信度）。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompositionReport {
    pub total_tokens: usize,
    pub by_kind: BTreeMap<SegmentKind, usize>,
    pub trusted_tokens: usize,
    pub untrusted_tokens: usize,
    /// file_id → 引用次数（同一 file_id 多次引用按多次计费）。
    pub document_ref_counts: BTreeMap<String, usize>,
    pub segments: Vec<ContextSegment>,
}

impl CompositionReport {
    pub fn from_segments(segments: Vec<ContextSegment>) -> Self {
        let mut by_kind: BTreeMap<SegmentKind, usize> = BTreeMap::new();
        let mut trusted_tokens = 0usize;
        let mut untrusted_tokens = 0usize;
        let mut document_ref_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut total_tokens = 0usize;
        for s in &segments {
            *by_kind.entry(s.kind).or_insert(0) += s.token_count;
            total_tokens = total_tokens.saturating_add(s.token_count);
            match s.trust {
                Trust::Trusted => trusted_tokens += s.token_count,
                Trust::Untrusted => untrusted_tokens += s.token_count,
            }
            for id in &s.document_refs {
                *document_ref_counts.entry(id.clone()).or_insert(0) += 1;
            }
        }
        Self {
            total_tokens,
            by_kind,
            trusted_tokens,
            untrusted_tokens,
            document_ref_counts,
            segments,
        }
    }

    /// 某 kind 的 token 占比（0.0–1.0）。
    pub fn kind_ratio(&self, kind: SegmentKind) -> f64 {
        if self.total_tokens == 0 {
            return 0.0;
        }
        self.by_kind.get(&kind).copied().unwrap_or(0) as f64 / self.total_tokens as f64
    }
}
