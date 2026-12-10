//! 记忆契约（MEM-01/02/04/05/06）。
//!
//! 设计原则（对应 ADR-0002 D6/D7）：
//! 1. **保守写入**：默认不自动写入；隐式抽取必须高置信，写入前过敏感检测。
//! 2. **可撤销 + provenance**：错误记忆必须可追溯、可标记 Superseded，不硬删除历史。
//! 3. **作用域隔离**：session / user / global / project 四级，跨用户永不共享。
//! 4. **存储可替换**：M2 实现 SQLite+FTS5，向量检索留增量，因此 trait 不绑定任何存储。
//! 5. **检索结果稳定**：同一 turn 内结果必须可复现，避免破坏上下文缓存前缀。

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::ids::{MemoryId, SessionId, TurnId};

/// 记忆作用域（MEM-01 / MEM-06）。
/// 可见性从窄到宽：Session → User → Project → Global。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryScope {
    /// 仅当前会话可见，会话结束即失效。
    Session,
    /// 单用户跨会话可见；必须带 user_id 隔离。
    User,
    /// 单项目可见；必须带 project_id 隔离。
    Project,
    /// 全局可见；只应放无隐私的通用事实。
    Global,
}

/// 记忆类别（MEM-01）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    /// 语义记忆：事实、知识。
    Fact,
    /// 情节记忆：发生过什么（含时间、参与者）。
    Episode,
    /// 偏好：用户喜欢/讨厌什么。
    Preference,
    /// 程序记忆：技能/流程。只存引用，实体由 SKILL 模块承载。
    Procedure,
    /// 产物引用：文件、文档、结果的句柄。
    Artifact,
}

/// 记忆状态（MEM-02 冲突裁决）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryStatus {
    /// 当前有效。
    Active,
    /// 被新记忆取代；保留以供追溯。
    Superseded,
    /// 已归档（冷记忆）。
    Archived,
    /// 已撤销（逻辑删除，可审计）。
    Revoked,
}

/// 记忆写入来源（MEM-02 可审计）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MemorySource {
    /// 用户显式要求记住。
    Explicit { turn: Option<TurnId> },
    /// 模型/规则隐式抽取；必须带置信度。
    Inferred { turn: Option<TurnId>, confidence: f32 },
    /// 任务结论写入。
    TaskOutcome { task: String },
    /// 外部导入。
    Imported { from: String },
}

impl MemorySource {
    /// 是否为显式来源（冲突裁决时优先级最高）。
    pub fn is_explicit(&self) -> bool {
        matches!(self, Self::Explicit { .. })
    }

    pub fn confidence(&self) -> f32 {
        match self {
            Self::Inferred { confidence, .. } => *confidence,
            _ => 1.0,
        }
    }
}

/// 来源溯源信息（MEM-02）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
    /// 产生这条记忆的会话。
    pub session: Option<SessionId>,
    /// 产生这条记忆的 turn。
    pub turn: Option<TurnId>,
    /// 原始文本片段（脱敏后），可为空。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub excerpt: Option<String>,
}

/// 一条记忆记录（MEM-01）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub id: MemoryId,
    pub scope: MemoryScope,
    pub kind: MemoryKind,
    /// 隔离键：User 作用域为 user_id，Project 为 project_id，其余可为空。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    /// 记忆正文（敏感信息写入前必须脱敏）。
    pub content: String,
    pub source: MemorySource,
    pub provenance: Provenance,
    /// 置信度 0.0–1.0；显式写入为 1.0。
    pub confidence: f32,
    /// 重要性 0.0–1.0，用于检索加权。
    pub importance: f32,
    /// 标签（检索过滤）。
    #[serde(default)]
    pub tags: Vec<String>,
    /// 创建时间（Unix 毫秒）。
    pub created_at_ms: i64,
    /// 最近一次被检索命中。
    pub last_used_at_ms: i64,
    pub use_count: u64,
    /// 过期时间（Unix 毫秒）；None 表示永不过期。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at_ms: Option<i64>,
    pub status: MemoryStatus,
    /// 被哪条记忆取代（Superseded 时有效）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<MemoryId>,
}

impl MemoryRecord {
    /// 构造一条显式记忆；调用方负责注入 ID 与时钟。
    #[allow(clippy::too_many_arguments)]
    pub fn new_explicit(
        id: MemoryId,
        scope: MemoryScope,
        kind: MemoryKind,
        owner: Option<String>,
        content: impl Into<String>,
        provenance: Provenance,
        now_ms: i64,
    ) -> Self {
        Self {
            id,
            scope,
            kind,
            owner,
            content: content.into(),
            source: MemorySource::Explicit {
                turn: provenance.turn,
            },
            provenance,
            confidence: 1.0,
            importance: 0.5,
            tags: Vec::new(),
            created_at_ms: now_ms,
            last_used_at_ms: now_ms,
            use_count: 0,
            expires_at_ms: None,
            status: MemoryStatus::Active,
            superseded_by: None,
        }
    }

    /// 是否已过期。
    pub fn is_expired(&self, now_ms: i64) -> bool {
        self.expires_at_ms.is_some_and(|t| now_ms >= t)
    }

    /// 是否当前有效（Active 且未过期）。
    pub fn is_active(&self, now_ms: i64) -> bool {
        self.status == MemoryStatus::Active && !self.is_expired(now_ms)
    }
}

/// 写入决策（MEM-02）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryWriteDecision {
    /// 写入。
    Write,
    /// 跳过（低置信 / 重复 / 敏感）。
    Skip,
    /// 取代已有记忆（旧记录标记 Superseded）。
    Supersede,
}

/// 写入策略输入（MEM-02）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryWriteCandidate {
    pub scope: MemoryScope,
    pub kind: MemoryKind,
    pub owner: Option<String>,
    pub content: String,
    pub source: MemorySource,
    pub importance: f32,
    pub tags: Vec<String>,
}

/// 写入策略接口（MEM-02）。
///
/// 默认实现必须保守：仅显式来源无条件写入，隐式来源需超阈值。
pub trait MemoryWritePolicy: Send + Sync {
    fn decide(&self, candidate: &MemoryWriteCandidate) -> MemoryWriteDecision;
    /// 隐式抽取的置信度阈值；低于此值一律 Skip。
    fn inferred_confidence_threshold(&self) -> f32;
}

/// 检索过滤条件（MEM-05/06）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MemoryQuery {
    /// 检索文本；空表示按标签/时间过滤。
    pub text: String,
    pub scopes: Vec<MemoryScope>,
    /// 隔离键过滤：调用方必须传入当前 user/project，越权由 store 兜底。
    pub owners: Vec<String>,
    pub kinds: Vec<MemoryKind>,
    pub tags: Vec<String>,
    /// 最多返回条数。
    pub top_k: usize,
    /// 检索时的当前时间；None 表示 use clock。
    pub now_ms: Option<i64>,
}

/// 检索命中（MEM-05）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryHit {
    pub record: MemoryRecord,
    /// 相关性分数 0.0–1.0。
    pub score: f32,
    /// 命中来源：fts / tag / vector（预留）。
    pub matched_by: String,
}

/// 记忆存储契约（MEM-04/05/06）。
///
/// 所有方法都带隔离键 `owner`，实现必须拒绝越权读取。
pub trait MemoryStore: Send + Sync {
    /// 写入一条记忆，返回最终 ID（可能与 candidate 不同，如去重后复用）。
    fn write(&self, record: MemoryRecord) -> Result<MemoryId>;

    /// 按 ID 读取；越权返回 PermissionDenied。
    fn get(&self, id: &MemoryId, owner: Option<&str>) -> Result<Option<MemoryRecord>>;

    /// 检索；只返回 Active 且未过期且 scope/owner 允许的记忆。
    fn search(&self, query: &MemoryQuery) -> Result<Vec<MemoryHit>>;

    /// 撤销（逻辑删除，保留审计）。
    fn revoke(&self, id: &MemoryId, owner: Option<&str>, reason: &str) -> Result<()>;

    /// 标记被取代（旧记忆保留）。
    fn supersede(&self, old: &MemoryId, new: MemoryId, owner: Option<&str>) -> Result<()>;

    /// 记录一次命中（用于重要性/衰减）。
    fn mark_used(&self, id: &MemoryId, now_ms: i64) -> Result<()>;

    /// 存储条目数（含非 Active）。
    fn len(&self) -> Result<usize>;

    fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }
}

/// 保守写入策略（默认实现）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ConservativeWritePolicy {
    pub inferred_confidence_threshold: f32,
}

impl Default for ConservativeWritePolicy {
    fn default() -> Self {
        Self {
            inferred_confidence_threshold: 0.85,
        }
    }
}

impl MemoryWritePolicy for ConservativeWritePolicy {
    fn decide(&self, candidate: &MemoryWriteCandidate) -> MemoryWriteDecision {
        match &candidate.source {
            MemorySource::Explicit { .. } | MemorySource::TaskOutcome { .. } => {
                MemoryWriteDecision::Write
            }
            MemorySource::Inferred { confidence, .. } => {
                if *confidence >= self.inferred_confidence_threshold {
                    MemoryWriteDecision::Write
                } else {
                    MemoryWriteDecision::Skip
                }
            }
            MemorySource::Imported { .. } => MemoryWriteDecision::Write,
        }
    }

    fn inferred_confidence_threshold(&self) -> f32 {
        self.inferred_confidence_threshold
    }
}
