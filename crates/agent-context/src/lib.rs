//! # agent-context
//!
//! 上下文管理：分块模型（CTX-01）、预算（CTX-02）、缓存友好组装（CTX-03）、
//! 规则压缩（CTX-04）、关键信息保护（CTX-06）、事件与指标（CTX-07）、
//! LLM 摘要压缩的接口边界（CTX-05）。
//!
//! 契约来源：`agent_core::traits::context`。
//!
//! **三条硬约束**：
//! 1. 稳定前缀在前、只追加不回改（否则前缀缓存全失效，未命中价约为命中 50 倍）。
//! 2. 带 `tool_calls` 的助手消息必须保留 `reasoning_content`（否则 provider 400）。
//! 3. 文档引用必须前置预算（超长返回 400 且不静默截断）。
//!
//! ## 模块
//! - [`segment`]：CTX-01 分块模型与上下文构成报告
//! - [`budget`]：CTX-02 token 计量（含文档/图片）与预算报告
//! - [`fingerprint`]：CTX-03 稳定前缀指纹（sha256）
//! - [`pairing`]：`tool_calls ↔ tool_result ↔ reasoning_content` 配对不变量
//! - [`compactor`]：CTX-04 规则压缩 + CTX-06 关键信息保护
//! - [`summarizer`]：CTX-05 摘要压缩接口边界（不依赖 agent-llm）
//! - [`events`]：CTX-07 事件负载与发布
//! - [`assembler`]：CTX-03 缓存友好组装

pub mod assembler;
pub mod budget;
pub mod compactor;
pub mod events;
pub mod fingerprint;
pub mod pairing;
pub mod segment;
pub mod summarizer;

pub use agent_core;

pub use assembler::{
    AssemblerConfig, DefaultContextAssembler, MAX_DOCUMENTS_PER_REQUEST, composition_report,
    segments_of, tools_token_cost,
};
pub use budget::{
    BudgetReport, count_document_refs, count_image_refs, derive_message_budget,
    document_part_tokens, document_ref_tokens, message_tokens, messages_tokens, snippet_tokens,
    tool_tokens,
};
pub use compactor::{CompactionOutcome, CompactionPolicy, RuleCompactor, truncate_tool_result};
pub use events::{ContextAssembledPayload, ContextCompactedPayload, now_ms};
pub use fingerprint::{hash_hex, prefix_fingerprint};
pub use pairing::{
    MessageUnit, count_orphan_tool_results, group_units, reasoning_intact, validate_pairing,
};
pub use segment::{
    CompositionReport, ContextSegment, SegmentKind, Trust, kind_of, segments_from_messages,
};
pub use summarizer::{ContextSummarizer, SummaryCompactor};
