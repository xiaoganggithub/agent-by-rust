//! # agent-context
//!
//! 上下文管理：分块模型（CTX-01）、预算（CTX-02）、缓存友好组装（CTX-03）、
//! 压缩（CTX-04/05）、关键信息保护（CTX-06）、事件与指标（CTX-07）。
//!
//! 契约来源：`agent_core::traits::context`。
//!
//! **三条硬约束**：
//! 1. 稳定前缀在前、只追加不回改（否则前缀缓存全失效，未命中价约为命中 50 倍）。
//! 2. 带 `tool_calls` 的助手消息必须保留 `reasoning_content`（否则 provider 400）。
//! 3. 文档引用必须前置预算（超长返回 400 且不静默截断）。
//!
//! ## 待实现
//! - [ ] CTX-01 消息分块模型（稳定前缀 / 可回收历史 / 本轮输入）
//! - [ ] CTX-02 预算计算（含文档/图片 token）
//! - [ ] CTX-03 缓存友好组装 + `prefix_fingerprint`（sha256）
//! - [ ] CTX-04 规则压缩（保配对：tool_call ↔ tool_result ↔ reasoning_content）
//! - [ ] CTX-05 LLM 摘要压缩（仅预算触发时；不得回写历史）
//! - [ ] CTX-06 关键信息保护（system / 活跃任务 / 最近工具结果）
//! - [ ] CTX-07 `ContextAssembled` / `ContextCompacted` 事件

pub use agent_core;
