//! # agent-memory
//!
//! 记忆管理（M2 起）：记忆模型（MEM-01）、写入策略（MEM-02）、存储（MEM-03/04）、
//! 检索（MEM-05）、作用域隔离（MEM-06）。
//!
//! 契约来源：`agent_core`。本 crate 在 M0/M1 阶段仅保留骨架。
//!
//! ## 待实现（M2）
//! - [ ] MEM-01 记忆模型（语义 / 情节 / 程序）
//! - [ ] MEM-02 写入策略（保守优先：宁漏勿错，可撤销）
//! - [ ] MEM-03/04 会话级短期记忆 + 全局长期记忆存储
//! - [ ] MEM-05 混合检索 + provenance
//! - [ ] MEM-06 作用域隔离（session / user / global）

pub use agent_core;
