//! # agent-eval
//!
//! 评估与效率指标：分层指标体系（EVAL-01）、事件埋点聚合（EVAL-02）、
//! 评测集与断言（EVAL-03/04）、离线运行器（EVAL-05）。
//!
//! 契约来源：`agent_core::event`（唯一数据源）与 `agent_core::pricing`（成本）。
//!
//! 边界：**不改运行时行为**，只消费事件。
//!
//! ## 待实现
//! - [ ] EVAL-01 指标定义（效果 / 效率 / 成本 / 可靠性 / 安全）
//! - [ ] EVAL-02 事件聚合器（`EventSubscriber` 实现）+ turn 级汇总
//! - [ ] EVAL-03 评测集格式与加载
//! - [ ] EVAL-04 断言与评分（含 LLM-as-judge 接口预留）
//! - [ ] EVAL-05 离线运行器 + 对比报告

pub use agent_core;
