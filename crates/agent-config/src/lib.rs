//! # agent-config
//!
//! 配置管理：分层配置与合并（CFG-01）、校验 fail-fast（CFG-02）、密钥与脱敏（CFG-03）、
//! 运行期动态配置（CFG-04）、配置快照（CFG-05）。
//!
//! 契约来源：`agent_core`（[`agent_core::Redactor`]、错误模型、能力矩阵、价目表）。
//!
//! **provider 事实必须集中在此**（模型名与别名、base_url、价目与生效日期、并发上限、
//! 能力矩阵），禁止散落硬编码。
//!
//! ## 待实现
//! - [ ] CFG-01 四层合并（内置默认 < 配置文件 < 环境变量 < 运行时覆盖）
//! - [ ] CFG-01 provider 事实表（DeepSeek 模型/别名/价目/并发/能力）
//! - [ ] CFG-02 校验器（区间、互斥、跨字段），错误信息含字段路径与实际值
//! - [ ] CFG-03 密钥来源（env / keyring / 外部命令）+ `Redactor` 实现
//! - [ ] CFG-04 运行期热更新（`ArcSwap`）+ 变更审计事件
//! - [ ] CFG-05 turn 级配置快照 hash

pub use agent_core;
