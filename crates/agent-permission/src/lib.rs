//! # agent-permission
//!
//! 权限管理：三级决策 Auto/Ask/Deny（PERM-01）、策略引擎（PERM-02）、风险分级（PERM-03）、
//! 询问交互（PERM-04）、审计（PERM-06）、审批策略配置（PERM-14）。
//!
//! 契约来源：`agent_core::traits::permission`。
//!
//! **红线**：
//! - 策略由设计者定义（配置/代码），**不由 Agent 自决**（PERM-14）。
//! - 不可逆操作（外发、破坏性）**永不 Auto**。
//! - 不实现工具、不绕过策略放行。
//!
//! ## 待实现
//! - [ ] PERM-01/02 策略引擎（默认策略 + 显式规则 + 优先级）
//! - [ ] PERM-03 风险分级与参数预览（脱敏）
//! - [ ] PERM-04 审批通道实现（CLI 交互；其他渠道由 XC-08 适配）
//! - [ ] PERM-06 append-only 审计日志（`PermissionAsked` / `PermissionDecided` 事件）
//! - [ ] PERM-14 策略配置加载与校验（拒绝「允许模型自决」的配置）

pub use agent_core;
