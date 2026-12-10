#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]
// `agent_core::AgentError` 体积较大（契约层定义，不可改），所有 `Result` 都会触发
// `clippy::result_large_err`；这是契约层既定形状，不在本 crate 修正范围内。
#![allow(clippy::result_large_err)]
//! # agent-permission
//!
//! 权限管理：三级决策 Auto/Ask/Deny（PERM-01）、策略引擎（PERM-02）、风险分级与参数预览（PERM-03）、
//! 审批交互（PERM-04）、会话授权（PERM-05）、append-only 审计（PERM-06）、
//! 审批策略配置校验（PERM-14）。
//!
//! 契约来源：`agent_core::traits::permission`。
//!
//! **红线**：
//! - 策略由设计者定义（配置/代码），**不由 Agent 自决**（PERM-14）：加载期拒绝
//!   「允许模型/Agent 决定权限」的字段与「放行不可逆操作」的规则；
//! - 不可逆操作（`ExternalSend` / `Destructive`）**永不 Auto**（D9）：配置校验期拒绝，
//!   运行时另有硬约束兜底（[`GUARD_IRREVERSIBLE`]）；
//! - 高风险（生效风险 ≥ `High`）强制 Ask（PERM-03，工具自报低风险不可信）；
//! - 权限模块不实现工具、不绕过策略放行；每次判定都有事件 + 审计（无静默放行）。
//!
//! ## 快速上手
//! ```no_run
//! use std::sync::Arc;
//! use agent_permission::{DefaultPermissionEngine, Policy};
//! # fn redactor() -> Arc<dyn agent_core::event::Redactor> { unimplemented!() }
//! # fn main() -> agent_core::Result<()> {
//! let policy = Policy::from_toml_str("version = 1\n")?;   // 违规策略在这里就会被拒绝
//! let engine = DefaultPermissionEngine::builder(policy, redactor()).build()?;
//! # let _ = engine; Ok(())
//! # }
//! ```

pub mod approval;
pub mod audit;
pub mod engine;
pub mod policy;
pub mod preview;
pub mod risk;
pub mod session;

pub use approval::{DEFAULT_MAX_INVALID_ATTEMPTS, StdioApprovalChannel, render_approval_prompt};
pub use audit::{
    AuditFilter, AuditKind, AuditLogger, AuditRecord, AuditSink, JsonlAuditLog, MemoryAuditLog,
    NoopAudit, read_records,
};
pub use engine::{
    Authorization, DefaultPermissionEngine, GUARD_HIGH_RISK, GUARD_IRREVERSIBLE,
    PermissionEngineBuilder,
};
pub use policy::{
    POLICY_SCHEMA_VERSION, Policy, PolicyRejection, PolicyViolation, RiskFloor, Rule, RuleEffect,
    RuleMatch, default_policy_decision, glob_match, parse_policy_toml,
};
pub use preview::{
    ArgumentPreview, DEFAULT_PREVIEW_MAX_BYTES, redact_text, redacted_arguments, render_preview,
};
pub use risk::{IRREVERSIBLE_MIN_RISK, RiskAssessment, impact_description};
pub use session::{GrantKey, SessionGrant, SessionGrantStore};

pub use agent_core;
