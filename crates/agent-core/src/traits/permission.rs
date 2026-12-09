//! 权限契约（PERM-01~04、PERM-14）。
//!
//! 三级决策：Auto / Ask / Deny。
//!
//! **红线**：
//! - 审批策略由设计者定义（配置/代码），**不由 Agent 自决**（PERM-14）。
//! - 不可逆操作（外发、破坏性）**永不 Auto**（D9、D22）。
//! - 权限引擎不实现工具、不绕过策略放行。

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cancel::CancelToken;
use crate::error::Result;
use crate::event::EventContext;
use crate::traits::tool::{RiskLevel, SideEffect, ToolSpec};

/// 三级权限决策。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionDecision {
    /// 自动放行。
    Auto,
    /// 必须询问用户。
    Ask,
    /// 直接拒绝。
    Deny,
}

/// 决策来源（审计用）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionSource {
    /// 默认策略（按副作用/风险推导）。
    DefaultPolicy,
    /// 显式规则匹配。
    Rule,
    /// 会话内用户已授权。
    SessionGrant,
    /// 用户本次确认。
    UserApproved,
    /// 用户拒绝。
    UserDenied,
    /// 策略拒绝。
    PolicyDenied,
    /// 超时未响应。
    Timeout,
}

/// 权限判定请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PermissionRequest {
    pub tool: ToolSpec,
    /// 已解析的工具参数。
    pub arguments: Value,
    /// 供用户审阅的参数摘要（脱敏后）。
    pub arguments_preview: String,
    /// 当前任务/会话上下文。
    pub ids: EventContext,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
}

/// 用户审批请求。必须展示原文（外发类操作尤其，D22）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApprovalRequest {
    /// 审批单 ID（用于审计与去重）。
    pub approval_id: String,
    pub tool_name: String,
    pub side_effect: SideEffect,
    pub risk: RiskLevel,
    /// 完整参数原文（脱敏后）。外发类必须展示。
    pub arguments_preview: String,
    /// 为什么要做这件事（Agent 的理由）。
    pub reason: String,
    /// 影响说明（不可逆操作必填）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub impact: Option<String>,
    /// 是否允许「本会话内始终允许」。
    pub allow_session_grant: bool,
}

/// 用户审批结果。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalOutcome {
    /// 本次允许。
    Approved,
    /// 本会话内始终允许（仅非不可逆操作可提供）。
    ApprovedForSession,
    /// 拒绝。
    Denied,
    /// 拒绝并中止整个任务。
    DeniedAndAbort,
    /// 用户给出反馈（拒绝但允许 Agent 换方案）。
    DeniedWithFeedback(String),
    /// 超时未响应（按拒绝处理）。
    Timeout,
}

impl ApprovalOutcome {
    pub fn is_approved(&self) -> bool {
        matches!(self, Self::Approved | Self::ApprovedForSession)
    }
}

/// 权限判定结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PermissionOutcome {
    pub decision: PermissionDecision,
    pub source: DecisionSource,
    /// 判定理由（审计 + 回灌模型）。
    pub reason: String,
    /// 命中的规则 ID（便于排查）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule_id: Option<String>,
}

impl PermissionOutcome {
    pub fn allow(source: DecisionSource, reason: impl Into<String>) -> Self {
        Self {
            decision: PermissionDecision::Auto,
            source,
            reason: reason.into(),
            rule_id: None,
        }
    }

    pub fn ask(reason: impl Into<String>) -> Self {
        Self {
            decision: PermissionDecision::Ask,
            source: DecisionSource::DefaultPolicy,
            reason: reason.into(),
            rule_id: None,
        }
    }

    pub fn deny(source: DecisionSource, reason: impl Into<String>) -> Self {
        Self {
            decision: PermissionDecision::Deny,
            source,
            reason: reason.into(),
            rule_id: None,
        }
    }

    pub fn with_rule(mut self, rule_id: impl Into<String>) -> Self {
        self.rule_id = Some(rule_id.into());
        self
    }
}

/// 权限引擎：给定工具与上下文，判定 Auto/Ask/Deny。
///
/// 实现必须：
/// - 不可逆操作永不返回 `Auto`；
/// - 每次判定发 `PermissionDecided` 事件；
/// - 策略来自配置（PERM-14），不得由模型输出决定。
#[async_trait::async_trait]
pub trait PermissionEngine: Send + Sync {
    async fn decide(
        &self,
        request: &PermissionRequest,
        cancel: CancelToken,
    ) -> Result<PermissionOutcome>;

    /// 记录用户审批结果（用于会话授权与审计）。
    async fn record_approval(
        &self,
        request: &PermissionRequest,
        outcome: &ApprovalOutcome,
    ) -> Result<()>;
}

/// 审批交互通道（CLI 提示、HTTP 回调、IM 卡片）。由渠道层实现（XC-08）。
#[async_trait::async_trait]
pub trait ApprovalChannel: Send + Sync {
    /// 向用户请求审批。必须展示 `arguments_preview` 原文。
    async fn ask(&self, request: ApprovalRequest, cancel: CancelToken) -> Result<ApprovalOutcome>;
}

/// D9 默认策略：只读 Auto，写操作 Ask，不可逆永不 Auto。
///
/// 这是**兜底策略**，可被显式规则覆盖（但不可逆操作不可被覆盖为 Auto）。
pub fn default_decision(tool: &ToolSpec) -> PermissionOutcome {
    if tool.is_irreversible() {
        return PermissionOutcome::ask(format!(
            "`{}` 是不可逆操作（{:?}），必须由用户确认",
            tool.name, tool.side_effect
        ))
        .with_rule("default.irreversible_always_ask");
    }
    if tool.is_read_only() {
        return PermissionOutcome::allow(
            DecisionSource::DefaultPolicy,
            format!("`{}` 为只读操作，默认放行", tool.name),
        )
        .with_rule("default.read_only_auto");
    }
    PermissionOutcome::ask(format!(
        "`{}` 会产生副作用（{:?}，风险 {:?}），需要确认",
        tool.name, tool.side_effect, tool.risk
    ))
    .with_rule("default.side_effect_ask")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::tool::{execute_spec, external_send_spec, read_only_spec, write_spec};

    #[test]
    fn d9_default_policy() {
        let ro = default_decision(&read_only_spec("read_file", ""));
        assert_eq!(ro.decision, PermissionDecision::Auto);

        let w = default_decision(&write_spec("write_file", ""));
        assert_eq!(w.decision, PermissionDecision::Ask);

        let x = default_decision(&execute_spec("run_cmd", ""));
        assert_eq!(x.decision, PermissionDecision::Ask);

        let s = default_decision(&external_send_spec("send_message", ""));
        assert_eq!(s.decision, PermissionDecision::Ask);
    }

    #[test]
    fn irreversible_never_auto_even_for_low_risk_declaration() {
        let mut spec = external_send_spec("send_message", "");
        spec.risk = RiskLevel::Low; // 即使工具自报低风险
        let out = default_decision(&spec);
        assert_ne!(out.decision, PermissionDecision::Auto);
    }

    #[test]
    fn approval_outcome_semantics() {
        assert!(ApprovalOutcome::Approved.is_approved());
        assert!(ApprovalOutcome::ApprovedForSession.is_approved());
        assert!(!ApprovalOutcome::Denied.is_approved());
        assert!(!ApprovalOutcome::Timeout.is_approved());
    }
}
