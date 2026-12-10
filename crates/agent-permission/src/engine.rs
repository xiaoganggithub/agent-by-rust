//! 权限引擎（PERM-01/02/03/04/06/14）。
//!
//! [`DefaultPermissionEngine`] 实现 `agent_core::traits::permission::PermissionEngine`：
//!
//! - **决策链**：风险评估 → 显式规则（deny > ask > allow）→ D9 默认策略 → 硬约束兜底 → 会话授权；
//! - **硬约束（运行时兜底，绕过配置校验也生效）**：不可逆操作永不 `Auto`；生效风险 ≥ `High` 强制 `Ask`；
//! - **无静默放行**：每次判定都发 `PermissionDecided` 事件并落审计；询问前发 `PermissionAsked`；
//! - **脱敏**：预览、事件负载、审计记录统一过注入的 [`Redactor`]；
//! - **审批**：由 [`DefaultPermissionEngine::authorize`] 驱动 [`ApprovalChannel`]，
//!   超时按拒绝处理；不可逆/高风险不提供「本会话始终允许」。

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use agent_core::cancel::CancelToken;
use agent_core::error::{AgentError, Result};
use agent_core::event::{AgentEvent, EventContext, EventKind, EventSink, NoopSink, Redactor};
use agent_core::ids::{Clock, EventId, SystemClock};
use agent_core::traits::permission::{
    ApprovalChannel, ApprovalOutcome, ApprovalRequest, DecisionSource, PermissionDecision,
    PermissionEngine, PermissionOutcome, PermissionRequest,
};
use agent_core::traits::tool::{RiskLevel, ToolSpec};
use serde_json::{Value, json};

use crate::audit::{AuditKind, AuditLogger, AuditRecord, AuditSink, NoopAudit};
use crate::policy::{Policy, default_policy_decision};
use crate::preview::{ArgumentPreview, DEFAULT_PREVIEW_MAX_BYTES, redact_text, render_preview};
use crate::risk::{RiskAssessment, impact_description};
use crate::session::{GrantKey, SessionGrantStore};

/// 兜底规则 ID：不可逆操作永不 Auto。
pub const GUARD_IRREVERSIBLE: &str = "guard.irreversible_never_auto";
/// 兜底规则 ID：高风险强制 Ask。
pub const GUARD_HIGH_RISK: &str = "guard.high_risk_ask";

/// 授权结果（策略判定 + 用户审批）。
#[derive(Debug, Clone, PartialEq)]
pub struct Authorization {
    /// 最终判定（`Auto` 表示已获授权）。
    pub outcome: PermissionOutcome,
    /// 用户审批结果（未询问则为 `None`）。
    pub approval: Option<ApprovalOutcome>,
    /// 风险评估。
    pub risk: RiskAssessment,
    /// 审批单 ID（未询问则为 `None`）。
    pub approval_id: Option<String>,
}

impl Authorization {
    pub fn is_allowed(&self) -> bool {
        self.outcome.decision == PermissionDecision::Auto
    }

    /// 用户是否要求中止整个任务。
    pub fn should_abort(&self) -> bool {
        matches!(self.approval, Some(ApprovalOutcome::DeniedAndAbort))
    }

    /// 用户反馈（拒绝但允许 Agent 换方案）。
    pub fn feedback(&self) -> Option<&str> {
        match &self.approval {
            Some(ApprovalOutcome::DeniedWithFeedback(f)) => Some(f.as_str()),
            _ => None,
        }
    }
}

/// 引擎构造器。
pub struct PermissionEngineBuilder {
    policy: Policy,
    redactor: Arc<dyn Redactor>,
    events: Option<Arc<dyn EventSink>>,
    audit: Option<Arc<dyn AuditSink>>,
    clock: Option<Arc<dyn Clock>>,
    grants: Option<Arc<SessionGrantStore>>,
    approval_timeout: Option<Duration>,
    preview_max_bytes: usize,
}

impl PermissionEngineBuilder {
    pub fn new(policy: Policy, redactor: Arc<dyn Redactor>) -> Self {
        Self {
            policy,
            redactor,
            events: None,
            audit: None,
            clock: None,
            grants: None,
            approval_timeout: None,
            preview_max_bytes: DEFAULT_PREVIEW_MAX_BYTES,
        }
    }

    pub fn events(mut self, events: Arc<dyn EventSink>) -> Self {
        self.events = Some(events);
        self
    }

    pub fn audit(mut self, audit: Arc<dyn AuditSink>) -> Self {
        self.audit = Some(audit);
        self
    }

    pub fn clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = Some(clock);
        self
    }

    pub fn grants(mut self, grants: Arc<SessionGrantStore>) -> Self {
        self.grants = Some(grants);
        self
    }

    /// 询问用户的超时（超时按拒绝处理）。`None` 表示由审批通道自行控制。
    pub fn approval_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.approval_timeout = timeout;
        self
    }

    pub fn preview_max_bytes(mut self, max_bytes: usize) -> Self {
        self.preview_max_bytes = max_bytes.max(64);
        self
    }

    /// 构造引擎，并**校验策略**（PERM-14：违规策略拒绝加载）。
    pub fn build(self) -> Result<DefaultPermissionEngine> {
        if let Err(violations) = self.policy.validate() {
            return Err(crate::policy::PolicyRejection { violations }.into_agent_error());
        }
        Ok(self.build_unchecked())
    }

    /// 跳过策略校验构造引擎。运行时硬约束仍然生效（不可逆永不 Auto）。
    pub fn build_unchecked(self) -> DefaultPermissionEngine {
        let redactor = self.redactor;
        let clock = self.clock.unwrap_or_else(|| Arc::new(SystemClock));
        let audit = AuditLogger::new(
            self.audit.unwrap_or_else(|| Arc::new(NoopAudit)),
            redactor.clone(),
            clock.clone(),
        );
        DefaultPermissionEngine {
            policy: RwLock::new(Arc::new(self.policy)),
            revision: AtomicU64::new(1),
            redactor,
            events: self.events.unwrap_or_else(|| Arc::new(NoopSink)),
            audit,
            clock,
            grants: self.grants.unwrap_or_default(),
            approval_timeout: self.approval_timeout,
            preview_max_bytes: self.preview_max_bytes,
        }
    }
}

impl fmt::Debug for PermissionEngineBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PermissionEngineBuilder")
            .field("rules", &self.policy.rules.len())
            .field("risk_floors", &self.policy.risk_floors.len())
            .field("approval_timeout", &self.approval_timeout)
            .field("preview_max_bytes", &self.preview_max_bytes)
            .finish_non_exhaustive()
    }
}

/// 默认权限引擎。
pub struct DefaultPermissionEngine {
    policy: RwLock<Arc<Policy>>,
    revision: AtomicU64,
    redactor: Arc<dyn Redactor>,
    events: Arc<dyn EventSink>,
    audit: AuditLogger,
    clock: Arc<dyn Clock>,
    grants: Arc<SessionGrantStore>,
    approval_timeout: Option<Duration>,
    preview_max_bytes: usize,
}

impl fmt::Debug for DefaultPermissionEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DefaultPermissionEngine")
            .field("policy_revision", &self.policy_revision())
            .field("rules", &self.policy().rules.len())
            .field("approval_timeout", &self.approval_timeout)
            .field("preview_max_bytes", &self.preview_max_bytes)
            .finish_non_exhaustive()
    }
}

impl DefaultPermissionEngine {
    pub fn builder(policy: Policy, redactor: Arc<dyn Redactor>) -> PermissionEngineBuilder {
        PermissionEngineBuilder::new(policy, redactor)
    }

    /// 当前策略快照。
    pub fn policy(&self) -> Arc<Policy> {
        self.policy
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// 策略版本（每次变更 +1）。
    pub fn policy_revision(&self) -> u64 {
        self.revision.load(Ordering::SeqCst)
    }

    /// 替换策略（**设计者操作**，Agent 无此入口）。校验失败则拒绝，并留审计。
    pub fn replace_policy(&self, policy: Policy) -> Result<u64> {
        policy.validate().map_err(|violations| {
            crate::policy::PolicyRejection { violations }.into_agent_error()
        })?;

        let revision = self.revision.fetch_add(1, Ordering::SeqCst) + 1;
        *self.policy.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(policy);

        let mut record = AuditRecord::new(AuditKind::PolicyChanged);
        record.reason = Some(format!(
            "策略已更新为版本 {revision}（{} 条规则）",
            self.policy().rules.len()
        ));
        record.policy_revision = Some(revision);
        self.audit.record(record)?;
        Ok(revision)
    }

    /// 会话授权存储（可撤销）。
    pub fn grants(&self) -> Arc<SessionGrantStore> {
        self.grants.clone()
    }

    /// 撤销单条会话授权（留审计）。
    pub fn revoke_grant(&self, key: &GrantKey) -> Result<bool> {
        let revoked = self.grants.revoke(key);
        let mut record = AuditRecord::new(AuditKind::GrantRevoked);
        record.tool = Some(key.tool.clone());
        record.session_id = Some(key.session.clone());
        record.reason = Some(format!("撤销会话授权（命中={revoked}）"));
        self.audit.record(record)?;
        Ok(revoked)
    }

    /// 撤销某会话全部授权（留审计）。
    pub fn revoke_session_grants(&self, session: &str) -> Result<usize> {
        let count = self.grants.revoke_session(session);
        let mut record = AuditRecord::new(AuditKind::GrantRevoked);
        record.session_id = Some(session.to_string());
        record.reason = Some(format!("撤销会话全部授权（{count} 条）"));
        self.audit.record(record)?;
        Ok(count)
    }

    /// 风险评估（工具自报风险 + 策略上调）。
    pub fn assess_risk(&self, tool: &ToolSpec, arguments: &Value) -> RiskAssessment {
        self.policy().assess_risk(tool, arguments)
    }

    /// 生成脱敏参数预览。
    pub fn preview(&self, arguments: &Value) -> ArgumentPreview {
        render_preview(arguments, self.redactor.as_ref(), self.preview_max_bytes)
    }

    /// 纯判定（不落事件/审计），便于测试与上层预判。
    pub fn evaluate(&self, request: &PermissionRequest) -> PermissionOutcome {
        let policy = self.policy();
        let risk = policy.assess_risk(&request.tool, &request.arguments);
        self.evaluate_with(&policy, request, &risk)
    }

    fn evaluate_with(
        &self,
        policy: &Policy,
        request: &PermissionRequest,
        risk: &RiskAssessment,
    ) -> PermissionOutcome {
        let outcome = match policy.best_rule(&request.tool, &request.arguments, risk.effective) {
            Some(rule) => rule.to_outcome(),
            None => default_policy_decision(&request.tool),
        };
        let outcome = clamp_hard_constraints(outcome, &request.tool, risk);

        if outcome.decision == PermissionDecision::Ask && risk.allows_session_grant() {
            let key = GrantKey::new(session_of(request), &request.tool);
            if self.grants.contains(&key) {
                return PermissionOutcome {
                    decision: PermissionDecision::Auto,
                    source: DecisionSource::SessionGrant,
                    reason: format!("会话 `{}` 内已授权 `{}`", key.session, key.tool),
                    rule_id: None,
                };
            }
        }
        outcome
    }

    /// 构造审批请求（展示参数原文 + 影响说明）。
    pub fn build_approval_request(
        &self,
        request: &PermissionRequest,
        risk: &RiskAssessment,
        policy_reason: &str,
        agent_reason: Option<&str>,
    ) -> ApprovalRequest {
        ApprovalRequest {
            approval_id: EventId::new().to_string(),
            tool_name: request.tool.name.clone(),
            side_effect: request.tool.side_effect,
            risk: risk.effective,
            arguments_preview: redact_text(self.redactor.as_ref(), &request.arguments_preview),
            reason: agent_reason
                .map(|r| redact_text(self.redactor.as_ref(), r))
                .unwrap_or_else(|| policy_reason.to_string()),
            impact: Some(impact_description(&request.tool)),
            allow_session_grant: risk.allows_session_grant(),
        }
    }

    /// 判定 + 询问 + 记录（推荐入口）。
    pub async fn authorize(
        &self,
        request: &PermissionRequest,
        channel: &dyn ApprovalChannel,
        cancel: CancelToken,
    ) -> Result<Authorization> {
        self.authorize_with_reason(request, channel, None, cancel)
            .await
    }

    /// 同 [`Self::authorize`]，可附带 Agent 给出的理由（展示给用户，不影响判定）。
    pub async fn authorize_with_reason(
        &self,
        request: &PermissionRequest,
        channel: &dyn ApprovalChannel,
        agent_reason: Option<&str>,
        cancel: CancelToken,
    ) -> Result<Authorization> {
        if cancel.is_cancelled() {
            return Err(AgentError::cancelled("permission authorize cancelled"));
        }

        let policy = self.policy();
        let risk = policy.assess_risk(&request.tool, &request.arguments);
        let outcome = self.evaluate_with(&policy, request, &risk);

        if outcome.decision != PermissionDecision::Ask {
            self.publish_decided(request, &risk, &outcome, None, AuditKind::PermissionDecided)?;
            return Ok(Authorization {
                outcome,
                approval: None,
                risk,
                approval_id: None,
            });
        }

        let approval_request =
            self.build_approval_request(request, &risk, &outcome.reason, agent_reason);
        self.publish_asked(request, &risk, &approval_request)?;

        let approval = match self.ask(channel, approval_request.clone(), cancel).await {
            Ok(approval) => approval,
            Err(err) => {
                let mut record = self.base_record(request, &risk);
                record.kind = AuditKind::ApprovalRecorded;
                record.approval_id = Some(approval_request.approval_id.clone());
                record.reason = Some(format!("审批通道失败，按拒绝处理：{err}"));
                self.audit.record(record)?;
                return Err(err);
            }
        };

        self.apply_approval(
            request,
            &risk,
            &approval,
            Some(&approval_request.approval_id),
        );
        let decided = approval_to_outcome(&approval);
        self.publish_decided(
            request,
            &risk,
            &decided,
            Some(&approval_request.approval_id),
            AuditKind::PermissionDecided,
        )?;

        Ok(Authorization {
            outcome: decided,
            approval: Some(approval),
            risk,
            approval_id: Some(approval_request.approval_id),
        })
    }

    async fn ask(
        &self,
        channel: &dyn ApprovalChannel,
        request: ApprovalRequest,
        cancel: CancelToken,
    ) -> Result<ApprovalOutcome> {
        let fut = channel.ask(request, cancel.clone());
        tokio::select! {
            biased;
            () = cancel.cancelled() => Err(AgentError::cancelled("approval cancelled")),
            result = async {
                match self.approval_timeout {
                    Some(timeout) => match tokio::time::timeout(timeout, fut).await {
                        Ok(v) => v,
                        Err(_) => {
                            tracing::warn!(timeout_ms = timeout.as_millis() as u64, "审批超时，按拒绝处理");
                            Ok(ApprovalOutcome::Timeout)
                        }
                    },
                    None => fut.await,
                }
            } => result,
        }
    }

    fn apply_approval(
        &self,
        request: &PermissionRequest,
        risk: &RiskAssessment,
        approval: &ApprovalOutcome,
        approval_id: Option<&str>,
    ) -> bool {
        if !matches!(approval, ApprovalOutcome::ApprovedForSession) {
            return false;
        }
        if !risk.allows_session_grant() {
            tracing::warn!(
                tool = %request.tool.name,
                "不可逆/高风险操作不接受会话授权"
            );
            return false;
        }
        let key = GrantKey::new(session_of(request), &request.tool);
        self.grants.grant(
            key,
            self.clock.now_ms(),
            approval_id.map(|id| id.to_string()),
        )
    }

    fn base_record(&self, request: &PermissionRequest, risk: &RiskAssessment) -> AuditRecord {
        let mut record = AuditRecord::new(AuditKind::PermissionDecided);
        record.tool = Some(request.tool.name.clone());
        record.side_effect = Some(request.tool.side_effect);
        record.declared_risk = Some(risk.declared);
        record.effective_risk = Some(risk.effective);
        record.arguments_preview = Some(request.arguments_preview.clone());
        record.session_id = request.session_id.clone();
        record.task_id = request.task_id.clone();
        record.trace_id = request.ids.trace_id.map(|id| id.to_string());
        record.tool_call_id = request.ids.tool_call_id.clone();
        record.policy_revision = Some(self.policy_revision());
        record
    }

    fn publish_asked(
        &self,
        request: &PermissionRequest,
        risk: &RiskAssessment,
        approval: &ApprovalRequest,
    ) -> Result<()> {
        let mut payload = json!({
            "approval_id": approval.approval_id,
            "tool": approval.tool_name,
            "side_effect": approval.side_effect,
            "risk": approval.risk,
            "declared_risk": risk.declared,
            "arguments_preview": approval.arguments_preview,
            "reason": approval.reason,
            "impact": approval.impact,
            "allow_session_grant": approval.allow_session_grant,
            "session_id": request.session_id,
            "task_id": request.task_id,
        });
        self.redactor.redact_value(&mut payload);
        self.emit(EventKind::PermissionAsked, &request.ids, payload);

        let mut record = self.base_record(request, risk);
        record.kind = AuditKind::PermissionAsked;
        record.approval_id = Some(approval.approval_id.clone());
        record.reason = Some(approval.reason.clone());
        self.audit.record(record)?;
        Ok(())
    }

    fn publish_decided(
        &self,
        request: &PermissionRequest,
        risk: &RiskAssessment,
        outcome: &PermissionOutcome,
        approval_id: Option<&str>,
        kind: AuditKind,
    ) -> Result<()> {
        let mut payload = json!({
            "tool": request.tool.name,
            "side_effect": request.tool.side_effect,
            "risk": risk.effective,
            "decision": outcome.decision,
            "source": outcome.source,
            "reason": outcome.reason,
            "rule_id": outcome.rule_id,
            "approval_id": approval_id,
            "session_id": request.session_id,
            "task_id": request.task_id,
        });
        self.redactor.redact_value(&mut payload);
        self.emit(EventKind::PermissionDecided, &request.ids, payload);

        let mut record = self.base_record(request, risk);
        record.kind = kind;
        record.decision = Some(outcome.decision);
        record.source = Some(outcome.source);
        record.rule_id = outcome.rule_id.clone();
        record.reason = Some(outcome.reason.clone());
        record.approval_id = approval_id.map(|id| id.to_string());
        self.audit.record(record)?;
        Ok(())
    }

    fn emit(&self, kind: EventKind, ctx: &EventContext, payload: Value) {
        let event = AgentEvent::new(kind, ctx.clone(), payload, self.clock.now_ms());
        self.events.emit(event);
    }
}

#[async_trait::async_trait]
impl PermissionEngine for DefaultPermissionEngine {
    async fn decide(
        &self,
        request: &PermissionRequest,
        cancel: CancelToken,
    ) -> Result<PermissionOutcome> {
        if cancel.is_cancelled() {
            return Err(AgentError::cancelled("permission decision cancelled"));
        }
        let policy = self.policy();
        let risk = policy.assess_risk(&request.tool, &request.arguments);
        let outcome = self.evaluate_with(&policy, request, &risk);
        self.publish_decided(request, &risk, &outcome, None, AuditKind::PermissionDecided)?;
        Ok(outcome)
    }

    async fn record_approval(
        &self,
        request: &PermissionRequest,
        outcome: &ApprovalOutcome,
    ) -> Result<()> {
        let risk = self.assess_risk(&request.tool, &request.arguments);
        self.apply_approval(request, &risk, outcome, None);
        let decided = approval_to_outcome(outcome);
        self.publish_decided(request, &risk, &decided, None, AuditKind::ApprovalRecorded)?;
        Ok(())
    }
}

/// 硬约束兜底：不可逆永不 Auto；生效风险 ≥ High 强制 Ask。
fn clamp_hard_constraints(
    outcome: PermissionOutcome,
    tool: &ToolSpec,
    risk: &RiskAssessment,
) -> PermissionOutcome {
    if outcome.decision != PermissionDecision::Auto {
        return outcome;
    }

    let (guard, why) = if tool.is_irreversible() {
        (
            GUARD_IRREVERSIBLE,
            format!(
                "`{}` 是不可逆操作（{:?}），策略放行被忽略，必须由用户确认",
                tool.name, tool.side_effect
            ),
        )
    } else if risk.effective >= RiskLevel::High {
        (
            GUARD_HIGH_RISK,
            format!(
                "`{}` 生效风险为 {:?}（策略上调），高风险强制询问",
                tool.name, risk.effective
            ),
        )
    } else {
        return outcome;
    };

    PermissionOutcome {
        decision: PermissionDecision::Ask,
        source: outcome.source,
        reason: format!("{why}（原判定：{}）", outcome.reason),
        rule_id: Some(guard.to_string()),
    }
}

/// 用户审批结果 → 权限判定。
fn approval_to_outcome(approval: &ApprovalOutcome) -> PermissionOutcome {
    match approval {
        ApprovalOutcome::Approved => {
            PermissionOutcome::allow(DecisionSource::UserApproved, "用户本次确认允许")
        }
        ApprovalOutcome::ApprovedForSession => {
            PermissionOutcome::allow(DecisionSource::UserApproved, "用户允许本会话内始终执行")
        }
        ApprovalOutcome::Denied => PermissionOutcome::deny(DecisionSource::UserDenied, "用户拒绝"),
        ApprovalOutcome::DeniedAndAbort => {
            PermissionOutcome::deny(DecisionSource::UserDenied, "用户拒绝并要求中止任务")
        }
        ApprovalOutcome::DeniedWithFeedback(feedback) => PermissionOutcome::deny(
            DecisionSource::UserDenied,
            format!("用户拒绝并给出反馈：{feedback}"),
        ),
        ApprovalOutcome::Timeout => {
            PermissionOutcome::deny(DecisionSource::Timeout, "审批超时，按拒绝处理")
        }
    }
}

fn session_of(request: &PermissionRequest) -> String {
    request
        .session_id
        .clone()
        .unwrap_or_else(|| "default".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::traits::tool::{external_send_spec, read_only_spec, write_spec};

    fn request(tool: ToolSpec) -> PermissionRequest {
        PermissionRequest {
            tool,
            arguments: Value::Null,
            arguments_preview: "{}".into(),
            ids: EventContext::default(),
            task_id: None,
            session_id: Some("s1".into()),
        }
    }

    #[test]
    fn clamp_turns_auto_into_ask_for_irreversible() {
        let tool = external_send_spec("send", "");
        let risk = RiskAssessment {
            declared: RiskLevel::Critical,
            effective: RiskLevel::Critical,
            escalated_by: vec![],
            irreversible: true,
        };
        let allow = PermissionOutcome::allow(DecisionSource::Rule, "rule allow");
        let clamped = clamp_hard_constraints(allow, &tool, &risk);
        assert_eq!(clamped.decision, PermissionDecision::Ask);
        assert_eq!(clamped.rule_id.as_deref(), Some(GUARD_IRREVERSIBLE));
    }

    #[test]
    fn clamp_turns_auto_into_ask_for_high_risk() {
        let tool = read_only_spec("fs_read", "");
        let risk = RiskAssessment {
            declared: RiskLevel::Low,
            effective: RiskLevel::High,
            escalated_by: vec!["floor".into()],
            irreversible: false,
        };
        let allow = PermissionOutcome::allow(DecisionSource::DefaultPolicy, "read only");
        let clamped = clamp_hard_constraints(allow, &tool, &risk);
        assert_eq!(clamped.decision, PermissionDecision::Ask);
        assert_eq!(clamped.rule_id.as_deref(), Some(GUARD_HIGH_RISK));
    }

    #[test]
    fn clamp_keeps_deny_and_ask() {
        let tool = write_spec("fs_write", "");
        let risk = RiskAssessment {
            declared: RiskLevel::Medium,
            effective: RiskLevel::Medium,
            escalated_by: vec![],
            irreversible: false,
        };
        let deny = PermissionOutcome::deny(DecisionSource::Rule, "no");
        assert_eq!(
            clamp_hard_constraints(deny, &tool, &risk).decision,
            PermissionDecision::Deny
        );
        let ask = PermissionOutcome::ask("ask");
        assert_eq!(
            clamp_hard_constraints(ask, &tool, &risk).decision,
            PermissionDecision::Ask
        );
    }

    #[test]
    fn approval_mapping() {
        assert_eq!(
            approval_to_outcome(&ApprovalOutcome::Approved).source,
            DecisionSource::UserApproved
        );
        assert_eq!(
            approval_to_outcome(&ApprovalOutcome::Timeout).decision,
            PermissionDecision::Deny
        );
        assert_eq!(
            approval_to_outcome(&ApprovalOutcome::DeniedWithFeedback("换个方案".into())).decision,
            PermissionDecision::Deny
        );
    }

    #[test]
    fn evaluate_uses_default_policy_for_empty_policy() {
        #[derive(Debug, Default)]
        struct Noop;
        impl Redactor for Noop {
            fn redact_value(&self, _v: &mut Value) {}
            fn redact_str(&self, s: &str) -> String {
                s.to_string()
            }
        }
        let engine = DefaultPermissionEngine::builder(Policy::empty(), Arc::new(Noop))
            .build()
            .expect("build");
        assert_eq!(
            engine
                .evaluate(&request(read_only_spec("fs_read", "")))
                .decision,
            PermissionDecision::Auto
        );
        assert_eq!(
            engine
                .evaluate(&request(write_spec("fs_write", "")))
                .decision,
            PermissionDecision::Ask
        );
        assert_eq!(
            engine
                .evaluate(&request(external_send_spec("send", "")))
                .decision,
            PermissionDecision::Ask
        );
    }
}
