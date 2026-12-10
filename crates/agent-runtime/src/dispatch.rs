//! 工具分发：权限判定 → 审批 → 执行 → observation（LOOP-02、PERM 编排）。
//!
//! 运行时**不直接执行工具**，一律经由注入的 `ToolRegistry` / `PermissionEngine` /
//! `ApprovalChannel`。所有分支都会产出一条与 `tool_call_id` 严格配对的工具消息，
//! 保证 provider 侧配对校验不报错。

use std::sync::Arc;

use agent_core::cancel::CancelToken;
use agent_core::error::{AgentError, Result};
use agent_core::event::{EventContext, EventKind};
use agent_core::ids::Clock;
use agent_core::message::{Message, ToolCall};
use agent_core::traits::permission::{
    ApprovalChannel, ApprovalOutcome, ApprovalRequest, DecisionSource, PermissionDecision,
    PermissionEngine, PermissionRequest,
};
use agent_core::traits::tool::{ToolContext, ToolRegistry, ToolSpec};

use crate::config::{LoopConfig, ToolPolicy};
use crate::events::{
    ApprovalResolvedPayload, EVT_APPROVAL_RESOLVED, EventPublisher, PermissionAskedPayload,
    PermissionDecidedPayload, ToolCallFinishedPayload, ToolCallStartedPayload, custom_kind,
};

/// 工具调用的放行方式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate {
    /// 策略直接放行（只读工具）。
    Auto,
    /// 用户批准。
    Approved,
    /// 策略或用户拒绝（回灌模型继续）。
    Denied,
    /// 用户拒绝并要求中止整个任务。
    Aborted,
    /// 需要人工介入（没有审批通道）。
    NeedsHuman,
}

/// 分发请求。
#[derive(Debug, Clone)]
pub struct DispatchRequest {
    pub call: ToolCall,
    pub ids: EventContext,
    pub session_id: Option<String>,
    /// Agent 给出的理由（审批单展示）。
    pub reason: String,
    /// 步骤级取消令牌。
    pub cancel: CancelToken,
    pub deadline_ms: Option<i64>,
    pub parallel: bool,
}

/// 分发结果。
#[derive(Debug, Clone)]
pub struct DispatchOutcome {
    pub call_id: String,
    pub tool_name: String,
    /// 回灌模型的工具消息（与 `call_id` 配对）。
    pub message: Message,
    pub gate: Gate,
    pub executed: bool,
    pub is_error: bool,
    pub truncated: bool,
    pub surcharge_micro_cny: u64,
    pub duration_ms: i64,
    pub approval_timeout: bool,
    /// 是否走过审批通道（用于生成 `StepKind::Approval` 步骤）。
    pub asked: bool,
    pub spec: Option<ToolSpec>,
}

impl DispatchOutcome {
    /// 是否应中止循环（用户拒绝并中止 / 需要人工）。
    pub fn stops_loop(&self) -> bool {
        matches!(self.gate, Gate::Aborted | Gate::NeedsHuman)
    }
}

/// 工具分发器。
#[derive(Clone)]
pub struct ToolDispatcher {
    registry: Arc<dyn ToolRegistry>,
    permission: Arc<dyn PermissionEngine>,
    approval: Option<Arc<dyn ApprovalChannel>>,
    events: EventPublisher,
    clock: Arc<dyn Clock>,
    policy: ToolPolicy,
    config: LoopConfig,
}

impl std::fmt::Debug for ToolDispatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolDispatcher")
            .field("has_approval_channel", &self.approval.is_some())
            .finish_non_exhaustive()
    }
}

impl ToolDispatcher {
    pub fn new(
        registry: Arc<dyn ToolRegistry>,
        permission: Arc<dyn PermissionEngine>,
        approval: Option<Arc<dyn ApprovalChannel>>,
        events: EventPublisher,
        clock: Arc<dyn Clock>,
        policy: ToolPolicy,
        config: LoopConfig,
    ) -> Self {
        Self {
            registry,
            permission,
            approval,
            events,
            clock,
            policy,
            config,
        }
    }

    pub fn has_approval_channel(&self) -> bool {
        self.approval.is_some()
    }

    /// 参数摘要（脱敏由事件出口的 `Redactor` 负责；这里只做截断）。
    pub fn preview(&self, args: &serde_json::Value) -> String {
        let raw = args.to_string();
        truncate(&raw, self.config.approval_preview_max_chars)
    }

    /// 执行一次工具调用的完整编排。
    ///
    /// 只有取消与权限引擎自身故障会返回 `Err`；其余失败都转成可回灌的 observation。
    pub async fn dispatch(&self, req: DispatchRequest) -> Result<DispatchOutcome> {
        let started_ms = self.clock.now_ms();
        let call_id = req.call.id.clone();
        let tool_name = req.call.name.clone();
        let mut ids = req.ids.clone();
        ids.tool_call_id = Some(call_id.clone());
        let mut asked = false;

        let tool = self.registry.get(&tool_name);
        let spec = tool.as_ref().map(|t| t.spec().clone());

        self.events.emit(
            EventKind::ToolCallStarted,
            &ids,
            ToolCallStartedPayload {
                tool: tool_name.clone(),
                call_id: call_id.clone(),
                side_effect: spec
                    .as_ref()
                    .map(|s| format!("{:?}", s.side_effect))
                    .unwrap_or_else(|| "unknown".into()),
                risk: spec
                    .as_ref()
                    .map(|s| format!("{:?}", s.risk))
                    .unwrap_or_else(|| "unknown".into()),
                arguments_preview: truncate(
                    &req.call.arguments,
                    self.config.approval_preview_max_chars,
                ),
                parallel: req.parallel,
            },
        );

        let Some(tool) = tool else {
            let available = self
                .registry
                .specs()
                .iter()
                .map(|s| s.name.clone())
                .collect::<Vec<_>>()
                .join(", ");
            return Ok(self.finish(
                &ids,
                &call_id,
                &tool_name,
                None,
                Gate::Auto,
                false,
                format!("tool `{tool_name}` 不存在。可用工具：{available}"),
                true,
                false,
                0,
                false,
                false,
                started_ms,
            ));
        };
        let spec = spec.unwrap_or_else(|| tool.spec().clone());

        // 1. 解析参数（模型常产出非法 JSON，必须兜底并回灌）
        let args = match req.call.parse_arguments() {
            Ok(v) => v,
            Err(e) => {
                return Ok(self.finish(
                    &ids,
                    &call_id,
                    &tool_name,
                    Some(spec),
                    Gate::Auto,
                    false,
                    format!("工具参数非法：{}", e.model_message()),
                    true,
                    false,
                    0,
                    false,
                    false,
                    started_ms,
                ));
            }
        };

        // 2. schema 顶层校验
        if let Err(e) = spec.validate_arguments(&args) {
            return Ok(self.finish(
                &ids,
                &call_id,
                &tool_name,
                Some(spec),
                Gate::Auto,
                false,
                format!("工具参数校验失败：{}", e.model_message()),
                true,
                false,
                0,
                false,
                false,
                started_ms,
            ));
        }

        // 3. 权限判定
        let preview = self.preview(&args);
        let perm_req = PermissionRequest {
            tool: spec.clone(),
            arguments: args.clone(),
            arguments_preview: preview.clone(),
            ids: ids.clone(),
            task_id: ids.task_id.map(|t| t.to_string()),
            session_id: req.session_id.clone(),
        };
        let decision = self
            .permission
            .decide(&perm_req, req.cancel.child())
            .await?;
        self.emit_decision(&ids, &call_id, &tool_name, &decision);

        let mut gate = match decision.decision {
            PermissionDecision::Auto => Gate::Auto,
            PermissionDecision::Deny => Gate::Denied,
            PermissionDecision::Ask => Gate::Denied, // 下面按审批结果覆盖
        };
        let mut denial_reason = decision.reason.clone();
        let mut approval_timeout = false;

        if decision.decision == PermissionDecision::Ask {
            asked = true;
            let approval_id = format!(
                "apr-{}-{}",
                ids.step_id
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| "nostep".into()),
                call_id
            );
            self.events.emit(
                EventKind::PermissionAsked,
                &ids,
                PermissionAskedPayload {
                    tool: tool_name.clone(),
                    call_id: call_id.clone(),
                    approval_id: approval_id.clone(),
                    side_effect: format!("{:?}", spec.side_effect),
                    risk: format!("{:?}", spec.risk),
                    arguments_preview: preview.clone(),
                    reason: decision.reason.clone(),
                    allow_session_grant: self.policy.allow_session_grant && !spec.is_irreversible(),
                },
            );

            let Some(channel) = &self.approval else {
                // 没有审批通道：不能擅自放行，交还给人（LOOP-08）。
                gate = Gate::NeedsHuman;
                denial_reason = "需要用户审批，但运行时未配置审批通道".to_string();
                self.events.emit(
                    custom_kind(EVT_APPROVAL_RESOLVED),
                    &ids,
                    ApprovalResolvedPayload {
                        tool: tool_name.clone(),
                        call_id: call_id.clone(),
                        approval_id,
                        outcome: "no_channel".into(),
                        feedback: None,
                    },
                );
                return Ok(self.finish(
                    &ids,
                    &call_id,
                    &tool_name,
                    Some(spec),
                    gate,
                    false,
                    format!("需要用户审批：{denial_reason}"),
                    false,
                    false,
                    0,
                    false,
                    true,
                    started_ms,
                ));
            };

            let ask = ApprovalRequest {
                approval_id: approval_id.clone(),
                tool_name: tool_name.clone(),
                side_effect: spec.side_effect,
                risk: spec.risk,
                arguments_preview: preview.clone(),
                reason: if req.reason.is_empty() {
                    decision.reason.clone()
                } else {
                    req.reason.clone()
                },
                impact: spec.is_irreversible().then(|| {
                    format!(
                        "`{}` 是不可逆操作（{:?}），执行后无法撤销",
                        spec.name, spec.side_effect
                    )
                }),
                allow_session_grant: self.policy.allow_session_grant && !spec.is_irreversible(),
            };
            let outcome = channel.ask(ask, req.cancel.child()).await?;
            self.permission.record_approval(&perm_req, &outcome).await?;

            let feedback = match &outcome {
                ApprovalOutcome::DeniedWithFeedback(fb) => Some(fb.clone()),
                _ => None,
            };
            self.events.emit(
                custom_kind(EVT_APPROVAL_RESOLVED),
                &ids,
                ApprovalResolvedPayload {
                    tool: tool_name.clone(),
                    call_id: call_id.clone(),
                    approval_id,
                    outcome: format!("{outcome:?}"),
                    feedback: feedback.clone(),
                },
            );
            let (source, approved) = match &outcome {
                ApprovalOutcome::Approved | ApprovalOutcome::ApprovedForSession => {
                    (DecisionSource::UserApproved, true)
                }
                ApprovalOutcome::Timeout => {
                    approval_timeout = true;
                    (DecisionSource::Timeout, false)
                }
                _ => (DecisionSource::UserDenied, false),
            };
            self.events.emit(
                EventKind::PermissionDecided,
                &ids,
                PermissionDecidedPayload {
                    tool: tool_name.clone(),
                    call_id: call_id.clone(),
                    decision: if approved { "auto" } else { "deny" }.to_string(),
                    source: format!("{source:?}"),
                    reason: match &feedback {
                        Some(fb) => format!("{}；用户反馈：{fb}", decision.reason),
                        None => decision.reason.clone(),
                    },
                    rule_id: decision.rule_id.clone(),
                },
            );

            if approved {
                gate = Gate::Approved;
            } else {
                gate = match outcome {
                    ApprovalOutcome::DeniedAndAbort => Gate::Aborted,
                    _ => Gate::Denied,
                };
                denial_reason = match (&outcome, &feedback) {
                    (ApprovalOutcome::DeniedAndAbort, _) => {
                        "用户拒绝该操作并要求中止任务".to_string()
                    }
                    (ApprovalOutcome::Timeout, _) => "审批超时，按拒绝处理".to_string(),
                    (_, Some(fb)) => format!("用户拒绝：{fb}"),
                    _ => "用户拒绝该操作".to_string(),
                };
            }
        }

        // 4. 拒绝路径：回灌模型（或按要求中止）
        if matches!(gate, Gate::Denied | Gate::Aborted) {
            let content = format!(
                "权限拒绝：{denial_reason}。请改用其他方式完成，或向用户说明无法执行的原因。"
            );
            return Ok(self.finish(
                &ids,
                &call_id,
                &tool_name,
                Some(spec),
                gate,
                false,
                content,
                false,
                false,
                0,
                approval_timeout,
                asked,
                started_ms,
            ));
        }

        // 5. 执行
        let tool_cancel = req.cancel.child();
        let ctx = ToolContext {
            cancel: tool_cancel,
            events: self.events.sink().clone(),
            ids: ids.clone(),
            workspace_root: self.policy.workspace_root.clone(),
            allowed_paths: self.policy.allowed_paths.clone(),
            allow_network: self.policy.allow_network,
            deadline_ms: req.deadline_ms,
        };
        let timeout = self.config.tool_timeout.unwrap_or(spec.default_timeout);
        let scope = format!("tool.{tool_name}");
        let result = req
            .cancel
            .run_with_deadline(tool.call(args, ctx), timeout, &scope)
            .await;

        let (content, is_error, truncated, surcharge) = match result {
            Ok(Ok(output)) => {
                let surcharge = output
                    .metadata
                    .get("surcharge_micro_cny")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let truncated = output.truncated
                    || output.content.chars().count() > self.config.max_tool_result_chars;
                let content = truncate(&output.content, self.config.max_tool_result_chars);
                (content, output.is_error, truncated, surcharge)
            }
            Ok(Err(e)) => {
                if e.is_cancelled() {
                    return Err(e);
                }
                (
                    format!("工具执行失败：{}", e.model_message()),
                    true,
                    false,
                    0,
                )
            }
            Err(e) => {
                if e.is_cancelled() {
                    return Err(e);
                }
                (
                    format!("工具执行失败：{}", e.model_message()),
                    true,
                    false,
                    0,
                )
            }
        };

        Ok(self.finish(
            &ids,
            &call_id,
            &tool_name,
            Some(spec),
            gate,
            true,
            content,
            is_error,
            truncated,
            surcharge,
            approval_timeout,
            asked,
            started_ms,
        ))
    }

    fn emit_decision(
        &self,
        ids: &EventContext,
        call_id: &str,
        tool_name: &str,
        decision: &agent_core::traits::permission::PermissionOutcome,
    ) {
        self.events.emit(
            EventKind::PermissionDecided,
            ids,
            PermissionDecidedPayload {
                tool: tool_name.to_string(),
                call_id: call_id.to_string(),
                decision: format!("{:?}", decision.decision),
                source: format!("{:?}", decision.source),
                reason: decision.reason.clone(),
                rule_id: decision.rule_id.clone(),
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        &self,
        ids: &EventContext,
        call_id: &str,
        tool_name: &str,
        spec: Option<ToolSpec>,
        gate: Gate,
        executed: bool,
        content: String,
        is_error: bool,
        truncated: bool,
        surcharge_micro_cny: u64,
        approval_timeout: bool,
        asked: bool,
        started_ms: i64,
    ) -> DispatchOutcome {
        let duration_ms = self.clock.now_ms().saturating_sub(started_ms);
        let message = Message::tool_result(call_id, content);
        let content_chars = message.text_content().chars().count();
        self.events.emit(
            EventKind::ToolCallFinished,
            ids,
            ToolCallFinishedPayload {
                tool: tool_name.to_string(),
                call_id: call_id.to_string(),
                executed,
                is_error,
                truncated,
                content_chars,
                duration_ms,
                surcharge_micro_cny,
                artifacts: 0,
            },
        );
        DispatchOutcome {
            call_id: call_id.to_string(),
            tool_name: tool_name.to_string(),
            message,
            gate,
            executed,
            is_error,
            truncated,
            surcharge_micro_cny,
            duration_ms,
            approval_timeout,
            asked,
            spec,
        }
    }
}

/// 按字符数截断并留下痕迹（不静默丢内容）。
pub fn truncate(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max_chars {
            out.push_str(&format!("…(truncated, total {} chars)", s.chars().count()));
            break;
        }
        out.push(ch);
    }
    out
}

/// 审批超时/无通道等需要人工介入的场景，供循环判断。
pub fn needs_human(outcome: &DispatchOutcome) -> bool {
    outcome.gate == Gate::NeedsHuman
}

/// 取消错误构造（统一出口，便于循环识别）。
pub fn cancelled_err(scope: &str) -> AgentError {
    AgentError::cancelled(format!("{scope} 已取消"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncate_keeps_marker() {
        assert_eq!(truncate("abc", 10), "abc");
        let t = truncate("abcdef", 3);
        assert!(t.starts_with("abc"));
        assert!(t.contains("truncated"));
        assert_eq!(truncate("abc", 0), "");
    }
}
