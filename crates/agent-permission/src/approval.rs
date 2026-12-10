//! 审批交互（PERM-04）。
//!
//! [`StdioApprovalChannel`] 在 CLI 上提示用户：
//! - 必须展示**参数原文**（脱敏后）与影响说明，而不是模型描述（防注入，PERM-08）；
//! - 选项：本次允许 / 本会话始终允许 / 拒绝 / 拒绝并中止 / 拒绝并给反馈；
//! - 不可逆或高风险操作**不提供**「本会话始终允许」（由 `ApprovalRequest::allow_session_grant` 控制）；
//! - 超时返回 [`ApprovalOutcome::Timeout`]（调用方按拒绝处理）；取消返回 `AgentError::Cancelled`；
//! - 输入流结束（EOF）按拒绝处理（安全默认）。

use std::fmt;
use std::time::Duration;

use agent_core::cancel::CancelToken;
use agent_core::error::{AgentError, Result};
use agent_core::traits::permission::{ApprovalChannel, ApprovalOutcome, ApprovalRequest};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::Mutex;

/// 默认最大无效输入重试次数，超过后按拒绝处理。
pub const DEFAULT_MAX_INVALID_ATTEMPTS: usize = 3;

/// 渲染审批提示（纯函数，便于测试与复用）。
pub fn render_approval_prompt(request: &ApprovalRequest) -> String {
    let mut out = String::new();
    out.push_str("┌─ 需要确认的操作 ─────────────────────────────\n");
    out.push_str(&format!(
        "│ 工具：{}（副作用 {:?}，风险 {:?}）\n",
        request.tool_name, request.side_effect, request.risk
    ));
    out.push_str(&format!("│ 理由：{}\n", request.reason));
    if let Some(impact) = &request.impact {
        out.push_str(&format!("│ 影响：{impact}\n"));
    }
    out.push_str("│ 参数原文（已脱敏）：\n");
    for line in request.arguments_preview.lines() {
        out.push_str(&format!("│   {line}\n"));
    }
    out.push_str("├─ 选项 ───────────────────────────────────────\n");
    out.push_str("│ [y] 本次允许\n");
    if request.allow_session_grant {
        out.push_str("│ [s] 本会话始终允许\n");
    }
    out.push_str("│ [n] 拒绝\n");
    out.push_str("│ [a] 拒绝并中止任务\n");
    out.push_str("│ [f] 拒绝并给出反馈\n");
    out.push_str("└──────────────────────────────────────────────\n");
    out.push_str("请输入选项 > ");
    out
}

/// 用户输入解析结果。
#[derive(Debug, Clone, PartialEq, Eq)]
enum Answer {
    Outcome(ApprovalOutcome),
    Feedback,
}

/// 解析一行用户输入。
fn parse_answer(line: &str, allow_session_grant: bool) -> Option<Answer> {
    let normalized = line.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "y" | "yes" | "1" | "允许" | "本次允许" => {
            Some(Answer::Outcome(ApprovalOutcome::Approved))
        }
        "s" | "session" | "本会话" | "本会话始终允许" => {
            allow_session_grant.then_some(Answer::Outcome(ApprovalOutcome::ApprovedForSession))
        }
        "n" | "no" | "2" | "拒绝" => Some(Answer::Outcome(ApprovalOutcome::Denied)),
        "a" | "abort" | "中止" | "拒绝并中止" => {
            Some(Answer::Outcome(ApprovalOutcome::DeniedAndAbort))
        }
        "f" | "feedback" | "反馈" => Some(Answer::Feedback),
        _ => None,
    }
}

/// CLI 审批通道（stdin/stdout 或注入的 IO）。
pub struct StdioApprovalChannel<R, W> {
    input: Mutex<BufReader<R>>,
    output: Mutex<W>,
    timeout: Option<Duration>,
    max_invalid_attempts: usize,
}

impl StdioApprovalChannel<tokio::io::Stdin, tokio::io::Stdout> {
    /// 使用进程标准输入/输出。
    pub fn stdio() -> Self {
        Self::with_io(tokio::io::stdin(), tokio::io::stdout())
    }
}

impl<R, W> StdioApprovalChannel<R, W>
where
    R: AsyncRead + Unpin + Send,
    W: AsyncWrite + Unpin + Send,
{
    pub fn with_io(reader: R, writer: W) -> Self {
        Self {
            input: Mutex::new(BufReader::new(reader)),
            output: Mutex::new(writer),
            timeout: None,
            max_invalid_attempts: DEFAULT_MAX_INVALID_ATTEMPTS,
        }
    }

    /// 等待用户响应的超时；超时返回 [`ApprovalOutcome::Timeout`]。
    pub fn with_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn with_max_invalid_attempts(mut self, attempts: usize) -> Self {
        self.max_invalid_attempts = attempts.max(1);
        self
    }

    async fn ask_inner(&self, request: &ApprovalRequest) -> Result<ApprovalOutcome> {
        self.write(&render_approval_prompt(request)).await?;

        for _ in 0..self.max_invalid_attempts {
            let Some(line) = self.read_line().await? else {
                tracing::warn!(
                    approval_id = %request.approval_id,
                    "审批输入流结束（EOF），按拒绝处理"
                );
                return Ok(ApprovalOutcome::Denied);
            };

            match parse_answer(&line, request.allow_session_grant) {
                Some(Answer::Outcome(outcome)) => return Ok(outcome),
                Some(Answer::Feedback) => {
                    self.write("请输入反馈内容（回车结束）> ").await?;
                    let feedback = self.read_line().await?.unwrap_or_default();
                    let feedback = feedback.trim().to_string();
                    if feedback.is_empty() {
                        return Ok(ApprovalOutcome::Denied);
                    }
                    return Ok(ApprovalOutcome::DeniedWithFeedback(feedback));
                }
                None => {
                    let hint = if request.allow_session_grant {
                        "无效输入，请输入 y / s / n / a / f\n"
                    } else {
                        "无效输入（该操作不可「本会话始终允许」），请输入 y / n / a / f\n"
                    };
                    self.write(hint).await?;
                }
            }
        }

        tracing::warn!(
            approval_id = %request.approval_id,
            attempts = self.max_invalid_attempts,
            "审批输入无效次数过多，按拒绝处理"
        );
        Ok(ApprovalOutcome::Denied)
    }

    async fn write(&self, text: &str) -> Result<()> {
        let mut out = self.output.lock().await;
        out.write_all(text.as_bytes())
            .await
            .map_err(|e| AgentError::internal(format!("审批通道写入失败：{e}")).with_source(e))?;
        out.flush()
            .await
            .map_err(|e| AgentError::internal(format!("审批通道刷新失败：{e}")).with_source(e))
    }

    /// 读取一行；EOF 返回 `Ok(None)`。
    async fn read_line(&self) -> Result<Option<String>> {
        let mut input = self.input.lock().await;
        let mut line = String::new();
        let read = input
            .read_line(&mut line)
            .await
            .map_err(|e| AgentError::internal(format!("审批通道读取失败：{e}")).with_source(e))?;
        if read == 0 {
            return Ok(None);
        }
        Ok(Some(line))
    }
}

impl<R, W> fmt::Debug for StdioApprovalChannel<R, W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StdioApprovalChannel")
            .field("timeout", &self.timeout)
            .field("max_invalid_attempts", &self.max_invalid_attempts)
            .finish_non_exhaustive()
    }
}

#[async_trait::async_trait]
impl<R, W> ApprovalChannel for StdioApprovalChannel<R, W>
where
    R: AsyncRead + Unpin + Send,
    W: AsyncWrite + Unpin + Send,
{
    async fn ask(&self, request: ApprovalRequest, cancel: CancelToken) -> Result<ApprovalOutcome> {
        let timeout = self.timeout;
        let fut = self.ask_inner(&request);
        tokio::select! {
            biased;
            () = cancel.cancelled() => Err(AgentError::cancelled("approval cancelled")),
            result = async {
                match timeout {
                    Some(t) => match tokio::time::timeout(t, fut).await {
                        Ok(v) => v,
                        Err(_) => {
                            tracing::warn!(
                                approval_id = %request.approval_id,
                                timeout_ms = t.as_millis() as u64,
                                "审批超时，按拒绝处理"
                            );
                            Ok(ApprovalOutcome::Timeout)
                        }
                    },
                    None => fut.await,
                }
            } => result,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::traits::tool::{RiskLevel, SideEffect};

    fn request(allow_session_grant: bool) -> ApprovalRequest {
        ApprovalRequest {
            approval_id: "ap-1".into(),
            tool_name: "send_message".into(),
            side_effect: SideEffect::ExternalSend,
            risk: RiskLevel::Critical,
            arguments_preview: "{\n  \"to\": \"a@b.com\",\n  \"body\": \"hi\"\n}".into(),
            reason: "用户要求通知对方".into(),
            impact: Some("发送后无法撤回".into()),
            allow_session_grant,
        }
    }

    #[test]
    fn prompt_shows_raw_arguments_and_impact() {
        let text = render_approval_prompt(&request(false));
        assert!(text.contains("send_message"));
        assert!(text.contains("\"to\": \"a@b.com\""));
        assert!(text.contains("发送后无法撤回"));
        assert!(!text.contains("[s] 本会话始终允许"));
    }

    #[test]
    fn prompt_offers_session_option_when_allowed() {
        let text = render_approval_prompt(&request(true));
        assert!(text.contains("[s] 本会话始终允许"));
    }

    #[test]
    fn answer_parsing() {
        assert_eq!(
            parse_answer("y", false),
            Some(Answer::Outcome(ApprovalOutcome::Approved))
        );
        assert_eq!(
            parse_answer(" S ", true),
            Some(Answer::Outcome(ApprovalOutcome::ApprovedForSession))
        );
        assert_eq!(parse_answer("s", false), None, "不可逆操作不接受会话授权");
        assert_eq!(
            parse_answer("a", false),
            Some(Answer::Outcome(ApprovalOutcome::DeniedAndAbort))
        );
        assert_eq!(parse_answer("f", false), Some(Answer::Feedback));
        assert_eq!(parse_answer("???", true), None);
    }
}
