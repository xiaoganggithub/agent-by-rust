//! TOOL-03 执行器：参数校验 → 超时/取消 → 执行 → 结果治理 → 事件。
//!
//! 统一包装所有工具调用，职责：
//! 1. 查注册表（未注册 → 带 `hint` 的错误）；
//! 2. **执行前**做 JSON Schema 校验（TOOL-02）并填充默认值；
//! 3. 超时（默认取 `ToolSpec.default_timeout`，可被策略覆盖）+ 监听 `ctx.cancel`；
//! 4. 重试：**仅 `idempotent` 且错误 `retryable` 时**才重放（TOOL-04/07）；
//! 5. 结果治理（TOOL-05）+ `ToolCallStarted/Finished/Restarted` 事件。
//!
//! 不做权限判定（走 PERM）。

use std::sync::Arc;
use std::time::{Duration, Instant};

use agent_core::error::{AgentError, Result};
use agent_core::ids::{Clock, SystemClock};
use agent_core::traits::tool::{
    Tool, ToolContext, ToolInvocation, ToolOutput, ToolRegistry, ToolSpec,
};

use crate::events::{emit_finished, emit_restarted, emit_started};
use crate::governance::{OutputGovernance, error_output};
use crate::validate::validate_spec;

/// 单个工具的执行策略。
#[derive(Debug, Clone)]
pub struct ToolPolicy {
    /// 覆盖 `ToolSpec.default_timeout`（`None` = 用工具自报值）。
    pub timeout: Option<Duration>,
    /// 额外重试次数（仅对幂等工具生效）。0 = 不重试。
    pub max_retries: u32,
    /// 首次退避；后续按 2 的幂增长。
    pub retry_backoff: Duration,
    /// 退避上限。
    pub max_retry_backoff: Duration,
    /// 结果治理策略。
    pub governance: OutputGovernance,
}

impl Default for ToolPolicy {
    fn default() -> Self {
        Self {
            timeout: None,
            max_retries: 0,
            retry_backoff: Duration::from_millis(200),
            max_retry_backoff: Duration::from_secs(5),
            governance: OutputGovernance::default(),
        }
    }
}

/// 一次工具调用的执行报告（观测用）。
#[derive(Debug, Clone)]
pub struct ToolCallReport {
    pub call_id: String,
    pub tool: String,
    /// 实际尝试次数（含首次）。
    pub attempts: u32,
    pub elapsed_ms: u64,
    pub output: ToolOutput,
}

/// 工具执行器。
#[derive(Clone)]
pub struct ToolExecutor {
    registry: Arc<dyn ToolRegistry>,
    policy: Arc<ToolPolicy>,
    clock: Arc<dyn Clock>,
}

impl std::fmt::Debug for ToolExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolExecutor")
            .field("policy", &self.policy)
            .field("tools", &self.registry.specs().len())
            .finish_non_exhaustive()
    }
}

impl ToolExecutor {
    pub fn new(registry: Arc<dyn ToolRegistry>) -> Self {
        Self {
            registry,
            policy: Arc::new(ToolPolicy::default()),
            clock: Arc::new(SystemClock),
        }
    }

    pub fn with_policy(mut self, policy: ToolPolicy) -> Self {
        self.policy = Arc::new(policy);
        self
    }

    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    pub fn policy(&self) -> &ToolPolicy {
        &self.policy
    }

    pub fn registry(&self) -> &Arc<dyn ToolRegistry> {
        &self.registry
    }

    /// 有效超时：策略覆盖 > 工具自报 > `ctx.deadline_ms` 收紧。
    fn effective_timeout(&self, spec: &ToolSpec, ctx: &ToolContext) -> Result<Duration> {
        let mut timeout = self.policy.timeout.unwrap_or(spec.default_timeout);
        if let Some(deadline_ms) = ctx.deadline_ms {
            let remaining = deadline_ms - self.clock.now_ms();
            if remaining <= 0 {
                return Err(AgentError::timeout(format!("tool:{}", spec.name), 0));
            }
            timeout = timeout.min(Duration::from_millis(remaining as u64));
        }
        Ok(timeout)
    }

    /// 执行并返回结构化报告。错误（含超时/取消）以 `Err` 返回。
    pub async fn execute_report(
        &self,
        invocation: &ToolInvocation,
        ctx: &ToolContext,
    ) -> Result<ToolCallReport> {
        let tool = self.registry.get(&invocation.name).ok_or_else(|| {
            let available: Vec<String> =
                self.registry.specs().into_iter().map(|s| s.name).collect();
            AgentError::tool(
                &invocation.name,
                format!("工具 `{}` 未注册", invocation.name),
            )
            .with_code("tool.not_found")
            .with_hint(format!("可用工具：{}", available.join(", ")))
        })?;
        let spec = tool.spec().clone();

        // TOOL-02：执行前拦截 + 默认值填充
        let args = validate_spec(&spec, &invocation.arguments)?;
        let timeout = self.effective_timeout(&spec, ctx)?;

        let started = Instant::now();
        let mut attempt: u32 = 1;
        loop {
            emit_started(ctx, Some(&invocation.call_id), &spec, &args, attempt);
            let attempt_start = Instant::now();
            let result = run_once(&tool, &args, ctx, timeout).await;
            let attempt_elapsed = attempt_start.elapsed().as_millis() as u64;

            match result {
                Ok(raw) => {
                    let governed = self.policy.governance.govern(raw, &spec);
                    emit_finished(
                        ctx,
                        Some(&invocation.call_id),
                        &spec,
                        attempt,
                        attempt_elapsed,
                        Some(&governed),
                        None,
                    );
                    return Ok(ToolCallReport {
                        call_id: invocation.call_id.clone(),
                        tool: spec.name.clone(),
                        attempts: attempt,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                        output: governed,
                    });
                }
                Err(err) => {
                    emit_finished(
                        ctx,
                        Some(&invocation.call_id),
                        &spec,
                        attempt,
                        attempt_elapsed,
                        None,
                        Some(&err),
                    );
                    // TOOL-04/07：只有幂等工具才允许自动重放
                    let retryable = spec.idempotent
                        && err.retryable()
                        && !err.is_cancelled()
                        && attempt <= self.policy.max_retries;
                    if !retryable {
                        return Err(err);
                    }
                    let backoff = self.backoff_for(attempt);
                    emit_restarted(
                        ctx,
                        Some(&invocation.call_id),
                        &spec,
                        attempt + 1,
                        &err.sub_code(),
                        backoff.as_millis() as u64,
                    );
                    // 退避期间必须继续监听取消
                    tokio::select! {
                        biased;
                        () = ctx.cancel.cancelled() => {
                            return Err(AgentError::cancelled("cancel token triggered"));
                        }
                        () = tokio::time::sleep(backoff) => {}
                    }
                    attempt += 1;
                }
            }
        }
    }

    /// 执行并返回输出（失败即 `Err`）。
    pub async fn execute(
        &self,
        invocation: &ToolInvocation,
        ctx: &ToolContext,
    ) -> Result<ToolOutput> {
        self.execute_report(invocation, ctx).await.map(|r| r.output)
    }

    /// 执行并**永远返回可回灌模型的输出**：失败转成 `ToolOutput::error` + hint（TOOL-05）。
    ///
    /// 调用方若需要区分取消/超时，应改用 [`ToolExecutor::execute`]。
    pub async fn execute_to_output(
        &self,
        invocation: &ToolInvocation,
        ctx: &ToolContext,
    ) -> ToolOutput {
        match self.execute_report(invocation, ctx).await {
            Ok(report) => report.output,
            Err(err) => error_output(&err),
        }
    }

    fn backoff_for(&self, attempt: u32) -> Duration {
        let factor = 2u32.saturating_pow(attempt.saturating_sub(1));
        self.policy
            .retry_backoff
            .saturating_mul(factor)
            .min(self.policy.max_retry_backoff)
    }
}

/// 单次执行：取消优先，其次超时。future 被丢弃时，工具必须靠 `Drop` 释放资源。
async fn run_once(
    tool: &Arc<dyn Tool>,
    args: &serde_json::Value,
    ctx: &ToolContext,
    timeout: Duration,
) -> Result<ToolOutput> {
    if ctx.cancel.is_cancelled() {
        return Err(AgentError::cancelled("cancel token triggered"));
    }
    let scope = format!("tool:{}", tool.spec().name);
    ctx.cancel
        .run_with_deadline(tool.call(args.clone(), ctx.clone()), timeout, &scope)
        .await?
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::RecordingSink;
    use crate::registry::InMemoryToolRegistry;
    use agent_core::CancelToken;
    use agent_core::event::EventContext;
    use agent_core::event::{EventKind, NoopSink};
    use agent_core::traits::tool::{SideEffect, read_only_spec, write_spec};
    use async_trait::async_trait;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct SlowTool {
        spec: ToolSpec,
        calls: Arc<AtomicUsize>,
        sleep: Duration,
    }

    impl SlowTool {
        fn new(name: &str, idempotent: bool, sleep: Duration) -> (Self, Arc<AtomicUsize>) {
            let calls = Arc::new(AtomicUsize::new(0));
            let mut spec = if idempotent {
                read_only_spec(name, "slow tool")
            } else {
                write_spec(name, "slow tool")
            };
            spec.parameters = serde_json::json!({
                "type": "object",
                "properties": {"x": {"type": "string", "default": "d"}},
                "additionalProperties": false
            });
            (
                Self {
                    spec,
                    calls: calls.clone(),
                    sleep,
                },
                calls,
            )
        }
    }

    #[async_trait]
    impl Tool for SlowTool {
        fn spec(&self) -> &ToolSpec {
            &self.spec
        }
        async fn call(&self, _args: serde_json::Value, ctx: ToolContext) -> Result<ToolOutput> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(self.sleep).await;
            if ctx.cancel.is_cancelled() {
                return Err(AgentError::cancelled("cancelled inside tool"));
            }
            Ok(ToolOutput::ok("done"))
        }
    }

    #[derive(Debug)]
    struct FlakyTool {
        spec: ToolSpec,
        calls: Arc<AtomicUsize>,
        fail_times: usize,
    }

    #[async_trait]
    impl Tool for FlakyTool {
        fn spec(&self) -> &ToolSpec {
            &self.spec
        }
        async fn call(&self, _args: serde_json::Value, _ctx: ToolContext) -> Result<ToolOutput> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if n < self.fail_times {
                return Err(AgentError::tool(&self.spec.name, "临时失败").mark_retryable(true));
            }
            Ok(ToolOutput::ok("ok"))
        }
    }

    fn ctx(sink: Arc<dyn agent_core::event::EventSink>) -> ToolContext {
        ToolContext {
            cancel: CancelToken::new(),
            events: sink,
            ids: EventContext::default(),
            workspace_root: PathBuf::from("/tmp"),
            allowed_paths: vec![],
            allow_network: false,
            deadline_ms: None,
        }
    }

    fn invocation(name: &str, args: serde_json::Value) -> ToolInvocation {
        ToolInvocation {
            call_id: "call_1".into(),
            name: name.into(),
            arguments: args,
            trace_id: None,
            turn_id: None,
            task_id: None,
            step_id: None,
        }
    }

    fn registry_with(tools: Vec<Arc<dyn Tool>>) -> Arc<InMemoryToolRegistry> {
        let reg = InMemoryToolRegistry::new();
        for t in tools {
            reg.register(t).expect("register");
        }
        Arc::new(reg)
    }

    #[tokio::test]
    async fn unknown_tool_returns_actionable_error() {
        let reg = registry_with(vec![]);
        let exec = ToolExecutor::new(reg);
        let err = exec
            .execute(
                &invocation("nope", serde_json::json!({})),
                &ctx(Arc::new(NoopSink)),
            )
            .await
            .expect_err("未注册");
        assert_eq!(err.sub_code(), "tool.not_found");
        assert!(err.model_message().contains("hint:"));
    }

    #[tokio::test]
    async fn invalid_arguments_are_blocked_before_execution() {
        let (tool, calls) = SlowTool::new("slow", true, Duration::from_millis(1));
        let exec = ToolExecutor::new(registry_with(vec![Arc::new(tool)]));
        let err = exec
            .execute(
                &invocation("slow", serde_json::json!({"x": 1})),
                &ctx(Arc::new(NoopSink)),
            )
            .await
            .expect_err("类型错");
        assert_eq!(err.sub_code(), "tool.invalid_argument");
        assert_eq!(calls.load(Ordering::SeqCst), 0, "参数非法不得执行");
    }

    #[tokio::test]
    async fn defaults_are_filled_before_execution() {
        #[derive(Debug)]
        struct Echo {
            spec: ToolSpec,
        }
        #[async_trait]
        impl Tool for Echo {
            fn spec(&self) -> &ToolSpec {
                &self.spec
            }
            async fn call(&self, args: serde_json::Value, _c: ToolContext) -> Result<ToolOutput> {
                Ok(ToolOutput::ok(args.to_string()))
            }
        }
        let mut spec = read_only_spec("echo", "echo args");
        spec.parameters = serde_json::json!({
            "type": "object",
            "properties": {"x": {"type": "string", "default": "d"}},
            "additionalProperties": false
        });
        let exec = ToolExecutor::new(registry_with(vec![Arc::new(Echo { spec })]));
        let out = exec
            .execute(
                &invocation("echo", serde_json::json!({})),
                &ctx(Arc::new(NoopSink)),
            )
            .await
            .expect("ok");
        assert!(out.content.contains("\"d\""));
    }

    #[tokio::test]
    async fn timeout_returns_timeout_error() {
        let (tool, _calls) = SlowTool::new("slow", true, Duration::from_secs(5));
        let exec = ToolExecutor::new(registry_with(vec![Arc::new(tool)])).with_policy(ToolPolicy {
            timeout: Some(Duration::from_millis(50)),
            ..Default::default()
        });
        let err = exec
            .execute(
                &invocation("slow", serde_json::json!({})),
                &ctx(Arc::new(NoopSink)),
            )
            .await
            .expect_err("应超时");
        assert!(matches!(err, AgentError::Timeout { .. }), "{err}");
        assert!(err.retryable());
    }

    #[tokio::test]
    async fn spec_default_timeout_is_used_when_not_overridden() {
        let (mut tool, _calls) = SlowTool::new("slow", true, Duration::from_secs(5));
        tool.spec.default_timeout = Duration::from_millis(50);
        let exec = ToolExecutor::new(registry_with(vec![Arc::new(tool)]));
        let err = exec
            .execute(
                &invocation("slow", serde_json::json!({})),
                &ctx(Arc::new(NoopSink)),
            )
            .await
            .expect_err("应超时");
        assert!(matches!(err, AgentError::Timeout { .. }));
    }

    #[tokio::test]
    async fn cancel_aborts_within_100ms() {
        let (tool, _calls) = SlowTool::new("slow", true, Duration::from_secs(30));
        let exec = ToolExecutor::new(registry_with(vec![Arc::new(tool)]));
        let c = ctx(Arc::new(NoopSink));
        let cancel = c.cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            cancel.cancel();
        });
        let start = Instant::now();
        let err = exec
            .execute(&invocation("slow", serde_json::json!({})), &c)
            .await
            .expect_err("应被取消");
        assert!(err.is_cancelled(), "{err}");
        assert!(start.elapsed() < Duration::from_millis(100));
    }

    #[tokio::test]
    async fn deadline_in_context_tightens_timeout() {
        let (tool, _calls) = SlowTool::new("slow", true, Duration::from_secs(30));
        let exec = ToolExecutor::new(registry_with(vec![Arc::new(tool)]));
        let mut c = ctx(Arc::new(NoopSink));
        c.deadline_ms = Some(SystemClock.now_ms() + 40);
        let err = exec
            .execute(&invocation("slow", serde_json::json!({})), &c)
            .await
            .expect_err("deadline 应触发超时");
        assert!(matches!(err, AgentError::Timeout { .. }));
    }

    #[tokio::test]
    async fn idempotent_tool_is_retried_and_emits_restarted() {
        let mut spec = read_only_spec("flaky", "flaky tool");
        spec.parameters = serde_json::json!({"type": "object", "properties": {}});
        let calls = Arc::new(AtomicUsize::new(0));
        let tool = FlakyTool {
            spec,
            calls: calls.clone(),
            fail_times: 2,
        };
        let sink = Arc::new(RecordingSink::new());
        let exec = ToolExecutor::new(registry_with(vec![Arc::new(tool)])).with_policy(ToolPolicy {
            max_retries: 2,
            retry_backoff: Duration::from_millis(1),
            ..Default::default()
        });
        let report = exec
            .execute_report(
                &invocation("flaky", serde_json::json!({})),
                &ctx(sink.clone()),
            )
            .await
            .expect("重试后应成功");
        assert_eq!(report.attempts, 3);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert_eq!(sink.of_kind(&EventKind::ToolRestarted).len(), 2);
        assert_eq!(sink.of_kind(&EventKind::ToolCallStarted).len(), 3);
        assert_eq!(sink.of_kind(&EventKind::ToolCallFinished).len(), 3);
    }

    #[tokio::test]
    async fn non_idempotent_tool_is_never_retried() {
        let mut spec = write_spec("flaky_write", "flaky write tool");
        spec.parameters = serde_json::json!({"type": "object", "properties": {}});
        assert!(!spec.idempotent);
        let calls = Arc::new(AtomicUsize::new(0));
        let tool = FlakyTool {
            spec,
            calls: calls.clone(),
            fail_times: 5,
        };
        let exec = ToolExecutor::new(registry_with(vec![Arc::new(tool)])).with_policy(ToolPolicy {
            max_retries: 3,
            retry_backoff: Duration::from_millis(1),
            ..Default::default()
        });
        let err = exec
            .execute(
                &invocation("flaky_write", serde_json::json!({})),
                &ctx(Arc::new(NoopSink)),
            )
            .await
            .expect_err("非幂等工具不重试");
        assert_eq!(calls.load(Ordering::SeqCst), 1, "只允许一次尝试");
        assert!(err.retryable(), "错误本身可重试，但工具非幂等所以不重放");
    }

    #[tokio::test]
    async fn events_carry_elapsed_truncated_and_error_code() {
        let (tool, _calls) = SlowTool::new("slow", true, Duration::from_millis(5));
        let sink = Arc::new(RecordingSink::new());
        let exec = ToolExecutor::new(registry_with(vec![Arc::new(tool)]));
        exec.execute(
            &invocation("slow", serde_json::json!({})),
            &ctx(sink.clone()),
        )
        .await
        .expect("ok");

        let started = sink.of_kind(&EventKind::ToolCallStarted);
        let finished = sink.of_kind(&EventKind::ToolCallFinished);
        assert_eq!(started.len(), 1);
        assert_eq!(finished.len(), 1);
        assert_eq!(started[0].ctx.tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(finished[0].payload["tool"], "slow");
        assert!(finished[0].payload["elapsed_ms"].is_u64());
        assert_eq!(finished[0].payload["truncated"], false);
    }

    #[tokio::test]
    async fn governance_truncates_and_marks_event() {
        #[derive(Debug)]
        struct Big {
            spec: ToolSpec,
        }
        #[async_trait]
        impl Tool for Big {
            fn spec(&self) -> &ToolSpec {
                &self.spec
            }
            async fn call(&self, _a: serde_json::Value, _c: ToolContext) -> Result<ToolOutput> {
                Ok(ToolOutput::ok("z".repeat(50_000)))
            }
        }
        let spec = read_only_spec("big", "big output tool");
        let sink = Arc::new(RecordingSink::new());
        let exec = ToolExecutor::new(registry_with(vec![Arc::new(Big { spec })])).with_policy(
            ToolPolicy {
                governance: OutputGovernance {
                    max_chars: 500,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        let out = exec
            .execute(
                &invocation("big", serde_json::json!({})),
                &ctx(sink.clone()),
            )
            .await
            .expect("ok");
        assert!(out.truncated);
        assert!(out.content.chars().count() <= 500);
        let finished = sink.of_kind(&EventKind::ToolCallFinished);
        assert_eq!(finished[0].payload["truncated"], true);
    }

    #[tokio::test]
    async fn execute_to_output_returns_error_output_with_hint() {
        let exec = ToolExecutor::new(registry_with(vec![]));
        let out = exec
            .execute_to_output(
                &invocation("nope", serde_json::json!({})),
                &ctx(Arc::new(NoopSink)),
            )
            .await;
        assert!(out.is_error);
        assert!(out.content.contains("hint:"));
        assert_eq!(
            out.metadata.get("error_sub_code"),
            Some(&serde_json::json!("tool.not_found"))
        );
    }

    #[tokio::test]
    async fn cancelled_call_is_never_retried() {
        let (tool, calls) = SlowTool::new("slow", true, Duration::from_secs(30));
        let exec = ToolExecutor::new(registry_with(vec![Arc::new(tool)])).with_policy(ToolPolicy {
            max_retries: 3,
            retry_backoff: Duration::from_millis(1),
            ..Default::default()
        });
        let c = ctx(Arc::new(NoopSink));
        c.cancel.cancel();
        let err = exec
            .execute(&invocation("slow", serde_json::json!({})), &c)
            .await
            .expect_err("已取消");
        assert!(err.is_cancelled());
        assert_eq!(calls.load(Ordering::SeqCst), 0, "取消后不得执行");
    }

    #[test]
    fn side_effects_are_declared_honestly_by_helper() {
        // 写/执行类工具不得被当成只读（否则 D9 会错误地 Auto 放行）
        assert!(!SideEffect::WriteLocal.is_read_only());
        assert!(!SideEffect::Execute.is_read_only());
    }
}
