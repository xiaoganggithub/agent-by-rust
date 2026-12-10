//! `run_command`：在子进程中执行命令（L1 隔离，副作用 `Execute`，非幂等）。
//!
//! D5 的 L1 手段：
//! - 独立进程（`tokio::process`），**不经 shell**（`argv` 数组，避免命令注入）；
//! - env 白名单（`env_clear` + [`EnvPolicy`]），禁止注入 `LD_PRELOAD` 等劫持向量；
//! - 超时（工具自身 + 执行器兜底）；
//! - 输出截断（字节上限 + 字符预算）；
//! - **取消/超时即杀进程组**（[`ProcessGroupGuard`]）。
//!
//! 不做权限判定（走 PERM）：`Execute` 在 D9 下默认 Ask。

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use agent_core::error::{AgentError, Result};
use agent_core::traits::tool::{
    RiskLevel, SideEffect, Tool, ToolContext, ToolOutput, ToolSource, ToolSpec, execute_spec,
};
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncReadExt};

use super::{BUILTIN_MAX_OUTPUT_CHARS, display_path, opt_str, opt_u64};
use crate::governance::limit_output;
use crate::isolation::{EnvPolicy, ProcessGroupGuard, resolve_path};

/// 参数允许的最大超时（毫秒）。
pub const MAX_TIMEOUT_MS: u64 = 600_000;
/// 单路输出（stdout / stderr）的字节捕获上限。
pub const MAX_CAPTURE_BYTES: usize = 256 * 1024;
/// 最大参数个数。
const MAX_ARGV_LEN: usize = 64;
/// 单个参数最大字节数。
const MAX_ARG_BYTES: usize = 32 * 1024;
/// 进程退出后等待输出管道收尾的时间。
const DRAIN_TIMEOUT: Duration = Duration::from_millis(1000);

/// `run_command` 工具。
#[derive(Debug)]
pub struct RunCommandTool {
    spec: ToolSpec,
    env_policy: EnvPolicy,
    max_output_chars: usize,
    max_capture_bytes: usize,
}

impl Default for RunCommandTool {
    fn default() -> Self {
        Self::new()
    }
}

impl RunCommandTool {
    pub fn new() -> Self {
        let mut spec = execute_spec(
            "run_command",
            "在子进程中执行一条命令（argv 数组，不经过 shell）。用于构建、测试、git 等操作；\
             命令的工作目录限制在工作区内，环境变量按白名单继承。",
        );
        spec.parameters = serde_json::json!({
            "type": "object",
            "properties": {
                "argv": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                    "minItems": 1,
                    "maxItems": MAX_ARGV_LEN,
                    "description": "命令与参数，如 [\"/bin/ls\", \"-la\"]。不经过 shell，特殊字符按字面传递"
                },
                "cwd": {
                    "type": "string",
                    "description": "工作目录（相对工作区根，默认工作区根）"
                },
                "timeout_ms": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_TIMEOUT_MS,
                    "description": "本次执行的超时（毫秒），不能超过工具默认超时"
                },
                "env": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": "追加的环境变量（禁止 LD_PRELOAD / DYLD_* / PATH 等）"
                }
            },
            "required": ["argv"],
            "additionalProperties": false
        });
        spec.side_effect = SideEffect::Execute;
        spec.risk = RiskLevel::High;
        spec.idempotent = false;
        spec.source = ToolSource::Builtin;
        Self {
            spec,
            env_policy: EnvPolicy::default(),
            max_output_chars: BUILTIN_MAX_OUTPUT_CHARS,
            max_capture_bytes: MAX_CAPTURE_BYTES,
        }
    }

    pub fn with_env_policy(mut self, policy: EnvPolicy) -> Self {
        self.env_policy = policy;
        self
    }

    pub fn with_max_output_chars(mut self, max: usize) -> Self {
        self.max_output_chars = max;
        self
    }

    pub fn with_max_capture_bytes(mut self, max: usize) -> Self {
        self.max_capture_bytes = max;
        self
    }

    async fn execute(&self, args: &Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let argv = parse_argv(args, &self.spec.name)?;
        let program = resolve_program(&argv[0], &self.env_policy)?;

        let mut extra_env = BTreeMap::new();
        if let Some(obj) = args.get("env").and_then(Value::as_object) {
            for (k, v) in obj {
                let value = v.as_str().ok_or_else(|| {
                    AgentError::tool(&self.spec.name, format!("env.{k} 的值必须是字符串"))
                        .with_code("tool.invalid_argument")
                        .with_hint("把 env 的值改成字符串")
                })?;
                extra_env.insert(k.clone(), value.to_string());
            }
        }
        let env = self.env_policy.build(&extra_env)?;

        let cwd = match opt_str(args, "cwd") {
            Some(raw) => {
                let p = resolve_path(ctx, Path::new(raw))?;
                let meta = tokio::fs::metadata(&p).await.map_err(|e| {
                    AgentError::tool(
                        &self.spec.name,
                        format!("cwd `{}` 不可访问：{e}", p.display()),
                    )
                    .with_code("tool.not_found")
                    .with_source(e)
                })?;
                if !meta.is_dir() {
                    return Ok(ToolOutput::error(format!(
                        "cwd `{}` 不是目录",
                        display_path(&ctx.workspace_root, &p)
                    )));
                }
                p
            }
            None => ctx
                .workspace_root
                .canonicalize()
                .unwrap_or_else(|_| ctx.workspace_root.clone()),
        };

        let default_timeout = self.spec.default_timeout;
        let timeout = opt_u64(args, "timeout_ms")
            .map(|ms| Duration::from_millis(ms.min(MAX_TIMEOUT_MS)))
            .unwrap_or(default_timeout)
            .min(default_timeout);

        let mut cmd = tokio::process::Command::new(&program);
        cmd.args(&argv[1..]);
        cmd.env_clear();
        for (k, v) in &env {
            cmd.env(k, v);
        }
        cmd.current_dir(&cwd);
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        cmd.kill_on_drop(true);
        #[cfg(unix)]
        {
            // 独立进程组：取消/超时时可整组杀掉（含孙进程）
            cmd.process_group(0);
        }

        let started = Instant::now();
        let mut child = cmd.spawn().map_err(|e| {
            AgentError::tool(
                &self.spec.name,
                format!("无法启动 `{}`：{e}", program.display()),
            )
            .with_code("tool.spawn_failed")
            .with_hint("确认可执行文件存在且有执行权限；必要时使用绝对路径")
            .with_source(e)
        })?;

        let mut guard = ProcessGroupGuard::new(child.id());
        let stdout = spawn_reader(child.stdout.take(), self.max_capture_bytes);
        let stderr = spawn_reader(child.stderr.take(), self.max_capture_bytes);

        enum Outcome {
            Exited(std::process::ExitStatus),
            Timeout,
            Cancelled,
            IoError(String),
        }

        let outcome = {
            let wait = child.wait();
            tokio::select! {
                biased;
                () = ctx.cancel.cancelled() => Outcome::Cancelled,
                res = tokio::time::timeout(timeout, wait) => match res {
                    Ok(Ok(status)) => Outcome::Exited(status),
                    Ok(Err(e)) => Outcome::IoError(e.to_string()),
                    Err(_) => Outcome::Timeout,
                },
            }
        };

        let status = match outcome {
            Outcome::Cancelled => {
                guard.kill_now();
                let _ = child.start_kill();
                let _ = child.wait().await;
                return Err(AgentError::cancelled("cancel token triggered"));
            }
            Outcome::Timeout => {
                guard.kill_now();
                let _ = child.start_kill();
                let _ = child.wait().await;
                return Err(AgentError::timeout(
                    format!("tool:{}", self.spec.name),
                    timeout.as_millis() as u64,
                ));
            }
            Outcome::IoError(msg) => {
                guard.kill_now();
                let _ = child.start_kill();
                let _ = child.wait().await;
                return Err(
                    AgentError::tool(&self.spec.name, format!("等待子进程失败：{msg}"))
                        .with_code("tool.io_error"),
                );
            }
            Outcome::Exited(status) => {
                // 进程已正常回收：解除武装，避免 pid 复用后误杀
                guard.disarm();
                status
            }
        };

        let (out_bytes, out_trunc, err_bytes, err_trunc, drain_timeout) =
            collect(stdout, stderr).await;

        let stdout_text = String::from_utf8_lossy(&out_bytes).into_owned();
        let stderr_text = String::from_utf8_lossy(&err_bytes).into_owned();
        let exit_code = status.code();
        let success = status.success();

        let mut body = String::new();
        body.push_str(&format!(
            "exit_code={}\n",
            exit_code
                .map(|c| c.to_string())
                .unwrap_or_else(|| "signal".to_string())
        ));
        body.push_str("--- stdout ---\n");
        body.push_str(&stdout_text);
        if !stdout_text.ends_with('\n') && !stdout_text.is_empty() {
            body.push('\n');
        }
        body.push_str("--- stderr ---\n");
        body.push_str(&stderr_text);
        if !stderr_text.ends_with('\n') && !stderr_text.is_empty() {
            body.push('\n');
        }

        let mut out = if success {
            ToolOutput::ok(body)
        } else {
            let mut o = ToolOutput::error(body);
            o.metadata.insert(
                "hint".into(),
                serde_json::json!("命令非零退出；请根据 stderr 修正命令或参数后重试"),
            );
            o
        };
        out.metadata
            .insert("exit_code".into(), serde_json::json!(exit_code));
        out.metadata
            .insert("argv".into(), serde_json::json!(argv.join(" ")));
        out.metadata.insert(
            "cwd".into(),
            serde_json::json!(display_path(&ctx.workspace_root, &cwd)),
        );
        out.metadata.insert(
            "duration_ms".into(),
            serde_json::json!(started.elapsed().as_millis() as u64),
        );
        out.metadata
            .insert("stdout_truncated".into(), serde_json::json!(out_trunc));
        out.metadata
            .insert("stderr_truncated".into(), serde_json::json!(err_trunc));
        out.metadata.insert(
            "env_keys".into(),
            serde_json::json!(env.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>()),
        );
        if out_trunc || err_trunc || drain_timeout {
            out.truncated = true;
        }
        Ok(limit_output(out, self.max_output_chars, None))
    }
}

/// 解析并校验 `argv`。
fn parse_argv(args: &Value, tool: &str) -> Result<Vec<String>> {
    let arr = args.get("argv").and_then(Value::as_array).ok_or_else(|| {
        AgentError::tool(tool, "缺少数组参数 `argv`")
            .with_code("tool.invalid_argument")
            .with_hint("argv 必须是字符串数组，例如 [\"/bin/ls\", \"-la\"]")
    })?;
    if arr.is_empty() || arr.len() > MAX_ARGV_LEN {
        return Err(AgentError::tool(
            tool,
            format!("argv 长度必须在 1..={MAX_ARGV_LEN}，实际 {}", arr.len()),
        )
        .with_code("tool.invalid_argument"));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (i, v) in arr.iter().enumerate() {
        let s = v.as_str().ok_or_else(|| {
            AgentError::tool(tool, format!("argv[{i}] 必须是字符串"))
                .with_code("tool.invalid_argument")
        })?;
        if s.is_empty() || s.len() > MAX_ARG_BYTES || s.contains('\0') {
            return Err(
                AgentError::tool(tool, format!("argv[{i}] 非法（空、过长或含 NUL）"))
                    .with_code("tool.invalid_argument"),
            );
        }
        out.push(s.to_string());
    }
    Ok(out)
}

/// 解析可执行文件：含 `/` 直接使用；否则只按**白名单 PATH** 查找（结果可预测）。
fn resolve_program(program: &str, policy: &EnvPolicy) -> Result<PathBuf> {
    if program.contains('/') {
        return Ok(PathBuf::from(program));
    }
    let path_var = policy
        .whitelist
        .iter()
        .find(|k| k.as_str() == "PATH")
        .and_then(|_| std::env::var("PATH").ok())
        .unwrap_or_default();
    for dir in path_var.split(':').filter(|d| !d.is_empty()) {
        let candidate = Path::new(dir).join(program);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(AgentError::tool(
        "run_command",
        format!("在白名单 PATH 中找不到可执行文件 `{program}`"),
    )
    .with_code("tool.command_not_found")
    .with_hint("使用绝对路径（如 /bin/ls），或确认命令已安装"))
}

/// 读取输出直到 EOF，超过上限后继续丢弃（避免子进程因管道满而阻塞）。
async fn read_capped<R>(mut reader: R, cap: usize) -> std::io::Result<(Vec<u8>, bool)>
where
    R: AsyncRead + Unpin,
{
    let mut out: Vec<u8> = Vec::new();
    let mut buf = [0u8; 8192];
    let mut truncated = false;
    loop {
        let n = reader.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        if out.len() < cap {
            let take = n.min(cap - out.len());
            out.extend_from_slice(&buf[..take]);
            if take < n {
                truncated = true;
            }
        } else {
            truncated = true;
        }
    }
    Ok((out, truncated))
}

fn spawn_reader<R>(reader: Option<R>, cap: usize) -> tokio::task::JoinHandle<(Vec<u8>, bool)>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        match reader {
            Some(r) => match read_capped(r, cap).await {
                Ok(v) => v,
                Err(err) => {
                    tracing::warn!(error = %err, "读取子进程输出失败");
                    (Vec::new(), true)
                }
            },
            None => (Vec::new(), false),
        }
    })
}

type Collected = (Vec<u8>, bool, Vec<u8>, bool, bool);

async fn collect(
    stdout: tokio::task::JoinHandle<(Vec<u8>, bool)>,
    stderr: tokio::task::JoinHandle<(Vec<u8>, bool)>,
) -> Collected {
    let joined = tokio::time::timeout(DRAIN_TIMEOUT, async {
        let (o, e) = tokio::join!(stdout, stderr);
        (o.ok(), e.ok())
    })
    .await;

    match joined {
        Ok((Some((ob, ot)), Some((eb, et)))) => (ob, ot, eb, et, false),
        Ok((o, e)) => (
            o.map(|(b, _)| b).unwrap_or_default(),
            true,
            e.map(|(b, _)| b).unwrap_or_default(),
            true,
            false,
        ),
        Err(_) => (Vec::new(), true, Vec::new(), true, true),
    }
}

#[async_trait::async_trait]
impl Tool for RunCommandTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(&self, args: Value, ctx: ToolContext) -> Result<ToolOutput> {
        ctx.cancel
            .run_until_cancelled(self.execute(&args, &ctx))
            .await?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isolation::process_alive;
    use agent_core::CancelToken;
    use agent_core::event::EventContext;
    use agent_core::event::NoopSink;
    use std::sync::Arc;

    fn ctx(root: &Path) -> ToolContext {
        ToolContext {
            cancel: CancelToken::new(),
            events: Arc::new(NoopSink),
            ids: EventContext::default(),
            workspace_root: root.to_path_buf(),
            allowed_paths: vec![],
            allow_network: false,
            deadline_ms: None,
        }
    }

    fn temp_root() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().canonicalize().expect("canonical");
        (dir, root)
    }

    #[tokio::test]
    async fn captures_stdout_and_exit_code() {
        let (_d, root) = temp_root();
        let out = RunCommandTool::new()
            .call(
                serde_json::json!({"argv": ["/bin/echo", "hello"]}),
                ctx(&root),
            )
            .await
            .expect("ok");
        assert!(!out.is_error);
        assert!(out.content.contains("hello"));
        assert_eq!(out.metadata["exit_code"], 0);
        assert_eq!(out.metadata["cwd"], ".");
    }

    #[tokio::test]
    async fn arguments_are_not_shell_interpreted() {
        let (_d, root) = temp_root();
        let out = RunCommandTool::new()
            .call(
                serde_json::json!({"argv": ["/bin/echo", "a; touch pwned.txt && echo b"]}),
                ctx(&root),
            )
            .await
            .expect("ok");
        assert!(out.content.contains("a; touch pwned.txt && echo b"));
        assert!(!root.join("pwned.txt").exists(), "不得经过 shell 解释");
    }

    #[tokio::test]
    async fn non_zero_exit_returns_error_output_with_hint() {
        let (_d, root) = temp_root();
        let out = RunCommandTool::new()
            .call(
                serde_json::json!({"argv": ["/bin/sh", "-c", "echo boom >&2; exit 3"]}),
                ctx(&root),
            )
            .await
            .expect("错误结果应作为输出回灌模型");
        assert!(out.is_error);
        assert_eq!(out.metadata["exit_code"], 3);
        assert!(out.content.contains("boom"));
        assert!(out.metadata["hint"].as_str().is_some());
    }

    #[tokio::test]
    async fn env_is_whitelisted_and_extras_are_merged() {
        let (_d, root) = temp_root();
        let out = RunCommandTool::new()
            .call(
                serde_json::json!({"argv": ["/usr/bin/env"], "env": {"FOO": "bar"}}),
                ctx(&root),
            )
            .await
            .expect("ok");
        assert!(out.content.contains("FOO=bar"));
        let policy = EnvPolicy::default();
        let stdout_section = out
            .content
            .split("--- stdout ---")
            .nth(1)
            .and_then(|s| s.split("--- stderr ---").next())
            .unwrap_or_default();
        for line in stdout_section.lines() {
            if let Some((key, _)) = line.split_once('=')
                && !key.is_empty()
                && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            {
                assert!(
                    policy.whitelist.iter().any(|w| w == key) || key == "FOO",
                    "非白名单变量泄漏：{key}"
                );
            }
        }
        let keys = out.metadata["env_keys"].as_array().expect("keys");
        assert!(keys.iter().any(|k| k == "FOO"));
    }

    #[tokio::test]
    async fn dangerous_env_keys_are_rejected() {
        let (_d, root) = temp_root();
        for bad in ["LD_PRELOAD", "DYLD_INSERT_LIBRARIES", "PATH"] {
            let err = RunCommandTool::new()
                .call(
                    serde_json::json!({"argv": ["/bin/echo", "x"], "env": {bad: "y"}}),
                    ctx(&root),
                )
                .await
                .expect_err("危险 env 必须被拒");
            assert!(err.user_message().contains(bad), "{bad}: {err}");
        }
    }

    #[tokio::test]
    async fn cwd_must_stay_inside_workspace() {
        let (_d, root) = temp_root();
        let err = RunCommandTool::new()
            .call(
                serde_json::json!({"argv": ["/bin/pwd"], "cwd": "../.."}),
                ctx(&root),
            )
            .await
            .expect_err("cwd 越界");
        assert!(err.is_permission_denied());
    }

    #[tokio::test]
    async fn cwd_inside_workspace_is_used() {
        let (_d, root) = temp_root();
        std::fs::create_dir(root.join("sub")).expect("mkdir");
        let out = RunCommandTool::new()
            .call(
                serde_json::json!({"argv": ["/bin/pwd"], "cwd": "sub"}),
                ctx(&root),
            )
            .await
            .expect("ok");
        assert!(out.content.contains("sub"));
    }

    #[tokio::test]
    async fn unknown_program_returns_actionable_error() {
        let (_d, root) = temp_root();
        let err = RunCommandTool::new()
            .call(
                serde_json::json!({"argv": ["definitely_not_a_command_xyz"]}),
                ctx(&root),
            )
            .await
            .expect_err("找不到命令");
        assert_eq!(err.sub_code(), "tool.command_not_found");
        assert!(err.model_message().contains("hint:"));
    }

    #[tokio::test]
    async fn timeout_returns_timeout_error_and_kills_process() {
        let (_d, root) = temp_root();
        let pidfile = root.join("pid.txt");
        let script = format!("echo $$ > '{}'; sleep 30", pidfile.display());
        let err = RunCommandTool::new()
            .call(
                serde_json::json!({"argv": ["/bin/sh", "-c", script], "timeout_ms": 200}),
                ctx(&root),
            )
            .await
            .expect_err("应超时");
        assert!(matches!(err, AgentError::Timeout { .. }), "{err}");
        let pid: u32 = std::fs::read_to_string(&pidfile)
            .expect("pidfile")
            .trim()
            .parse()
            .expect("pid");
        for _ in 0..50 {
            if !process_alive(pid) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("超时后子进程仍存活（pid={pid}）");
    }

    #[tokio::test]
    async fn cancel_kills_the_whole_process_group() {
        let (_d, root) = temp_root();
        let pidfile = root.join("gpid.txt");
        // sh 派生的后台 sleep 与 sh 处于同一进程组
        let script = format!("sleep 30 & echo $! > '{}'; wait", pidfile.display());
        let c = ctx(&root);
        let cancel = c.cancel.clone();
        let args = serde_json::json!({"argv": ["/bin/sh", "-c", script]});

        let handle = tokio::spawn(async move { RunCommandTool::new().call(args, c).await });

        // 等孙进程 pid 落盘
        let mut grandchild: Option<u32> = None;
        for _ in 0..100 {
            if let Ok(text) = std::fs::read_to_string(&pidfile)
                && let Ok(pid) = text.trim().parse::<u32>()
            {
                grandchild = Some(pid);
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let grandchild = grandchild.expect("孙进程应已启动");
        assert!(process_alive(grandchild), "孙进程应存活");

        let start = Instant::now();
        cancel.cancel();
        let result = handle.await.expect("join");
        assert!(result.is_err(), "取消后应返回错误");
        let err = result.expect_err("cancelled");
        assert!(err.is_cancelled(), "{err}");
        assert!(
            start.elapsed() < Duration::from_millis(500),
            "取消应快速生效"
        );

        for _ in 0..50 {
            if !process_alive(grandchild) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("取消后孙进程仍存活（pid={grandchild}）");
    }

    #[tokio::test]
    async fn large_output_is_truncated() {
        let (_d, root) = temp_root();
        std::fs::write(root.join("big.txt"), "abcdefghij\n".repeat(20_000)).expect("write");
        let out = RunCommandTool::new()
            .with_max_output_chars(500)
            .with_max_capture_bytes(4096)
            .call(
                serde_json::json!({"argv": ["/bin/cat", "big.txt"]}),
                ctx(&root),
            )
            .await
            .expect("ok");
        assert!(out.truncated);
        assert!(out.content.chars().count() <= 500);
        assert_eq!(out.metadata["stdout_truncated"], true);
    }

    #[tokio::test]
    async fn invalid_argv_is_rejected() {
        let (_d, root) = temp_root();
        let err = RunCommandTool::new()
            .call(serde_json::json!({"argv": []}), ctx(&root))
            .await
            .expect_err("空 argv");
        assert_eq!(err.sub_code(), "tool.invalid_argument");

        let err = RunCommandTool::new()
            .call(serde_json::json!({"argv": ["/bin/echo", ""]}), ctx(&root))
            .await
            .expect_err("空参数");
        assert_eq!(err.sub_code(), "tool.invalid_argument");
    }

    #[tokio::test]
    async fn cancel_before_call_returns_cancelled_without_spawning() {
        let (_d, root) = temp_root();
        let c = ctx(&root);
        c.cancel.cancel();
        let err = RunCommandTool::new()
            .call(serde_json::json!({"argv": ["/bin/echo", "x"]}), c)
            .await
            .expect_err("已取消");
        assert!(err.is_cancelled());
    }

    #[test]
    fn spec_declares_execute_high_risk_and_non_idempotent() {
        let spec = RunCommandTool::new().spec().clone();
        assert_eq!(spec.side_effect, SideEffect::Execute);
        assert_eq!(spec.risk, RiskLevel::High);
        assert!(!spec.idempotent, "执行类工具不得声明幂等");
        assert!(!spec.is_read_only());
        assert_eq!(spec.parameters["required"][0], "argv");
        assert_eq!(spec.default_timeout, Duration::from_secs(120));
    }

    #[test]
    fn program_resolution_uses_whitelisted_path_only() {
        let policy = EnvPolicy::default();
        assert!(resolve_program("/bin/echo", &policy).is_ok());
        let err = resolve_program("no_such_program_xyz", &policy).expect_err("找不到");
        assert_eq!(err.sub_code(), "tool.command_not_found");
    }
}
