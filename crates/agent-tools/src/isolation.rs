//! TOOL-08 分级隔离（D5 的 L0 / L1）。
//!
//! - **L0 进程内**（`None` / `ReadLocal`）：路径边界（[`ToolContext::check_path`] 的加固版
//!   [`resolve_path`]）+ 超时 + 取消。
//! - **L1 子进程**（`Execute` / `WriteLocal` 的执行类）：独立进程 + env 白名单 +
//!   超时 + 输出截断 + **取消即杀进程组**（[`ProcessGroupGuard`]）。
//!
//! 本模块不做权限判定（走 PERM），只负责把能力限制在必要范围内。

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use agent_core::error::{AgentError, Result};
use agent_core::traits::tool::ToolContext;

/// 默认 env 白名单：只透传与运行环境相关、且不含凭据的变量。
pub const DEFAULT_ENV_WHITELIST: &[&str] = &[
    "PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TERM", "TMPDIR", "USER", "LOGNAME",
];

/// 永远禁止注入的 env 键（动态链接器/解释器劫持向量）。
pub const DENIED_ENV_KEYS: &[&str] = &[
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "LD_AUDIT",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "BASH_ENV",
    "ENV",
    "IFS",
    "PYTHONSTARTUP",
    "PYTHONPATH",
    "PERL5OPT",
    "PERL5LIB",
    "NODE_OPTIONS",
    "RUBYOPT",
];

/// env 策略：白名单继承 + 受限扩展。
#[derive(Debug, Clone)]
pub struct EnvPolicy {
    /// 从父进程继承的键白名单。
    pub whitelist: Vec<String>,
    /// 禁止注入的键（优先级高于一切）。
    pub denied: Vec<String>,
    /// 是否允许调用方通过参数追加 env。
    pub allow_extra: bool,
}

impl Default for EnvPolicy {
    fn default() -> Self {
        Self {
            whitelist: DEFAULT_ENV_WHITELIST
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            denied: DENIED_ENV_KEYS.iter().map(|s| (*s).to_string()).collect(),
            allow_extra: true,
        }
    }
}

impl EnvPolicy {
    /// 计算子进程 env：白名单继承 + 校验后的扩展项。
    pub fn build(&self, extra: &BTreeMap<String, String>) -> Result<Vec<(String, String)>> {
        if !extra.is_empty() && !self.allow_extra {
            return Err(AgentError::invalid_argument(
                "env",
                "当前策略不允许通过参数注入环境变量",
            ));
        }
        let mut out: Vec<(String, String)> = Vec::new();
        for key in &self.whitelist {
            if self.denied.iter().any(|d| d == key) {
                continue;
            }
            if let Ok(value) = std::env::var(key) {
                out.push((key.clone(), value));
            }
        }
        for (key, value) in extra {
            validate_env_key(key)?;
            if self.denied.iter().any(|d| d == key) {
                return Err(AgentError::invalid_argument(
                    format!("env.{key}"),
                    format!("环境变量 `{key}` 禁止注入（动态链接器/解释器劫持风险）"),
                )
                .with_hint("不要通过 env 注入加载器或解释器变量"));
            }
            if key == "PATH" {
                return Err(AgentError::invalid_argument(
                    "env.PATH",
                    "不允许覆盖 PATH（命令解析必须可预测）",
                )
                .with_hint("使用 argv 的绝对路径，或改用工作区内的可执行文件"));
            }
            out.push((key.clone(), value.clone()));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out.dedup_by(|a, b| a.0 == b.0);
        Ok(out)
    }
}

/// env 键合法性：`^[A-Za-z_][A-Za-z0-9_]*$`。
pub fn validate_env_key(key: &str) -> Result<()> {
    if key.is_empty() || key.len() > 64 {
        return Err(AgentError::invalid_argument(
            "env",
            format!("环境变量名 `{key}` 长度非法（1..=64）"),
        ));
    }
    let mut chars = key.chars();
    let first = chars.next().unwrap_or(' ');
    if !(first.is_ascii_alphabetic() || first == '_') {
        return Err(AgentError::invalid_argument(
            "env",
            format!("环境变量名 `{key}` 必须以字母或下划线开头"),
        ));
    }
    if let Some(bad) = key
        .chars()
        .find(|c| !(c.is_ascii_alphanumeric() || *c == '_'))
    {
        return Err(AgentError::invalid_argument(
            "env",
            format!("环境变量名 `{key}` 含非法字符 `{bad}`"),
        ));
    }
    Ok(())
}

/// 路径边界加固：在 [`ToolContext::check_path`] 之上补「符号链接目录 + 不存在文件」逃逸。
///
/// `check_path` 只在目标**已存在**时做 canonicalize；当目标文件尚未创建（例如 write_file）
/// 而其父目录是指向外部的符号链接时，词法规范化会误判为在边界内。这里向上找到最近的
/// 已存在祖先并做 canonicalize，再校验其仍在边界内。
pub fn resolve_path(ctx: &ToolContext, path: &Path) -> Result<PathBuf> {
    let checked = ctx.check_path(path)?;
    let mut probe = checked.clone();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if let Ok(real) = std::fs::canonicalize(&probe) {
            // 真实路径必须仍在允许集合内（check_path 内部会 canonicalize 并比对）
            let real = ctx.check_path(&real)?;
            let mut out = real;
            for comp in tail.iter().rev() {
                out.push(comp);
            }
            return Ok(out);
        }
        match probe.file_name() {
            Some(name) => {
                tail.push(name.to_os_string());
                probe.pop();
            }
            None => break,
        }
    }
    Ok(checked)
}

/// 进程组守卫：Drop 时杀掉整个进程组（取消/超时/被上层丢弃 future 时生效）。
///
/// 库内 `unsafe_code = "forbid"`，无法直接调 `kill(2)`，因此通过 `/bin/kill` 发信号。
#[derive(Debug)]
pub struct ProcessGroupGuard {
    pgid: Option<u32>,
    armed: bool,
}

impl ProcessGroupGuard {
    /// 以子进程 pid 作为进程组 id（需配合 `Command::process_group(0)`）。
    pub fn new(pid: Option<u32>) -> Self {
        Self {
            pgid: pid,
            armed: true,
        }
    }

    /// 进程已正常回收：解除武装，避免 pid 被复用后误杀。
    pub fn disarm(&mut self) {
        self.armed = false;
    }

    /// 立即杀掉进程组（同步；`/bin/kill` 只需毫秒级）。
    pub fn kill_now(&self) {
        if let (true, Some(pgid)) = (self.armed, self.pgid) {
            kill_process_group(pgid);
        }
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        self.kill_now();
    }
}

/// 杀掉进程组（`-pgid`），并对单进程再补一刀。
pub fn kill_process_group(pgid: u32) {
    let group = format!("-{pgid}");
    let single = pgid.to_string();
    for target in [group.as_str(), single.as_str()] {
        let _ = std::process::Command::new("/bin/kill")
            .args(["-KILL", target])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
}

/// 进程是否仍存活（`kill -0` 探测）。
pub fn process_alive(pid: u32) -> bool {
    std::process::Command::new("/bin/kill")
        .args(["-0", &pid.to_string()])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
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

    #[test]
    fn traversal_and_absolute_outside_are_blocked() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().canonicalize().expect("canonical");
        let c = ctx(&root);
        assert!(resolve_path(&c, Path::new("sub/a.txt")).is_ok());
        assert!(resolve_path(&c, Path::new("../../etc/passwd")).is_err());
        assert!(resolve_path(&c, Path::new("/etc/passwd")).is_err());
    }

    #[test]
    fn symlink_escape_is_blocked_for_existing_target() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().canonicalize().expect("canonical");
        let outside = tempfile::tempdir().expect("outside");
        let secret = outside.path().join("secret.txt");
        std::fs::write(&secret, "top secret").expect("write");
        std::os::unix::fs::symlink(outside.path(), root.join("link")).expect("symlink");

        let c = ctx(&root);
        let err = resolve_path(&c, Path::new("link/secret.txt")).expect_err("符号链接逃逸必须被拒");
        assert!(err.is_permission_denied(), "{err}");
    }

    #[test]
    fn symlink_escape_is_blocked_for_new_file_under_symlinked_dir() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().canonicalize().expect("canonical");
        let outside = tempfile::tempdir().expect("outside");
        std::os::unix::fs::symlink(outside.path(), root.join("link")).expect("symlink");

        let c = ctx(&root);
        // 目标文件不存在：仅靠词法规范化会漏判
        let err =
            resolve_path(&c, Path::new("link/new.txt")).expect_err("父目录符号链接逃逸必须被拒");
        assert!(err.is_permission_denied(), "{err}");
    }

    #[test]
    fn allowed_paths_extend_the_boundary() {
        let ws = tempfile::tempdir().expect("ws");
        let extra = tempfile::tempdir().expect("extra");
        let ws_root = ws.path().canonicalize().expect("canonical");
        let extra_root = extra.path().canonicalize().expect("canonical");
        let mut c = ctx(&ws_root);
        c.allowed_paths.push(extra_root.clone());
        let resolved = resolve_path(&c, &extra_root.join("a.txt")).expect("额外允许路径内应通过");
        assert!(resolved.starts_with(&extra_root));
    }

    #[test]
    fn env_policy_inherits_whitelist_and_rejects_dangerous_keys() {
        let policy = EnvPolicy::default();
        let mut extra = BTreeMap::new();
        extra.insert("FOO".to_string(), "bar".to_string());
        let env = policy.build(&extra).expect("build");
        assert!(env.iter().any(|(k, v)| k == "FOO" && v == "bar"));
        assert!(
            env.iter()
                .all(|(k, _)| policy.whitelist.contains(k) || k == "FOO")
        );

        for bad in ["LD_PRELOAD", "DYLD_INSERT_LIBRARIES", "NODE_OPTIONS"] {
            let mut e = BTreeMap::new();
            e.insert(bad.to_string(), "x".to_string());
            assert!(policy.build(&e).is_err(), "{bad} 必须被拒");
        }
        let mut e = BTreeMap::new();
        e.insert("PATH".to_string(), "/tmp/evil".to_string());
        assert!(policy.build(&e).is_err(), "PATH 覆盖必须被拒");

        let mut e = BTreeMap::new();
        e.insert("BAD KEY".to_string(), "x".to_string());
        assert!(policy.build(&e).is_err(), "非法键名必须被拒");
    }

    #[test]
    fn env_policy_can_forbid_extra_entirely() {
        let policy = EnvPolicy {
            allow_extra: false,
            ..Default::default()
        };
        let mut e = BTreeMap::new();
        e.insert("FOO".to_string(), "bar".to_string());
        assert!(policy.build(&e).is_err());
        assert!(policy.build(&BTreeMap::new()).is_ok());
    }
}
