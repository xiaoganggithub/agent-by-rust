//! 密钥来源与解析（CFG-03）。
//!
//! 三种来源（配置里只写 [`SecretRef`] 引用，**永不写明文**）：
//! - env：读环境变量；
//! - keyring：读系统 keyring（feature `keyring`，**默认关闭**；无额外依赖，走平台 CLI）；
//! - command：调外部命令取 stdout（`op read` / `security find-generic-password -w` / `vault` …）。
//!
//! 密钥值用 [`secrecy::SecretString`] 承载：`Debug` 输出恒为 `[REDACTED]`，
//! drop 时清零内存。**连接器凭据与模型 API Key 走同一套机制**（CONN-07）。
//!
//! 库内不 panic、不把密钥写进错误信息。

use std::collections::BTreeMap;
use std::fmt;
use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use agent_core::error::{AgentError, Result};
use secrecy::{ExposeSecret, SecretString};

use crate::schema::{SecretRef, SecretsConfig};

/// 构造 [`SecretString`]。
pub fn secret_string(value: impl Into<String>) -> SecretString {
    SecretString::new(value.into().into_boxed_str())
}

/// 密钥来源抽象。
pub trait SecretSource: Send + Sync + fmt::Debug {
    /// 来源种类（`env` / `keyring` / `command`）。
    fn kind(&self) -> &'static str;

    /// 解析引用。错误信息**不得**包含密钥值。
    fn resolve(&self, reference: &SecretRef) -> Result<SecretString>;
}

fn unsupported(kind: &str, source_kind: &str) -> AgentError {
    AgentError::config(format!(
        "密钥来源 `{kind}` 无法由 `{source_kind}` 解析（缺少对应 SecretSource）"
    ))
    .with_code("config.secret_source_missing")
}

// ── env ───────────────────────────────────────────────────────────────────

/// 环境变量来源。可注入变量表（测试）以避免读进程环境。
#[derive(Debug, Clone, Default)]
pub struct EnvSecretSource {
    vars: Option<BTreeMap<String, String>>,
}

impl EnvSecretSource {
    /// 读进程环境。
    pub fn from_process() -> Self {
        Self { vars: None }
    }

    /// 读注入的变量表。
    pub fn from_map(vars: BTreeMap<String, String>) -> Self {
        Self { vars: Some(vars) }
    }
}

impl SecretSource for EnvSecretSource {
    fn kind(&self) -> &'static str {
        "env"
    }

    fn resolve(&self, reference: &SecretRef) -> Result<SecretString> {
        let SecretRef::Env { var } = reference else {
            return Err(unsupported("env", self.kind()));
        };
        let value = match &self.vars {
            Some(map) => map.get(var).cloned(),
            None => std::env::var(var).ok(),
        };
        match value {
            Some(v) if !v.is_empty() => Ok(secret_string(v)),
            _ => Err(AgentError::config(format!(
                "环境变量 `{var}` 未设置或为空，无法解析 API Key"
            ))
            .with_code("config.secret_not_found")
            .with_hint(format!("请导出 `{var}`，或改用 keyring / command 来源"))),
        }
    }
}

// ── command ───────────────────────────────────────────────────────────────

/// 外部命令来源：执行 `argv`，取 stdout（去掉尾部换行）。
#[derive(Debug, Clone)]
pub struct CommandSecretSource {
    /// 超时（毫秒）。超时即 kill。
    pub timeout_ms: u64,
}

impl Default for CommandSecretSource {
    fn default() -> Self {
        Self { timeout_ms: 10_000 }
    }
}

impl CommandSecretSource {
    pub fn new(timeout_ms: u64) -> Self {
        Self { timeout_ms }
    }
}

impl SecretSource for CommandSecretSource {
    fn kind(&self) -> &'static str {
        "command"
    }

    fn resolve(&self, reference: &SecretRef) -> Result<SecretString> {
        let SecretRef::Command { argv } = reference else {
            return Err(unsupported("command", self.kind()));
        };
        let Some(program) = argv.first() else {
            return Err(
                AgentError::config("外部命令 argv 为空").with_code("config.secret_command_empty")
            );
        };
        run_and_capture(program, &argv[1..], Duration::from_millis(self.timeout_ms))
    }
}

/// 执行命令并捕获 stdout（带超时）。**stderr 与 stdout 都不进错误信息**（可能含密钥）。
fn run_and_capture(program: &str, args: &[String], timeout: Duration) -> Result<SecretString> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            AgentError::config(format!("启动密钥命令 `{program}` 失败：{e}"))
                .with_code("config.secret_command_spawn")
        })?;

    // 用线程读管道，避免输出超过管道缓冲导致死锁。
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let out_handle = std::thread::spawn(move || read_all(stdout));
    let err_handle = std::thread::spawn(move || read_all(stderr));

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(AgentError::config(format!(
                        "密钥命令 `{program}` 超时（{} ms）",
                        timeout.as_millis()
                    ))
                    .with_code("config.secret_command_timeout"));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                let _ = child.kill();
                return Err(
                    AgentError::config(format!("等待密钥命令 `{program}` 失败：{e}"))
                        .with_code("config.secret_command_wait"),
                );
            }
        }
    };

    let stdout_bytes = out_handle.join().unwrap_or_default();
    let _stderr_bytes = err_handle.join().unwrap_or_default();

    if !status.success() {
        return Err(
            AgentError::config(format!("密钥命令 `{program}` 退出码非 0（{status}）"))
                .with_code("config.secret_command_failed"),
        );
    }

    let text = String::from_utf8_lossy(&stdout_bytes).trim().to_string();
    if text.is_empty() {
        return Err(AgentError::config(format!("密钥命令 `{program}` 输出为空"))
            .with_code("config.secret_not_found"));
    }
    Ok(secret_string(text))
}

fn read_all<R: Read + Send + 'static>(reader: Option<R>) -> Vec<u8> {
    let Some(mut reader) = reader else {
        return Vec::new();
    };
    let mut buf = Vec::new();
    let _ = reader.read_to_end(&mut buf);
    buf
}

// ── keyring ───────────────────────────────────────────────────────────────

/// keyring 后端抽象（feature `keyring` 提供平台实现）。
pub trait KeyringBackend: Send + Sync + fmt::Debug {
    fn name(&self) -> &'static str;
    fn get(&self, service: &str, account: &str) -> Result<SecretString>;
}

/// keyring 来源（需显式提供后端）。
#[derive(Debug, Clone)]
pub struct KeyringSecretSource<B: KeyringBackend> {
    pub backend: B,
}

impl<B: KeyringBackend> KeyringSecretSource<B> {
    pub fn new(backend: B) -> Self {
        Self { backend }
    }
}

impl<B: KeyringBackend + 'static> SecretSource for KeyringSecretSource<B> {
    fn kind(&self) -> &'static str {
        "keyring"
    }

    fn resolve(&self, reference: &SecretRef) -> Result<SecretString> {
        let SecretRef::Keyring { service, account } = reference else {
            return Err(unsupported("keyring", self.kind()));
        };
        self.backend.get(service, account)
    }
}

/// macOS `security` CLI 后端（feature `keyring`）。
#[cfg(feature = "keyring")]
#[derive(Debug, Clone, Default)]
pub struct MacOsSecurityKeyring {
    pub timeout_ms: u64,
}

#[cfg(feature = "keyring")]
impl MacOsSecurityKeyring {
    pub fn new(timeout_ms: u64) -> Self {
        Self { timeout_ms }
    }
}

#[cfg(feature = "keyring")]
impl KeyringBackend for MacOsSecurityKeyring {
    fn name(&self) -> &'static str {
        "macos-security"
    }

    fn get(&self, service: &str, account: &str) -> Result<SecretString> {
        let args = vec![
            "find-generic-password".to_string(),
            "-s".to_string(),
            service.to_string(),
            "-a".to_string(),
            account.to_string(),
            "-w".to_string(),
        ];
        run_and_capture(
            "security",
            &args,
            Duration::from_millis(if self.timeout_ms == 0 {
                10_000
            } else {
                self.timeout_ms
            }),
        )
    }
}

/// Linux `secret-tool` 后端（feature `keyring`）。
#[cfg(feature = "keyring")]
#[derive(Debug, Clone, Default)]
pub struct SecretToolKeyring {
    pub timeout_ms: u64,
}

#[cfg(feature = "keyring")]
impl SecretToolKeyring {
    pub fn new(timeout_ms: u64) -> Self {
        Self { timeout_ms }
    }
}

#[cfg(feature = "keyring")]
impl KeyringBackend for SecretToolKeyring {
    fn name(&self) -> &'static str {
        "secret-tool"
    }

    fn get(&self, service: &str, account: &str) -> Result<SecretString> {
        let args = vec![
            "lookup".to_string(),
            "service".to_string(),
            service.to_string(),
            "username".to_string(),
            account.to_string(),
        ];
        run_and_capture(
            "secret-tool",
            &args,
            Duration::from_millis(if self.timeout_ms == 0 {
                10_000
            } else {
                self.timeout_ms
            }),
        )
    }
}

// ── resolver ──────────────────────────────────────────────────────────────

/// 密钥解析器：按引用种类分派到对应来源。
#[derive(Debug, Default)]
pub struct SecretResolver {
    sources: Vec<Box<dyn SecretSource>>,
}

impl SecretResolver {
    pub fn new(sources: Vec<Box<dyn SecretSource>>) -> Self {
        Self { sources }
    }

    /// 默认链：env + command（keyring 需显式加入，默认关闭）。
    pub fn default_chain() -> Self {
        Self::new(vec![
            Box::new(EnvSecretSource::from_process()),
            Box::new(CommandSecretSource::default()),
        ])
    }

    /// 注册来源。
    pub fn with_source(mut self, source: Box<dyn SecretSource>) -> Self {
        self.sources.push(source);
        self
    }

    /// 已注册的来源种类。
    pub fn kinds(&self) -> Vec<&'static str> {
        self.sources.iter().map(|s| s.kind()).collect()
    }

    /// 解析引用。
    pub fn resolve(&self, reference: &SecretRef) -> Result<SecretString> {
        let wanted = match reference {
            SecretRef::Env { .. } => "env",
            SecretRef::Keyring { .. } => "keyring",
            SecretRef::Command { .. } => "command",
        };
        for source in &self.sources {
            if source.kind() == wanted {
                return source.resolve(reference);
            }
        }
        Err(AgentError::config(format!(
            "没有可处理 `{wanted}` 引用的密钥来源（已注册：{}）",
            self.kinds().join(", ")
        ))
        .with_code("config.secret_source_missing")
        .with_hint("keyring 来源默认关闭：启用 feature `keyring` 并注册 KeyringSecretSource"))
    }

    /// 解析配置里的 API Key。
    pub fn resolve_api_key(&self, cfg: &SecretsConfig) -> Result<SecretString> {
        self.resolve(&cfg.api_key)
    }
}

/// 把已解析的密钥注册进脱敏器，保证它不出现在任何输出里。
pub fn register_secret(redactor: &mut crate::redact::PatternRedactor, secret: &SecretString) {
    redactor.add_known_secret(secret.expose_secret().to_string());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_source_reads_injected_map() {
        let source = EnvSecretSource::from_map(BTreeMap::from([(
            "DEEPSEEK_API_KEY".to_string(),
            "sk-test-1234567890".to_string(),
        )]));
        let secret = source
            .resolve(&SecretRef::Env {
                var: "DEEPSEEK_API_KEY".to_string(),
            })
            .expect("resolve");
        assert_eq!(secret.expose_secret(), "sk-test-1234567890");
    }

    #[test]
    fn missing_env_var_error_does_not_leak() {
        let source = EnvSecretSource::from_map(BTreeMap::new());
        let err = source
            .resolve(&SecretRef::Env {
                var: "MISSING_KEY".to_string(),
            })
            .expect_err("must fail");
        assert_eq!(err.code(), "config");
        assert!(err.sub_code().contains("secret_not_found"));
        assert!(!format!("{err:?}").contains("sk-"));
    }

    #[test]
    fn secret_debug_is_redacted() {
        let s = secret_string("sk-super-secret-value");
        let rendered = format!("{s:?}");
        assert!(!rendered.contains("sk-super-secret-value"));
        assert!(rendered.contains("REDACTED"));
    }

    #[test]
    fn secret_ref_describe_has_no_value() {
        let r = SecretRef::Command {
            argv: vec!["op".to_string(), "read".to_string(), "op://x".to_string()],
        };
        assert_eq!(r.describe(), "command:op (3 args)");
    }

    #[test]
    fn resolver_dispatches_by_kind() {
        let resolver =
            SecretResolver::new(vec![Box::new(EnvSecretSource::from_map(BTreeMap::from([
                ("K".to_string(), "value-1234".to_string()),
            ])))]);
        assert!(
            resolver
                .resolve(&SecretRef::Env {
                    var: "K".to_string()
                })
                .is_ok()
        );
        let err = resolver
            .resolve(&SecretRef::Keyring {
                service: "s".to_string(),
                account: "a".to_string(),
            })
            .expect_err("no keyring source");
        assert!(err.sub_code().contains("secret_source_missing"));
    }
}
