//! 脱敏器（CFG-03）。
//!
//! 实现 [`agent_core::Redactor`]，在**事件与日志的统一出口**执行：
//! - [`PatternRedactor`]：模式脱敏（`sk-*`、Bearer、Basic、Authorization、Cookie、
//!   JWT、AWS/GitHub/Slack token、PEM 私钥、URL 内联口令、常见 `key=value` 凭据）。
//! - 支持注册**已知密钥原文**（来自 [`crate::secrets`] 解析结果），任何输出里出现即替换。
//! - [`RedactingSink`]：包一层 `EventSink`，保证事件 payload 出总线前必过脱敏。
//!
//! 库内不 panic：模式编译失败返回 `AgentError::Internal`。

use std::sync::{Arc, OnceLock};

use agent_core::AgentError;
use agent_core::event::{AgentEvent, EventSink, Redactor};
use regex::Regex;
use serde_json::Value;

/// 脱敏占位符。
pub const REDACTED: &str = "[REDACTED]";

/// 敏感 JSON 键（精确匹配，已归一化小写并去掉 `-`/`_`）。
const SENSITIVE_KEYS: &[&str] = &[
    "apikey",
    "authorization",
    "proxyauthorization",
    "token",
    "accesstoken",
    "refreshtoken",
    "idtoken",
    "sessiontoken",
    "secret",
    "clientsecret",
    "password",
    "passwd",
    "pwd",
    "cookie",
    "setcookie",
    "privatekey",
    "credentials",
    "credential",
    "xapikey",
    "xauthtoken",
    "auth",
];

/// 敏感键后缀（归一化后）。
const SENSITIVE_SUFFIXES: &[&str] = &["key", "token", "secret", "password", "passwd", "cookie"];

/// 模式规则：`(名称, 正则, 替换模板)`。顺序敏感（先具体后通用）。
const RULES: &[(&str, &str, &str)] = &[
    (
        "private_key",
        r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
        "[REDACTED:private_key]",
    ),
    ("api_key", r"\bsk-[A-Za-z0-9_\-]{8,}", "[REDACTED:api_key]"),
    (
        "jwt",
        r"\beyJ[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{5,}",
        "[REDACTED:jwt]",
    ),
    (
        "aws_access_key",
        r"\bAKIA[0-9A-Z]{16}\b",
        "[REDACTED:aws_access_key]",
    ),
    (
        "github_token",
        r"\bgh[pousr]_[A-Za-z0-9]{20,}",
        "[REDACTED:github_token]",
    ),
    (
        "slack_token",
        r"\bxox[baprs]-[A-Za-z0-9\-]{10,}",
        "[REDACTED:slack_token]",
    ),
    (
        "bearer",
        r"(?i)\b(bearer)\s+[A-Za-z0-9\-._~+/]{8,}=*",
        "$1 [REDACTED:bearer]",
    ),
    (
        "basic",
        r"(?i)\b(basic)\s+[A-Za-z0-9+/]{8,}={0,2}",
        "$1 [REDACTED:basic]",
    ),
    (
        "authorization_header",
        r#"(?i)(authorization\s*[:=]\s*)(["']?)([^"'\s,;}\]]+)"#,
        "$1$2[REDACTED:authorization]",
    ),
    (
        "cookie_header",
        r"(?i)((?:set-)?cookie\s*:\s*)([^\r\n]+)",
        "$1[REDACTED:cookie]",
    ),
    (
        "url_userinfo",
        r"(?i)\b([a-z][a-z0-9+.\-]*://)([^/\s:@]+):([^/\s:@]+)@",
        "$1$2:[REDACTED]@",
    ),
    (
        "credential_kv",
        r#"(?i)\b(api[_-]?key|apikey|access[_-]?token|refresh[_-]?token|id[_-]?token|session[_-]?token|client[_-]?secret|secret|password|passwd|pwd|token|cookie|x-api-key|x-auth-token)\b(\s*[:=]\s*)(["']?)([^"'\s,;}\]]+)"#,
        "$1$2$3[REDACTED]",
    ),
];

#[derive(Debug)]
struct Rule {
    #[allow(dead_code)]
    name: &'static str,
    re: Regex,
    replacement: &'static str,
}

/// 模式脱敏器。
#[derive(Debug)]
pub struct PatternRedactor {
    rules: Vec<Rule>,
    known_secrets: Vec<String>,
}

impl PatternRedactor {
    /// 构造（编译全部内置模式；失败返回 `AgentError::Internal`）。
    #[allow(clippy::new_without_default)]
    pub fn new() -> Result<Self, AgentError> {
        let mut rules = Vec::with_capacity(RULES.len());
        for (name, pattern, replacement) in RULES {
            let re = Regex::new(pattern).map_err(|e| {
                AgentError::internal(format!("脱敏模式 `{name}` 编译失败：{e}"))
                    .with_code("config.redactor_pattern")
            })?;
            rules.push(Rule {
                name,
                re,
                replacement,
            });
        }
        Ok(Self {
            rules,
            known_secrets: Vec::new(),
        })
    }

    /// 注册已知密钥原文：任何输出中出现都会被替换（长度 < 4 的忽略，避免误伤）。
    pub fn with_known_secrets<I, S>(mut self, secrets: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        for s in secrets {
            self.add_known_secret(s.into());
        }
        self
    }

    /// 注册单个已知密钥原文。
    pub fn add_known_secret(&mut self, secret: String) {
        if secret.chars().count() >= 4 && !self.known_secrets.contains(&secret) {
            self.known_secrets.push(secret);
        }
    }

    /// 已注册的已知密钥数量（诊断用，不暴露内容）。
    pub fn known_secret_count(&self) -> usize {
        self.known_secrets.len()
    }

    /// 内置模式名称（测试与文档用）。
    pub fn rule_names() -> Vec<&'static str> {
        RULES.iter().map(|(n, _, _)| *n).collect()
    }

    /// 字符串脱敏。
    pub fn redact_string(&self, input: &str) -> String {
        let mut out = input.to_string();
        for secret in &self.known_secrets {
            if out.contains(secret.as_str()) {
                out = out.replace(secret.as_str(), "[REDACTED:known_secret]");
            }
        }
        for rule in &self.rules {
            if rule.re.is_match(&out) {
                out = rule.re.replace_all(&out, rule.replacement).into_owned();
            }
        }
        out
    }

    /// JSON 值就地脱敏：敏感键整体替换，其余字符串走模式脱敏。
    pub fn redact_json(&self, value: &mut Value) {
        match value {
            Value::String(s) => {
                if s != REDACTED && !s.starts_with("[REDACTED") {
                    *s = self.redact_string(s);
                }
            }
            Value::Array(items) => {
                for item in items.iter_mut() {
                    self.redact_json(item);
                }
            }
            Value::Object(map) => {
                for (key, val) in map.iter_mut() {
                    if is_sensitive_key(key) {
                        *val = Value::String(REDACTED.to_string());
                    } else {
                        self.redact_json(val);
                    }
                }
            }
            _ => {}
        }
    }
}

impl Redactor for PatternRedactor {
    fn redact_value(&self, value: &mut Value) {
        self.redact_json(value);
    }

    fn redact_str(&self, s: &str) -> String {
        self.redact_string(s)
    }
}

/// 键是否敏感（归一化后精确匹配或后缀匹配）。
pub fn is_sensitive_key(key: &str) -> bool {
    let normalized: String = key
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if normalized.is_empty() {
        return false;
    }
    if SENSITIVE_KEYS.contains(&normalized.as_str()) {
        return true;
    }
    SENSITIVE_SUFFIXES
        .iter()
        .any(|suffix| normalized.ends_with(suffix))
}

static SHARED: OnceLock<Arc<PatternRedactor>> = OnceLock::new();

/// 进程内共享脱敏器（首次调用时构造）。
pub fn shared() -> Result<Arc<PatternRedactor>, AgentError> {
    if let Some(existing) = SHARED.get() {
        return Ok(existing.clone());
    }
    let built = Arc::new(PatternRedactor::new()?);
    let _ = SHARED.set(built.clone());
    Ok(SHARED.get().cloned().unwrap_or(built))
}

/// 事件出口脱敏包装：**任何事件在进入总线前必过脱敏**（CFG-03）。
#[derive(Clone)]
pub struct RedactingSink {
    inner: Arc<dyn EventSink>,
    redactor: Arc<dyn Redactor>,
}

impl std::fmt::Debug for RedactingSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RedactingSink").finish_non_exhaustive()
    }
}

impl RedactingSink {
    pub fn new(inner: Arc<dyn EventSink>, redactor: Arc<dyn Redactor>) -> Self {
        Self { inner, redactor }
    }

    /// 对单条事件就地脱敏。
    pub fn redact_event(redactor: &dyn Redactor, event: &mut AgentEvent) {
        redactor.redact_value(&mut event.payload);
    }
}

impl EventSink for RedactingSink {
    fn emit(&self, mut event: AgentEvent) {
        Self::redact_event(self.redactor.as_ref(), &mut event);
        self.inner.emit(event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn redactor() -> PatternRedactor {
        PatternRedactor::new().expect("patterns must compile")
    }

    #[test]
    fn all_patterns_compile() {
        let r = redactor();
        assert_eq!(r.rules.len(), RULES.len());
        assert!(PatternRedactor::rule_names().contains(&"api_key"));
    }

    #[test]
    fn sensitive_key_detection() {
        assert!(is_sensitive_key("api_key"));
        assert!(is_sensitive_key("Authorization"));
        assert!(is_sensitive_key("X-Api-Key"));
        assert!(is_sensitive_key("deepseek_token"));
        assert!(!is_sensitive_key("model"));
        assert!(!is_sensitive_key("max_output_tokens"));
    }

    #[test]
    fn already_redacted_values_are_not_reprocessed() {
        let r = redactor();
        assert_eq!(r.redact_string(REDACTED), REDACTED);
    }
}
