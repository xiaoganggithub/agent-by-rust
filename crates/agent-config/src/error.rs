//! 配置问题模型（CFG-02）。
//!
//! 所有配置错误都收敛到 [`ConfigIssue`]，再统一转成 [`AgentError::Config`]。
//! 硬要求：错误信息必须含**字段路径 + 实际值 + 期望范围**（CFG-02 验收），
//! 便于直接定位到配置文件行。

use agent_core::AgentError;
use serde::{Deserialize, Serialize};

/// 严重级别。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// 阻断启动 / 拒绝热更新。
    Error,
    /// 可继续，但必须留痕（例如「思考开启时该参数静默失效」）。
    Warning,
}

/// 稳定的问题码（用于测试断言与指标聚合）。
pub mod codes {
    pub const UNKNOWN_FIELD: &str = "config.unknown_field";
    pub const TYPE_MISMATCH: &str = "config.type_mismatch";
    pub const OUT_OF_RANGE: &str = "config.out_of_range";
    pub const MUTUALLY_EXCLUSIVE: &str = "config.mutually_exclusive";
    pub const CROSS_FIELD: &str = "config.cross_field";
    pub const UNKNOWN_PROVIDER: &str = "config.unknown_provider";
    pub const UNKNOWN_MODEL: &str = "config.unknown_model";
    pub const UNSUPPORTED_CAPABILITY: &str = "config.unsupported_capability";
    pub const SECURITY_VIOLATION: &str = "config.security_violation";
    pub const PARSE: &str = "config.parse";
    pub const IO: &str = "config.io";
    pub const DESERIALIZE: &str = "config.deserialize";
    pub const IGNORED_PARAM: &str = "config.ignored_param";
}

/// 一条配置问题。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigIssue {
    pub severity: Severity,
    /// 稳定问题码，见 [`codes`]。
    pub code: String,
    /// 字段路径（点分，数组带下标，如 `permissions.rules[0].decision`）。
    pub path: String,
    /// 实际值（已截断；密钥类字段永不放原值）。
    pub actual: String,
    /// 期望（范围 / 枚举 / 说明）。
    pub expected: String,
    /// 面向人的完整说明。
    pub message: String,
    /// 来源定位（如 `config.toml:12` 或 `env:AGENT_CONFIG__LLM__MODEL`）。
    pub location: Option<String>,
}

impl ConfigIssue {
    pub fn error(
        code: impl Into<String>,
        path: impl Into<String>,
        actual: impl Into<String>,
        expected: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            severity: Severity::Error,
            code: code.into(),
            path: path.into(),
            actual: actual.into(),
            expected: expected.into(),
            message: message.into(),
            location: None,
        }
    }

    pub fn warning(
        code: impl Into<String>,
        path: impl Into<String>,
        actual: impl Into<String>,
        expected: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            severity: Severity::Warning,
            ..Self::error(code, path, actual, expected, message)
        }
    }

    /// 附加来源定位。
    pub fn at(mut self, location: impl Into<String>) -> Self {
        self.location = Some(location.into());
        self
    }

    pub fn is_error(&self) -> bool {
        self.severity == Severity::Error
    }

    /// 单行渲染。
    pub fn render(&self) -> String {
        let tag = match self.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
        };
        let loc = self
            .location
            .as_deref()
            .map(|l| format!("（{l}）"))
            .unwrap_or_default();
        format!(
            "[{tag}] {}{loc}: {}；实际值 = {}；期望 = {}",
            self.path, self.message, self.actual, self.expected
        )
    }

    /// 转成统一错误。
    pub fn to_agent_error(&self) -> AgentError {
        AgentError::config(self.render())
            .with_code(self.code.clone())
            .with_hint(format!("修正 `{}` 后重试（{}）", self.path, self.expected))
    }
}

/// 把多条问题聚合成一个错误；只有 warning 时返回 `None`。
pub fn issues_to_error(issues: &[ConfigIssue]) -> Option<AgentError> {
    let errors: Vec<&ConfigIssue> = issues.iter().filter(|i| i.is_error()).collect();
    if errors.is_empty() {
        return None;
    }
    let mut msg = format!("配置校验失败（{} 项）：", errors.len());
    for issue in &errors {
        msg.push('\n');
        msg.push_str("- ");
        msg.push_str(&issue.render());
    }
    let code = errors
        .first()
        .map(|i| i.code.clone())
        .unwrap_or_else(|| codes::OUT_OF_RANGE.to_string());
    let hint = errors
        .first()
        .map(|i| format!("修正 `{}`（期望 {}）", i.path, i.expected))
        .unwrap_or_default();
    Some(AgentError::config(msg).with_code(code).with_hint(hint))
}

/// 截断过长的实际值，避免错误信息爆炸。
pub fn short(value: impl AsRef<str>) -> String {
    let s = value.as_ref();
    const MAX: usize = 96;
    if s.chars().count() <= MAX {
        return s.to_string();
    }
    let head: String = s.chars().take(MAX).collect();
    format!("{head}…(len={})", s.chars().count())
}
