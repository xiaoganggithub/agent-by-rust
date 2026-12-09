//! 错误模型（INF-02）。
//!
//! 设计目标：让每个错误都能被程序判定「能否重试 / 是否致命 / 给用户看什么 / 给模型看什么」。
//!
//! 约定：
//! - 库内统一返回 [`AgentError`]，禁止 `anyhow`（仅 CLI 层可用）。
//! - 每个变体都必须能回答 [`AgentError::retryable`]、[`AgentError::code`]、[`AgentError::user_message`]。
//! - 外部接口错误码（如 Search/Fetch 的 402/403/404/429 语义不同）由各适配器映射到本模型，
//!   映射表集中在适配器内，不得散落在业务代码。

use std::fmt;

/// 装箱的底层错误源，用于保留 `source` 链。
pub type BoxError = Box<dyn std::error::Error + Send + Sync + 'static>;

/// 错误的结构化细节。工具/连接器错误必须填 `hint`，以便回灌给模型自愈。
#[derive(Debug, Default)]
pub struct ErrorDetail {
    /// 面向开发者的说明。
    pub message: String,
    /// 稳定的细分错误码（如 `deepseek.rate_limited`），用于指标聚合与测试断言。
    pub code: Option<String>,
    /// 是否可重试。默认 `false`，必须显式声明。
    pub retryable: bool,
    /// 可操作建议：给模型（工具错误回灌）或给用户（终止类错误）。
    pub hint: Option<String>,
    /// 底层错误源。
    pub source: Option<BoxError>,
}

impl ErrorDetail {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            ..Self::default()
        }
    }

    pub fn retryable(mut self, retryable: bool) -> Self {
        self.retryable = retryable;
        self
    }

    pub fn code(mut self, code: impl Into<String>) -> Self {
        self.code = Some(code.into());
        self
    }

    pub fn hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    pub fn source(mut self, source: impl Into<BoxError>) -> Self {
        self.source = Some(source.into());
        self
    }
}

/// Agent 框架统一错误类型。
#[derive(Debug)]
#[non_exhaustive]
pub enum AgentError {
    /// 配置错误：启动期或热更新校验失败。
    Config(ErrorDetail),
    /// LLM 调用失败（网络、协议、provider 报错、参数被拒）。
    Llm(ErrorDetail),
    /// 工具执行失败。
    Tool { tool: String, detail: ErrorDetail },
    /// 外部连接器失败（REST / MCP / DB / Search / Fetch）。
    Connector {
        connector: String,
        detail: ErrorDetail,
    },
    /// 多模态失败（文档解析、图像理解、语音）。
    Multimodal(ErrorDetail),
    /// 记忆读写失败。
    Memory(ErrorDetail),
    /// 知识检索失败。
    Knowledge(ErrorDetail),
    /// 权限被拒（策略 Deny 或用户拒绝）。不可重试。
    PermissionDenied { tool: String, reason: String },
    /// 上下文超限。注意：provider 可能直接返回 400 且不静默截断。
    ContextOverflow { needed: usize, limit: usize },
    /// 操作被取消（用户取消 / 上游 token 取消 / 任务中止）。
    Cancelled { reason: String },
    /// 预算熔断（成本、token、步数、时长）。
    BudgetExceeded { used: f64, limit: f64, unit: String },
    /// 超时。
    Timeout { scope: String, after_ms: u64 },
    /// 入参非法（工具参数校验、API 误用）。
    InvalidArgument { field: String, message: String },
    /// 内部不变量被破坏（bug）。
    Internal(ErrorDetail),
}

impl AgentError {
    // ── 构造器 ────────────────────────────────────────────────────────────

    pub fn config(message: impl Into<String>) -> Self {
        Self::Config(ErrorDetail::new(message))
    }

    pub fn llm(message: impl Into<String>) -> Self {
        Self::Llm(ErrorDetail::new(message))
    }

    pub fn tool(tool: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Tool {
            tool: tool.into(),
            detail: ErrorDetail::new(message),
        }
    }

    pub fn connector(connector: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Connector {
            connector: connector.into(),
            detail: ErrorDetail::new(message),
        }
    }

    pub fn multimodal(message: impl Into<String>) -> Self {
        Self::Multimodal(ErrorDetail::new(message))
    }

    pub fn memory(message: impl Into<String>) -> Self {
        Self::Memory(ErrorDetail::new(message))
    }

    pub fn knowledge(message: impl Into<String>) -> Self {
        Self::Knowledge(ErrorDetail::new(message))
    }

    pub fn permission_denied(tool: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::PermissionDenied {
            tool: tool.into(),
            reason: reason.into(),
        }
    }

    pub fn cancelled(reason: impl Into<String>) -> Self {
        Self::Cancelled {
            reason: reason.into(),
        }
    }

    pub fn timeout(scope: impl Into<String>, after_ms: u64) -> Self {
        Self::Timeout {
            scope: scope.into(),
            after_ms,
        }
    }

    pub fn invalid_argument(field: impl Into<String>, message: impl Into<String>) -> Self {
        Self::InvalidArgument {
            field: field.into(),
            message: message.into(),
        }
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::Internal(ErrorDetail::new(message))
    }

    // ── 链式补充 ──────────────────────────────────────────────────────────

    fn detail_mut(&mut self) -> Option<&mut ErrorDetail> {
        match self {
            Self::Config(d)
            | Self::Llm(d)
            | Self::Multimodal(d)
            | Self::Memory(d)
            | Self::Knowledge(d)
            | Self::Internal(d) => Some(d),
            Self::Tool { detail, .. } | Self::Connector { detail, .. } => Some(detail),
            _ => None,
        }
    }

    /// 读取结构化细节。
    pub fn detail(&self) -> Option<&ErrorDetail> {
        match self {
            Self::Config(d)
            | Self::Llm(d)
            | Self::Multimodal(d)
            | Self::Memory(d)
            | Self::Knowledge(d)
            | Self::Internal(d) => Some(d),
            Self::Tool { detail, .. } | Self::Connector { detail, .. } => Some(detail),
            _ => None,
        }
    }

    pub fn with_source(mut self, source: impl Into<BoxError>) -> Self {
        if let Some(d) = self.detail_mut() {
            d.source = Some(source.into());
        }
        self
    }

    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        if let Some(d) = self.detail_mut() {
            d.code = Some(code.into());
        }
        self
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        if let Some(d) = self.detail_mut() {
            d.hint = Some(hint.into());
        }
        self
    }

    pub fn mark_retryable(mut self, retryable: bool) -> Self {
        if let Some(d) = self.detail_mut() {
            d.retryable = retryable;
        }
        self
    }

    // ── 判定接口（每个变体都必须有确定答案）───────────────────────────────

    /// 是否可以原样重试。调用方仍需结合退避与预算判断。
    pub fn retryable(&self) -> bool {
        match self {
            Self::Config(_)
            | Self::PermissionDenied { .. }
            | Self::ContextOverflow { .. }
            | Self::Cancelled { .. }
            | Self::BudgetExceeded { .. }
            | Self::InvalidArgument { .. }
            | Self::Internal(_) => false,
            Self::Timeout { .. } => true,
            Self::Tool { detail, .. } | Self::Connector { detail, .. } => detail.retryable,
            Self::Llm(d) | Self::Multimodal(d) | Self::Memory(d) | Self::Knowledge(d) => {
                d.retryable
            }
        }
    }

    /// 稳定的一级错误码，用于指标聚合、日志检索与测试断言。
    pub fn code(&self) -> &'static str {
        match self {
            Self::Config(_) => "config",
            Self::Llm(_) => "llm",
            Self::Tool { .. } => "tool",
            Self::Connector { .. } => "connector",
            Self::Multimodal(_) => "multimodal",
            Self::Memory(_) => "memory",
            Self::Knowledge(_) => "knowledge",
            Self::PermissionDenied { .. } => "permission_denied",
            Self::ContextOverflow { .. } => "context_overflow",
            Self::Cancelled { .. } => "cancelled",
            Self::BudgetExceeded { .. } => "budget_exceeded",
            Self::Timeout { .. } => "timeout",
            Self::InvalidArgument { .. } => "invalid_argument",
            Self::Internal(_) => "internal",
        }
    }

    /// 细分错误码（如 `deepseek.rate_limited`）；无则返回一级码。
    pub fn sub_code(&self) -> String {
        self.detail()
            .and_then(|d| d.code.clone())
            .unwrap_or_else(|| self.code().to_string())
    }

    /// 给用户看的消息：不含内部细节，必要时附带可操作建议。
    pub fn user_message(&self) -> String {
        let hint = self.detail().and_then(|d| d.hint.as_deref());
        let base = match self {
            Self::Config(d) => format!("配置有误：{}", d.message),
            Self::Llm(d) => format!("模型调用失败：{}", d.message),
            Self::Tool { tool, detail } => format!("工具 `{}` 执行失败：{}", tool, detail.message),
            Self::Connector { connector, detail } => {
                format!("外部服务 `{}` 调用失败：{}", connector, detail.message)
            }
            Self::Multimodal(d) => format!("多模态处理失败：{}", d.message),
            Self::Memory(d) => format!("记忆读写失败：{}", d.message),
            Self::Knowledge(d) => format!("知识检索失败：{}", d.message),
            Self::PermissionDenied { tool, reason } => {
                format!("操作 `{}` 未获授权：{}", tool, reason)
            }
            Self::ContextOverflow { needed, limit } => {
                format!("上下文超限：需要 {} tokens，上限 {}", needed, limit)
            }
            Self::Cancelled { reason } => format!("操作已取消：{}", reason),
            Self::BudgetExceeded { used, limit, unit } => {
                format!("预算超限：已用 {} {}，上限 {}", used, unit, limit)
            }
            Self::Timeout { scope, after_ms } => {
                format!("`{}` 超时（{} ms）", scope, after_ms)
            }
            Self::InvalidArgument { field, message } => {
                format!("参数 `{}` 非法：{}", field, message)
            }
            Self::Internal(d) => format!("内部错误：{}", d.message),
        };
        match hint {
            Some(h) => format!("{base}（建议：{h}）"),
            None => base,
        }
    }

    /// 给模型看的消息：工具/连接器错误回灌时使用，保留 `hint` 以便模型自愈。
    pub fn model_message(&self) -> String {
        match self {
            Self::Tool { tool, detail } => {
                let mut s = format!("tool `{}` failed: {}", tool, detail.message);
                if let Some(h) = &detail.hint {
                    s.push_str(&format!("\nhint: {h}"));
                }
                s
            }
            other => other.user_message(),
        }
    }

    /// 是否为取消（调用方据此走清理而非错误上报）。
    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled { .. })
    }

    /// 是否为权限拒绝。
    pub fn is_permission_denied(&self) -> bool {
        matches!(self, Self::PermissionDenied { .. })
    }
}

impl fmt::Display for AgentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.sub_code(), self.user_message())
    }
}

impl std::error::Error for AgentError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.detail()
            .and_then(|d| d.source.as_ref())
            .map(|e| e.as_ref() as &(dyn std::error::Error + 'static))
    }
}

/// 库内统一 Result 别名。
pub type Result<T, E = AgentError> = std::result::Result<T, E>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_variant_answers_the_three_questions() {
        let cases = vec![
            AgentError::config("bad"),
            AgentError::llm("boom"),
            AgentError::tool("read_file", "missing"),
            AgentError::connector("search", "429"),
            AgentError::multimodal("parse"),
            AgentError::memory("db"),
            AgentError::knowledge("index"),
            AgentError::permission_denied("write_file", "user denied"),
            AgentError::ContextOverflow {
                needed: 10,
                limit: 5,
            },
            AgentError::cancelled("user"),
            AgentError::BudgetExceeded {
                used: 1.0,
                limit: 0.5,
                unit: "CNY".into(),
            },
            AgentError::timeout("llm", 1000),
            AgentError::invalid_argument("path", "must be absolute"),
            AgentError::internal("invariant"),
        ];
        for e in cases {
            assert!(!e.code().is_empty(), "code missing");
            assert!(!e.user_message().is_empty(), "user_message missing");
            // retryable 只需有确定答案，不做断言
            let _ = e.retryable();
        }
    }

    #[test]
    fn retryable_defaults_to_false_and_is_explicit() {
        assert!(!AgentError::llm("x").retryable());
        assert!(AgentError::llm("x").mark_retryable(true).retryable());
        assert!(AgentError::timeout("llm", 1).retryable());
        assert!(!AgentError::permission_denied("t", "r").retryable());
        assert!(!AgentError::cancelled("r").retryable());
    }

    #[test]
    fn source_chain_is_preserved() {
        let io = std::io::Error::new(std::io::ErrorKind::NotFound, "no such file");
        let err = AgentError::tool("read_file", "failed").with_source(io);
        assert!(std::error::Error::source(&err).is_some());
    }

    #[test]
    fn model_message_carries_hint() {
        let err = AgentError::tool("read_file", "not found").with_hint("use an absolute path");
        assert!(err.model_message().contains("hint:"));
        assert!(err.model_message().contains("absolute path"));
    }
}
