//! 错误码映射表（LLM-03 / LLM-12 语义）。
//!
//! **映射表集中在此**，业务代码与调用方不得散落状态码判断。
//! 每个映射都必须明确 `retryable`（[`agent_core::AgentError::retryable`]）。
//!
//! | 状态码 | 语义 | retryable |
//! | --- | --- | --- |
//! | 400 | 请求非法（含 reasoning_content 缺失、上下文超长） | 否 |
//! | 401 | 鉴权失败 | 否 |
//! | 402 | 余额不足（先充值，**不重试**） | 否 |
//! | 403 | 内容安全策略拒绝 | 否 |
//! | 404 | 模型/端点不存在 | 否 |
//! | 408 | 请求超时 | 是 |
//! | 413 | 载荷过大（文档/图片超限） | 否 |
//! | 429 | 限流（账号级并发/QPS） | 是 |
//! | 500/502/503/504 | 服务端错误 | 是 |
//! | 501/505 | 未实现 / 协议不支持 | 否 |

use agent_core::AgentError;

use crate::wire::WireErrorBody;

/// 保留原始响应体的最大字符数（排障用，避免日志爆炸与泄露长上下文）。
pub const MAX_BODY_SNIPPET_CHARS: usize = 512;

/// 出错阶段。决定「是否已产生部分输出」，进而决定流式失败能否原样重试。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorPhase {
    /// 请求阶段（尚未收到任何模型输出）。
    Request,
    /// 流式阶段。`partial=true` 表示已向下游产出过增量，**不可原样重试**。
    Stream { partial: bool },
}

/// 映射上下文：用于生成可操作 hint 与上下文超限判定。
#[derive(Debug, Clone, Default)]
pub struct ErrorContext {
    pub model: String,
    pub phase: Option<ErrorPhase>,
    pub estimated_input_tokens: Option<usize>,
    pub context_window: Option<usize>,
    pub first_byte_ms: Option<u64>,
    pub overall_ms: Option<u64>,
}

impl ErrorContext {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            phase: Some(ErrorPhase::Request),
            ..Self::default()
        }
    }

    pub fn with_phase(mut self, phase: ErrorPhase) -> Self {
        self.phase = Some(phase);
        self
    }

    fn phase(&self) -> ErrorPhase {
        self.phase.unwrap_or(ErrorPhase::Request)
    }

    fn is_partial(&self) -> bool {
        matches!(self.phase(), ErrorPhase::Stream { partial: true })
    }
}

/// 单个状态码的映射条目。集中声明，便于测试逐条断言。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatusMapping {
    pub status: u16,
    pub sub_code: &'static str,
    pub retryable: bool,
    pub hint: &'static str,
}

/// 状态码 → 映射条目。未列出的 4xx 视为不可重试，未列出的 5xx 视为可重试。
pub fn status_mapping(status: u16) -> StatusMapping {
    let (sub_code, retryable, hint) = match status {
        400 => (
            "deepseek.bad_request",
            false,
            "请求体被 provider 拒绝：检查 tools/messages 配对、参数范围与 reasoning_content 回传",
        ),
        401 => (
            "deepseek.unauthorized",
            false,
            "API Key 无效或已过期：检查配置中的 api_key",
        ),
        402 => (
            "deepseek.insufficient_balance",
            false,
            "账户余额不足：先充值，**不要重试**（重试只会继续失败）",
        ),
        403 => (
            "deepseek.safety_rejected",
            false,
            "内容安全策略拒绝：调整输入内容或改用非思考/非工具路径",
        ),
        404 => (
            "deepseek.not_found",
            false,
            "模型或端点不存在：检查模型名与 base_url（strict 需 /beta）",
        ),
        408 => (
            "deepseek.request_timeout",
            true,
            "provider 侧超时（服务端 10 分钟未开始推理会断连）：可原样重试",
        ),
        413 => (
            "deepseek.payload_too_large",
            false,
            "载荷过大：文档 ≤100MiB/≤1000 页，单请求 ≤20 文档且文字 ≤8MiB",
        ),
        429 => (
            "deepseek.rate_limited",
            true,
            "触发账号级并发/QPS 限制：退避后重试，并考虑本地限流（REQ-02）",
        ),
        500 => (
            "deepseek.server_error",
            true,
            "provider 内部错误：可退避重试",
        ),
        502 | 503 => (
            "deepseek.server_unavailable",
            true,
            "provider 网关/服务暂不可用：可退避重试",
        ),
        504 => (
            "deepseek.gateway_timeout",
            true,
            "provider 网关超时：可退避重试",
        ),
        501 | 505 => (
            "deepseek.not_implemented",
            false,
            "provider 不支持该能力：检查模型能力矩阵与 base_url",
        ),
        s if (400..500).contains(&s) => (
            "deepseek.client_error",
            false,
            "客户端错误：不可原样重试，需修正请求",
        ),
        s if (500..600).contains(&s) => (
            "deepseek.server_error",
            true,
            "provider 服务端错误：可退避重试",
        ),
        _ => (
            "deepseek.unexpected_status",
            false,
            "非预期状态码：检查代理/网关是否改写了响应",
        ),
    };
    StatusMapping {
        status,
        sub_code,
        retryable,
        hint,
    }
}

/// 截断响应体（按字符，避免切断多字节序列）。
pub fn truncate_body(body: &str) -> String {
    if body.chars().count() <= MAX_BODY_SNIPPET_CHARS {
        return body.to_string();
    }
    let mut out: String = body.chars().take(MAX_BODY_SNIPPET_CHARS).collect();
    out.push_str("...(truncated)");
    out
}

/// 400 是否因 `reasoning_content` 缺失/非法（LLM-04 自愈路径）。
pub fn body_mentions_reasoning(body: &str) -> bool {
    let lower = body.to_ascii_lowercase();
    lower.contains("reasoning_content")
        && (lower.contains("missing")
            || lower.contains("required")
            || lower.contains("must")
            || lower.contains("invalid")
            || lower.contains("not found")
            || lower.contains("expected"))
}

/// 400 是否因上下文超长（provider **不会**静默截断）。
pub fn body_mentions_context_length(body: &str) -> bool {
    let lower = body.to_ascii_lowercase();
    lower.contains("context length")
        || lower.contains("maximum context")
        || lower.contains("context_length_exceeded")
        || lower.contains("too many tokens")
        || lower.contains("reduce the length")
}

/// HTTP 状态码 → [`AgentError`]。
pub fn map_status(status: u16, body: &str, ctx: &ErrorContext) -> AgentError {
    let mapping = status_mapping(status);
    let parsed: Option<WireErrorBody> = serde_json::from_str(body).ok();
    let provider_msg = parsed
        .as_ref()
        .and_then(|b| b.message())
        .unwrap_or_else(|| truncate_body(body));
    let provider_code = parsed.as_ref().and_then(|b| b.code());

    // 400 细分：上下文超限 / reasoning_content 缺失
    if status == 400 && body_mentions_context_length(body) {
        let needed = ctx.estimated_input_tokens.unwrap_or(0);
        let limit = ctx.context_window.unwrap_or(0);
        return AgentError::ContextOverflow { needed, limit };
    }
    if status == 400 && body_mentions_reasoning(body) {
        return AgentError::llm(format!(
            "DeepSeek 拒绝请求（{}）：历史 assistant 消息缺少 reasoning_content。provider: {provider_msg}",
            ctx.model
        ))
        .with_code("deepseek.reasoning_content_missing")
        .with_hint(
            "携带 tools 时必须完整回传历史所有轮次的 reasoning_content（LLM-04）：\
             检查上下文裁剪/压缩是否丢弃了该字段（CTX-04），补齐后重试",
        )
        .mark_retryable(false);
    }

    let mut msg = format!("DeepSeek HTTP {status}（{}）：{provider_msg}", ctx.model);
    if let Some(code) = provider_code {
        msg.push_str(&format!(" [provider_code={code}]"));
    }
    AgentError::llm(msg)
        .with_code(mapping.sub_code)
        .with_hint(mapping.hint)
        .mark_retryable(mapping.retryable)
}

/// 响应体不是合法 JSON / 协议不兼容。
pub fn invalid_response(reason: impl AsRef<str>, body: &str, ctx: &ErrorContext) -> AgentError {
    AgentError::llm(format!(
        "DeepSeek 响应无法解析（{}）：{}；body: {}",
        ctx.model,
        reason.as_ref(),
        truncate_body(body)
    ))
    .with_code("deepseek.invalid_response")
    .with_hint("provider 协议可能已变更：核对官方文档并更新线协议类型（LLM-10 契约回归）")
    .mark_retryable(false)
}

/// 流在收到结束标记前中断（半包 / 服务端断连）。
pub fn stream_interrupted(ctx: &ErrorContext) -> AgentError {
    if ctx.is_partial() {
        AgentError::llm(format!(
            "DeepSeek 流在产出部分内容后中断（{}）：已产生增量输出，不可原样重试",
            ctx.model
        ))
        .with_code("deepseek.stream_interrupted_partial")
        .with_hint(
            "已收到部分 token：按 partial 结果处理（REQ-03），重试必须整轮重来并丢弃已产出内容",
        )
        .mark_retryable(false)
    } else {
        AgentError::llm(format!(
            "DeepSeek 流在首字节前中断（{}）：连接被关闭或服务端断连",
            ctx.model
        ))
        .with_code("deepseek.stream_interrupted")
        .with_hint("尚未产生输出：可原样重试；服务端 10 分钟未开始推理会主动断连")
        .mark_retryable(true)
    }
}

/// reqwest 传输层错误 → [`AgentError`]。
pub fn map_transport_error(err: &reqwest::Error, ctx: &ErrorContext) -> AgentError {
    let partial = ctx.is_partial();
    if err.is_timeout() {
        let scope = match ctx.phase() {
            ErrorPhase::Stream { .. } => "llm.stream",
            ErrorPhase::Request => "llm.request",
        };
        let after_ms = ctx.overall_ms.or(ctx.first_byte_ms).unwrap_or(0);
        return AgentError::timeout(scope, after_ms);
    }
    if err.is_connect() {
        return AgentError::llm(format!("DeepSeek 建连失败（{}）：{err}", ctx.model))
            .with_code("deepseek.connect_failed")
            .with_hint("网络/代理不可达：可退避重试")
            .mark_retryable(true);
    }
    if err.is_body() || err.is_decode() {
        let code = if partial {
            "deepseek.stream_interrupted_partial"
        } else {
            "deepseek.stream_interrupted"
        };
        return AgentError::llm(format!("DeepSeek 响应体读取失败（{}）：{err}", ctx.model))
            .with_code(code)
            .with_hint(if partial {
                "已产生部分输出：不可原样重试"
            } else {
                "尚未产生输出：可原样重试"
            })
            .mark_retryable(!partial);
    }
    AgentError::llm(format!("DeepSeek 传输错误（{}）：{err}", ctx.model))
        .with_code("deepseek.transport_error")
        .with_hint("网络抖动：可退避重试")
        .mark_retryable(!partial)
}

/// SSE 帧 JSON 解析失败。
pub fn invalid_chunk(raw: &str, ctx: &ErrorContext) -> AgentError {
    AgentError::llm(format!(
        "DeepSeek 流式分片无法解析（{}）：{}",
        ctx.model,
        truncate_body(raw)
    ))
    .with_code("deepseek.invalid_chunk")
    .with_hint("provider 流式协议可能已变更：核对官方文档（LLM-10）")
    .mark_retryable(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> ErrorContext {
        ErrorContext::new("deepseek-flash")
    }

    #[test]
    fn mapping_table_matches_documented_retryability() {
        for (status, retryable) in [
            (400u16, false),
            (401, false),
            (402, false),
            (403, false),
            (404, false),
            (408, true),
            (413, false),
            (429, true),
            (500, true),
            (502, true),
            (503, true),
            (504, true),
            (501, false),
        ] {
            let m = status_mapping(status);
            assert_eq!(m.status, status);
            assert_eq!(m.retryable, retryable, "status {status}");
            assert!(!m.sub_code.is_empty());
            assert!(!m.hint.is_empty());
        }
    }

    #[test]
    fn every_mapping_has_hint_and_code() {
        for status in [
            400u16, 401, 402, 403, 404, 408, 413, 429, 500, 504, 418, 599,
        ] {
            let e = map_status(status, "{}", &ctx());
            assert!(e.detail().and_then(|d| d.hint.as_ref()).is_some());
            assert!(e.sub_code().starts_with("deepseek."));
        }
    }

    #[test]
    fn rate_limit_is_retryable_and_balance_is_not() {
        let e = map_status(429, r#"{"error":{"message":"rate limit"}}"#, &ctx());
        assert!(e.retryable());
        assert_eq!(e.sub_code(), "deepseek.rate_limited");

        let e = map_status(
            402,
            r#"{"error":{"message":"insufficient balance"}}"#,
            &ctx(),
        );
        assert!(!e.retryable());
        assert_eq!(e.sub_code(), "deepseek.insufficient_balance");
    }

    #[test]
    fn missing_reasoning_content_is_detected_and_actionable() {
        let body = r#"{"error":{"message":"messages[2]: reasoning_content is required when tools are present","type":"invalid_request_error"}}"#;
        let e = map_status(400, body, &ctx());
        assert_eq!(e.sub_code(), "deepseek.reasoning_content_missing");
        assert!(!e.retryable());
        assert!(e.user_message().contains("reasoning_content"));
    }

    #[test]
    fn context_length_400_maps_to_context_overflow() {
        let body =
            r#"{"error":{"message":"This model's maximum context length is 1000000 tokens"}}"#;
        let c = ErrorContext {
            estimated_input_tokens: Some(1_200_000),
            context_window: Some(1_000_000),
            ..ctx()
        };
        let e = map_status(400, body, &c);
        assert!(matches!(e, AgentError::ContextOverflow { .. }));
        assert!(!e.retryable());
    }

    #[test]
    fn body_is_truncated_by_chars() {
        let body = "中".repeat(MAX_BODY_SNIPPET_CHARS + 10);
        let t = truncate_body(&body);
        assert!(t.ends_with("...(truncated)"));
        // "...(truncated)" 共 14 个字符（3 个点 + "(truncated)" 11 个）
        assert_eq!(t.chars().count(), MAX_BODY_SNIPPET_CHARS + 14);
    }

    #[test]
    fn stream_interruption_retryability_depends_on_partial() {
        let clean = ErrorContext::new("m").with_phase(ErrorPhase::Stream { partial: false });
        assert!(stream_interrupted(&clean).retryable());
        let partial = ErrorContext::new("m").with_phase(ErrorPhase::Stream { partial: true });
        let e = stream_interrupted(&partial);
        assert!(!e.retryable());
        assert_eq!(e.sub_code(), "deepseek.stream_interrupted_partial");
    }
}
