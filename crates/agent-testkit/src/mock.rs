//! 可脚本化 mock HTTP 服务（基于 wiremock）。
//!
//! 覆盖 INF-06 的「可编排响应序列 + 错误注入」：
//! - 按调用顺序返回不同响应（脚本序列），脚本耗尽后返回显式的 `mock_script_exhausted`。
//! - 注入 429 / 500 / 402（余额不足）/ 403（安全策略拒绝）/ 404 / 504 / 400。
//! - 注入延迟（配合客户端超时验证超时路径）。
//! - 记录收到的请求（用于断言 `reasoning_content` 回传等契约）。
//!
//! 真正的「半包断连 / 分片间隔 / 永不响应」由 [`crate::raw::RawServer`] 提供。

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use agent_core::error::{AgentError, Result};
use serde_json::{Value, json};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

use crate::sse::SseScript;

/// Chat Completions 路径。
pub const CHAT_COMPLETIONS_PATH: &str = "/chat/completions";

/// 可注入的错误场景。
#[derive(Debug, Clone, PartialEq)]
pub enum MockError {
    /// 429 限流（账号级并发/QPS 超限）。可重试。
    RateLimited { retry_after_s: Option<u64> },
    /// 402 余额不足。**不可重试**，需先充值。
    InsufficientBalance,
    /// 403 安全策略拒绝。不可重试。
    SafetyRejected { reason: String },
    /// 404 无可用内容（如 Search/Fetch 无结果）。
    NotFound,
    /// 400 参数被拒（如缺 `reasoning_content`、上下文超长）。
    BadRequest { message: String },
    /// 500 服务端错误。可重试。
    ServerError,
    /// 504 网关超时。可重试。
    GatewayTimeout,
}

impl MockError {
    pub fn status(&self) -> u16 {
        match self {
            Self::RateLimited { .. } => 429,
            Self::InsufficientBalance => 402,
            Self::SafetyRejected { .. } => 403,
            Self::NotFound => 404,
            Self::BadRequest { .. } => 400,
            Self::ServerError => 500,
            Self::GatewayTimeout => 504,
        }
    }

    /// 稳定错误码（供测试断言与指标聚合）。
    pub fn code(&self) -> &'static str {
        match self {
            Self::RateLimited { .. } => "rate_limit_exceeded",
            Self::InsufficientBalance => "insufficient_balance",
            Self::SafetyRejected { .. } => "safety_rejected",
            Self::NotFound => "not_found",
            Self::BadRequest { .. } => "invalid_request_error",
            Self::ServerError => "internal_server_error",
            Self::GatewayTimeout => "gateway_timeout",
        }
    }

    /// 是否可重试（对齐附录 A.2：408/429/5xx 可重试，402 先充值，其余 4xx 不重试）。
    pub fn retryable(&self) -> bool {
        matches!(
            self,
            Self::RateLimited { .. } | Self::ServerError | Self::GatewayTimeout
        )
    }

    /// provider 风格错误体。
    pub fn body(&self) -> Value {
        let message = match self {
            Self::RateLimited { .. } => "rate limit exceeded".to_string(),
            Self::InsufficientBalance => "insufficient balance, please recharge".to_string(),
            Self::SafetyRejected { reason } => {
                format!("request rejected by safety policy: {reason}")
            }
            Self::NotFound => "no available content".to_string(),
            Self::BadRequest { message } => message.clone(),
            Self::ServerError => "internal server error".to_string(),
            Self::GatewayTimeout => "upstream timeout".to_string(),
        };
        json!({
            "error": {
                "message": message,
                "type": self.code(),
                "param": Value::Null,
                "code": self.code(),
            }
        })
    }

    fn headers(&self) -> Vec<(String, String)> {
        match self {
            Self::RateLimited {
                retry_after_s: Some(secs),
            } => vec![("retry-after".into(), secs.to_string())],
            _ => Vec::new(),
        }
    }
}

/// 一条脚本化响应。
#[derive(Debug, Clone, PartialEq)]
pub enum MockReply {
    /// JSON 响应。
    Json { status: u16, body: Value },
    /// 错误注入。
    Error(MockError),
    /// SSE 响应（一次性返回完整流，不含分片间隔）。
    Sse { script: SseScript },
    /// 先延迟再返回。
    Delay { ms: u64, then: Box<MockReply> },
}

impl MockReply {
    pub fn ok_json(body: Value) -> Self {
        Self::Json { status: 200, body }
    }

    pub fn error(err: MockError) -> Self {
        Self::Error(err)
    }

    pub fn sse(script: SseScript) -> Self {
        Self::Sse { script }
    }

    pub fn delayed(ms: u64, then: MockReply) -> Self {
        Self::Delay {
            ms,
            then: Box::new(then),
        }
    }

    fn to_template(&self) -> ResponseTemplate {
        match self {
            Self::Json { status, body } => {
                ResponseTemplate::new(*status).set_body_json(body.clone())
            }
            Self::Error(err) => {
                let mut t = ResponseTemplate::new(err.status()).set_body_json(err.body());
                for (k, v) in err.headers() {
                    t = t.insert_header(k, v);
                }
                t
            }
            Self::Sse { script } => ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .insert_header("cache-control", "no-cache")
                .set_body_string(script.render()),
            Self::Delay { ms, then } => then.to_template().set_delay(Duration::from_millis(*ms)),
        }
    }
}

/// 收到的请求快照。
#[derive(Debug, Clone, PartialEq)]
pub struct RequestRecord {
    pub method: String,
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl RequestRecord {
    pub fn json(&self) -> Result<Value> {
        serde_json::from_slice(&self.body).map_err(|e| {
            AgentError::invalid_argument("request.body", format!("请求体不是合法 JSON：{e}"))
        })
    }
}

struct ScriptedResponder {
    steps: Vec<MockReply>,
    calls: AtomicU64,
}

impl Respond for ScriptedResponder {
    fn respond(&self, _request: &Request) -> ResponseTemplate {
        let idx = self.calls.fetch_add(1, Ordering::SeqCst) as usize;
        match self.steps.get(idx) {
            Some(reply) => reply.to_template(),
            None => ResponseTemplate::new(500).set_body_json(json!({
                "error": {
                    "message": format!("mock script exhausted at call #{idx}"),
                    "type": "mock_script_exhausted",
                    "code": "mock_script_exhausted",
                }
            })),
        }
    }
}

/// 可脚本化的 mock LLM 服务。
pub struct MockLlmServer {
    server: MockServer,
}

impl fmt::Debug for MockLlmServer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MockLlmServer")
            .field("uri", &self.server.uri())
            .finish()
    }
}

impl MockLlmServer {
    pub async fn start() -> Self {
        Self {
            server: MockServer::start().await,
        }
    }

    /// 基础地址（`http://127.0.0.1:<port>`）。
    pub fn uri(&self) -> String {
        self.server.uri()
    }

    /// `{uri}/chat/completions`
    pub fn chat_completions_url(&self) -> String {
        format!("{}{CHAT_COMPLETIONS_PATH}", self.uri())
    }

    /// 为 `POST <path>` 挂载脚本序列（按调用顺序）。
    pub async fn script(&self, http_path: &str, steps: Vec<MockReply>) {
        let responder = ScriptedResponder {
            steps,
            calls: AtomicU64::new(0),
        };
        Mock::given(method("POST"))
            .and(path(http_path))
            .respond_with(responder)
            .mount(&self.server)
            .await;
    }

    /// 为 Chat Completions 挂载脚本序列。
    pub async fn script_chat(&self, steps: Vec<MockReply>) {
        self.script(CHAT_COMPLETIONS_PATH, steps).await;
    }

    /// 固定 JSON 响应。
    pub async fn mount_json(&self, http_path: &str, status: u16, body: Value) {
        Mock::given(method("POST"))
            .and(path(http_path))
            .respond_with(ResponseTemplate::new(status).set_body_json(body))
            .mount(&self.server)
            .await;
    }

    /// 固定错误响应。
    pub async fn mount_error(&self, http_path: &str, err: MockError) {
        self.script(http_path, vec![MockReply::error(err)]).await;
    }

    /// 收到的全部请求（按到达顺序）。
    pub async fn received_requests(&self) -> Vec<RequestRecord> {
        self.server
            .received_requests()
            .await
            .unwrap_or_default()
            .into_iter()
            .map(|r| RequestRecord {
                method: r.method.to_string(),
                url: r.url.to_string(),
                headers: r
                    .headers
                    .iter()
                    .map(|(k, v)| {
                        (
                            k.as_str().to_string(),
                            v.to_str().unwrap_or_default().to_string(),
                        )
                    })
                    .collect(),
                body: r.body.clone(),
            })
            .collect()
    }

    /// 清空已挂载的 mock 与请求记录。
    pub async fn reset(&self) {
        self.server.reset().await;
    }
}

/// 便捷：单个非流式 Chat Completions 成功响应体。
pub fn chat_completion_body(content: &str, usage: Option<Value>) -> Value {
    json!({
        "id": "chatcmpl-testkit",
        "object": "chat.completion",
        "model": "deepseek-flash",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": content },
            "finish_reason": "stop"
        }],
        "usage": usage.unwrap_or(json!({
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "prompt_cache_hit_tokens": 8,
            "prompt_cache_miss_tokens": 2
        })),
    })
}

/// 便捷：带 tool_calls 的助手响应体。
pub fn tool_call_body(reasoning_content: &str, id: &str, name: &str, arguments: &str) -> Value {
    json!({
        "id": "chatcmpl-testkit",
        "object": "chat.completion",
        "model": "deepseek-flash",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": Value::Null,
                "reasoning_content": reasoning_content,
                "tool_calls": [{
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": arguments }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })
}

/// 构造一个共享的 `Arc<MockLlmServer>`（多个测试任务共用时方便）。
pub async fn shared_server() -> Arc<MockLlmServer> {
    Arc::new(MockLlmServer::start().await)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_statuses_codes_and_retryability() {
        assert_eq!(
            MockError::RateLimited {
                retry_after_s: None
            }
            .status(),
            429
        );
        assert_eq!(MockError::InsufficientBalance.status(), 402);
        assert_eq!(
            MockError::SafetyRejected { reason: "x".into() }.status(),
            403
        );
        assert_eq!(MockError::ServerError.status(), 500);
        assert!(
            MockError::RateLimited {
                retry_after_s: None
            }
            .retryable()
        );
        assert!(!MockError::InsufficientBalance.retryable());
        assert!(!MockError::SafetyRejected { reason: "x".into() }.retryable());
        assert!(MockError::GatewayTimeout.retryable());
    }

    #[test]
    fn error_body_is_provider_shaped() {
        let body = MockError::InsufficientBalance.body();
        assert_eq!(body["error"]["code"], "insufficient_balance");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("recharge")
        );
    }

    #[test]
    fn reply_helpers_build_expected_shapes() {
        let body = chat_completion_body("hi", None);
        assert_eq!(body["choices"][0]["message"]["content"], "hi");
        let tc = tool_call_body("think", "call_1", "read_file", "{}");
        assert_eq!(tc["choices"][0]["message"]["reasoning_content"], "think");
        assert_eq!(
            tc["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "read_file"
        );
    }
}
