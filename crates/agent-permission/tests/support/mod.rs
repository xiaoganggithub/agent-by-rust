//! 测试公用件：脱敏器、事件收集器、审批通道桩。
#![allow(dead_code, clippy::expect_used, clippy::unwrap_used)]

use std::sync::{Arc, Mutex};

use agent_core::cancel::CancelToken;
use agent_core::error::Result;
use agent_core::event::{AgentEvent, EventKind, EventSink, Redactor};
use agent_core::traits::permission::{ApprovalChannel, ApprovalOutcome, ApprovalRequest};
use agent_core::traits::tool::ToolSpec;
use serde_json::Value;

/// 测试用密钥值。
pub const SECRET: &str = "sk-live-ABCDEF0123456789";

/// 脱敏器：按敏感键名与 `sk-` 前缀令牌脱敏。
#[derive(Debug, Default)]
pub struct KeyRedactor;

const SENSITIVE_KEYS: [&str; 7] = [
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "authorization",
    "credential",
];

impl KeyRedactor {
    fn is_sensitive_key(key: &str) -> bool {
        let k = key.to_ascii_lowercase();
        SENSITIVE_KEYS.iter().any(|s| k.contains(s))
    }

    fn mask_tokens(text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let bytes: Vec<char> = text.chars().collect();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == 's' && i + 2 < bytes.len() && bytes[i + 1] == 'k' && bytes[i + 2] == '-'
            {
                out.push_str("[REDACTED]");
                i += 3;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == '-' || bytes[i] == '_')
                {
                    i += 1;
                }
            } else {
                out.push(bytes[i]);
                i += 1;
            }
        }
        out
    }
}

impl Redactor for KeyRedactor {
    fn redact_value(&self, value: &mut Value) {
        match value {
            Value::Object(map) => {
                for (key, child) in map.iter_mut() {
                    if Self::is_sensitive_key(key) {
                        *child = Value::String("[REDACTED]".into());
                    } else {
                        self.redact_value(child);
                    }
                }
            }
            Value::Array(items) => {
                for item in items {
                    self.redact_value(item);
                }
            }
            Value::String(s) => {
                *s = Self::mask_tokens(s);
            }
            _ => {}
        }
    }

    fn redact_str(&self, s: &str) -> String {
        Self::mask_tokens(s)
    }
}

/// 收集事件（测试用）。
#[derive(Debug, Default)]
pub struct CollectingSink {
    events: Mutex<Vec<AgentEvent>>,
}

impl CollectingSink {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn events(&self) -> Vec<AgentEvent> {
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn kinds(&self) -> Vec<EventKind> {
        self.events().into_iter().map(|e| e.kind).collect()
    }

    pub fn payloads(&self) -> Vec<Value> {
        self.events().into_iter().map(|e| e.payload).collect()
    }

    pub fn count(&self, kind: &EventKind) -> usize {
        self.kinds().iter().filter(|k| *k == kind).count()
    }
}

impl EventSink for CollectingSink {
    fn emit(&self, event: AgentEvent) {
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(event);
    }
}

/// 固定审批结果的通道桩。
#[derive(Debug)]
pub struct ScriptedChannel {
    outcome: Mutex<Option<ApprovalOutcome>>,
    seen: Mutex<Vec<ApprovalRequest>>,
}

impl ScriptedChannel {
    pub fn new(outcome: ApprovalOutcome) -> Arc<Self> {
        Arc::new(Self {
            outcome: Mutex::new(Some(outcome)),
            seen: Mutex::new(Vec::new()),
        })
    }

    /// 永不响应（用于超时测试）。
    pub fn never() -> Arc<Self> {
        Arc::new(Self {
            outcome: Mutex::new(None),
            seen: Mutex::new(Vec::new()),
        })
    }

    pub fn requests(&self) -> Vec<ApprovalRequest> {
        self.seen.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

#[async_trait::async_trait]
impl ApprovalChannel for ScriptedChannel {
    async fn ask(&self, request: ApprovalRequest, cancel: CancelToken) -> Result<ApprovalOutcome> {
        self.seen
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(request);
        let outcome = {
            self.outcome
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
        };
        match outcome {
            Some(outcome) => Ok(outcome),
            None => {
                cancel.cancelled().await;
                Ok(ApprovalOutcome::Timeout)
            }
        }
    }
}

/// 构造权限请求（预览已脱敏）。
pub fn build_request(
    tool: ToolSpec,
    arguments: Value,
    session_id: Option<&str>,
) -> agent_core::traits::permission::PermissionRequest {
    let preview = agent_permission::render_preview(&arguments, &KeyRedactor, 4096);
    agent_core::traits::permission::PermissionRequest {
        tool,
        arguments,
        arguments_preview: preview.text,
        ids: agent_core::event::EventContext::default(),
        task_id: Some("task-1".into()),
        session_id: session_id.map(|s| s.to_string()),
    }
}
