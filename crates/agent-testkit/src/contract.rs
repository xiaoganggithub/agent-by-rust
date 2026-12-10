//! DeepSeek 请求契约校验（把「事实基线」变成可断言的测试辅助）。
//!
//! 事实（附录 A.1）：**携带 tools 时必须完整回传历史 `reasoning_content`，否则 provider 返回 400**。
//! 该规则无法在 provider 侧 mock，只能在测试里对「发出去的请求体」断言，因此放在 testkit。

use agent_core::error::{AgentError, Result};
use serde_json::Value;

/// 一处契约违规。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContractViolation {
    /// 违规项的 JSON 路径。
    pub path: String,
    pub message: String,
}

/// 校验 Chat Completions 请求体。
///
/// 返回全部违规项（空表示合规）。
pub fn check_chat_request(body: &Value) -> Vec<ContractViolation> {
    let mut out = Vec::new();
    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        out.push(ContractViolation {
            path: "messages".into(),
            message: "请求体缺少 messages 数组".into(),
        });
        return out;
    };

    let has_tools = body
        .get("tools")
        .and_then(Value::as_array)
        .map(|t| !t.is_empty())
        .unwrap_or(false);

    for (i, msg) in messages.iter().enumerate() {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or_default();
        let tool_calls = msg.get("tool_calls").and_then(Value::as_array);
        let has_tool_calls = tool_calls.map(|t| !t.is_empty()).unwrap_or(false);

        if role == "assistant" && has_tool_calls && has_tools {
            let reasoning = msg.get("reasoning_content").and_then(Value::as_str);
            if reasoning.is_none() {
                out.push(ContractViolation {
                    path: format!("messages[{i}].reasoning_content"),
                    message: "携带 tools 时，含 tool_calls 的助手消息必须回传 reasoning_content，否则 provider 返回 400".into(),
                });
            } else if reasoning.map(str::is_empty).unwrap_or(false) {
                out.push(ContractViolation {
                    path: format!("messages[{i}].reasoning_content"),
                    message: "reasoning_content 被裁剪为空串，等价于丢失，会触发 400".into(),
                });
            }
        }

        if role == "tool" && msg.get("tool_call_id").and_then(Value::as_str).is_none() {
            out.push(ContractViolation {
                path: format!("messages[{i}].tool_call_id"),
                message: "工具结果消息必须携带 tool_call_id".into(),
            });
        }

        if has_tool_calls {
            for (j, call) in tool_calls.into_iter().flatten().enumerate() {
                if call.get("id").and_then(Value::as_str).is_none() {
                    out.push(ContractViolation {
                        path: format!("messages[{i}].tool_calls[{j}].id"),
                        message: "tool_calls 必须原样带回 provider 分配的 id".into(),
                    });
                }
            }
        }
    }

    out
}

/// 断言请求体合规，违规时返回带全部细节的错误。
pub fn assert_chat_request(body: &Value) -> Result<()> {
    let violations = check_chat_request(body);
    if violations.is_empty() {
        return Ok(());
    }
    let detail = violations
        .iter()
        .map(|v| format!("{}: {}", v.path, v.message))
        .collect::<Vec<_>>()
        .join("; ");
    Err(AgentError::invalid_argument("chat_request", detail))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn body_with_tools(messages: Value) -> Value {
        json!({
            "model": "deepseek-flash",
            "messages": messages,
            "tools": [{ "type": "function", "function": { "name": "read_file" } }]
        })
    }

    #[test]
    fn missing_reasoning_content_with_tools_is_a_violation() {
        let body = body_with_tools(json!([
            { "role": "user", "content": "hi" },
            { "role": "assistant", "tool_calls": [{ "id": "c1", "function": { "name": "read_file", "arguments": "{}" } }] }
        ]));
        let v = check_chat_request(&body);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].path, "messages[1].reasoning_content");
        assert!(assert_chat_request(&body).is_err());
    }

    #[test]
    fn empty_reasoning_content_is_also_a_violation() {
        let body = body_with_tools(json!([
            { "role": "assistant", "reasoning_content": "", "tool_calls": [{ "id": "c1" }] }
        ]));
        let v = check_chat_request(&body);
        assert_eq!(v.len(), 1);
        assert!(v[0].message.contains("裁剪"));
    }

    #[test]
    fn compliant_request_passes() {
        let body = body_with_tools(json!([
            { "role": "user", "content": "hi" },
            { "role": "assistant", "reasoning_content": "step 1", "tool_calls": [{ "id": "c1", "function": { "name": "read_file", "arguments": "{}" } }] },
            { "role": "tool", "tool_call_id": "c1", "content": "ok" }
        ]));
        assert!(check_chat_request(&body).is_empty());
        assert!(assert_chat_request(&body).is_ok());
    }

    #[test]
    fn without_tools_reasoning_content_is_not_required() {
        let body = json!({
            "messages": [
                { "role": "assistant", "tool_calls": [{ "id": "c1" }] }
            ]
        });
        assert!(check_chat_request(&body).is_empty());
    }

    #[test]
    fn tool_message_without_call_id_and_missing_messages_are_reported() {
        let body = body_with_tools(json!([{ "role": "tool", "content": "ok" }]));
        let v = check_chat_request(&body);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].path, "messages[0].tool_call_id");

        let v = check_chat_request(&json!({ "model": "x" }));
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].path, "messages");
    }
}
