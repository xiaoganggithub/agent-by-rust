//! 请求构造：领域模型 → DeepSeek 线协议（LLM-03 / LLM-04 / LLM-08 / REQ-05 留痕）。
//!
//! 关键不变量：
//! 1. **参数必须经 [`agent_core::filter_params`] 过滤**并把 `ParamDecision` 全部回填
//!    （思考模式下 `temperature` 等静默失效 → 剔除 + 留痕，禁止静默丢弃）。
//! 2. **携带 tools 时必须完整回传历史 `reasoning_content`**（LLM-04），否则 provider 400；
//!    不带 tools 时不回传（传了被忽略且浪费 token）。
//! 3. 思考开关必须显式发送（provider 默认开启）。
//! 4. strict 工具不合规时自动降级并留痕（LLM-08）。

use std::collections::BTreeMap;

use serde_json::Value;

use agent_core::capabilities::{ModelCapabilities, ParamDecision, ParamValue, ThinkingConfig};
use agent_core::traits::llm::{ChatRequest, ToolChoice};
use agent_core::{AgentError, ContentPart, Message, ParamSet, ReasoningEffort, Result, Role};

use crate::config::DeepSeekConfig;
use crate::schema::{SchemaNote, StrictDowngrade, prepare_tools};
use crate::wire::{
    WireContent, WireContentPart, WireFileRef, WireFunctionCall, WireImageUrl, WireMessage,
    WireRequest, WireStreamOptions, WireThinking, WireToolCall, WireToolChoice,
    WireToolChoiceFunction,
};

/// 历史 assistant 消息缺少 `reasoning_content`（LLM-04 风险点）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReasoningIssue {
    /// 在 `ChatRequest.messages` 中的下标。
    pub message_index: usize,
    /// 该消息是否发起了工具调用（带 tool_calls 的缺失风险最高）。
    pub has_tool_calls: bool,
}

/// 请求计划：线协议请求体 + 全部可观测留痕。
#[derive(Debug, Clone, PartialEq)]
pub struct RequestPlan {
    pub body: WireRequest,
    /// 别名解析后的 provider 模型名。
    pub resolved_model: String,
    /// 参数过滤留痕（含生效与被剔除的）。
    pub param_decisions: Vec<ParamDecision>,
    /// 最终思考配置（可能被能力矩阵强制关闭）。
    pub thinking: ThinkingConfig,
    /// 本次请求是否承担 `reasoning_content` 回传义务。
    pub roundtrip_reasoning: bool,
    pub reasoning_issues: Vec<ReasoningIssue>,
    pub strict_applied: bool,
    pub strict_downgrade: Option<StrictDowngrade>,
    pub schema_notes: Vec<SchemaNote>,
    pub estimated_input_tokens: usize,
}

/// 构造请求计划。
pub fn build_request_plan(
    cfg: &DeepSeekConfig,
    caps: &ModelCapabilities,
    req: &ChatRequest,
    stream: bool,
) -> Result<RequestPlan> {
    // ── 1. 参数过滤（REQ-05）──────────────────────────────────────────────
    let filtered = agent_core::filter_params(&req.params, req.thinking, caps);
    let thinking = filtered.thinking;

    // ── 2. reasoning_content 回传义务（LLM-04）────────────────────────────
    let roundtrip_reasoning = req.has_tools() && caps.requires_reasoning_roundtrip_with_tools;
    let mut reasoning_issues = Vec::new();
    let mut messages = Vec::with_capacity(req.messages.len());
    for (i, m) in req.messages.iter().enumerate() {
        if roundtrip_reasoning && m.role == Role::Assistant && m.reasoning_content.is_none() {
            reasoning_issues.push(ReasoningIssue {
                message_index: i,
                has_tool_calls: !m.tool_calls.is_empty(),
            });
        }
        messages.push(to_wire_message(m, i, roundtrip_reasoning)?);
    }
    if cfg.strict_reasoning_roundtrip && !reasoning_issues.is_empty() {
        let idx = reasoning_issues
            .iter()
            .map(|i| i.message_index.to_string())
            .collect::<Vec<_>>()
            .join(",");
        return Err(AgentError::invalid_argument(
            format!("messages[{idx}].reasoning_content"),
            "携带 tools 时历史 assistant 消息必须完整回传 reasoning_content（LLM-04）",
        )
        .with_hint(
            "上下文裁剪/压缩（CTX-04）不得丢弃 assistant 消息的 reasoning_content；\
             或在不需要工具的轮次去掉 tools",
        ));
    }

    // ── 3. 工具与 strict（LLM-08）────────────────────────────────────────
    let tool_plan = prepare_tools(
        &req.tools,
        cfg.strict_tools,
        caps.supports_strict_tools,
        cfg.is_beta_endpoint(),
    );

    // ── 4. 思考开关（必须显式）────────────────────────────────────────────
    let wire_thinking = caps.supports_thinking.then(|| WireThinking {
        kind: if thinking.enabled {
            WireThinking::ENABLED.into()
        } else {
            WireThinking::DISABLED.into()
        },
    });
    let reasoning_effort = if thinking.enabled && caps.supports_reasoning_effort {
        thinking.effort.map(|e| {
            match e {
                ReasoningEffort::Low => "low",
                ReasoningEffort::High => "high",
                ReasoningEffort::Max => "max",
            }
            .to_string()
        })
    } else {
        None
    };

    // ── 5. 参数 → JSON ───────────────────────────────────────────────────
    let mut params: BTreeMap<String, Value> = BTreeMap::new();
    for (k, v) in filtered.params.iter() {
        params.insert(k.clone(), param_to_json(v));
    }

    let tool_choice = if tool_plan.tools.is_empty() {
        None
    } else {
        Some(to_tool_choice(&req.tool_choice))
    };

    let body = WireRequest {
        model: cfg.resolve_model(&req.model),
        messages,
        tools: (!tool_plan.tools.is_empty()).then_some(tool_plan.tools),
        tool_choice,
        thinking: wire_thinking,
        reasoning_effort,
        stream,
        stream_options: stream.then_some(WireStreamOptions {
            include_usage: true,
        }),
        user_id: req.metadata.user_id.clone(),
        params,
    };

    Ok(RequestPlan {
        body,
        resolved_model: cfg.resolve_model(&req.model),
        param_decisions: filtered.decisions,
        thinking,
        roundtrip_reasoning,
        reasoning_issues,
        strict_applied: tool_plan.strict_applied,
        strict_downgrade: tool_plan.downgrade,
        schema_notes: tool_plan.notes,
        estimated_input_tokens: req.estimate_input_tokens(),
    })
}

/// 领域消息 → 线协议消息。
pub fn to_wire_message(
    msg: &Message,
    index: usize,
    include_reasoning: bool,
) -> Result<WireMessage> {
    let role = match msg.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };

    if msg.role == Role::Tool && msg.tool_call_id.is_none() {
        return Err(AgentError::invalid_argument(
            format!("messages[{index}].tool_call_id"),
            "tool 角色消息必须携带 tool_call_id（provider 校验配对，缺失会 400）",
        ));
    }

    let content = to_wire_content(msg);
    let tool_calls = (!msg.tool_calls.is_empty()).then(|| {
        msg.tool_calls
            .iter()
            .map(|c| WireToolCall {
                id: c.id.clone(),
                kind: "function".into(),
                function: WireFunctionCall {
                    name: c.name.clone(),
                    // 原样回传：不做解析/重排，避免破坏 provider 的配对校验
                    arguments: c.arguments.clone(),
                },
            })
            .collect()
    });

    Ok(WireMessage {
        role: role.to_string(),
        content,
        name: msg.name.clone(),
        tool_calls,
        tool_call_id: msg.tool_call_id.clone(),
        // LLM-04：仅在承担回传义务时发送；否则省略（provider 会忽略，白占 token）
        reasoning_content: if include_reasoning {
            msg.reasoning_content.clone()
        } else {
            None
        },
    })
}

fn to_wire_content(msg: &Message) -> Option<WireContent> {
    if msg.content.is_empty() {
        // 工具结果为空时仍需给出空串（部分 provider 要求 content 字段存在）
        return if msg.role == Role::Tool {
            Some(WireContent::Text(String::new()))
        } else {
            None
        };
    }
    let all_text = msg
        .content
        .iter()
        .all(|p| matches!(p, ContentPart::Text { .. }));
    if all_text {
        return Some(WireContent::Text(msg.text_content()));
    }
    let parts = msg
        .content
        .iter()
        .map(|p| match p {
            ContentPart::Text { text } => WireContentPart::Text { text: text.clone() },
            ContentPart::Image { url, detail } => WireContentPart::ImageUrl {
                image_url: WireImageUrl {
                    url: url.clone(),
                    detail: detail.clone(),
                },
            },
            ContentPart::Document { file_id, purpose } => WireContentPart::File {
                file: WireFileRef {
                    file_id: file_id.clone(),
                    purpose: purpose.clone(),
                },
            },
        })
        .collect();
    Some(WireContent::Parts(parts))
}

fn to_tool_choice(choice: &ToolChoice) -> WireToolChoice {
    match choice {
        ToolChoice::Auto => WireToolChoice::Mode("auto".into()),
        ToolChoice::None => WireToolChoice::Mode("none".into()),
        ToolChoice::Required => WireToolChoice::Mode("required".into()),
        ToolChoice::Function(name) => WireToolChoice::Function {
            kind: "function".into(),
            function: WireToolChoiceFunction { name: name.clone() },
        },
    }
}

fn param_to_json(v: &ParamValue) -> Value {
    match v {
        ParamValue::Bool(b) => Value::Bool(*b),
        ParamValue::Int(i) => Value::from(*i),
        ParamValue::Float(f) => serde_json::Number::from_f64(*f)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        ParamValue::Str(s) => Value::String(s.clone()),
    }
}

/// 供测试与调用方复用：把 `ParamSet` 直接转成 JSON 映射（未过滤）。
pub fn params_to_json(params: &ParamSet) -> BTreeMap<String, Value> {
    params
        .iter()
        .map(|(k, v)| (k.clone(), param_to_json(v)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::defaults;
    use agent_core::ToolCall as DomainToolCall;
    use agent_core::traits::tool::{RiskLevel, SideEffect, ToolSource, ToolSpec};
    use serde_json::json;
    use std::time::Duration;

    /// 带思考内容的纯文本助手消息（`Message` 无 builder，直接填字段）。
    fn assistant_text_with_reasoning(text: &str, reasoning: &str) -> Message {
        let mut m = Message::assistant(text);
        m.reasoning_content = Some(reasoning.to_string());
        m
    }

    fn cfg() -> DeepSeekConfig {
        DeepSeekConfig::with_deepseek_defaults("https://api.deepseek.com/v1", "k")
    }

    fn caps(name: &str) -> ModelCapabilities {
        defaults::model_capabilities().remove(name).unwrap()
    }

    fn tool(name: &str) -> ToolSpec {
        ToolSpec {
            name: name.into(),
            description: "read a file".into(),
            parameters: json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }),
            side_effect: SideEffect::ReadLocal,
            risk: RiskLevel::Low,
            idempotent: true,
            default_timeout: Duration::from_secs(5),
            source: ToolSource::Builtin,
            version: "1".into(),
        }
    }

    fn assistant_with_tool_call(reasoning: Option<&str>) -> Message {
        Message::assistant_tool_calls(
            vec![DomainToolCall::new(
                "call_1",
                "read_file",
                r#"{"path":"a"}"#,
            )],
            reasoning.map(str::to_string),
        )
    }

    #[test]
    fn thinking_is_always_explicit() {
        let req = ChatRequest::new("deepseek-flash", vec![Message::user("hi")]);
        let plan = build_request_plan(&cfg(), &caps("deepseek-flash"), &req, false).unwrap();
        assert_eq!(
            plan.body.thinking.as_ref().map(|t| t.kind.as_str()),
            Some("disabled")
        );

        let req = req.with_thinking(ThinkingConfig::on(ReasoningEffort::High));
        let plan = build_request_plan(&cfg(), &caps("deepseek-flash"), &req, false).unwrap();
        assert_eq!(
            plan.body.thinking.as_ref().map(|t| t.kind.as_str()),
            Some("enabled")
        );
        assert_eq!(plan.body.reasoning_effort.as_deref(), Some("high"));
    }

    #[test]
    fn thinking_params_are_filtered_with_trace() {
        let req = ChatRequest::new("deepseek-flash", vec![Message::user("hi")])
            .with_thinking(ThinkingConfig::on(ReasoningEffort::High))
            .with_params(
                ParamSet::new()
                    .set("temperature", 0.7f64)
                    .set("presence_penalty", 0.1f64)
                    .set("max_tokens", 1024i64),
            );
        let plan = build_request_plan(&cfg(), &caps("deepseek-flash"), &req, false).unwrap();

        assert!(plan.body.params.get("temperature").is_none());
        assert!(plan.body.params.get("presence_penalty").is_none());
        assert_eq!(plan.body.params.get("max_tokens"), Some(&json!(1024)));

        let dropped: Vec<&str> = plan
            .param_decisions
            .iter()
            .filter(|d| d.applied.is_none())
            .map(|d| d.param.as_str())
            .collect();
        assert!(dropped.contains(&"temperature"));
        assert!(dropped.contains(&"presence_penalty"));
        for d in &plan.param_decisions {
            if d.param == "temperature" {
                assert_eq!(
                    d.drop_reason,
                    Some(agent_core::ParamDropReason::IgnoredWhenThinking)
                );
            }
            assert!(d.requested.is_some(), "留痕必须含原始期望值");
        }
    }

    #[test]
    fn params_survive_when_thinking_is_off() {
        let req = ChatRequest::new("deepseek-flash", vec![Message::user("hi")])
            .with_params(ParamSet::new().set("temperature", 0.7f64));
        let plan = build_request_plan(&cfg(), &caps("deepseek-flash"), &req, false).unwrap();
        assert_eq!(plan.body.params.get("temperature"), Some(&json!(0.7)));
    }

    #[test]
    fn reasoning_content_is_round_tripped_when_tools_present() {
        let req = ChatRequest::new(
            "deepseek-flash",
            vec![
                Message::user("read a"),
                assistant_with_tool_call(Some("step 1: need the file")),
                Message::tool_result("call_1", "content"),
                // 未实际调用工具的轮次也必须回传
                assistant_text_with_reasoning("done", "step 2: nothing to call"),
                Message::user("again"),
            ],
        )
        .with_tools(vec![tool("read_file")]);

        let plan = build_request_plan(&cfg(), &caps("deepseek-flash"), &req, false).unwrap();
        assert!(plan.roundtrip_reasoning);
        assert!(plan.reasoning_issues.is_empty());
        assert_eq!(
            plan.body.messages[1].reasoning_content.as_deref(),
            Some("step 1: need the file")
        );
        assert_eq!(
            plan.body.messages[3].reasoning_content.as_deref(),
            Some("step 2: nothing to call")
        );
        // tool 结果消息不带 reasoning_content
        assert!(plan.body.messages[2].reasoning_content.is_none());
    }

    #[test]
    fn reasoning_content_is_omitted_without_tools() {
        let req = ChatRequest::new(
            "deepseek-flash",
            vec![
                Message::user("hi"),
                assistant_with_tool_call(Some("thinking")),
            ],
        );
        let plan = build_request_plan(&cfg(), &caps("deepseek-flash"), &req, false).unwrap();
        assert!(!plan.roundtrip_reasoning);
        assert!(plan.body.messages[1].reasoning_content.is_none());
    }

    #[test]
    fn missing_reasoning_is_recorded_and_can_be_prevented() {
        let mut c = cfg();
        let req = ChatRequest::new(
            "deepseek-flash",
            vec![Message::user("hi"), assistant_with_tool_call(None)],
        )
        .with_tools(vec![tool("read_file")]);

        let plan = build_request_plan(&c, &caps("deepseek-flash"), &req, false).unwrap();
        assert_eq!(plan.reasoning_issues.len(), 1);
        assert!(plan.reasoning_issues[0].has_tool_calls);

        c.strict_reasoning_roundtrip = true;
        let err = build_request_plan(&c, &caps("deepseek-flash"), &req, false).unwrap_err();
        assert_eq!(err.code(), "invalid_argument");
        assert!(err.user_message().contains("reasoning_content"));
    }

    #[test]
    fn tool_message_without_id_is_rejected_early() {
        let mut m = Message::text(Role::Tool, "x");
        m.tool_call_id = None;
        let req = ChatRequest::new("deepseek-flash", vec![m]);
        let err = build_request_plan(&cfg(), &caps("deepseek-flash"), &req, false).unwrap_err();
        assert_eq!(err.code(), "invalid_argument");
    }

    #[test]
    fn tool_choice_is_only_sent_with_tools() {
        let req = ChatRequest::new("deepseek-flash", vec![Message::user("hi")])
            .with_tool_choice(ToolChoice::Required);
        let plan = build_request_plan(&cfg(), &caps("deepseek-flash"), &req, false).unwrap();
        assert!(plan.body.tool_choice.is_none());
        assert!(plan.body.tools.is_none());

        let req = req.with_tools(vec![tool("read_file")]);
        let plan = build_request_plan(&cfg(), &caps("deepseek-flash"), &req, false).unwrap();
        assert_eq!(
            plan.body.tool_choice,
            Some(WireToolChoice::Mode("required".into()))
        );

        let req = req.with_tool_choice(ToolChoice::Function("read_file".into()));
        let plan = build_request_plan(&cfg(), &caps("deepseek-flash"), &req, false).unwrap();
        let v = serde_json::to_value(plan.body.tool_choice.unwrap()).unwrap();
        assert_eq!(v["function"]["name"], json!("read_file"));
    }

    #[test]
    fn stream_requests_ask_for_usage() {
        let req = ChatRequest::new("deepseek-flash", vec![Message::user("hi")]);
        let plan = build_request_plan(&cfg(), &caps("deepseek-flash"), &req, true).unwrap();
        assert!(plan.body.stream);
        assert_eq!(
            plan.body.stream_options,
            Some(WireStreamOptions {
                include_usage: true
            })
        );
        let plan = build_request_plan(&cfg(), &caps("deepseek-flash"), &req, false).unwrap();
        assert!(plan.body.stream_options.is_none());
    }

    #[test]
    fn alias_is_resolved_in_body() {
        let req = ChatRequest::new("deepseek-v4-flash", vec![Message::user("hi")]);
        let plan = build_request_plan(&cfg(), &caps("deepseek-flash"), &req, false).unwrap();
        assert_eq!(plan.body.model, "deepseek-flash");
    }

    #[test]
    fn multimodal_content_uses_parts() {
        let mut m = Message::user("look");
        m.content.push(ContentPart::Image {
            url: "https://x/y.png".into(),
            detail: Some("high".into()),
        });
        m.content.push(ContentPart::Document {
            file_id: "file_1".into(),
            purpose: Some("user_data".into()),
        });
        let req = ChatRequest::new("deepseek-flash", vec![m]);
        let plan = build_request_plan(&cfg(), &caps("deepseek-flash"), &req, false).unwrap();
        let v = serde_json::to_value(&plan.body.messages[0]).unwrap();
        let parts = v["content"].as_array().unwrap();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[1]["type"], json!("image_url"));
        assert_eq!(parts[1]["image_url"]["detail"], json!("high"));
        assert_eq!(parts[2]["type"], json!("file"));
        assert_eq!(parts[2]["file"]["file_id"], json!("file_1"));
    }

    #[test]
    fn strict_downgrade_is_recorded_when_endpoint_is_not_beta() {
        let mut c = cfg();
        c.strict_tools = true;
        let req = ChatRequest::new("deepseek-flash", vec![Message::user("hi")])
            .with_tools(vec![tool("read_file")]);
        let plan = build_request_plan(&c, &caps("deepseek-flash"), &req, false).unwrap();
        assert!(!plan.strict_applied);
        assert_eq!(
            plan.strict_downgrade,
            Some(StrictDowngrade::BetaEndpointMissing)
        );
    }
}
