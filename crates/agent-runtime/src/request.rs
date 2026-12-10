//! 请求管线（REQ-01 / REQ-03 / REQ-04 / REQ-05）。
//!
//! 统一入口：`AssembledContext` → 参数决策 → `ChatRequest` → 发送（超时/取消/重试）→ 事件 + 账本。
//! 业务层**不得**绕过本管线直接持有 `LlmClient`（否则限流/记账/事件会出现旁路）。

use std::collections::BTreeMap;
use std::sync::Arc;

use agent_core::cancel::CancelToken;
use agent_core::capabilities::{FilteredParams, ParamSet, ThinkingConfig, filter_params};
use agent_core::error::{AgentError, Result};
use agent_core::event::{EventContext, EventKind};
use agent_core::ids::{Clock, RandomSource};
use agent_core::message::{Message, Role};
use agent_core::pricing::{CostEntry, PriceTable};
use agent_core::traits::context::AssembledContext;
use agent_core::traits::llm::{ChatRequest, ChatResponse, LlmClient, RequestMetadata, ToolChoice};

use crate::config::RequestConfig;
use crate::cost::{beijing_date_string, beijing_price_tier, token_cost};
use crate::events::{
    EVT_LLM_RETRY_SCHEDULED, EVT_PRICING_MISSING, ErrorPayload, EventPublisher,
    LlmRequestFinishedPayload, LlmRequestStartedPayload, LlmRetryPayload, PricingMissingPayload,
    custom_kind,
};
use crate::params::ParamLayer;
use crate::stream::collect_stream;

/// 管线输入。
#[derive(Debug, Clone)]
pub struct PipelineRequest {
    pub model: String,
    /// 请求用途（成本归因 + 参数档位选择）。
    pub purpose: String,
    pub context: AssembledContext,
    /// 期望参数（未过滤）。
    pub params: ParamSet,
    pub thinking: ThinkingConfig,
    pub tool_choice: ToolChoice,
    /// 参数来源层（解析链留痕）。
    pub param_sources: BTreeMap<String, ParamLayer>,
    pub ids: EventContext,
    pub session_id: Option<String>,
    /// provider 侧隔离键（内容安全 / KVCache / 调度隔离）。
    pub user_id: Option<String>,
    pub stream: bool,
    pub emit_deltas: bool,
}

impl PipelineRequest {
    pub fn new(
        model: impl Into<String>,
        purpose: impl Into<String>,
        context: AssembledContext,
    ) -> Self {
        Self {
            model: model.into(),
            purpose: purpose.into(),
            context,
            params: ParamSet::new(),
            thinking: ThinkingConfig::default(),
            tool_choice: ToolChoice::Auto,
            param_sources: BTreeMap::new(),
            ids: EventContext::default(),
            session_id: None,
            user_id: None,
            stream: false,
            emit_deltas: false,
        }
    }

    pub fn with_params(mut self, params: ParamSet, thinking: ThinkingConfig) -> Self {
        self.params = params;
        self.thinking = thinking;
        self
    }

    pub fn with_tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = choice;
        self
    }

    pub fn with_ids(mut self, ids: EventContext) -> Self {
        self.ids = ids;
        self
    }
}

/// 管线输出。
#[derive(Debug, Clone)]
pub struct PipelineOutput {
    /// 实际发出的请求（参数已过滤）。
    pub request: ChatRequest,
    pub response: ChatResponse,
    pub filtered: FilteredParams,
    pub attempts: u32,
    pub duration_ms: i64,
    /// 成本条目（价目缺失时 `token_cost_micro_cny` 为 0 且 `pricing_missing` 为真）。
    pub cost: CostEntry,
    pub pricing_missing: bool,
}

/// 请求管线。
#[derive(Clone)]
pub struct RequestPipeline {
    llm: Arc<dyn LlmClient>,
    events: EventPublisher,
    clock: Arc<dyn Clock>,
    random: Arc<dyn RandomSource>,
    prices: PriceTable,
    config: RequestConfig,
}

impl std::fmt::Debug for RequestPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestPipeline")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl RequestPipeline {
    pub fn new(
        llm: Arc<dyn LlmClient>,
        events: EventPublisher,
        clock: Arc<dyn Clock>,
        random: Arc<dyn RandomSource>,
        prices: PriceTable,
        config: RequestConfig,
    ) -> Self {
        Self {
            llm,
            events,
            clock,
            random,
            prices,
            config,
        }
    }

    pub fn config(&self) -> &RequestConfig {
        &self.config
    }

    /// 执行一次请求：参数决策 → 发送 → 事件 → 记账。
    pub async fn execute(
        &self,
        req: PipelineRequest,
        cancel: CancelToken,
    ) -> Result<PipelineOutput> {
        // 1. 能力矩阵（未知模型必须显式失败，禁止静默降级）
        let caps = self.llm.capabilities(&req.model).ok_or_else(|| {
            AgentError::config(format!(
                "模型 `{}` 的能力矩阵未知，无法做参数决策（禁止静默降级）",
                req.model
            ))
            .with_code("runtime.unknown_model")
        })?;

        if !req.context.tools.is_empty() && !caps.usable_for_tools() {
            return Err(
                AgentError::llm(format!("模型 `{}` 不支持工具调用", req.model))
                    .with_code("runtime.tools_unsupported"),
            );
        }

        // 2. 参数动态决策（REQ-05）：能力过滤 + 留痕
        let filtered = filter_params(&req.params, req.thinking, &caps);

        let request = ChatRequest::new(req.model.clone(), req.context.messages.clone())
            .with_tools(req.context.tools.clone())
            .with_tool_choice(req.tool_choice.clone())
            .with_params(filtered.params.clone())
            .with_thinking(filtered.thinking)
            .streaming(req.stream)
            .with_metadata(RequestMetadata {
                trace_id: req.ids.trace_id,
                turn_id: req.ids.turn_id,
                task_id: req.ids.task_id,
                step_id: req.ids.step_id,
                purpose: req.purpose.clone(),
                user_id: req.user_id.clone(),
            });

        // 3. reasoning_content 回传校验（LLM-04：缺失会导致 provider 400）
        let missing = verify_reasoning_roundtrip(&request);
        let roundtrip_ok = missing.is_empty();
        if !roundtrip_ok {
            let err = AgentError::llm(format!(
                "携带 tools 时历史助手消息缺少 reasoning_content（消息下标：{missing:?}），provider 会返回 400"
            ))
            .with_code("runtime.reasoning_roundtrip_violation")
            .with_hint("裁剪历史时必须保留带 tool_calls 助手消息的 reasoning_content");
            self.events.emit(
                EventKind::Error,
                &req.ids,
                ErrorPayload::from_error(&err, "request.reasoning_roundtrip"),
            );
            if self.config.enforce_reasoning_roundtrip {
                return Err(err);
            }
        }

        // 4. 请求开始事件（含参数决策留痕）
        let started_ms = self.clock.now_ms();
        self.events.emit(
            EventKind::LlmRequestStarted,
            &req.ids,
            LlmRequestStartedPayload {
                model: req.model.clone(),
                provider: self.llm.provider().to_string(),
                purpose: req.purpose.clone(),
                stream: req.stream,
                thinking: filtered.thinking,
                tool_choice: format!("{:?}", req.tool_choice),
                tools: request.tools.iter().map(|t| t.name.clone()).collect(),
                message_count: request.messages.len(),
                estimated_input_tokens: request.estimate_input_tokens(),
                prefix_fingerprint: req.context.prefix_fingerprint.clone(),
                param_decisions: filtered.decisions.clone(),
                param_sources: req.param_sources.clone(),
                reasoning_roundtrip_ok: roundtrip_ok,
            },
        );

        // 5. 发送（超时 + 取消 + 重试）
        let max_attempts = self.config.retry.max_attempts.max(1);
        let mut attempt: u32 = 0;
        let response = loop {
            attempt += 1;
            let call_cancel = cancel.child();
            let fut = async {
                if req.stream {
                    let stream = self.llm.stream(request.clone(), call_cancel);
                    let assembled =
                        collect_stream(stream, &self.events, &req.ids, req.emit_deltas).await?;
                    Ok(ChatResponse {
                        model: request.model.clone(),
                        message: assembled.message,
                        usage: assembled.usage,
                        finish_reason: assembled.finish_reason,
                        param_decisions: Vec::new(),
                        request_id: None,
                    })
                } else {
                    self.llm.complete(request.clone(), call_cancel).await
                }
            };

            let outcome = cancel
                .run_with_deadline(fut, self.config.overall_timeout, "llm.request")
                .await;

            let err = match outcome {
                Ok(Ok(resp)) => break resp,
                Ok(Err(e)) => e,
                Err(e) => e,
            };

            if cancel.is_cancelled() || err.is_cancelled() {
                self.events.emit(
                    EventKind::Error,
                    &req.ids,
                    ErrorPayload::from_error(&err, "llm.request"),
                );
                return Err(err);
            }

            if attempt < max_attempts && err.retryable() {
                let delay = self.config.retry.delay_for(attempt, self.random.as_ref());
                self.events.emit(
                    custom_kind(EVT_LLM_RETRY_SCHEDULED),
                    &req.ids,
                    LlmRetryPayload {
                        attempt,
                        max_attempts,
                        delay_ms: delay.as_millis() as u64,
                        error_code: err.sub_code(),
                        error_message: err.user_message(),
                    },
                );
                // 退避期间必须监听取消
                if let Err(c) = cancel.run_until_cancelled(tokio::time::sleep(delay)).await {
                    return Err(c);
                }
                continue;
            }

            self.events.emit(
                EventKind::Error,
                &req.ids,
                ErrorPayload::from_error(&err, "llm.request"),
            );
            return Err(err);
        };

        // 6. 记账（REQ-07）：缓存命中/未命中分开计价
        let now_ms = self.clock.now_ms();
        let lookup = token_cost(&self.prices, &req.model, now_ms, &response.usage);
        let pricing_missing = lookup.is_missing();
        if pricing_missing {
            self.events.emit(
                custom_kind(EVT_PRICING_MISSING),
                &req.ids,
                PricingMissingPayload {
                    model: req.model.clone(),
                    date: beijing_date_string(now_ms),
                    usage: response.usage,
                },
            );
            if self.config.require_pricing {
                return Err(AgentError::config(format!(
                    "价目表缺少模型 `{}` 在 {} 的条目（禁止静默按 0 计）",
                    req.model,
                    beijing_date_string(now_ms)
                ))
                .with_code("runtime.pricing_missing"));
            }
        }
        let tier = beijing_price_tier(now_ms);
        let cost = CostEntry {
            model: req.model.clone(),
            purpose: req.purpose.clone(),
            task_id: req.ids.task_id.map(|t| t.to_string()),
            session_id: req.session_id.clone(),
            tool_name: None,
            usage: response.usage,
            tier,
            token_cost_micro_cny: lookup.cost_or_zero(),
            surcharge_micro_cny: 0,
            ts_ms: now_ms,
        };

        // 7. 请求结束事件
        let duration_ms = now_ms.saturating_sub(started_ms);
        self.events.emit(
            EventKind::LlmRequestFinished,
            &req.ids,
            LlmRequestFinishedPayload {
                model: req.model.clone(),
                purpose: req.purpose.clone(),
                finish_reason: response.finish_reason.clone(),
                usage: response.usage,
                attempts: attempt,
                duration_ms,
                tool_calls: response
                    .message
                    .tool_calls
                    .iter()
                    .map(|c| c.name.clone())
                    .collect(),
                has_reasoning_content: response.message.reasoning_content.is_some(),
                answer_chars: response.message.text_content().chars().count(),
                param_decisions: filtered.decisions.clone(),
                adapter_param_decisions: response.param_decisions.clone(),
                cost_micro_cny: cost.total_micro_cny(),
                price_tier: tier,
                pricing_missing,
                request_id: response.request_id.clone(),
            },
        );

        Ok(PipelineOutput {
            request,
            response,
            filtered,
            attempts: attempt,
            duration_ms,
            cost,
            pricing_missing,
        })
    }
}

/// 校验「携带 tools 时历史 `reasoning_content` 是否完整」。
///
/// 返回缺失该字段的助手消息下标（LLM-04）。
pub fn verify_reasoning_roundtrip(request: &ChatRequest) -> Vec<usize> {
    if !request.has_tools() {
        return Vec::new();
    }
    request
        .messages
        .iter()
        .enumerate()
        .filter(|(_, m)| {
            m.role == Role::Assistant && !m.tool_calls.is_empty() && m.reasoning_content.is_none()
        })
        .map(|(i, _)| i)
        .collect()
}

/// 校验工具调用与工具结果是否严格配对（LOOP-02）。
///
/// 返回问题描述列表；空表示合法。
pub fn verify_tool_pairing(request: &ChatRequest) -> Vec<String> {
    let mut problems = Vec::new();
    let mut expected: Vec<String> = Vec::new();
    for (idx, msg) in request.messages.iter().enumerate() {
        match msg.role {
            Role::Assistant if !msg.tool_calls.is_empty() => {
                if !expected.is_empty() {
                    problems.push(format!(
                        "消息 {idx}：上一条助手消息的 tool_calls 尚未全部回灌（缺 {expected:?}）"
                    ));
                }
                expected = msg.tool_calls.iter().map(|c| c.id.clone()).collect();
            }
            Role::Tool => match &msg.tool_call_id {
                Some(id) => {
                    if let Some(pos) = expected.iter().position(|e| e == id) {
                        expected.remove(pos);
                    } else {
                        problems.push(format!("消息 {idx}：工具结果 `{id}` 没有对应的 tool_call"));
                    }
                }
                None => problems.push(format!("消息 {idx}：工具消息缺少 tool_call_id")),
            },
            _ => {
                if !expected.is_empty() {
                    problems.push(format!(
                        "消息 {idx}：助手 tool_calls 之后必须紧跟工具结果（缺 {expected:?}）"
                    ));
                    expected.clear();
                }
            }
        }
    }
    if !expected.is_empty() {
        problems.push(format!("末尾仍有未回灌的 tool_calls：{expected:?}"));
    }
    problems
}

/// 便捷：把单条消息序列化为可读文本（调试用）。
pub fn describe_messages(messages: &[Message]) -> Vec<String> {
    messages
        .iter()
        .map(|m| {
            format!(
                "{:?} text={} tools={} reasoning={}",
                m.role,
                m.text_content().chars().count(),
                m.tool_calls.len(),
                m.reasoning_content.is_some()
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::message::ToolCall;

    fn req(messages: Vec<Message>) -> ChatRequest {
        ChatRequest::new("flash", messages)
            .with_tools(vec![agent_core::traits::tool::read_only_spec("t", "d")])
    }

    #[test]
    fn reasoning_roundtrip_check_flags_missing_field() {
        let ok = req(vec![
            Message::user("hi"),
            Message::assistant_tool_calls(
                vec![ToolCall::new("c1", "t", "{}")],
                Some("because".into()),
            ),
            Message::tool_result("c1", "ok"),
        ]);
        assert!(verify_reasoning_roundtrip(&ok).is_empty());

        let bad = req(vec![
            Message::user("hi"),
            Message::assistant_tool_calls(vec![ToolCall::new("c1", "t", "{}")], None),
            Message::tool_result("c1", "ok"),
        ]);
        assert_eq!(verify_reasoning_roundtrip(&bad), vec![1]);
    }

    #[test]
    fn reasoning_check_is_skipped_without_tools() {
        let mut r = ChatRequest::new(
            "flash",
            vec![Message::assistant_tool_calls(
                vec![ToolCall::new("c1", "t", "{}")],
                None,
            )],
        );
        r.tools.clear();
        assert!(verify_reasoning_roundtrip(&r).is_empty());
    }

    #[test]
    fn tool_pairing_validation() {
        let good = req(vec![
            Message::user("hi"),
            Message::assistant_tool_calls(
                vec![
                    ToolCall::new("c1", "t", "{}"),
                    ToolCall::new("c2", "t", "{}"),
                ],
                Some("r".into()),
            ),
            Message::tool_result("c1", "a"),
            Message::tool_result("c2", "b"),
        ]);
        assert!(verify_tool_pairing(&good).is_empty());

        let missing = req(vec![
            Message::user("hi"),
            Message::assistant_tool_calls(vec![ToolCall::new("c1", "t", "{}")], Some("r".into())),
            Message::user("next"),
        ]);
        assert!(!verify_tool_pairing(&missing).is_empty());

        let orphan = req(vec![Message::tool_result("nope", "x")]);
        assert!(!verify_tool_pairing(&orphan).is_empty());
    }

    #[test]
    fn describe_messages_is_readable() {
        let d = describe_messages(&[Message::user("hello")]);
        assert_eq!(d.len(), 1);
        assert!(d[0].contains("User"));
    }
}
