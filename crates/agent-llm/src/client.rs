//! DeepSeek 适配器：实现 [`agent_core::LlmClient`]（LLM-03）。
//!
//! 边界（契约规定）：
//! - **不做重试 / 限流 / 排队**（REQ 的职责）——只把错误映射成带 `retryable` 的 [`AgentError`]；
//! - **不做参数决策**——一律经 [`agent_core::filter_params`] 并回填 `param_decisions`；
//! - **不组装上下文**（CTX 的职责）——但负责保证 `reasoning_content` 的序列化（LLM-04）。
//!
//! 可观测性：每次调用发 `LlmRequestStarted` / `LlmRequestFinished`
//! （含 usage、缓存命中率、成本、参数留痕、耗时）；`LlmDelta` 默认不发。

use std::sync::Arc;

use eventsource_stream::EventStream;
use futures::StreamExt;
use tokio::time::Instant;

use agent_core::capabilities::ModelCapabilities;
use agent_core::event::{EventContext, EventSink};
use agent_core::ids::Clock;
use agent_core::traits::llm::{ChatRequest, ChatResponse, LlmClient, LlmStream};
use agent_core::{AgentError, CancelToken, Result};

use crate::config::DeepSeekConfig;
use crate::error::{ErrorContext, ErrorPhase, invalid_response, map_status, map_transport_error};
use crate::events::{
    LlmRequestFinishedPayload, LlmRequestStartedPayload, Outcome, PROVIDER, emit_finished,
    emit_started, event_context,
};
use crate::plan::{RequestPlan, build_request_plan};
use crate::response::{ParsedResponse, parse_response};
use crate::stream::{ByteStream, SseStream, StreamMeta, StreamState};
use crate::usage::{cache_metrics, compute_cost};
use crate::wire::WireResponse;

/// DeepSeek Chat Completions 客户端。
pub struct DeepSeekClient {
    http: reqwest::Client,
    cfg: Arc<DeepSeekConfig>,
    events: Arc<dyn EventSink>,
    clock: Arc<dyn Clock>,
}

impl std::fmt::Debug for DeepSeekClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeepSeekClient")
            .field("provider", &PROVIDER)
            .field("config", &self.cfg)
            .finish_non_exhaustive()
    }
}

impl DeepSeekClient {
    /// 构造客户端。配置非法时返回 [`AgentError::Config`]（启动期失败优于运行期 400）。
    pub fn new(
        cfg: DeepSeekConfig,
        events: Arc<dyn EventSink>,
        clock: Arc<dyn Clock>,
    ) -> Result<Self> {
        cfg.validate()?;
        let http = reqwest::Client::builder()
            .connect_timeout(cfg.timeouts.connect)
            .build()
            .map_err(|e| AgentError::config(format!("无法构建 HTTP 客户端：{e}")))?;
        Ok(Self {
            http,
            cfg: Arc::new(cfg),
            events,
            clock,
        })
    }

    /// 用外部 HTTP 客户端构造（测试/代理场景）。
    pub fn with_http_client(
        cfg: DeepSeekConfig,
        http: reqwest::Client,
        events: Arc<dyn EventSink>,
        clock: Arc<dyn Clock>,
    ) -> Result<Self> {
        cfg.validate()?;
        Ok(Self {
            http,
            cfg: Arc::new(cfg),
            events,
            clock,
        })
    }

    pub fn config(&self) -> &DeepSeekConfig {
        &self.cfg
    }

    fn unknown_model(model: &str) -> AgentError {
        AgentError::config(format!("能力矩阵中没有模型 `{model}`"))
            .with_code("deepseek.unknown_model")
            .with_hint(
                "未知模型禁止静默降级：在 DeepSeekConfig.models（或 CFG-01）中补齐该模型的能力矩阵，\
                 或改用已声明的模型",
            )
    }

    fn started_payload(
        &self,
        request: &ChatRequest,
        plan: &RequestPlan,
        stream: bool,
    ) -> LlmRequestStartedPayload {
        LlmRequestStartedPayload {
            provider: PROVIDER,
            model: plan.resolved_model.clone(),
            purpose: request.metadata.purpose.clone(),
            stream,
            message_count: request.messages.len(),
            tool_count: request.tools.len(),
            thinking: plan.thinking,
            param_decisions: plan.param_decisions.clone(),
            strict_applied: plan.strict_applied,
            strict_downgrade: plan.strict_downgrade.as_ref().map(|d| d.reason()),
            roundtrip_reasoning: plan.roundtrip_reasoning,
            reasoning_issue_indexes: plan
                .reasoning_issues
                .iter()
                .map(|i| i.message_index)
                .collect(),
            schema_note_count: plan.schema_notes.len(),
            estimated_input_tokens: plan.estimated_input_tokens,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finished_payload(
        &self,
        request: &ChatRequest,
        plan: &RequestPlan,
        stream: bool,
        outcome: Outcome,
        duration_ms: i64,
        usage: agent_core::Usage,
        finish_reason: Option<agent_core::FinishReason>,
        request_id: Option<String>,
        block_tokens: usize,
        err: Option<&AgentError>,
    ) -> LlmRequestFinishedPayload {
        let cost = compute_cost(
            &self.cfg.prices,
            &plan.resolved_model,
            self.clock.now_ms(),
            &self.cfg.holidays,
            &usage,
        );
        LlmRequestFinishedPayload {
            provider: PROVIDER,
            model: plan.resolved_model.clone(),
            purpose: request.metadata.purpose.clone(),
            stream,
            outcome,
            duration_ms,
            usage,
            cache: cache_metrics(&usage, block_tokens),
            cost,
            finish_reason,
            request_id,
            param_decisions: plan.param_decisions.clone(),
            strict_applied: plan.strict_applied,
            strict_downgrade: plan.strict_downgrade.as_ref().map(|d| d.reason()),
            error_code: err.map(|e| e.sub_code()),
            error_retryable: err.map(AgentError::retryable),
        }
    }

    fn error_ctx(
        plan: &RequestPlan,
        caps: &ModelCapabilities,
        cfg: &DeepSeekConfig,
    ) -> ErrorContext {
        ErrorContext {
            model: plan.resolved_model.clone(),
            phase: Some(ErrorPhase::Request),
            estimated_input_tokens: Some(plan.estimated_input_tokens),
            context_window: Some(caps.context_window),
            first_byte_ms: Some(cfg.timeouts.first_byte.as_millis() as u64),
            overall_ms: Some(cfg.timeouts.overall.as_millis() as u64),
        }
    }

    async fn send_once(
        &self,
        plan: &RequestPlan,
        cancel: &CancelToken,
        ctx: &ErrorContext,
    ) -> Result<ParsedResponse> {
        let send = self
            .http
            .post(self.cfg.endpoint())
            .bearer_auth(&self.cfg.api_key)
            .json(&plan.body)
            .send();

        let resp = match cancel
            .run_with_deadline(send, self.cfg.timeouts.first_byte, "llm.first_byte")
            .await
        {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => return Err(map_transport_error(&e, ctx)),
            Err(e) => return Err(e),
        };

        let status = resp.status().as_u16();
        let text = match cancel
            .run_with_deadline(resp.text(), self.cfg.timeouts.overall, "llm.overall")
            .await
        {
            Ok(Ok(t)) => t,
            Ok(Err(e)) => return Err(map_transport_error(&e, ctx)),
            Err(e) => return Err(e),
        };

        if status >= 400 {
            return Err(map_status(status, &text, ctx));
        }

        // 非流式保活是空行：先 trim 再解析（禁止把空行当协议错误）
        let trimmed = text.trim();
        let wire: WireResponse = serde_json::from_str(trimmed)
            .map_err(|e| invalid_response(e.to_string(), &text, ctx))?;
        parse_response(&wire, &plan.resolved_model)
    }
}

#[async_trait::async_trait]
impl LlmClient for DeepSeekClient {
    fn provider(&self) -> &str {
        PROVIDER
    }

    fn capabilities(&self, model: &str) -> Option<Arc<ModelCapabilities>> {
        self.cfg.capabilities(model)
    }

    async fn complete(&self, request: ChatRequest, cancel: CancelToken) -> Result<ChatResponse> {
        let started_mono = self.clock.monotonic_ms();
        let ids = event_context(&request.metadata);
        let caps = self
            .cfg
            .capabilities(&request.model)
            .ok_or_else(|| Self::unknown_model(&request.model))?;
        let plan = build_request_plan(&self.cfg, &caps, &request, false)?;

        emit_started(
            self.events.as_ref(),
            self.clock.as_ref(),
            &ids,
            self.started_payload(&request, &plan, false),
        );
        if !plan.reasoning_issues.is_empty() {
            tracing::warn!(
                model = %plan.resolved_model,
                issues = plan.reasoning_issues.len(),
                "携带 tools 但历史 assistant 消息缺少 reasoning_content（LLM-04）：provider 可能返回 400"
            );
        }

        let ctx = Self::error_ctx(&plan, &caps, &self.cfg);
        let result = self.send_once(&plan, &cancel, &ctx).await;
        let duration_ms = self.clock.monotonic_ms() - started_mono;

        match result {
            Ok(parsed) => {
                let response = ChatResponse {
                    model: parsed.model.clone(),
                    message: parsed.message,
                    usage: parsed.usage,
                    finish_reason: parsed.finish_reason.clone(),
                    param_decisions: plan.param_decisions.clone(),
                    request_id: parsed.request_id.clone(),
                };
                emit_finished(
                    self.events.as_ref(),
                    self.clock.as_ref(),
                    &ids,
                    self.finished_payload(
                        &request,
                        &plan,
                        false,
                        Outcome::Ok,
                        duration_ms,
                        response.usage,
                        Some(response.finish_reason.clone()),
                        response.request_id.clone(),
                        caps.cache_block_tokens,
                        None,
                    ),
                );
                Ok(response)
            }
            Err(e) => {
                emit_finished(
                    self.events.as_ref(),
                    self.clock.as_ref(),
                    &ids,
                    self.finished_payload(
                        &request,
                        &plan,
                        false,
                        if e.is_cancelled() {
                            Outcome::Cancelled
                        } else {
                            Outcome::Error
                        },
                        duration_ms,
                        agent_core::Usage::default(),
                        None,
                        None,
                        caps.cache_block_tokens,
                        Some(&e),
                    ),
                );
                Err(e)
            }
        }
    }

    fn stream(&self, request: ChatRequest, cancel: CancelToken) -> LlmStream {
        let http = self.http.clone();
        let cfg = Arc::clone(&self.cfg);
        let events = Arc::clone(&self.events);
        let clock = Arc::clone(&self.clock);

        let init = async move { start_stream(http, cfg, events, clock, request, cancel).await };
        let outer = futures::stream::once(init)
            .map(|res| match res {
                Ok(state) => state.into_stream(),
                Err(e) => {
                    let once: LlmStream = Box::pin(futures::stream::once(async move { Err(e) }));
                    once
                }
            })
            .flatten();
        Box::pin(outer)
    }
}

/// 发起流式请求并构造状态机。
async fn start_stream(
    http: reqwest::Client,
    cfg: Arc<DeepSeekConfig>,
    events: Arc<dyn EventSink>,
    clock: Arc<dyn Clock>,
    request: ChatRequest,
    cancel: CancelToken,
) -> Result<StreamState> {
    let started_monotonic_ms = clock.monotonic_ms();
    let ids: EventContext = event_context(&request.metadata);

    let caps = cfg
        .capabilities(&request.model)
        .ok_or_else(|| DeepSeekClient::unknown_model(&request.model))?;
    let plan = build_request_plan(&cfg, &caps, &request, true)?;

    let started_payload = LlmRequestStartedPayload {
        provider: PROVIDER,
        model: plan.resolved_model.clone(),
        purpose: request.metadata.purpose.clone(),
        stream: true,
        message_count: request.messages.len(),
        tool_count: request.tools.len(),
        thinking: plan.thinking,
        param_decisions: plan.param_decisions.clone(),
        strict_applied: plan.strict_applied,
        strict_downgrade: plan.strict_downgrade.as_ref().map(|d| d.reason()),
        roundtrip_reasoning: plan.roundtrip_reasoning,
        reasoning_issue_indexes: plan
            .reasoning_issues
            .iter()
            .map(|i| i.message_index)
            .collect(),
        schema_note_count: plan.schema_notes.len(),
        estimated_input_tokens: plan.estimated_input_tokens,
    };
    emit_started(events.as_ref(), clock.as_ref(), &ids, started_payload);
    if !plan.reasoning_issues.is_empty() {
        tracing::warn!(
            model = %plan.resolved_model,
            issues = plan.reasoning_issues.len(),
            "携带 tools 但历史 assistant 消息缺少 reasoning_content（LLM-04）：provider 可能返回 400"
        );
    }

    let ctx = ErrorContext {
        model: plan.resolved_model.clone(),
        phase: Some(ErrorPhase::Stream { partial: false }),
        estimated_input_tokens: Some(plan.estimated_input_tokens),
        context_window: Some(caps.context_window),
        first_byte_ms: Some(cfg.timeouts.first_byte.as_millis() as u64),
        overall_ms: Some(cfg.timeouts.overall.as_millis() as u64),
    };

    let start = Instant::now();
    let first_byte_at = start + cfg.timeouts.first_byte;
    let overall_at = start + cfg.timeouts.overall;

    let send = http
        .post(cfg.endpoint())
        .bearer_auth(&cfg.api_key)
        .header(reqwest::header::ACCEPT, "text/event-stream")
        .json(&plan.body)
        .send();

    let resp = match cancel
        .run_with_deadline(send, cfg.timeouts.first_byte, "llm.first_byte")
        .await
    {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => return Err(map_transport_error(&e, &ctx)),
        Err(e) => return Err(e),
    };

    let status = resp.status().as_u16();
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();

    if status >= 400 || !content_type.contains("text/event-stream") {
        let text = match cancel
            .run_with_deadline(resp.text(), cfg.timeouts.overall, "llm.overall")
            .await
        {
            Ok(Ok(t)) => t,
            Ok(Err(e)) => return Err(map_transport_error(&e, &ctx)),
            Err(e) => return Err(e),
        };
        return Err(if status >= 400 {
            map_status(status, &text, &ctx)
        } else {
            invalid_response(
                format!("期望 text/event-stream，实际 {content_type}"),
                &text,
                &ctx,
            )
        });
    }

    let byte_stream: ByteStream = Box::pin(resp.bytes_stream().map(|r| r.map(|b| b.to_vec())));
    let sse: SseStream = Box::pin(EventStream::new(byte_stream));

    let meta = Arc::new(StreamMeta {
        cfg,
        events,
        clock,
        ids,
        model: plan.resolved_model.clone(),
        purpose: request.metadata.purpose.clone(),
        param_decisions: plan.param_decisions.clone(),
        strict_applied: plan.strict_applied,
        strict_downgrade: plan.strict_downgrade.as_ref().map(|d| d.reason()),
        cancel,
        block_tokens: caps.cache_block_tokens,
        started_monotonic_ms,
        first_byte_ms: ctx.first_byte_ms.unwrap_or(0),
        overall_ms: ctx.overall_ms.unwrap_or(0),
    });

    Ok(StreamState::new(sse, meta, first_byte_at, overall_at))
}
