//! # agent-llm
//!
//! LLM 适配器：provider 无关契约的实现 + DeepSeek Chat Completions 对接。
//!
//! 契约来源：`agent_core::traits::llm`（[`agent_core::LlmClient`]）与
//! `agent_core::capabilities`（能力矩阵、参数过滤）。
//!
//! 边界：**不做重试/限流/排队**（REQ 的职责），**不做参数决策**（能力矩阵过滤），
//! **不组装上下文**（CTX 的职责）。
//!
//! ## 已实现
//! - [x] LLM-03 DeepSeek 请求/响应序列化（messages / tools / tool_choice / thinking / stream）
//! - [x] LLM-04 **携带 tools 时完整回传历史 `reasoning_content`**（否则 400）+ 400 专项映射
//! - [x] LLM-05 流式解析（tool_calls 按 index 拼接、keep-alive、usage、半包、取消）
//! - [x] LLM-06 用量与成本核算（缓存命中/未命中分开、峰谷判定）
//! - [x] LLM-07 缓存命中率指标（[`usage::CacheMetrics`]）
//! - [x] LLM-08 strict schema 规范化器 + 自动降级
//! - [x] 错误码映射（400/401/402/403/404/408/413/429/5xx → `AgentError`，retryable 明确）
//!
//! ## 快速上手
//! ```no_run
//! use std::sync::Arc;
//! use agent_core::{CancelToken, LlmClient, Message};
//! use agent_llm::{DeepSeekClient, DeepSeekConfig};
//!
//! # async fn demo() -> agent_core::Result<()> {
//! let cfg = DeepSeekConfig::with_deepseek_defaults("https://api.deepseek.com/v1", "sk-***");
//! let client = DeepSeekClient::new(
//!     cfg,
//!     Arc::new(agent_core::NoopSink),
//!     Arc::new(agent_core::SystemClock),
//! )?;
//! let req = agent_core::ChatRequest::new("deepseek-flash", vec![Message::user("hi")]);
//! let resp = client.complete(req, CancelToken::new()).await?;
//! println!("{}", resp.message.text_content());
//! # Ok(())
//! # }
//! ```

pub mod client;
pub mod config;
pub mod error;
pub mod events;
pub mod plan;
pub mod response;
pub mod schema;
pub mod stream;
pub mod usage;
pub mod wire;

pub use agent_core;

pub use client::DeepSeekClient;
pub use config::{DeepSeekConfig, defaults};
pub use error::{
    ErrorContext, ErrorPhase, MAX_BODY_SNIPPET_CHARS, StatusMapping, invalid_chunk,
    invalid_response, map_status, map_transport_error, status_mapping, stream_interrupted,
    truncate_body,
};
pub use events::{
    LlmDeltaPayload, LlmRequestFinishedPayload, LlmRequestStartedPayload, Outcome, PROVIDER,
};
pub use plan::{ReasoningIssue, RequestPlan, build_request_plan, to_wire_message};
pub use response::{ParsedResponse, map_finish_reason, map_usage, parse_response};
pub use schema::{
    NormalizedSchema, SchemaAction, SchemaError, SchemaNote, StrictDowngrade, ToolPlan,
    normalize_for_strict, prepare_tools,
};
pub use stream::{ChunkAccumulator, ToolCallAssembler, events_from_chunk};
pub use usage::{
    CacheMetrics, CostReport, beijing_date_string, cache_metrics, compute_cost, price_tier_at,
};
pub use wire::{
    CHAT_COMPLETIONS_PATH, SSE_DONE, WireChunk, WireMessage, WireRequest, WireResponse, WireTool,
    WireToolCall, WireUsage,
};
