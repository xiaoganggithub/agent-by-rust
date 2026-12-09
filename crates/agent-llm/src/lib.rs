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
//! ## 待实现
//! - [ ] LLM-03 DeepSeek 请求/响应序列化（messages / tools / tool_choice / thinking）
//! - [ ] LLM-04 **携带 tools 时完整回传历史 `reasoning_content`**（否则 400）
//! - [ ] LLM-05 流式解析（tool_calls 增量按 index 拼接、keep-alive、usage）
//! - [ ] LLM-06 用量与成本核算（缓存命中/未命中分开）
//! - [ ] LLM-07 缓存命中率指标
//! - [ ] LLM-08 strict schema 规范化器 + 自动降级
//! - [ ] 错误码映射（400/401/402/403/429/5xx → `AgentError`，retryable 明确）

pub use agent_core;
