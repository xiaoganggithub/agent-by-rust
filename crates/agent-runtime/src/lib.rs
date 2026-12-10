//! # agent-runtime
//!
//! Agent 运行时：ReAct 循环状态机、请求管线、参数动态决策、预算与成本账本、
//! turn/step 生命周期与权限审批编排。
//!
//! ## 定位与边界
//!
//! 本 crate **只依赖 `agent-core` 的 trait**，不依赖 `agent-llm` / `agent-tools` /
//! `agent-permission` / `agent-context` 的任何具体实现，因此这些模块可以并行开发、
//! 独立测试、任意替换。所有外部能力都通过构造参数注入（见 [`RuntimeDeps`]）。
//!
//! 运行时**不直接调 LLM、不直接执行工具**：一律经由注入的 trait。
//!
//! ## 主入口
//!
//! ```no_run
//! use std::sync::Arc;
//! use agent_runtime::{AgentRuntime, TurnRequest};
//! # fn deps() -> (Arc<dyn agent_core::traits::llm::LlmClient>, Arc<dyn agent_core::traits::tool::ToolRegistry>, Arc<dyn agent_core::traits::permission::PermissionEngine>, Arc<dyn agent_core::traits::context::ContextAssembler>, Arc<dyn agent_core::event::EventSink>) { unimplemented!() }
//! # async fn run() -> agent_core::error::Result<()> {
//! let (llm, tools, permission, context, events) = deps();
//! let runtime = AgentRuntime::builder(llm, tools, permission, context, events).build()?;
//! let outcome = runtime.run_turn(TurnRequest::new("读一下 README 并总结")).await?;
//! println!("{:?}: {:?}", outcome.stop_reason, outcome.final_answer);
//! # Ok(())
//! # }
//! ```
//!
//! ## 已实现任务
//!
//! | 任务 | 内容 |
//! | --- | --- |
//! | LOOP-01 | [`state`]：显式状态机（非法迁移报错）+ 每步可序列化 |
//! | LOOP-02 | [`loop_engine`]：组装 → 参数决策 → LLM → 权限 → 工具 → observation 回灌 |
//! | LOOP-03 | 终止条件全覆盖（`StopReason` 全部可枚举） |
//! | LOOP-05 | [`stream`] 流式组装与 `LlmDelta` 转发；收敛控制（步数 / 重复调用 / 连续失败） |
//! | REQ-01 | [`request`]：统一请求管线（禁止旁路） |
//! | REQ-05 | [`params`]：五层解析链 × 能力矩阵过滤 + `ParamDecision` 留痕 |
//! | REQ-07 | [`cost`]：成本账本（模型/用途/任务/工具维度，缓存命中分开）+ 预算熔断 |
//! | TASK-06 | [`turn`]：Task / Turn / Step 生命周期与事件 |
//!
//! ## 硬约束落地
//!
//! - `reasoning_content` 保全：助手消息原样追加进历史；携带 tools 时校验回传完整性
//!   （[`request::verify_reasoning_roundtrip`]）。
//! - 工具配对：未执行的调用也会补占位工具消息（[`loop_engine::placeholder`]）。
//! - 取消：session → turn → step → tool_call 分层令牌，所有等待都 `select!` 监听取消。

#![forbid(unsafe_code)]

pub mod config;
pub mod cost;
pub mod dispatch;
pub mod events;
pub mod loop_engine;
pub mod params;
pub mod request;
pub mod runtime;
pub mod state;
pub mod stream;
pub mod testing;
pub mod turn;

pub use agent_core;

pub use config::{LoopConfig, RequestConfig, RetryPolicy, ToolPolicy};
pub use cost::{
    BudgetDimension, BudgetTracker, BudgetViolation, CostLedger, PriceLookup, beijing_date_string,
    beijing_price_tier, token_cost,
};
pub use dispatch::{DispatchOutcome, DispatchRequest, Gate, ToolDispatcher};
pub use events::{
    EVT_APPROVAL_RESOLVED, EVT_LLM_RETRY_SCHEDULED, EVT_LOOP_STATE_CHANGED, EVT_PRICING_MISSING,
    EVT_STEP_FINISHED, EVT_STEP_STARTED, EVT_TOOL_LOOP_DETECTED, EventPublisher,
};
pub use loop_engine::{LoopEngine, canonical_signature, placeholder, stop_for_error};
pub use params::{ParamLayer, ParamProfile, ParamProfiles, ResolvedParams};
pub use request::{
    PipelineOutput, PipelineRequest, RequestPipeline, verify_reasoning_roundtrip,
    verify_tool_pairing,
};
pub use runtime::{AgentRuntime, RuntimeBuilder, RuntimeDeps};
pub use state::{LoopPhase, LoopState, LoopStateMachine, TaskStateMachine, task_state_for_stop};
pub use stream::{AssembledStream, collect_stream};
pub use turn::{Observation, RequestSnapshot, StepRecord, TurnOutcome, TurnRequest};
