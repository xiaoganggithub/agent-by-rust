//! # agent-core
//!
//! Agent 框架的**契约层**：类型、trait 与可观测性基座。
//!
//! ## 定位
//!
//! 所有模块只依赖本 crate 的 trait，不依赖彼此的实现，因此可以并行开发、独立测试、
//! 任意替换实现（DeepSeek → 其他 provider、进程内工具 → 沙箱工具）。
//!
//! ## 硬约束
//!
//! 1. **零业务 IO**：本 crate 不做网络、文件、进程 IO（依赖树不得出现 reqwest / rusqlite / sqlx）。
//! 2. **事件先行**（INF-03）：[`event`] 是 EVAL/OPS 的唯一数据源，结构带 `schema_version`，
//!    事后补埋点等于重写。
//! 3. **能力矩阵驱动**（LLM-02）：provider 差异一律经 [`capabilities::ModelCapabilities`] 判断，
//!    禁止 `if model == "deepseek-..."`。
//! 4. **reasoning_content 不可丢**：携带 tools 时必须完整回传历史思考内容，否则 provider 返回 400。
//! 5. **缓存前缀稳定**：上下文组装「稳定前缀在前、只追加不回改」，
//!    否则前缀缓存全失效（未命中价约为命中的 50 倍）。
//!
//! ## 模块
//!
//! - [`error`]：分层错误模型（可判定重试/致命/用户消息/模型消息）
//! - [`ids`]：单调可排序 ID、时钟、随机源抽象（可注入 → 可复现）
//! - [`cancel`]：分层取消与超时原语（100ms 内释放资源）
//! - [`event`]：事件契约、脱敏器、发布/订阅
//! - [`message`]：provider 无关消息模型
//! - [`capabilities`]：模型能力矩阵 + 参数动态过滤与留痕
//! - [`task`]：任务/turn/step 模型与终止原因
//! - [`traits`]：LLM / 工具 / 权限 / 上下文 契约
//!
//! ## 对应任务
//!
//! INF-01（crate 划分）、INF-02（错误模型）、INF-03（事件总线契约）、INF-04（ID/时钟）、
//! INF-05（取消原语）、LLM-01/02（消息模型与能力矩阵）、REQ-05（参数动态管理）、
//! TOOL-01/02（工具契约）、PERM-01~04（权限契约）、CTX-01~03（上下文契约）、TASK-01/06（任务模型）。

pub mod cancel;
pub mod capabilities;
pub mod error;
pub mod event;
pub mod ids;
pub mod message;
pub mod pricing;
pub mod task;
pub mod traits;

pub use cancel::{CancelToken, Timeouts};
pub use capabilities::{
    FilteredParams, ModelCapabilities, ParamDecision, ParamDropReason, ParamSet, ParamValue, Range,
    ReasoningEffort, ThinkingConfig, filter_params,
};
pub use error::{AgentError, BoxError, ErrorDetail, Result};
pub use event::{
    AgentEvent, EVENT_SCHEMA_VERSION, EventBuilder, EventBusStats, EventContext, EventKind,
    EventSink, EventSubscriber, NoopSink, Redactor,
};
pub use ids::{
    Clock, EventId, FixedClock, IdGen, MemoryId, RandomSource, SeededRandom, SessionId, StepId,
    SystemClock, SystemIdGen, SystemRandom, TaskId, TraceId, TurnId,
};
pub use message::{ContentPart, FinishReason, Message, Role, ToolCall, Usage};
pub use pricing::{
    CostEntry, CostSummary, MICRO_CNY_PER_CNY, ModelPricing, PriceTable, PriceTier, Surcharge,
    TokenPrice,
};
pub use task::{Budget, Step, StepKind, StopReason, Task, TaskState, Turn};
pub use traits::*;

/// 常用导入。
pub mod prelude {
    pub use crate::cancel::{CancelToken, Timeouts};
    pub use crate::capabilities::{
        ModelCapabilities, ParamSet, ReasoningEffort, ThinkingConfig, filter_params,
    };
    pub use crate::error::{AgentError, Result};
    pub use crate::event::{AgentEvent, EventBuilder, EventKind, EventSink};
    pub use crate::ids::{Clock, EventId, MemoryId, StepId, TaskId, TraceId, TurnId};
    pub use crate::message::{ContentPart, Message, Role, ToolCall, Usage};
    pub use crate::task::{Budget, StopReason, TaskState};
    pub use crate::traits::*;
}
