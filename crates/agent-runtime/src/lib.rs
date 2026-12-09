//! # agent-runtime
//!
//! Agent 运行时：ReAct 循环状态机（LOOP-01~05）、请求管线与参数决策（REQ-01/05）、
//! 预算与熔断（REQ-07）、任务生命周期（TASK-06）。
//!
//! 契约来源：`agent_core`。**只依赖 trait，不依赖任何具体实现**，
//! 因此 LLM / 工具 / 权限 / 上下文 的实现可并行开发并任意替换。
//!
//! ## 待实现
//! - [ ] LOOP-01 循环状态机（Thinking → Acting → Observing → Finalizing）
//! - [ ] LOOP-02 单步执行（LLM 调用 → 工具调用 → observation 回灌）
//! - [ ] LOOP-03 终止条件与 `StopReason`
//! - [ ] LOOP-05 收敛控制（步数上限、重复调用检测）
//! - [ ] REQ-01 请求管线（组装 → 参数过滤 → 发送 → 事件）
//! - [ ] REQ-05 参数档位 × 能力过滤 + `ParamDecision` 留痕
//! - [ ] REQ-07 成本账本与预算熔断
//! - [ ] TASK-06 turn/step 生命周期与事件

pub use agent_core;
