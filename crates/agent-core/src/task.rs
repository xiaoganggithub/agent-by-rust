//! 任务模型（TASK-01/06）。
//!
//! 任务与 turn 的关系：一个 Task 可包含多个 Turn（长时任务、澄清后继续）；
//! 一个 Turn 包含多个 Step（LLM 调用 / 工具调用 / 认知任务 / 审批）。
//!
//! 预算与终止条件由运行时强制（REQ-07 成本账本、LOOP-05 收敛控制）。

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ids::{StepId, TaskId, TraceId, TurnId};

/// 任务状态机。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskState {
    Pending,
    Running,
    /// 等待用户审批。
    WaitingApproval,
    Paused,
    Completed,
    Failed,
    Cancelled,
}

impl TaskState {
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

/// 任务预算。任一维度超限即熔断（BudgetExceeded）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Budget {
    /// 成本上限（微元，避免浮点累计误差；1 元 = 1_000_000 微元）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cost_micro_cny: Option<u64>,
    /// 总 token 上限。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    /// 最大步数（防死循环）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<u32>,
    /// 最长时长（毫秒）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_duration_ms: Option<u64>,
}

/// 任务。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Task {
    pub id: TaskId,
    pub trace_id: TraceId,
    pub title: String,
    pub state: TaskState,
    pub created_ms: i64,
    pub updated_ms: i64,
    /// 截止时间（Unix ms）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deadline_ms: Option<i64>,
    #[serde(default)]
    pub budget: Budget,
    /// 父任务（子任务/子 Agent 委派）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<TaskId>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
}

/// 单步类型。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepKind {
    LlmCall,
    ToolCall,
    Cognitive,
    Approval,
    Compaction,
}

/// 一步执行。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Step {
    pub id: StepId,
    pub turn_id: TurnId,
    pub index: u32,
    pub kind: StepKind,
    /// 工具名（ToolCall 时）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    pub started_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_ms: Option<i64>,
}

/// 一轮对话。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Turn {
    pub id: TurnId,
    pub task_id: TaskId,
    pub index: u32,
    pub user_input: String,
    pub started_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_ms: Option<i64>,
    /// 结束原因（收敛路径）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<StopReason>,
}

/// 循环终止原因（LOOP-05）。必须可枚举，便于评测与失败分类。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// 模型给出最终回答（无 tool_calls）。
    FinalAnswer,
    /// 达到最大步数。
    MaxSteps,
    /// 预算熔断。
    BudgetExceeded,
    /// 上下文无法压缩到预算内。
    ContextOverflow,
    /// 用户取消。
    Cancelled,
    /// 用户拒绝且要求中止。
    UserAborted,
    /// 连续失败无法自愈。
    UnrecoverableError,
    /// 需要用户澄清/接管。
    NeedsHuman,
    /// 工具反复失败（防死循环）。
    ToolLoopDetected,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_states() {
        assert!(TaskState::Completed.is_terminal());
        assert!(TaskState::Failed.is_terminal());
        assert!(TaskState::Cancelled.is_terminal());
        assert!(!TaskState::Running.is_terminal());
        assert!(!TaskState::WaitingApproval.is_terminal());
    }

    #[test]
    fn budget_defaults_to_unlimited() {
        let b = Budget::default();
        assert!(b.max_cost_micro_cny.is_none());
        assert!(b.max_steps.is_none());
    }

    #[test]
    fn stop_reason_roundtrip() {
        let r = StopReason::ToolLoopDetected;
        let v = serde_json::to_value(&r).expect("ser");
        assert_eq!(v, "tool_loop_detected");
        let back: StopReason = serde_json::from_value(v).expect("de");
        assert_eq!(back, r);
    }
}
