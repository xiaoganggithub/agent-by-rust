//! 循环状态机与任务状态机（LOOP-01、TASK-06）。
//!
//! 状态迁移是**显式**的：非法迁移直接返回错误，不允许 `while + if` 隐式跳转。
//! 每个状态都可序列化，因此单步可以落盘、恢复与回放。

use agent_core::error::{AgentError, Result};
use agent_core::task::{StopReason, TaskState};
use serde::{Deserialize, Serialize};

/// 循环的四个语义阶段（对用户与事件可观测）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopPhase {
    /// 组装上下文 + 调模型（思考）。
    Thinking,
    /// 权限判定 + 工具执行（行动）。
    Acting,
    /// observation 回灌。
    Observing,
    /// 收敛与收尾。
    Finalizing,
}

/// 循环状态（LOOP-01 关键结构）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopState {
    Init,
    ContextAssembled,
    LlmCalling,
    ToolDispatching,
    Observing,
    Finalizing,
    Done,
    Failed,
    Cancelled,
}

impl LoopState {
    /// 所属语义阶段；`Init` 与终态不属于任何阶段。
    pub fn phase(&self) -> Option<LoopPhase> {
        match self {
            Self::Init | Self::Done | Self::Failed | Self::Cancelled => None,
            Self::ContextAssembled | Self::LlmCalling => Some(LoopPhase::Thinking),
            Self::ToolDispatching => Some(LoopPhase::Acting),
            Self::Observing => Some(LoopPhase::Observing),
            Self::Finalizing => Some(LoopPhase::Finalizing),
        }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Done | Self::Failed | Self::Cancelled)
    }

    /// 迁移表：返回 `to` 是否可从 `self` 到达。
    pub fn can_transition_to(&self, to: LoopState) -> bool {
        use LoopState::*;
        match self {
            Init => matches!(to, ContextAssembled | Cancelled | Failed),
            ContextAssembled => matches!(to, LlmCalling | Finalizing | Cancelled | Failed),
            LlmCalling => matches!(
                to,
                ToolDispatching | Observing | Finalizing | Cancelled | Failed
            ),
            ToolDispatching => matches!(to, Observing | Cancelled | Failed),
            Observing => matches!(
                to,
                ContextAssembled | LlmCalling | Finalizing | Cancelled | Failed
            ),
            Finalizing => matches!(to, Done | Failed | Cancelled),
            Done | Failed | Cancelled => false,
        }
    }

    /// 终止原因对应的终态。
    pub fn terminal_for(stop: &StopReason) -> LoopState {
        match stop {
            StopReason::FinalAnswer => LoopState::Done,
            StopReason::Cancelled | StopReason::UserAborted => LoopState::Cancelled,
            _ => LoopState::Failed,
        }
    }
}

/// 循环状态机：记录当前状态与迁移历史。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopStateMachine {
    state: LoopState,
    history: Vec<LoopState>,
}

impl Default for LoopStateMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl LoopStateMachine {
    pub fn new() -> Self {
        Self {
            state: LoopState::Init,
            history: vec![LoopState::Init],
        }
    }

    pub fn state(&self) -> LoopState {
        self.state
    }

    pub fn history(&self) -> &[LoopState] {
        &self.history
    }

    pub fn is_terminal(&self) -> bool {
        self.state.is_terminal()
    }

    /// 执行一次迁移。非法迁移返回 `AgentError::Internal`（内部不变量被破坏）。
    pub fn transition(&mut self, to: LoopState) -> Result<LoopState> {
        let from = self.state;
        if !from.can_transition_to(to) {
            return Err(
                AgentError::internal(format!("非法循环状态迁移：{from:?} → {to:?}"))
                    .with_code("runtime.illegal_state_transition"),
            );
        }
        self.state = to;
        self.history.push(to);
        Ok(from)
    }

    /// 迁移到终止原因对应的终态（先经由 `Finalizing`）。
    pub fn finish(&mut self, stop: &StopReason) -> Result<LoopState> {
        if self.state != LoopState::Finalizing && !self.state.is_terminal() {
            self.transition(LoopState::Finalizing)?;
        }
        if self.state.is_terminal() {
            return Ok(self.state);
        }
        self.transition(LoopState::terminal_for(stop))?;
        Ok(self.state)
    }
}

/// 任务状态机（TASK-01/06）。非法迁移直接报错。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskStateMachine {
    state: TaskState,
}

impl TaskStateMachine {
    pub fn new(initial: TaskState) -> Self {
        Self { state: initial }
    }

    pub fn state(&self) -> TaskState {
        self.state
    }

    pub fn can_transition_to(&self, to: TaskState) -> bool {
        use TaskState::*;
        match self.state {
            Pending => matches!(to, Running | Cancelled | Failed),
            Running => matches!(
                to,
                WaitingApproval | Paused | Completed | Failed | Cancelled
            ),
            WaitingApproval => matches!(to, Running | Failed | Cancelled),
            Paused => matches!(to, Running | Cancelled),
            Completed | Failed | Cancelled => false,
        }
    }

    pub fn transition(&mut self, to: TaskState) -> Result<TaskState> {
        let from = self.state;
        if !self.can_transition_to(to) {
            return Err(
                AgentError::internal(format!("非法任务状态迁移：{from:?} → {to:?}"))
                    .with_code("runtime.illegal_task_transition"),
            );
        }
        self.state = to;
        Ok(from)
    }
}

/// 终止原因 → 任务终态。
pub fn task_state_for_stop(stop: &StopReason) -> TaskState {
    match stop {
        StopReason::FinalAnswer => TaskState::Completed,
        StopReason::Cancelled | StopReason::UserAborted => TaskState::Cancelled,
        _ => TaskState::Failed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn happy_path_transitions_are_legal() {
        let mut sm = LoopStateMachine::new();
        sm.transition(LoopState::ContextAssembled).expect("1");
        sm.transition(LoopState::LlmCalling).expect("2");
        sm.transition(LoopState::ToolDispatching).expect("3");
        sm.transition(LoopState::Observing).expect("4");
        sm.transition(LoopState::ContextAssembled).expect("5");
        sm.transition(LoopState::LlmCalling).expect("6");
        sm.transition(LoopState::Finalizing).expect("7");
        sm.finish(&StopReason::FinalAnswer).expect("8");
        assert_eq!(sm.state(), LoopState::Done);
        assert!(sm.is_terminal());
    }

    #[test]
    fn illegal_transition_is_rejected() {
        let mut sm = LoopStateMachine::new();
        let err = sm
            .transition(LoopState::Observing)
            .expect_err("Init 不能直接到 Observing");
        assert_eq!(err.sub_code(), "runtime.illegal_state_transition");
        assert_eq!(sm.state(), LoopState::Init, "非法迁移不得改变状态");
    }

    #[test]
    fn terminal_states_are_final() {
        let mut sm = LoopStateMachine::new();
        sm.transition(LoopState::ContextAssembled).expect("1");
        sm.transition(LoopState::LlmCalling).expect("2");
        sm.transition(LoopState::Finalizing).expect("3");
        sm.finish(&StopReason::Cancelled).expect("4");
        assert_eq!(sm.state(), LoopState::Cancelled);
        assert!(sm.transition(LoopState::LlmCalling).is_err());
    }

    #[test]
    fn phases_map_to_four_stages() {
        assert_eq!(LoopState::LlmCalling.phase(), Some(LoopPhase::Thinking));
        assert_eq!(LoopState::ToolDispatching.phase(), Some(LoopPhase::Acting));
        assert_eq!(LoopState::Observing.phase(), Some(LoopPhase::Observing));
        assert_eq!(LoopState::Finalizing.phase(), Some(LoopPhase::Finalizing));
        assert_eq!(LoopState::Init.phase(), None);
        assert_eq!(LoopState::Done.phase(), None);
    }

    #[test]
    fn state_machine_is_serializable_for_replay() {
        let mut sm = LoopStateMachine::new();
        sm.transition(LoopState::ContextAssembled).expect("1");
        let json = serde_json::to_string(&sm).expect("ser");
        let back: LoopStateMachine = serde_json::from_str(&json).expect("de");
        assert_eq!(back, sm);
        assert_eq!(back.history().len(), 2);
    }

    #[test]
    fn stop_reason_maps_to_loop_terminal_state() {
        assert_eq!(
            LoopState::terminal_for(&StopReason::FinalAnswer),
            LoopState::Done
        );
        assert_eq!(
            LoopState::terminal_for(&StopReason::BudgetExceeded),
            LoopState::Failed
        );
        assert_eq!(
            LoopState::terminal_for(&StopReason::UserAborted),
            LoopState::Cancelled
        );
    }

    #[test]
    fn task_state_transitions() {
        let mut sm = TaskStateMachine::new(TaskState::Pending);
        sm.transition(TaskState::Running).expect("1");
        sm.transition(TaskState::WaitingApproval).expect("2");
        sm.transition(TaskState::Running).expect("3");
        sm.transition(TaskState::Completed).expect("4");
        assert!(sm.transition(TaskState::Running).is_err(), "终态不可再迁移");
    }

    #[test]
    fn task_state_for_stop_reason() {
        assert_eq!(
            task_state_for_stop(&StopReason::FinalAnswer),
            TaskState::Completed
        );
        assert_eq!(
            task_state_for_stop(&StopReason::Cancelled),
            TaskState::Cancelled
        );
        assert_eq!(
            task_state_for_stop(&StopReason::MaxSteps),
            TaskState::Failed
        );
        assert_eq!(
            task_state_for_stop(&StopReason::NeedsHuman),
            TaskState::Failed
        );
    }
}
