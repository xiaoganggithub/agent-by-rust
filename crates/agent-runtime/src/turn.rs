//! turn / step 生命周期数据结构（TASK-06、LOOP-01）。
//!
//! 一次 turn = 一个 Task；Loop 的每一步都是 Task 的 checkpoint（可序列化、可回放）。

use std::collections::BTreeMap;

use agent_core::cancel::CancelToken;
use agent_core::capabilities::{ParamDecision, ThinkingConfig};
use agent_core::error::{AgentError, Result};
use agent_core::ids::{SessionId, TaskId, TraceId};
use agent_core::message::{Message, ToolCall, Usage};
use agent_core::pricing::CostSummary;
use agent_core::task::{Budget, Step, StopReason, Task, Turn};
use agent_core::traits::context::{DocumentRef, Snippet};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cost::CostLedger;
use crate::params::ParamProfile;
use crate::state::LoopState;

/// 一次 turn 的输入。
#[derive(Debug, Clone)]
pub struct TurnRequest {
    /// 本轮用户输入。
    pub user_input: String,
    /// 系统提示词（稳定前缀，由 CTX 负责排序）。
    pub system_prompt: String,
    /// 已激活 Skill 的指令（按激活顺序追加）。
    pub skill_instructions: Vec<String>,
    /// 历史消息（**只追加**，调用方负责持久化）。
    pub history: Vec<Message>,
    /// 工具裁剪（`None` 表示全部工具）。
    pub tool_names: Option<Vec<String>>,
    /// 预算（任一维度超限即熔断）。
    pub budget: Budget,
    /// 模型覆盖（`None` 时用档位表里的模型）。
    pub model: Option<String>,
    /// 请求用途（参数档位 + 成本归因）。
    pub purpose: String,
    pub session_id: Option<SessionId>,
    pub trace_id: Option<TraceId>,
    pub task_id: Option<TaskId>,
    pub parent_task: Option<TaskId>,
    pub turn_index: u32,
    pub memory_snippets: Vec<Snippet>,
    pub knowledge_snippets: Vec<Snippet>,
    pub documents: Vec<DocumentRef>,
    /// 任务级参数覆盖（解析链第 4 层）。
    pub task_param_override: Option<ParamProfile>,
    /// 单次请求参数覆盖（解析链第 5 层）。
    pub param_override: Option<ParamProfile>,
    /// provider 侧隔离键。
    pub user_id: Option<String>,
    /// 会话级取消令牌（turn / step / tool_call 由此派生）。
    pub cancel: CancelToken,
    pub metadata: BTreeMap<String, Value>,
}

impl Default for TurnRequest {
    fn default() -> Self {
        Self {
            user_input: String::new(),
            system_prompt: String::new(),
            skill_instructions: Vec::new(),
            history: Vec::new(),
            tool_names: None,
            budget: Budget::default(),
            model: None,
            purpose: "agent_step".into(),
            session_id: None,
            trace_id: None,
            task_id: None,
            parent_task: None,
            turn_index: 0,
            memory_snippets: Vec::new(),
            knowledge_snippets: Vec::new(),
            documents: Vec::new(),
            task_param_override: None,
            param_override: None,
            user_id: None,
            cancel: CancelToken::new(),
            metadata: BTreeMap::new(),
        }
    }
}

impl TurnRequest {
    pub fn new(user_input: impl Into<String>) -> Self {
        Self {
            user_input: user_input.into(),
            ..Self::default()
        }
    }

    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = prompt.into();
        self
    }

    pub fn with_history(mut self, history: Vec<Message>) -> Self {
        self.history = history;
        self
    }

    pub fn with_budget(mut self, budget: Budget) -> Self {
        self.budget = budget;
        self
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    pub fn with_purpose(mut self, purpose: impl Into<String>) -> Self {
        self.purpose = purpose.into();
        self
    }

    pub fn with_tools(mut self, names: Vec<String>) -> Self {
        self.tool_names = Some(names);
        self
    }

    pub fn with_cancel(mut self, cancel: CancelToken) -> Self {
        self.cancel = cancel;
        self
    }

    pub fn with_session(mut self, session: SessionId) -> Self {
        self.session_id = Some(session);
        self
    }

    pub fn with_param_override(mut self, profile: ParamProfile) -> Self {
        self.param_override = Some(profile);
        self
    }
}

/// 请求快照（不含原文，兼顾隐私与可重放）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestSnapshot {
    pub model: String,
    pub purpose: String,
    pub message_count: usize,
    pub tools: Vec<String>,
    pub estimated_input_tokens: usize,
    pub prefix_fingerprint: String,
    pub thinking: ThinkingConfig,
    pub attempts: u32,
}

/// 一次工具调用的观察结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Observation {
    pub call_id: String,
    pub tool: String,
    pub executed: bool,
    pub is_error: bool,
    pub content_chars: usize,
    pub gate: String,
}

/// 一步执行记录（LOOP-01 的 `Step` 扩展：可序列化 checkpoint）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepRecord {
    pub step: Step,
    pub duration_ms: i64,
    pub usage: Usage,
    pub cost_micro_cny: u64,
    pub param_decisions: Vec<ParamDecision>,
    pub request: Option<RequestSnapshot>,
    pub tool_calls: Vec<ToolCall>,
    pub observations: Vec<Observation>,
    /// 本步经历的状态迁移。
    pub state_path: Vec<LoopState>,
    pub note: Option<String>,
}

/// 一次 turn 的结果。
#[derive(Debug)]
pub struct TurnOutcome {
    pub task: Task,
    pub turn: Turn,
    pub stop_reason: StopReason,
    pub final_answer: Option<String>,
    pub steps: Vec<StepRecord>,
    /// 本轮新增的消息（user + assistant + tool），按序。
    pub messages: Vec<Message>,
    /// 完整历史（`TurnRequest::history` + 本轮新增），可直接作为下一轮输入。
    pub history: Vec<Message>,
    pub ledger: CostLedger,
    pub cost: CostSummary,
    pub state_path: Vec<LoopState>,
    pub duration_ms: i64,
    /// 收敛时的错误（预算熔断、取消、不可恢复错误等）。
    pub error: Option<AgentError>,
}

impl TurnOutcome {
    pub fn is_success(&self) -> bool {
        matches!(self.stop_reason, StopReason::FinalAnswer)
    }

    pub fn error(&self) -> Option<&AgentError> {
        self.error.as_ref()
    }

    pub fn error_message(&self) -> Option<String> {
        self.error.as_ref().map(|e| e.user_message())
    }

    /// 需要上层处理的失败（把收敛原因转成错误）。
    pub fn into_result(self) -> Result<Self> {
        if self.is_success() {
            return Ok(self);
        }
        let mut this = self;
        match this.error.take() {
            Some(e) => Err(e),
            None => Ok(this),
        }
    }
}
