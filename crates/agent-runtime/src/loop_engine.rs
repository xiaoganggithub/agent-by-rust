//! ReAct 循环引擎（LOOP-01/02/03/05 + TASK-06）。
//!
//! 单步：组装上下文 → 参数决策 → LLM 调用 → 解析 tool_calls → 权限判定 →
//! 工具执行 → observation 回灌。
//!
//! 硬约束：
//! - 助手消息（含 `tool_calls` 与 `reasoning_content`）**原样追加**进历史；
//! - 工具结果与 `tool_call_id` 严格配对（含中止/取消时的占位消息）；
//! - 全链路监听分层 `CancelToken`（session → turn → step → tool_call）。

use std::sync::Arc;

use agent_core::error::{AgentError, Result};
use agent_core::event::{EventContext, EventKind, Redactor};
use agent_core::ids::StepId;
use agent_core::message::{Message, ToolCall, Usage};
use agent_core::pricing::CostEntry;
use agent_core::task::{Step, StepKind, StopReason, Task, TaskState, Turn};
use agent_core::traits::context::ContextInput;
use serde_json::Value;

use crate::config::{LoopConfig, RequestConfig, ToolPolicy};
use crate::cost::{BudgetTracker, CostLedger, beijing_price_tier};
use crate::dispatch::{DispatchOutcome, DispatchRequest, Gate, ToolDispatcher, truncate};
use crate::events::{
    BudgetExceededPayload, ContextAssembledPayload, EVT_LOOP_STATE_CHANGED, EVT_STEP_FINISHED,
    EVT_STEP_STARTED, EVT_TOOL_LOOP_DETECTED, ErrorPayload, EventPublisher,
    LoopStateChangedPayload, StepFinishedPayload, StepStartedPayload, TaskStateChangedPayload,
    ToolLoopDetectedPayload, TurnFinishedPayload, TurnStartedPayload, custom_kind,
};
use crate::params::ParamProfiles;
use crate::request::{PipelineRequest, RequestPipeline};
use crate::runtime::RuntimeDeps;
use crate::state::{LoopState, LoopStateMachine, TaskStateMachine, task_state_for_stop};
use crate::turn::{Observation, RequestSnapshot, StepRecord, TurnOutcome, TurnRequest};

/// 循环引擎。
#[derive(Clone)]
pub struct LoopEngine {
    deps: RuntimeDeps,
    config: LoopConfig,
    profiles: ParamProfiles,
    publisher: EventPublisher,
    pipeline: RequestPipeline,
    dispatcher: ToolDispatcher,
}

impl std::fmt::Debug for LoopEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoopEngine")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl LoopEngine {
    pub fn new(
        deps: RuntimeDeps,
        config: LoopConfig,
        request_config: RequestConfig,
        profiles: ParamProfiles,
        tool_policy: ToolPolicy,
        redactor: Option<Arc<dyn Redactor>>,
    ) -> Self {
        let publisher = {
            let p = EventPublisher::new(deps.events.clone(), deps.clock.clone());
            match redactor {
                Some(r) => p.with_redactor(r),
                None => p,
            }
        };
        let pipeline = RequestPipeline::new(
            deps.llm.clone(),
            publisher.clone(),
            deps.clock.clone(),
            deps.random.clone(),
            deps.prices.clone(),
            request_config,
        );
        let dispatcher = ToolDispatcher::new(
            deps.tools.clone(),
            deps.permission.clone(),
            deps.approval.clone(),
            publisher.clone(),
            deps.clock.clone(),
            tool_policy,
            config.clone(),
        );
        Self {
            deps,
            config,
            profiles,
            publisher,
            pipeline,
            dispatcher,
        }
    }

    pub fn config(&self) -> &LoopConfig {
        &self.config
    }

    pub fn events(&self) -> &EventPublisher {
        &self.publisher
    }

    /// 跑一次 turn。
    ///
    /// 除入口参数错误外，所有收敛路径都返回 `Ok(TurnOutcome)`，
    /// 终止原因与错误记录在 `stop_reason` / `error` 中（便于评测与重放）。
    pub async fn run_turn(&self, req: TurnRequest) -> Result<TurnOutcome> {
        let started_ms = self.deps.clock.now_ms();
        let trace_id = req.trace_id.unwrap_or_else(|| self.deps.ids.trace_id());
        let task_id = req.task_id.unwrap_or_else(|| self.deps.ids.task_id());
        let turn_id = self.deps.ids.turn_id();
        let session_str = req.session_id.map(|s| s.to_string());

        // ── 参数解析（解析链）──────────────────────────────────────────────
        let seed_model = req
            .model
            .clone()
            .or_else(|| self.profiles.global().model.clone())
            .unwrap_or_default();
        let resolved = self.profiles.resolve(
            &seed_model,
            &req.purpose,
            req.task_param_override.as_ref(),
            req.param_override.as_ref(),
        );
        if resolved.model.is_empty() {
            return Err(
                AgentError::config("未指定模型：TurnRequest::model 与全局参数档位都为空")
                    .with_code("runtime.model_missing"),
            );
        }

        // ── 工具定义（顺序固定 = 字典序，保证缓存前缀稳定）────────────────
        let mut tool_specs = match &req.tool_names {
            Some(names) => self.deps.tools.subset(names),
            None => self.deps.tools.specs(),
        };
        tool_specs.sort_by(|a, b| a.name.cmp(&b.name));
        let tool_names: Vec<String> = tool_specs.iter().map(|t| t.name.clone()).collect();

        // ── Task / Turn ───────────────────────────────────────────────────
        let mut budget = BudgetTracker::new(req.budget.clone(), started_ms);
        let mut ledger = CostLedger::new();
        let mut task = Task {
            id: task_id,
            trace_id,
            title: truncate(&req.user_input, 120),
            state: TaskState::Pending,
            created_ms: started_ms,
            updated_ms: started_ms,
            deadline_ms: req
                .budget
                .max_duration_ms
                .map(|d| started_ms.saturating_add(d as i64)),
            budget: req.budget.clone(),
            parent: req.parent_task,
            metadata: req.metadata.clone(),
        };
        let mut task_sm = TaskStateMachine::new(TaskState::Pending);
        let mut turn = Turn {
            id: turn_id,
            task_id,
            index: req.turn_index,
            user_input: req.user_input.clone(),
            started_ms,
            finished_ms: None,
            stop_reason: None,
        };
        let mut ids = EventContext {
            trace_id: Some(trace_id),
            turn_id: Some(turn_id),
            task_id: Some(task_id),
            step_id: None,
            tool_call_id: None,
            sub_agent_id: None,
        };

        self.set_task_state(
            &mut task_sm,
            &mut task,
            TaskState::Running,
            "turn_started",
            &ids,
        )?;
        self.publisher.emit(
            EventKind::TurnStarted,
            &ids,
            TurnStartedPayload {
                turn_index: req.turn_index,
                model: resolved.model.clone(),
                purpose: req.purpose.clone(),
                input_preview: truncate(&req.user_input, self.config.approval_preview_max_chars),
                input_chars: req.user_input.chars().count(),
                history_messages: req.history.len(),
                tools: tool_names.clone(),
                budget: req.budget.clone(),
            },
        );

        let mut sm = LoopStateMachine::new();
        let mut history: Vec<Message> = req.history.clone();
        let mut new_messages: Vec<Message> = Vec::new();
        let mut pending_user: Option<Message> = Some(Message::user(req.user_input.clone()));
        let mut steps: Vec<StepRecord> = Vec::new();
        let mut step_index: u32 = 0;
        let mut final_answer: Option<String> = None;
        let mut error: Option<AgentError> = None;
        let mut identical: Option<(String, u32)> = None;
        let mut consecutive_failures: u32 = 0;
        let mut empty_responses: u32 = 0;
        let mut approval_timeouts: u32 = 0;

        let turn_cancel = req.cancel.child();

        let stop: StopReason = 'outer: loop {
            // ── 取消 / 预算 / 步数 ────────────────────────────────────────
            if turn_cancel.is_cancelled() {
                break 'outer StopReason::Cancelled;
            }
            let now_ms = self.deps.clock.now_ms();
            if let Some(violation) = budget.check(now_ms) {
                let err = violation.to_error();
                self.publisher.emit(
                    EventKind::Error,
                    &ids,
                    BudgetExceededPayload {
                        violation: violation.clone(),
                        message: err.user_message(),
                    },
                );
                error = Some(err);
                break 'outer StopReason::BudgetExceeded;
            }
            if budget.steps() >= self.config.max_steps {
                break 'outer StopReason::MaxSteps;
            }

            // ── 组装上下文（稳定前缀在前，只追加）─────────────────────────
            self.set_loop_state(&mut sm, LoopState::ContextAssembled, &ids)?;
            let input = ContextInput {
                system_prompt: req.system_prompt.clone(),
                skill_instructions: req.skill_instructions.clone(),
                history: history.clone(),
                user_input: pending_user.clone(),
                tools: tool_specs.clone(),
                memory_snippets: req.memory_snippets.clone(),
                knowledge_snippets: req.knowledge_snippets.clone(),
                documents: req.documents.clone(),
                budget: self.config.context_budget,
            };
            let assembled = match self.deps.context.assemble(input, turn_cancel.child()).await {
                Ok(a) => a,
                Err(e) => {
                    self.emit_error(&ids, &e, "context.assemble");
                    let stop = stop_for_error(&e);
                    error = Some(e);
                    break 'outer stop;
                }
            };
            self.publisher.emit(
                EventKind::ContextAssembled,
                &ids,
                ContextAssembledPayload {
                    messages: assembled.messages.len(),
                    tools: assembled.tools.iter().map(|t| t.name.clone()).collect(),
                    estimated_tokens: assembled.estimated_tokens,
                    prefix_fingerprint: assembled.prefix_fingerprint.clone(),
                    compacted: assembled.compacted,
                    dropped: assembled.dropped.clone(),
                },
            );
            if self
                .config
                .context_budget
                .over_hard_limit(assembled.estimated_tokens)
            {
                let e = AgentError::ContextOverflow {
                    needed: assembled.estimated_tokens,
                    limit: self.config.context_budget.input_limit(),
                };
                self.emit_error(&ids, &e, "context.budget");
                error = Some(e);
                break 'outer StopReason::ContextOverflow;
            }

            // ── LLM 调用 ─────────────────────────────────────────────────
            self.set_loop_state(&mut sm, LoopState::LlmCalling, &ids)?;
            let step_id = self.deps.ids.step_id();
            ids.step_id = Some(step_id);
            let llm_started = self.deps.clock.now_ms();
            let state_before = sm.history().to_vec();
            self.emit_step_started(&ids, step_index, StepKind::LlmCall, None);

            let pipeline_req = PipelineRequest {
                model: resolved.model.clone(),
                purpose: req.purpose.clone(),
                context: assembled.clone(),
                params: resolved.params.clone(),
                thinking: resolved.thinking,
                tool_choice: resolved.tool_choice.clone(),
                param_sources: resolved.sources.clone(),
                ids: ids.clone(),
                session_id: session_str.clone(),
                user_id: req.user_id.clone(),
                stream: self.config.stream,
                emit_deltas: self.config.emit_deltas,
            };
            let out = match self
                .pipeline
                .execute(pipeline_req, turn_cancel.child())
                .await
            {
                Ok(o) => o,
                Err(e) => {
                    self.emit_error(&ids, &e, "llm.request");
                    self.emit_step_finished(
                        &ids,
                        step_index,
                        StepKind::LlmCall,
                        0,
                        false,
                        Some(e.sub_code()),
                    );
                    let stop = stop_for_error(&e);
                    error = Some(e);
                    break 'outer stop;
                }
            };

            budget.record_step();
            budget.record_usage(&out.response.usage, out.cost.total_micro_cny());
            ledger.record(out.cost.clone());

            // 历史只追加：先补本轮用户消息，再原样追加助手消息（含 reasoning_content）
            if let Some(u) = pending_user.take() {
                history.push(u.clone());
                new_messages.push(u);
            }
            let assistant = out.response.message.clone();
            history.push(assistant.clone());
            new_messages.push(assistant.clone());

            let llm_finished = self.deps.clock.now_ms();
            steps.push(StepRecord {
                step: Step {
                    id: step_id,
                    turn_id,
                    index: step_index,
                    kind: StepKind::LlmCall,
                    tool_name: None,
                    started_ms: llm_started,
                    finished_ms: Some(llm_finished),
                },
                duration_ms: llm_finished.saturating_sub(llm_started),
                usage: out.response.usage,
                cost_micro_cny: out.cost.total_micro_cny(),
                param_decisions: out.filtered.decisions.clone(),
                request: Some(RequestSnapshot {
                    model: out.request.model.clone(),
                    purpose: req.purpose.clone(),
                    message_count: out.request.messages.len(),
                    tools: out.request.tools.iter().map(|t| t.name.clone()).collect(),
                    estimated_input_tokens: out.request.estimate_input_tokens(),
                    prefix_fingerprint: assembled.prefix_fingerprint.clone(),
                    thinking: out.filtered.thinking,
                    attempts: out.attempts,
                }),
                tool_calls: assistant.tool_calls.clone(),
                observations: Vec::new(),
                state_path: state_before,
                note: None,
            });
            self.emit_step_finished(
                &ids,
                step_index,
                StepKind::LlmCall,
                llm_finished.saturating_sub(llm_started),
                true,
                None,
            );
            step_index += 1;

            // 预算即时熔断（避免明知超限还继续调工具）
            if let Some(violation) = budget.check(self.deps.clock.now_ms()) {
                let err = violation.to_error();
                self.publisher.emit(
                    EventKind::Error,
                    &ids,
                    BudgetExceededPayload {
                        violation,
                        message: err.user_message(),
                    },
                );
                error = Some(err);
                break 'outer StopReason::BudgetExceeded;
            }

            // ── 无 tool_calls：收敛 ──────────────────────────────────────
            if assistant.tool_calls.is_empty() {
                let text = assistant.text_content();
                if text.trim().is_empty() {
                    empty_responses += 1;
                    self.set_loop_state(&mut sm, LoopState::Observing, &ids)?;
                    if empty_responses >= self.config.max_empty_responses.max(1) {
                        let e = AgentError::llm("模型连续返回空响应，无法收敛")
                            .with_code("runtime.empty_response");
                        self.emit_error(&ids, &e, "llm.empty_response");
                        error = Some(e);
                        break 'outer StopReason::UnrecoverableError;
                    }
                    if self.config.empty_response_nudge {
                        let nudge =
                            Message::user("上一轮回复为空。请给出最终回答，或调用工具继续。");
                        history.push(nudge.clone());
                        new_messages.push(nudge);
                    }
                    continue 'outer;
                }
                final_answer = Some(text);
                break 'outer StopReason::FinalAnswer;
            }

            // ── 工具分发 ─────────────────────────────────────────────────
            self.set_loop_state(&mut sm, LoopState::ToolDispatching, &ids)?;
            let calls = assistant.tool_calls.clone();
            let agent_reason = assistant.text_content();

            // 重复调用检测（防死循环）：在执行前拦截，避免副作用
            let mut sig_state = identical.take();
            let mut detected: Option<(String, String, u32)> = None;
            for call in &calls {
                let sig = canonical_signature(&call.name, &call.arguments);
                match &mut sig_state {
                    Some((last, count)) if *last == sig => *count += 1,
                    _ => sig_state = Some((sig.clone(), 1)),
                }
                let count = sig_state.as_ref().map(|(_, c)| *c).unwrap_or(1);
                if count > self.config.max_identical_tool_calls.max(1) {
                    detected = Some((call.name.clone(), sig, count));
                    break;
                }
            }
            identical = sig_state;
            if let Some((tool, signature, repeats)) = detected {
                self.publisher.emit(
                    custom_kind(EVT_TOOL_LOOP_DETECTED),
                    &ids,
                    ToolLoopDetectedPayload {
                        tool,
                        signature,
                        repeats,
                        limit: self.config.max_identical_tool_calls,
                    },
                );
                for call in &calls {
                    let m = placeholder(call, "检测到重复工具调用，循环已中止");
                    history.push(m.clone());
                    new_messages.push(m);
                }
                break 'outer StopReason::ToolLoopDetected;
            }

            // 每個 tool_call 一步
            let mut call_steps: Vec<(StepId, i64)> = Vec::with_capacity(calls.len());
            for _ in &calls {
                call_steps.push((self.deps.ids.step_id(), self.deps.clock.now_ms()));
            }
            let parallel = self.config.parallel_tool_calls && calls.len() > 1;
            let mut outcomes: Vec<DispatchOutcome> = Vec::with_capacity(calls.len());
            let mut executed_upto = 0usize;

            if parallel {
                let mut futs = Vec::with_capacity(calls.len());
                for (i, call) in calls.iter().enumerate() {
                    let mut call_ids = ids.clone();
                    call_ids.step_id = Some(call_steps[i].0);
                    call_ids.tool_call_id = Some(call.id.clone());
                    self.emit_step_started(
                        &call_ids,
                        step_index + i as u32,
                        StepKind::ToolCall,
                        Some(call.name.clone()),
                    );
                    futs.push(self.dispatcher.dispatch(DispatchRequest {
                        call: call.clone(),
                        ids: call_ids,
                        session_id: session_str.clone(),
                        reason: agent_reason.clone(),
                        cancel: turn_cancel.child(),
                        deadline_ms: task.deadline_ms,
                        parallel: true,
                    }));
                }
                let results = futures::future::join_all(futs).await;
                for r in results {
                    match r {
                        Ok(o) => {
                            executed_upto += 1;
                            outcomes.push(o);
                        }
                        Err(e) => {
                            self.emit_error(&ids, &e, "tool.dispatch");
                            let stop = stop_for_error(&e);
                            error = Some(e);
                            for call in calls.iter().skip(executed_upto) {
                                let m = placeholder(call, "调用已中止");
                                history.push(m.clone());
                                new_messages.push(m);
                            }
                            break 'outer stop;
                        }
                    }
                }
            } else {
                for (i, call) in calls.iter().enumerate() {
                    let mut call_ids = ids.clone();
                    call_ids.step_id = Some(call_steps[i].0);
                    call_ids.tool_call_id = Some(call.id.clone());
                    self.emit_step_started(
                        &call_ids,
                        step_index + i as u32,
                        StepKind::ToolCall,
                        Some(call.name.clone()),
                    );
                    let result = self
                        .dispatcher
                        .dispatch(DispatchRequest {
                            call: call.clone(),
                            ids: call_ids,
                            session_id: session_str.clone(),
                            reason: agent_reason.clone(),
                            cancel: turn_cancel.child(),
                            deadline_ms: task.deadline_ms,
                            parallel: false,
                        })
                        .await;
                    match result {
                        Ok(o) => {
                            executed_upto += 1;
                            let stops = o.stops_loop();
                            outcomes.push(o);
                            if stops {
                                for rest in calls.iter().skip(executed_upto) {
                                    let m = placeholder(rest, "调用未执行：任务已中止");
                                    history.push(m.clone());
                                    new_messages.push(m);
                                }
                                break;
                            }
                        }
                        Err(e) => {
                            self.emit_error(&ids, &e, "tool.dispatch");
                            let stop = stop_for_error(&e);
                            error = Some(e);
                            for rest in calls.iter().skip(executed_upto) {
                                let m = placeholder(rest, "调用已中止");
                                history.push(m.clone());
                                new_messages.push(m);
                            }
                            break 'outer stop;
                        }
                    }
                }
            }

            // ── observation 回灌 ─────────────────────────────────────────
            let mut batch_gate: Option<Gate> = None;
            for (i, o) in outcomes.iter().enumerate() {
                history.push(o.message.clone());
                new_messages.push(o.message.clone());

                if o.surcharge_micro_cny > 0 {
                    let now_ms = self.deps.clock.now_ms();
                    ledger.record(CostEntry {
                        model: "-".into(),
                        purpose: "tool_surcharge".into(),
                        task_id: Some(task_id.to_string()),
                        session_id: session_str.clone(),
                        tool_name: Some(o.tool_name.clone()),
                        usage: Usage::default(),
                        tier: beijing_price_tier(now_ms),
                        token_cost_micro_cny: 0,
                        surcharge_micro_cny: o.surcharge_micro_cny,
                        ts_ms: now_ms,
                    });
                    budget.record_cost(o.surcharge_micro_cny);
                }

                if o.is_error {
                    consecutive_failures += 1;
                } else if o.executed {
                    consecutive_failures = 0;
                }
                if o.approval_timeout {
                    approval_timeouts += 1;
                } else if o.asked {
                    approval_timeouts = 0;
                }
                if matches!(o.gate, Gate::Aborted | Gate::NeedsHuman) {
                    batch_gate = Some(o.gate);
                }

                let (sid, started) = call_steps[i];
                let finished = self.deps.clock.now_ms();
                let mut call_ids = ids.clone();
                call_ids.step_id = Some(sid);
                call_ids.tool_call_id = Some(o.call_id.clone());

                if o.asked {
                    steps.push(StepRecord {
                        step: Step {
                            id: sid,
                            turn_id,
                            index: step_index,
                            kind: StepKind::Approval,
                            tool_name: Some(o.tool_name.clone()),
                            started_ms: started,
                            finished_ms: Some(finished),
                        },
                        duration_ms: 0,
                        usage: Usage::default(),
                        cost_micro_cny: 0,
                        param_decisions: Vec::new(),
                        request: None,
                        tool_calls: Vec::new(),
                        observations: Vec::new(),
                        state_path: vec![LoopState::ToolDispatching],
                        note: Some(format!("gate={:?}", o.gate)),
                    });
                    self.emit_step_finished(
                        &call_ids,
                        step_index,
                        StepKind::Approval,
                        0,
                        !o.is_error,
                        Some(format!("gate={:?}", o.gate)),
                    );
                    step_index += 1;
                }

                steps.push(StepRecord {
                    step: Step {
                        id: sid,
                        turn_id,
                        index: step_index,
                        kind: StepKind::ToolCall,
                        tool_name: Some(o.tool_name.clone()),
                        started_ms: started,
                        finished_ms: Some(finished),
                    },
                    duration_ms: o.duration_ms,
                    usage: Usage::default(),
                    cost_micro_cny: o.surcharge_micro_cny,
                    param_decisions: Vec::new(),
                    request: None,
                    tool_calls: vec![calls[i].clone()],
                    observations: vec![Observation {
                        call_id: o.call_id.clone(),
                        tool: o.tool_name.clone(),
                        executed: o.executed,
                        is_error: o.is_error,
                        content_chars: o.message.text_content().chars().count(),
                        gate: format!("{:?}", o.gate),
                    }],
                    state_path: vec![LoopState::ToolDispatching, LoopState::Observing],
                    note: None,
                });
                self.emit_step_finished(
                    &call_ids,
                    step_index,
                    StepKind::ToolCall,
                    o.duration_ms,
                    !o.is_error,
                    None,
                );
                step_index += 1;
            }

            self.set_loop_state(&mut sm, LoopState::Observing, &ids)?;

            if let Some(gate) = batch_gate {
                break 'outer match gate {
                    Gate::Aborted => StopReason::UserAborted,
                    _ => StopReason::NeedsHuman,
                };
            }
            if approval_timeouts >= self.config.max_approval_timeouts.max(1) {
                let e = AgentError::permission_denied("approval", "审批连续超时，需要人工介入");
                self.emit_error(&ids, &e, "approval.timeout");
                error = Some(e);
                break 'outer StopReason::NeedsHuman;
            }
            if consecutive_failures >= self.config.max_consecutive_tool_failures.max(1) {
                let e = AgentError::tool("loop", "工具连续失败达上限，无法自愈")
                    .with_code("runtime.tool_failures_exceeded");
                self.emit_error(&ids, &e, "tool.consecutive_failures");
                error = Some(e);
                break 'outer StopReason::UnrecoverableError;
            }
        };

        // ── 收敛 ─────────────────────────────────────────────────────────
        let finished_ms = self.deps.clock.now_ms();
        if let Err(e) = sm.finish(&stop) {
            // 状态机不一致属于内部不变量被破坏：记录但不吞掉终止原因
            self.emit_error(&ids, &e, "loop.finalize");
            if error.is_none() {
                error = Some(e);
            }
        }
        turn.finished_ms = Some(finished_ms);
        turn.stop_reason = Some(stop.clone());
        let final_state = task_state_for_stop(&stop);
        if let Err(e) = self.set_task_state(
            &mut task_sm,
            &mut task,
            final_state,
            &format!("stop:{stop:?}"),
            &ids,
        ) {
            self.emit_error(&ids, &e, "task.finalize");
            if error.is_none() {
                error = Some(e);
            }
        }

        let cost = ledger.summary();
        self.publisher.emit(
            EventKind::TurnFinished,
            &ids,
            TurnFinishedPayload {
                stop_reason: stop.clone(),
                steps: budget.steps(),
                duration_ms: finished_ms.saturating_sub(started_ms),
                final_answer_chars: final_answer
                    .as_deref()
                    .map(|s| s.chars().count())
                    .unwrap_or(0),
                cost_micro_cny: ledger.total_micro_cny(),
                tokens: ledger.total_tokens(),
                error_code: error.as_ref().map(|e| e.sub_code()),
                error_message: error.as_ref().map(|e| e.user_message()),
            },
        );

        Ok(TurnOutcome {
            task,
            turn,
            stop_reason: stop,
            final_answer,
            steps,
            messages: new_messages,
            history,
            ledger,
            cost,
            state_path: sm.history().to_vec(),
            duration_ms: finished_ms.saturating_sub(started_ms),
            error,
        })
    }

    // ── 内部工具 ──────────────────────────────────────────────────────────

    fn set_task_state(
        &self,
        sm: &mut TaskStateMachine,
        task: &mut Task,
        to: TaskState,
        reason: &str,
        ids: &EventContext,
    ) -> Result<()> {
        let from = sm.transition(to)?;
        task.state = to;
        task.updated_ms = self.deps.clock.now_ms();
        self.publisher.emit(
            EventKind::TaskStateChanged,
            ids,
            TaskStateChangedPayload {
                from,
                to,
                reason: reason.to_string(),
            },
        );
        Ok(())
    }

    fn set_loop_state(
        &self,
        sm: &mut LoopStateMachine,
        to: LoopState,
        ids: &EventContext,
    ) -> Result<()> {
        let from = sm.transition(to)?;
        self.publisher.emit(
            custom_kind(EVT_LOOP_STATE_CHANGED),
            ids,
            LoopStateChangedPayload {
                from,
                to,
                phase: to.phase(),
            },
        );
        Ok(())
    }

    fn emit_error(&self, ids: &EventContext, err: &AgentError, scope: &str) {
        self.publisher
            .emit(EventKind::Error, ids, ErrorPayload::from_error(err, scope));
    }

    fn emit_step_started(
        &self,
        ids: &EventContext,
        index: u32,
        kind: StepKind,
        tool_name: Option<String>,
    ) {
        self.publisher.emit(
            custom_kind(EVT_STEP_STARTED),
            ids,
            StepStartedPayload {
                index,
                kind,
                tool_name,
            },
        );
    }

    fn emit_step_finished(
        &self,
        ids: &EventContext,
        index: u32,
        kind: StepKind,
        duration_ms: i64,
        ok: bool,
        note: Option<String>,
    ) {
        self.publisher.emit(
            custom_kind(EVT_STEP_FINISHED),
            ids,
            StepFinishedPayload {
                index,
                kind,
                duration_ms,
                ok,
                note,
            },
        );
    }
}

/// 错误 → 终止原因。
pub fn stop_for_error(err: &AgentError) -> StopReason {
    match err {
        AgentError::Cancelled { .. } => StopReason::Cancelled,
        AgentError::ContextOverflow { .. } => StopReason::ContextOverflow,
        AgentError::BudgetExceeded { .. } => StopReason::BudgetExceeded,
        AgentError::PermissionDenied { .. } => StopReason::NeedsHuman,
        _ => StopReason::UnrecoverableError,
    }
}

/// 未执行调用的占位工具消息（保证 tool_calls 与 tool 结果严格配对）。
pub fn placeholder(call: &ToolCall, reason: &str) -> Message {
    Message::tool_result(call.id.clone(), format!("未执行：{reason}"))
}

/// 工具调用签名（名称 + 规范化参数），用于重复调用检测。
pub fn canonical_signature(name: &str, arguments: &str) -> String {
    match serde_json::from_str::<Value>(arguments) {
        Ok(v) => format!("{name}::{}", canonical_json(&v)),
        Err(_) => format!("{name}::raw::{arguments}"),
    }
}

/// 规范化 JSON（对象键排序），保证「同参」判定不受键序影响。
pub fn canonical_json(v: &Value) -> String {
    match v {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let body = keys
                .iter()
                .map(|k| {
                    format!(
                        "{}:{}",
                        serde_json::to_string(k).unwrap_or_else(|_| "\"\"".into()),
                        canonical_json(&map[*k])
                    )
                })
                .collect::<Vec<_>>()
                .join(",");
            format!("{{{body}}}")
        }
        Value::Array(items) => {
            let body = items
                .iter()
                .map(canonical_json)
                .collect::<Vec<_>>()
                .join(",");
            format!("[{body}]")
        }
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_signature_ignores_key_order_and_whitespace() {
        let a = canonical_signature("read_file", "{\"b\": 1, \"a\": {\"y\":2,\"x\":1}}");
        let b = canonical_signature("read_file", "{\"a\":{\"x\":1,\"y\":2},\"b\":1}");
        assert_eq!(a, b);
        assert_ne!(a, canonical_signature("read_file", "{\"a\":2}"));
    }

    #[test]
    fn canonical_signature_falls_back_to_raw_for_invalid_json() {
        let s = canonical_signature("t", "{not json");
        assert!(s.contains("raw"));
    }

    #[test]
    fn canonical_json_sorts_nested_objects() {
        let v: Value = serde_json::json!({"b":[1,{"z":1,"a":2}],"a":null});
        assert_eq!(
            canonical_json(&v),
            "{\"a\":null,\"b\":[1,{\"a\":2,\"z\":1}]}"
        );
    }

    #[test]
    fn error_maps_to_stop_reason() {
        assert_eq!(
            stop_for_error(&AgentError::cancelled("x")),
            StopReason::Cancelled
        );
        assert_eq!(
            stop_for_error(&AgentError::BudgetExceeded {
                used: 1.0,
                limit: 0.0,
                unit: "cny".into()
            }),
            StopReason::BudgetExceeded
        );
        assert_eq!(
            stop_for_error(&AgentError::ContextOverflow {
                needed: 2,
                limit: 1
            }),
            StopReason::ContextOverflow
        );
        assert_eq!(
            stop_for_error(&AgentError::permission_denied("t", "r")),
            StopReason::NeedsHuman
        );
        assert_eq!(
            stop_for_error(&AgentError::llm("boom")),
            StopReason::UnrecoverableError
        );
    }

    #[test]
    fn placeholder_message_is_paired() {
        let call = ToolCall::new("c1", "t", "{}");
        let m = placeholder(&call, "why");
        assert_eq!(m.tool_call_id.as_deref(), Some("c1"));
        assert!(m.text_content().contains("未执行"));
    }
}
