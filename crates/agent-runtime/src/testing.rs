//! 测试替身（fake 实现）。
//!
//! 无外网、无具体实现依赖：所有外部能力都在这里用可脚本化的替身实现，
//! 供本 crate 的单元/集成测试以及上层 crate（CLI / EVAL）复用。

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use agent_core::cancel::CancelToken;
use agent_core::capabilities::{ModelCapabilities, Range};
use agent_core::error::{AgentError, Result};
use agent_core::event::{AgentEvent, EventKind, EventSink};
use agent_core::ids::Clock;
use agent_core::message::{ContentPart, FinishReason, Message, Role, ToolCall, Usage};
use agent_core::traits::context::{AssembledContext, ContextAssembler, ContextInput};
use agent_core::traits::llm::{
    ChatRequest, ChatResponse, ChatStreamEvent, LlmClient, LlmStream, ToolCallDelta,
};
use agent_core::traits::permission::{
    ApprovalChannel, ApprovalOutcome, ApprovalRequest, PermissionEngine, PermissionOutcome,
    PermissionRequest, default_decision,
};
use agent_core::traits::tool::{Tool, ToolContext, ToolOutput, ToolRegistry, ToolSpec};
use serde_json::Value;

// ── 事件 ────────────────────────────────────────────────────────────────────

/// 记录所有事件的 sink。
#[derive(Debug, Default)]
pub struct RecordingSink {
    events: Mutex<Vec<AgentEvent>>,
}

impl RecordingSink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn events(&self) -> Vec<AgentEvent> {
        self.events.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn kinds(&self) -> Vec<EventKind> {
        self.events().into_iter().map(|e| e.kind).collect()
    }

    pub fn kind_names(&self) -> Vec<String> {
        self.events()
            .into_iter()
            .map(|e| match &e.kind {
                EventKind::Other(s) => s.clone(),
                other => serde_json::to_value(other)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_string))
                    .unwrap_or_default(),
            })
            .collect()
    }

    pub fn of_kind(&self, kind: &EventKind) -> Vec<AgentEvent> {
        self.events()
            .into_iter()
            .filter(|e| &e.kind == kind)
            .collect()
    }

    pub fn by_name(&self, name: &str) -> Vec<AgentEvent> {
        self.events()
            .into_iter()
            .filter(|e| kind_name(&e.kind) == name)
            .collect()
    }

    pub fn len(&self) -> usize {
        self.events().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl EventSink for RecordingSink {
    fn emit(&self, event: AgentEvent) {
        if let Ok(mut g) = self.events.lock() {
            g.push(event);
        }
    }
}

/// 事件种类名（自定义种类返回其字符串）。
pub fn kind_name(kind: &EventKind) -> String {
    match kind {
        EventKind::Other(s) => s.clone(),
        other => serde_json::to_value(other)
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_default(),
    }
}

// ── 时钟 ────────────────────────────────────────────────────────────────────

/// 每次读数后自动前进的确定性时钟（用于时长预算与耗时断言）。
#[derive(Debug)]
pub struct SteppingClock {
    now: AtomicI64,
    step_ms: i64,
}

impl SteppingClock {
    pub fn new(start_ms: i64, step_ms: i64) -> Self {
        Self {
            now: AtomicI64::new(start_ms),
            step_ms,
        }
    }

    pub fn set(&self, now_ms: i64) {
        self.now.store(now_ms, Ordering::SeqCst);
    }
}

impl Clock for SteppingClock {
    fn now_ms(&self) -> i64 {
        let v = self.now.load(Ordering::SeqCst);
        self.now
            .store(v.saturating_add(self.step_ms), Ordering::SeqCst);
        v
    }

    fn monotonic_ms(&self) -> i64 {
        self.now_ms()
    }
}

// ── LLM ─────────────────────────────────────────────────────────────────────

/// 脚本化回复。
#[derive(Debug, Clone)]
pub enum LlmReply {
    /// 返回一条助手消息。
    Message {
        message: Message,
        usage: Usage,
        finish_reason: FinishReason,
    },
    /// 返回错误。
    Fail { message: String, retryable: bool },
    /// 挂起直到被取消（用于取消测试）。
    Hang,
}

impl LlmReply {
    /// 纯文本回答。
    pub fn answer(text: impl Into<String>) -> Self {
        Self::Message {
            message: Message::assistant(text),
            usage: Usage {
                prompt_tokens: 100,
                completion_tokens: 20,
                prompt_cache_hit_tokens: 80,
                prompt_cache_miss_tokens: 20,
                reasoning_tokens: 0,
            },
            finish_reason: FinishReason::Stop,
        }
    }

    /// 带工具调用的助手消息（可带 reasoning_content）。
    pub fn tool_calls(calls: Vec<ToolCall>, reasoning: Option<String>) -> Self {
        Self::Message {
            message: Message::assistant_tool_calls(calls, reasoning),
            usage: Usage {
                prompt_tokens: 120,
                completion_tokens: 30,
                prompt_cache_hit_tokens: 100,
                prompt_cache_miss_tokens: 20,
                reasoning_tokens: 10,
            },
            finish_reason: FinishReason::ToolCalls,
        }
    }

    pub fn fail(message: impl Into<String>, retryable: bool) -> Self {
        Self::Fail {
            message: message.into(),
            retryable,
        }
    }
}

/// 脚本化 LLM：按顺序返回预设回复，并记录收到的每个请求。
#[derive(Debug)]
pub struct ScriptedLlm {
    provider: String,
    caps: Arc<ModelCapabilities>,
    script: Mutex<VecDeque<LlmReply>>,
    requests: Mutex<Vec<ChatRequest>>,
    calls: AtomicUsize,
    /// 每次调用前的固定延迟。
    delay: Option<Duration>,
}

impl ScriptedLlm {
    pub fn new(caps: ModelCapabilities, script: Vec<LlmReply>) -> Self {
        Self {
            provider: "fake".into(),
            caps: Arc::new(caps),
            script: Mutex::new(script.into()),
            requests: Mutex::new(Vec::new()),
            calls: AtomicUsize::new(0),
            delay: None,
        }
    }

    pub fn with_delay(mut self, delay: Duration) -> Self {
        self.delay = Some(delay);
        self
    }

    pub fn requests(&self) -> Vec<ChatRequest> {
        self.requests.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn next_reply(&self) -> LlmReply {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mut guard = self.script.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .pop_front()
            .unwrap_or_else(|| LlmReply::fail("script exhausted: 模型被调用次数超出脚本", false))
    }

    fn record(&self, request: &ChatRequest) {
        if let Ok(mut g) = self.requests.lock() {
            g.push(request.clone());
        }
    }
}

#[async_trait::async_trait]
impl LlmClient for ScriptedLlm {
    fn provider(&self) -> &str {
        &self.provider
    }

    fn capabilities(&self, model: &str) -> Option<Arc<ModelCapabilities>> {
        if model == self.caps.model {
            Some(self.caps.clone())
        } else {
            None
        }
    }

    async fn complete(&self, request: ChatRequest, _cancel: CancelToken) -> Result<ChatResponse> {
        self.record(&request);
        if let Some(d) = self.delay {
            tokio::time::sleep(d).await;
        }
        match self.next_reply() {
            LlmReply::Message {
                message,
                usage,
                finish_reason,
            } => Ok(ChatResponse {
                model: request.model.clone(),
                message,
                usage,
                finish_reason,
                param_decisions: Vec::new(),
                request_id: Some(format!("req-{}", self.call_count())),
            }),
            LlmReply::Fail { message, retryable } => {
                Err(AgentError::llm(message).mark_retryable(retryable))
            }
            LlmReply::Hang => {
                tokio::time::sleep(Duration::from_secs(3_600)).await;
                Err(AgentError::llm("hang"))
            }
        }
    }

    fn stream(&self, request: ChatRequest, _cancel: CancelToken) -> LlmStream {
        self.record(&request);
        let reply = self.next_reply();
        let events = match reply {
            LlmReply::Message {
                message,
                usage,
                finish_reason,
            } => message_to_stream_events(&message, usage, finish_reason),
            LlmReply::Fail { message, retryable } => {
                let err = AgentError::llm(message).mark_retryable(retryable);
                return Box::pin(futures::stream::iter(vec![Err(err)]));
            }
            LlmReply::Hang => {
                return Box::pin(futures::stream::pending::<Result<ChatStreamEvent>>());
            }
        };
        Box::pin(futures::stream::iter(events.into_iter().map(Ok)))
    }
}

/// 把一条完整消息拆成流式增量（测试流式组装）。
pub fn message_to_stream_events(
    message: &Message,
    usage: Usage,
    finish_reason: FinishReason,
) -> Vec<ChatStreamEvent> {
    let mut out = Vec::new();
    if let Some(r) = &message.reasoning_content {
        for chunk in r.split_inclusive(' ') {
            out.push(ChatStreamEvent::ReasoningDelta {
                text: chunk.to_string(),
            });
        }
    }
    let text = message.text_content();
    if !text.is_empty() {
        for chunk in text.split_inclusive(' ') {
            out.push(ChatStreamEvent::TextDelta {
                text: chunk.to_string(),
            });
        }
    }
    for (i, c) in message.tool_calls.iter().enumerate() {
        out.push(ChatStreamEvent::ToolCallDelta(ToolCallDelta {
            index: i,
            id: Some(c.id.clone()),
            name: Some(c.name.clone()),
            arguments_delta: Some(c.arguments.clone()),
        }));
    }
    out.push(ChatStreamEvent::Usage(usage));
    out.push(ChatStreamEvent::Finished { finish_reason });
    out
}

/// DeepSeek flash 风格的能力快照（测试用；生产值来自集中配置）。
pub fn deepseek_flash_caps() -> ModelCapabilities {
    ModelCapabilities {
        model: "deepseek-flash".into(),
        context_window: 1_000_000,
        max_output_tokens: 384_000,
        max_concurrency: 2500,
        supports_tools: true,
        supports_parallel_tool_calls: true,
        supports_strict_tools: false,
        supports_deferred_tool_loading: false,
        requires_reasoning_roundtrip_with_tools: true,
        supports_thinking: true,
        thinking_enabled_by_default: true,
        supports_reasoning_effort: true,
        params_ignored_when_thinking: vec![
            "temperature".into(),
            "presence_penalty".into(),
            "frequency_penalty".into(),
        ],
        top_p_range_when_thinking: Some(Range {
            min: 0.95,
            max: 1.0,
        }),
        supports_temperature: true,
        supports_top_p: true,
        supports_presence_penalty: true,
        supports_frequency_penalty: true,
        temperature_range: Some(Range { min: 0.0, max: 2.0 }),
        supports_vision: true,
        supports_documents: true,
        max_documents_per_request: 20,
        supports_json_mode: true,
        supports_prefix_cache: true,
        cache_block_tokens: 64,
    }
}

// ── 工具 ────────────────────────────────────────────────────────────────────

/// 工具行为。
#[derive(Clone)]
pub enum ToolBehavior {
    Output(ToolOutput),
    Fail(String),
    /// 挂起直到取消。
    Hang,
    /// 自定义（同步闭包）。
    Custom(Arc<dyn Fn(Value) -> Result<ToolOutput> + Send + Sync>),
}

impl std::fmt::Debug for ToolBehavior {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Output(o) => f.debug_tuple("Output").field(o).finish(),
            Self::Fail(s) => f.debug_tuple("Fail").field(s).finish(),
            Self::Hang => f.write_str("Hang"),
            Self::Custom(_) => f.write_str("Custom"),
        }
    }
}

/// 静态工具：固定行为 + 记录调用。
#[derive(Debug)]
pub struct StaticTool {
    spec: ToolSpec,
    behavior: ToolBehavior,
    calls: Mutex<Vec<Value>>,
}

impl StaticTool {
    pub fn new(spec: ToolSpec, behavior: ToolBehavior) -> Self {
        Self {
            spec,
            behavior,
            calls: Mutex::new(Vec::new()),
        }
    }

    /// 只读工具，返回固定文本。
    pub fn read_only(name: &str, output: &str) -> Self {
        let mut spec = agent_core::traits::tool::read_only_spec(name, "fake read tool");
        spec.parameters = serde_json::json!({
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"]
        });
        Self::new(spec, ToolBehavior::Output(ToolOutput::ok(output)))
    }

    /// 写操作工具（默认触发审批）。
    pub fn write(name: &str, output: &str) -> Self {
        let mut spec = agent_core::traits::tool::write_spec(name, "fake write tool");
        spec.parameters = serde_json::json!({
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path"]
        });
        Self::new(spec, ToolBehavior::Output(ToolOutput::ok(output)))
    }

    pub fn calls(&self) -> Vec<Value> {
        self.calls.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn call_count(&self) -> usize {
        self.calls().len()
    }
}

#[async_trait::async_trait]
impl Tool for StaticTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(&self, args: Value, _ctx: ToolContext) -> Result<ToolOutput> {
        if let Ok(mut g) = self.calls.lock() {
            g.push(args.clone());
        }
        match &self.behavior {
            ToolBehavior::Output(o) => Ok(o.clone()),
            ToolBehavior::Fail(msg) => {
                Err(AgentError::tool(self.spec.name.clone(), msg.clone())
                    .with_hint("检查参数后重试"))
            }
            ToolBehavior::Hang => {
                tokio::time::sleep(Duration::from_secs(3_600)).await;
                Err(AgentError::tool(self.spec.name.clone(), "hang"))
            }
            ToolBehavior::Custom(f) => f(args),
        }
    }
}

/// 内存工具注册表。
#[derive(Default)]
pub struct InMemoryToolRegistry {
    tools: RwLock<BTreeMap<String, Arc<dyn Tool>>>,
}

impl std::fmt::Debug for InMemoryToolRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InMemoryToolRegistry")
            .field(
                "tools",
                &self
                    .specs()
                    .iter()
                    .map(|s| s.name.clone())
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl InMemoryToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_tools(tools: Vec<Arc<dyn Tool>>) -> Self {
        let reg = Self::new();
        for t in tools {
            let _ = reg.register(t);
        }
        reg
    }
}

impl ToolRegistry for InMemoryToolRegistry {
    fn register(&self, tool: Arc<dyn Tool>) -> Result<()> {
        let name = tool.spec().name.clone();
        let mut guard = self
            .tools
            .write()
            .map_err(|_| AgentError::internal("registry lock poisoned"))?;
        if guard.contains_key(&name) {
            return Err(AgentError::invalid_argument(
                "tool",
                format!("工具 `{name}` 已存在（禁止静默覆盖）"),
            ));
        }
        guard.insert(name, tool);
        Ok(())
    }

    fn unregister(&self, name: &str) -> Result<()> {
        let mut guard = self
            .tools
            .write()
            .map_err(|_| AgentError::internal("registry lock poisoned"))?;
        guard.remove(name);
        Ok(())
    }

    fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.read().ok()?.get(name).cloned()
    }

    fn specs(&self) -> Vec<ToolSpec> {
        self.tools
            .read()
            .map(|g| g.values().map(|t| t.spec().clone()).collect())
            .unwrap_or_default()
    }

    fn subset(&self, names: &[String]) -> Vec<ToolSpec> {
        let guard = match self.tools.read() {
            Ok(g) => g,
            Err(_) => return Vec::new(),
        };
        names
            .iter()
            .filter_map(|n| guard.get(n))
            .map(|t| t.spec().clone())
            .collect()
    }
}

// ── 权限与审批 ──────────────────────────────────────────────────────────────

/// 策略权限引擎：默认走 D9 兜底策略，可按工具名覆盖。
#[derive(Debug, Default)]
pub struct PolicyPermissionEngine {
    overrides: BTreeMap<String, PermissionOutcome>,
    approvals: Mutex<Vec<(String, ApprovalOutcome)>>,
}

impl PolicyPermissionEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_override(mut self, tool: &str, outcome: PermissionOutcome) -> Self {
        self.overrides.insert(tool.to_string(), outcome);
        self
    }

    pub fn approvals(&self) -> Vec<(String, ApprovalOutcome)> {
        self.approvals.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

#[async_trait::async_trait]
impl PermissionEngine for PolicyPermissionEngine {
    async fn decide(
        &self,
        request: &PermissionRequest,
        _cancel: CancelToken,
    ) -> Result<PermissionOutcome> {
        Ok(self
            .overrides
            .get(&request.tool.name)
            .cloned()
            .unwrap_or_else(|| default_decision(&request.tool)))
    }

    async fn record_approval(
        &self,
        request: &PermissionRequest,
        outcome: &ApprovalOutcome,
    ) -> Result<()> {
        if let Ok(mut g) = self.approvals.lock() {
            g.push((request.tool.name.clone(), outcome.clone()));
        }
        Ok(())
    }
}

/// 脚本化审批通道。
#[derive(Debug)]
pub struct ScriptedApprovalChannel {
    outcomes: Mutex<VecDeque<ApprovalOutcome>>,
    requests: Mutex<Vec<ApprovalRequest>>,
    default_outcome: ApprovalOutcome,
}

impl ScriptedApprovalChannel {
    pub fn new(outcomes: Vec<ApprovalOutcome>) -> Self {
        Self {
            outcomes: Mutex::new(outcomes.into()),
            requests: Mutex::new(Vec::new()),
            default_outcome: ApprovalOutcome::Denied,
        }
    }

    pub fn always(outcome: ApprovalOutcome) -> Self {
        Self {
            outcomes: Mutex::new(VecDeque::new()),
            requests: Mutex::new(Vec::new()),
            default_outcome: outcome,
        }
    }

    pub fn requests(&self) -> Vec<ApprovalRequest> {
        self.requests.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

#[async_trait::async_trait]
impl ApprovalChannel for ScriptedApprovalChannel {
    async fn ask(&self, request: ApprovalRequest, _cancel: CancelToken) -> Result<ApprovalOutcome> {
        if let Ok(mut g) = self.requests.lock() {
            g.push(request);
        }
        let mut guard = self.outcomes.lock().unwrap_or_else(|e| e.into_inner());
        Ok(guard
            .pop_front()
            .unwrap_or_else(|| self.default_outcome.clone()))
    }
}

// ── 上下文 ──────────────────────────────────────────────────────────────────

/// 直通组装器：system + skill 指令 + history + user_input，**不做任何裁剪**
/// （因此 `reasoning_content` 一定原样保留）。
#[derive(Debug, Default)]
pub struct PassThroughAssembler {
    inputs: Mutex<Vec<ContextInput>>,
}

impl PassThroughAssembler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn inputs(&self) -> Vec<ContextInput> {
        self.inputs.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

#[async_trait::async_trait]
impl ContextAssembler for PassThroughAssembler {
    async fn assemble(
        &self,
        input: ContextInput,
        _cancel: CancelToken,
    ) -> Result<AssembledContext> {
        if let Ok(mut g) = self.inputs.lock() {
            g.push(input.clone());
        }
        let mut messages: Vec<Message> = Vec::new();
        if !input.system_prompt.is_empty() {
            messages.push(Message::system(input.system_prompt.clone()));
        }
        for s in &input.skill_instructions {
            messages.push(Message::system(s.clone()));
        }
        messages.extend(input.history.iter().cloned());
        if let Some(u) = input.user_input.clone() {
            messages.push(u);
        }
        let tools = input.tools.clone();
        let estimated_tokens = messages.iter().map(|m| m.estimate_tokens()).sum::<usize>()
            + tools
                .iter()
                .map(|t| {
                    agent_core::message::estimate_tokens_from_chars(
                        &(t.name.len() + t.description.len() + t.parameters.to_string().len()),
                    )
                })
                .sum::<usize>();
        let mut fp_input = input.system_prompt.clone();
        for s in &input.skill_instructions {
            fp_input.push_str(s);
        }
        for t in &tools {
            fp_input.push_str(&t.name);
            fp_input.push_str(&t.parameters.to_string());
        }
        Ok(AssembledContext {
            messages,
            tools,
            estimated_tokens,
            prefix_fingerprint: fnv1a_hex(fp_input.as_bytes()),
            dropped: Vec::new(),
            compacted: false,
        })
    }
}

/// FNV-1a 指纹（测试替身用；生产实现用 sha256，见 CTX 契约）。
pub fn fnv1a_hex(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

// ── 便捷构造 ────────────────────────────────────────────────────────────────

/// 构造工具调用。
pub fn call(id: &str, name: &str, args: Value) -> ToolCall {
    ToolCall::new(id, name, args.to_string())
}

/// 统计某个角色消息里带 tool_calls 且缺 reasoning_content 的条数。
pub fn missing_reasoning(messages: &[Message]) -> usize {
    messages
        .iter()
        .filter(|m| {
            m.role == Role::Assistant && !m.tool_calls.is_empty() && m.reasoning_content.is_none()
        })
        .count()
}

/// 提取所有助手消息的 reasoning_content。
pub fn reasoning_contents(messages: &[Message]) -> Vec<String> {
    messages
        .iter()
        .filter(|m| m.role == Role::Assistant)
        .filter_map(|m| m.reasoning_content.clone())
        .collect()
}

/// 文本分片辅助（测试断言用）。
pub fn text_of(message: &Message) -> String {
    message
        .content
        .iter()
        .filter_map(|p| match p {
            ContentPart::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("")
}
