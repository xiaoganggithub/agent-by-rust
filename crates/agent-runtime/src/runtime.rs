//! 运行时装配：依赖注入 + 主入口。
//!
//! 本 crate **只依赖 `agent-core` 的 trait**，不依赖任何具体实现，
//! 因此 LLM / 工具 / 权限 / 上下文 / 事件 的实现可以并行开发并任意替换。

use std::sync::Arc;

use agent_core::error::{AgentError, Result};
use agent_core::event::{EventSink, Redactor};
use agent_core::ids::{Clock, IdGen, RandomSource, SystemClock, SystemIdGen, SystemRandom};
use agent_core::pricing::PriceTable;
use agent_core::traits::context::ContextAssembler;
use agent_core::traits::llm::LlmClient;
use agent_core::traits::permission::{ApprovalChannel, PermissionEngine};
use agent_core::traits::tool::ToolRegistry;

use crate::config::{LoopConfig, RequestConfig, ToolPolicy};
use crate::loop_engine::LoopEngine;
use crate::params::{ParamProfile, ParamProfiles};
use crate::turn::{TurnOutcome, TurnRequest};

/// 运行时依赖（全部经构造参数注入）。
#[derive(Clone)]
pub struct RuntimeDeps {
    pub llm: Arc<dyn LlmClient>,
    pub tools: Arc<dyn ToolRegistry>,
    pub permission: Arc<dyn PermissionEngine>,
    /// 审批通道（`None` 时 Ask 决策会以 `StopReason::NeedsHuman` 收敛）。
    pub approval: Option<Arc<dyn ApprovalChannel>>,
    pub context: Arc<dyn ContextAssembler>,
    pub events: Arc<dyn EventSink>,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
    pub random: Arc<dyn RandomSource>,
    pub prices: PriceTable,
}

impl std::fmt::Debug for RuntimeDeps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RuntimeDeps")
            .field("llm", &self.llm.provider())
            .field("has_approval", &self.approval.is_some())
            .field("prices_models", &self.prices.models.len())
            .finish_non_exhaustive()
    }
}

/// Agent 运行时。
#[derive(Debug, Clone)]
pub struct AgentRuntime {
    engine: LoopEngine,
    deps: RuntimeDeps,
}

impl AgentRuntime {
    /// 构造器（必需依赖：LLM / 工具 / 权限 / 上下文 / 事件）。
    pub fn builder(
        llm: Arc<dyn LlmClient>,
        tools: Arc<dyn ToolRegistry>,
        permission: Arc<dyn PermissionEngine>,
        context: Arc<dyn ContextAssembler>,
        events: Arc<dyn EventSink>,
    ) -> RuntimeBuilder {
        RuntimeBuilder::new(llm, tools, permission, context, events)
    }

    /// 主入口：跑一次 turn。
    pub async fn run_turn(&self, request: TurnRequest) -> Result<TurnOutcome> {
        self.engine.run_turn(request).await
    }

    pub fn deps(&self) -> &RuntimeDeps {
        &self.deps
    }

    pub fn engine(&self) -> &LoopEngine {
        &self.engine
    }
}

/// 运行时构造器。
pub struct RuntimeBuilder {
    llm: Arc<dyn LlmClient>,
    tools: Arc<dyn ToolRegistry>,
    permission: Arc<dyn PermissionEngine>,
    approval: Option<Arc<dyn ApprovalChannel>>,
    context: Arc<dyn ContextAssembler>,
    events: Arc<dyn EventSink>,
    clock: Option<Arc<dyn Clock>>,
    ids: Option<Arc<dyn IdGen>>,
    random: Option<Arc<dyn RandomSource>>,
    prices: PriceTable,
    config: LoopConfig,
    request_config: RequestConfig,
    profiles: Option<ParamProfiles>,
    tool_policy: ToolPolicy,
    redactor: Option<Arc<dyn Redactor>>,
}

impl std::fmt::Debug for RuntimeBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RuntimeBuilder")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl RuntimeBuilder {
    pub fn new(
        llm: Arc<dyn LlmClient>,
        tools: Arc<dyn ToolRegistry>,
        permission: Arc<dyn PermissionEngine>,
        context: Arc<dyn ContextAssembler>,
        events: Arc<dyn EventSink>,
    ) -> Self {
        Self {
            llm,
            tools,
            permission,
            approval: None,
            context,
            events,
            clock: None,
            ids: None,
            random: None,
            prices: PriceTable::default(),
            config: LoopConfig::default(),
            request_config: RequestConfig::default(),
            profiles: None,
            tool_policy: ToolPolicy::default(),
            redactor: None,
        }
    }

    pub fn approval(mut self, channel: Arc<dyn ApprovalChannel>) -> Self {
        self.approval = Some(channel);
        self
    }

    pub fn clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = Some(clock);
        self
    }

    pub fn ids(mut self, ids: Arc<dyn IdGen>) -> Self {
        self.ids = Some(ids);
        self
    }

    pub fn random(mut self, random: Arc<dyn RandomSource>) -> Self {
        self.random = Some(random);
        self
    }

    pub fn prices(mut self, prices: PriceTable) -> Self {
        self.prices = prices;
        self
    }

    pub fn config(mut self, config: LoopConfig) -> Self {
        self.config = config;
        self
    }

    pub fn request_config(mut self, config: RequestConfig) -> Self {
        self.request_config = config;
        self
    }

    pub fn profiles(mut self, profiles: ParamProfiles) -> Self {
        self.profiles = Some(profiles);
        self
    }

    pub fn tool_policy(mut self, policy: ToolPolicy) -> Self {
        self.tool_policy = policy;
        self
    }

    pub fn redactor(mut self, redactor: Arc<dyn Redactor>) -> Self {
        self.redactor = Some(redactor);
        self
    }

    /// 组装运行时。默认：系统时钟 / 系统 ID / 系统随机源 / 空价目表 / 中性参数档位。
    pub fn build(self) -> Result<AgentRuntime> {
        if self.config.max_steps == 0 {
            return Err(AgentError::config("LoopConfig::max_steps 必须 ≥ 1")
                .with_code("runtime.invalid_config"));
        }
        let deps = RuntimeDeps {
            llm: self.llm,
            tools: self.tools,
            permission: self.permission,
            approval: self.approval,
            context: self.context,
            events: self.events,
            clock: self
                .clock
                .unwrap_or_else(|| Arc::new(SystemClock) as Arc<dyn Clock>),
            ids: self
                .ids
                .unwrap_or_else(|| Arc::new(SystemIdGen) as Arc<dyn IdGen>),
            random: self
                .random
                .unwrap_or_else(|| Arc::new(SystemRandom) as Arc<dyn RandomSource>),
            prices: self.prices,
        };
        let profiles = self.profiles.unwrap_or_else(|| {
            ParamProfiles::new(
                ParamProfile::new()
                    .with_thinking(agent_core::capabilities::ThinkingConfig::off())
                    .with_param("max_tokens", 8_192i64),
            )
        });
        let engine = LoopEngine::new(
            deps.clone(),
            self.config,
            self.request_config,
            profiles,
            self.tool_policy,
            self.redactor,
        );
        Ok(AgentRuntime { engine, deps })
    }
}
