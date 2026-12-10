//! CLI 装配层：把各业务模块的具体实现注入 `agent-core` 契约。
//!
//! 装配链路（ADR-0001 D1：CLI 只是薄壳）：
//! - `agent-config`：四层配置 → provider 事实表 → `SecretRef` 解析 → `PatternRedactor`
//! - `agent-llm`：`DeepSeekClient` 实现 `LlmClient`（Chat Completions，D3）
//! - `agent-tools`：`InMemoryToolRegistry` 实现 `ToolRegistry`（读写 + 命令执行）
//! - `agent-permission`：`DefaultPermissionEngine` + `StdioApprovalChannel` + JSONL 审计（D9）
//! - `agent-context`：`DefaultContextAssembler` + `RuleCompactor` 实现 `ContextAssembler`
//! - `agent-testkit::bus`：`EventBus` 实现 `EventSink`，出口统一脱敏
//! - `agent-runtime`：`AgentRuntime` 只持有 trait 对象，不感知上述具体实现
//!
//! 库代码不使用 `unwrap` / `expect`：所有失败都返回 [`CliFailure`]（内部为 `AgentError`）。

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use agent_config::schema::{PermissionMode, PermissionRule};
use agent_config::secrets::register_secret;
use agent_config::{
    CommandSecretSource, Config, EffectiveConfig, EnvSecretSource, LoadOptions, Overrides,
    PatternRedactor, RedactingSink, SecretResolver, default_config_path, load, providers,
};
use agent_context::{AssemblerConfig, CompactionPolicy, DefaultContextAssembler};
use agent_core::AgentError;
use agent_core::event::{EventSink, EventSubscriber, Redactor};
use agent_core::ids::{Clock, SystemClock};
use agent_core::task::Budget;
use agent_core::traits::context::ContextBudget;
use agent_core::traits::permission::ApprovalChannel;
use agent_core::traits::tool::ToolRegistry;
use agent_core::{CancelToken, Timeouts};
use agent_llm::{DeepSeekClient, DeepSeekConfig};
use agent_permission::{
    DefaultPermissionEngine, JsonlAuditLog, Policy, Rule, RuleEffect, RuleMatch,
    StdioApprovalChannel,
};
use agent_runtime::{
    AgentRuntime, LoopConfig, ParamProfile, ParamProfiles, RequestConfig, RetryPolicy, ToolPolicy,
    TurnOutcome, TurnRequest,
};
use agent_testkit::bus::{BusConfig, EventBus};
use agent_testkit::record::{EventRecorder, RecordOptions};
use agent_tools::{InMemoryToolRegistry, builtin_tools};
use secrecy::ExposeSecret;

use crate::cli::{Cli, Command, ConfigCommand};

/// 进程环境注入点。生产从 `std::env` 读取；测试可注入隔离的 map。
#[derive(Debug, Clone, Default)]
pub struct CliEnv {
    /// 同时供配置层（`AGENT_CONFIG__*`）与密钥来源使用。
    pub vars: BTreeMap<String, String>,
}

impl CliEnv {
    /// 读取当前进程环境。
    pub fn from_process() -> Self {
        Self {
            vars: std::env::vars().collect(),
        }
    }
}

/// CLI 层错误：保留 `AgentError` 的可判定性，同时给出稳定退出码。
#[derive(Debug)]
pub enum CliFailure {
    /// 配置加载 / 校验 / 密钥解析失败。
    Config(AgentError),
    /// 提示词缺失。
    PromptMissing,
    /// 模块装配失败。
    Assembly(AgentError),
    /// 运行时执行失败。
    Run(AgentError),
    /// 用户取消。
    Cancelled,
}

impl CliFailure {
    /// 稳定退出码：0 成功，2 配置，3 权限，4 预算，130 取消，1 其他。
    pub fn exit_code(&self) -> u8 {
        match self {
            Self::Config(err) | Self::Assembly(err) | Self::Run(err) => exit_code_for_error(err),
            Self::PromptMissing => 2,
            Self::Cancelled => 130,
        }
    }

    /// 面向用户的单行消息（不含密钥 / prompt 原文）。
    pub fn user_message(&self) -> String {
        match self {
            Self::Config(err) | Self::Assembly(err) | Self::Run(err) => err.user_message(),
            Self::PromptMissing => {
                "请用 --prompt 提供任务，或通过 stdin 输入（stdin 不能是交互终端）".to_string()
            }
            Self::Cancelled => "任务已取消".to_string(),
        }
    }
}

impl fmt::Display for CliFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.user_message())
    }
}

impl std::error::Error for CliFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Config(err) | Self::Assembly(err) | Self::Run(err) => Some(err),
            _ => None,
        }
    }
}

impl From<AgentError> for CliFailure {
    fn from(err: AgentError) -> Self {
        if err.is_cancelled() {
            Self::Cancelled
        } else {
            Self::Assembly(err)
        }
    }
}

/// `AgentError` → 退出码。
pub fn exit_code_for_error(err: &AgentError) -> u8 {
    match err {
        AgentError::Config(_) | AgentError::InvalidArgument { .. } => 2,
        AgentError::PermissionDenied { .. } => 3,
        AgentError::BudgetExceeded { .. } => 4,
        AgentError::Cancelled { .. } => 130,
        _ => 1,
    }
}

/// `TurnOutcome` → 退出码（终止原因优先于内部错误）。
pub fn exit_code_for_outcome(outcome: &TurnOutcome) -> u8 {
    use agent_core::task::StopReason;
    if outcome.is_success() {
        return 0;
    }
    match outcome.stop_reason {
        StopReason::UserAborted | StopReason::NeedsHuman => 3,
        StopReason::BudgetExceeded => 4,
        StopReason::Cancelled => 130,
        _ => outcome.error().map(exit_code_for_error).unwrap_or(1),
    }
}

/// 命令结果：`config` 子命令返回文本；`run` 返回完整 turn 结果。
#[derive(Debug)]
pub enum CommandResult {
    Text(String),
    Turn(Box<TurnOutcome>),
}

/// 已完成装配的运行时与可观测句柄。
pub struct Assembled {
    pub runtime: AgentRuntime,
    pub effective: EffectiveConfig,
    pub bus: EventBus,
    pub tools: Arc<InMemoryToolRegistry>,
    pub permission: Arc<dyn agent_core::traits::permission::PermissionEngine>,
    pub redactor: Arc<dyn Redactor>,
    /// 事件落盘器（`telemetry.jsonl_path` 配置时启用）。
    pub event_recorder: Option<Arc<EventRecorder>>,
    /// 实际使用的（别名解析后的）模型名。
    pub model: String,
    pub budget: Budget,
}

impl fmt::Debug for Assembled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Assembled")
            .field("model", &self.model)
            .field("tools", &self.tools.names())
            .field("budget", &self.budget)
            .finish_non_exhaustive()
    }
}

/// 加载四层配置；CLI 参数作为最高优先级覆盖层。
pub fn load_config(cli: &Cli, env: &CliEnv) -> Result<EffectiveConfig, CliFailure> {
    let mut options = LoadOptions::new().env_map(env.vars.clone());
    let file = match cli.config.clone() {
        Some(path) => Some(path),
        None => default_config_path().filter(|path| path.is_file()),
    };
    if let Some(path) = file {
        options = options.file(path);
    }

    let mut overrides = Overrides::new();
    if let Some(run) = matches_run(&cli.command) {
        if let Some(model) = &run.model {
            overrides = overrides.set("llm.model", model.clone());
        }
        if let Some(max_steps) = run.max_steps {
            if max_steps == 0 {
                return Err(CliFailure::Config(AgentError::invalid_argument(
                    "--max-steps",
                    "必须 ≥ 1",
                )));
            }
            overrides = overrides.set("limits.budget.max_steps", i64::from(max_steps));
        }
        if let Some(budget) = run.budget {
            if !budget.is_finite() || budget <= 0.0 {
                return Err(CliFailure::Config(AgentError::invalid_argument(
                    "--budget",
                    "必须是正数（单位：元）",
                )));
            }
            overrides = overrides.set("limits.budget.max_cost_cny", budget);
        }
    }

    load(options.overrides(overrides)).map_err(CliFailure::Config)
}

fn matches_run(command: &Command) -> Option<&crate::cli::RunArgs> {
    match command {
        Command::Run(args) => Some(args),
        _ => None,
    }
}

/// 把配置里的权限规则翻译成 `agent-permission` 策略。
///
/// 空策略即 D9 默认策略（只读 Auto / 写 Ask / 不可逆 Ask 且永不 Auto）。
fn build_policy(config: &Config) -> Result<Policy, AgentError> {
    let mut policy = Policy::empty();
    policy.description = Some(
        "由 agent-cli 从分层配置装配（D9 默认：只读 Auto / 写 Ask；策略由设计者定义）".to_string(),
    );

    let global_rule = match config.permissions.mode {
        PermissionMode::Default => None,
        PermissionMode::Ask => Some(Rule::new(
            "cli.global.ask",
            RuleEffect::Ask,
            RuleMatch::default(),
        )),
        PermissionMode::Deny => Some(Rule::new(
            "cli.global.deny",
            RuleEffect::Deny,
            RuleMatch::default(),
        )),
        // 配置校验已拒绝全局 Auto；这里保留防御分支，避免将来绕过校验时静默放行。
        PermissionMode::Auto => {
            return Err(AgentError::config(
                "permissions.mode = auto 会绕过 D9「只读 Auto + 写 Ask」红线",
            )
            .with_code("cli.permission_global_auto"));
        }
    };
    if let Some(rule) = global_rule {
        policy.rules.push(rule.with_reason("CLI 全局权限模式"));
    }
    for (index, rule) in config.permissions.rules.iter().enumerate() {
        policy.rules.push(convert_rule(rule, index)?);
    }
    Ok(policy)
}

fn convert_rule(rule: &PermissionRule, index: usize) -> Result<Rule, AgentError> {
    let effect = match rule.decision {
        PermissionMode::Default => {
            return Err(AgentError::config(format!(
                "permissions.rules[{index}].decision 不能是 default"
            ))
            .with_code("cli.permission_rule_default"));
        }
        PermissionMode::Auto if rule.side_effect.is_irreversible() => {
            return Err(AgentError::config(format!(
                "permissions.rules[{index}] 试图自动放行不可逆操作"
            ))
            .with_code("cli.permission_irreversible_auto"));
        }
        PermissionMode::Auto => RuleEffect::Allow,
        PermissionMode::Ask => RuleEffect::Ask,
        PermissionMode::Deny => RuleEffect::Deny,
    };
    if effect == RuleEffect::Allow && rule.side_effect.is_irreversible() {
        return Err(AgentError::config(format!(
            "permissions.rules[{index}] 不可逆操作永不 Auto（D9 / PERM-14）"
        ))
        .with_code("cli.permission_irreversible_auto"));
    }
    let matcher = RuleMatch {
        tool: Some(rule.tool.clone()),
        side_effects: vec![rule.side_effect],
        ..RuleMatch::default()
    };
    Ok(Rule::new(format!("cli.config.{index}"), effect, matcher)
        .with_reason(format!("配置规则：{} → {:?}", rule.tool, rule.decision)))
}

fn audit_path(effective: &EffectiveConfig) -> PathBuf {
    if let Some(path) = effective.config().telemetry.jsonl_path.as_ref()
        && let Some(parent) = Path::new(path).parent()
        && !parent.as_os_str().is_empty()
    {
        return parent.join("audit.jsonl");
    }
    std::env::temp_dir()
        .join("agent-by-rust")
        .join("audit.jsonl")
}

fn budget_from(config: &Config) -> Budget {
    let source = &config.limits.budget;
    Budget {
        max_cost_micro_cny: source
            .max_cost_cny
            .map(|cny| (cny * agent_core::pricing::MICRO_CNY_PER_CNY as f64).round() as u64),
        max_tokens: source.max_tokens,
        max_steps: source.max_steps,
        max_duration_ms: source.max_duration_ms,
    }
}

fn build_profiles(config: &Config, model: &str) -> ParamProfiles {
    let mut profile = ParamProfile::new()
        .with_model(model)
        .with_thinking(config.llm.thinking.to_core());
    if let Some(value) = config.llm.temperature {
        profile = profile.with_param("temperature", value);
    }
    if let Some(value) = config.llm.top_p {
        profile = profile.with_param("top_p", value);
    }
    if let Some(value) = config.llm.presence_penalty {
        profile = profile.with_param("presence_penalty", value);
    }
    if let Some(value) = config.llm.frequency_penalty {
        profile = profile.with_param("frequency_penalty", value);
    }
    profile = profile.with_param(
        "max_tokens",
        i64::from(config.llm.max_output_tokens.unwrap_or(8_192)),
    );
    ParamProfiles::new(profile)
}

/// 完整装配：配置 → 密钥 → 脱敏 → 总线 → LLM / 工具 / 权限 / 上下文 → Runtime。
pub fn assemble(cli: &Cli, env: &CliEnv) -> Result<Assembled, CliFailure> {
    let effective = load_config(cli, env)?;
    // 持有 owned 快照，避免在把 effective 移入 Assembled 时仍被借用。
    let config = effective.config().clone();

    // provider 事实表：显式复核别名与能力矩阵（加载期校验之外再确认一次）。
    let provider = providers::provider(&config.llm.provider).ok_or_else(|| {
        CliFailure::Config(
            AgentError::config(format!("未知 provider `{}`", config.llm.provider))
                .with_code("cli.unknown_provider"),
        )
    })?;
    let resolved = provider.resolve(&config.llm.model).ok_or_else(|| {
        CliFailure::Config(
            AgentError::config(format!(
                "未知模型 `{}`（可用：{}）",
                config.llm.model,
                provider.known_names().join(", ")
            ))
            .with_code("cli.unknown_model"),
        )
    })?;
    let base_url = effective.effective_base_url().ok_or_else(|| {
        CliFailure::Config(AgentError::config("无法确定 base_url").with_code("cli.base_url"))
    })?;

    // 密钥只经 SecretRef 解析，不进入 argv / 日志 / 错误信息。
    let resolver = SecretResolver::new(vec![
        Box::new(EnvSecretSource::from_map(env.vars.clone())),
        Box::new(CommandSecretSource::default()),
    ]);
    let api_key = resolver
        .resolve_api_key(&config.secrets)
        .map_err(CliFailure::Config)?;
    let api_key_text = api_key.expose_secret().to_string();

    let mut pattern = PatternRedactor::new().map_err(CliFailure::Assembly)?;
    register_secret(&mut pattern, &api_key);
    let redactor: Arc<dyn Redactor> = Arc::new(pattern);

    // 总线出口脱敏 + 各模块入口再包一层 RedactingSink（双保险）。
    let bus = EventBus::with_config(
        BusConfig::new()
            .redactor(redactor.clone())
            .forward_llm_delta(false),
    );
    let sink: Arc<dyn EventSink> = Arc::new(RedactingSink::new(
        Arc::new(bus.clone()) as Arc<dyn EventSink>,
        redactor.clone(),
    ));
    // 事件落盘（可选）：默认跳过不可持久化的 LlmDelta，落盘前再过一次脱敏。
    let event_recorder = match config.telemetry.jsonl_path.as_ref() {
        Some(path)
            if config.telemetry.enabled && config.telemetry.persist_events && !path.is_empty() =>
        {
            if let Some(parent) = Path::new(path).parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|err| {
                    CliFailure::Assembly(
                        AgentError::config(format!(
                            "创建事件目录 `{}` 失败：{err}",
                            parent.display()
                        ))
                        .with_source(err),
                    )
                })?;
            }
            let recorder = Arc::new(
                EventRecorder::to_file_with(
                    path,
                    RecordOptions::new()
                        .redactor(redactor.clone())
                        .max_payload_bytes(config.telemetry.max_payload_bytes as usize),
                )
                .map_err(CliFailure::Assembly)?,
            );
            let _forwarder = bus.spawn_forwarder(recorder.clone() as Arc<dyn EventSubscriber>);
            Some(recorder)
        }
        _ => None,
    };
    let clock: Arc<dyn Clock> = Arc::new(SystemClock);

    // LLM：能力矩阵 / 别名 / 价目全部来自 agent-config 事实表。
    let models = provider
        .models
        .iter()
        .map(|(name, facts)| (name.clone(), facts.capabilities.clone()))
        .collect::<BTreeMap<_, _>>();
    let mut llm_config = DeepSeekConfig::new(base_url, api_key_text);
    llm_config.models = models;
    llm_config.aliases = provider.aliases.clone();
    llm_config.prices = effective.price_table();
    llm_config.timeouts = Timeouts {
        connect: Duration::from_millis(config.request.connect_timeout_ms),
        first_byte: Duration::from_millis(config.request.stream_idle_timeout_ms),
        overall: Duration::from_millis(config.request.timeout_ms),
    };
    llm_config.strict_tools = config.llm.strict_tools;
    llm_config.holidays = BTreeSet::new();
    llm_config.validate().map_err(CliFailure::Assembly)?;
    let llm = Arc::new(
        DeepSeekClient::new(llm_config, sink.clone(), clock.clone())
            .map_err(CliFailure::Assembly)?,
    ) as Arc<dyn agent_core::traits::llm::LlmClient>;

    // 工具：只读（read_file/list_dir/search_text）+ 写（write_file）+ 命令执行（run_command）。
    let registry = InMemoryToolRegistry::new();
    if config.tools.enabled {
        for tool in builtin_tools() {
            registry.register(tool).map_err(CliFailure::Assembly)?;
        }
    }
    let tools = Arc::new(registry);

    // 权限：D9 默认策略 + Stdio 审批 + append-only 审计；脱敏贯穿预览/事件/审计。
    let policy = build_policy(&config).map_err(CliFailure::Config)?;
    let audit =
        Arc::new(JsonlAuditLog::open(audit_path(&effective)).map_err(CliFailure::Assembly)?);
    let ask_timeout = Duration::from_millis(config.permissions.ask_timeout_ms);
    let permission = Arc::new(
        DefaultPermissionEngine::builder(policy, redactor.clone())
            .events(sink.clone())
            .audit(audit)
            .clock(clock.clone())
            .approval_timeout(Some(ask_timeout))
            .build()
            .map_err(CliFailure::Assembly)?,
    ) as Arc<dyn agent_core::traits::permission::PermissionEngine>;
    let approval = Arc::new(StdioApprovalChannel::stdio().with_timeout(Some(ask_timeout)))
        as Arc<dyn ApprovalChannel>;

    // 上下文：稳定前缀在前、规则压缩、软阈值按配置比例推导。
    let context_window = resolved.facts.capabilities.context_window;
    let reserved = config.context.reserve_output_tokens as usize;
    let usable = context_window.saturating_sub(reserved);
    let soft_limit = (usable as f64 * config.context.compaction_trigger_ratio) as usize;
    let assembler_config = AssemblerConfig {
        policy: CompactionPolicy {
            protected_recent_tool_results: config.context.keep_recent_turns as usize,
            ..CompactionPolicy::default()
        },
        max_documents: resolved.facts.capabilities.max_documents_per_request as usize,
        ..AssemblerConfig::default()
    };
    let context = Arc::new(
        DefaultContextAssembler::with_rule_compactor(assembler_config).with_sink(sink.clone()),
    ) as Arc<dyn agent_core::traits::context::ContextAssembler>;

    // Runtime：只接收 trait 对象与配置值。
    let workspace_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let loop_config = LoopConfig {
        max_steps: config.limits.budget.max_steps.unwrap_or(12),
        parallel_tool_calls: config.tools.parallel_tool_calls,
        context_budget: ContextBudget {
            context_window,
            reserved_output_tokens: reserved,
            soft_limit_tokens: soft_limit.max(1),
        },
        tool_timeout: Some(Duration::from_millis(config.tools.tool_timeout_ms)),
        max_tool_result_chars: usize::try_from(config.tools.max_tool_result_bytes)
            .unwrap_or(usize::MAX),
        approval_preview_max_chars: 2_000,
        empty_response_nudge: true,
        stream: config.llm.stream,
        emit_deltas: false,
        ..LoopConfig::default()
    };
    let request_config = RequestConfig {
        overall_timeout: Duration::from_millis(config.request.timeout_ms),
        retry: RetryPolicy {
            max_attempts: config.request.max_retries.saturating_add(1),
            base_delay_ms: config.request.retry_initial_backoff_ms,
            max_delay_ms: config.request.retry_max_backoff_ms,
            jitter: true,
        },
        enforce_reasoning_roundtrip: true,
        require_pricing: false,
    };
    let runtime = AgentRuntime::builder(
        llm,
        tools.clone(),
        permission.clone(),
        context,
        sink.clone(),
    )
    .approval(approval)
    .clock(clock)
    .prices(effective.price_table())
    .config(loop_config)
    .request_config(request_config)
    .profiles(build_profiles(&config, resolved.canonical))
    .tool_policy(ToolPolicy {
        workspace_root,
        allowed_paths: Vec::new(),
        allow_network: false,
        // 来自配置的 permissions.allow_session_grant；不可逆操作仍由运行时硬兜底拒绝。
        allow_session_grant: effective.config().permissions.allow_session_grant,
    })
    .redactor(redactor.clone())
    .build()
    .map_err(CliFailure::Assembly)?;

    Ok(Assembled {
        runtime,
        effective,
        bus,
        tools,
        permission,
        redactor,
        event_recorder,
        model: resolved.canonical.to_string(),
        budget: budget_from(&config),
    })
}

/// 执行 CLI 命令。
pub async fn run_command(
    cli: Cli,
    env: &CliEnv,
    stdin_prompt: Option<String>,
    cancel: CancelToken,
) -> Result<CommandResult, CliFailure> {
    match &cli.command {
        Command::Config(args) => {
            let effective = load_config(&cli, env)?;
            match args.command {
                ConfigCommand::Check => {
                    let mut lines = vec!["配置校验通过".to_string()];
                    for warning in effective.warnings() {
                        lines.push(warning.render());
                    }
                    for source in effective.sources() {
                        lines.push(format!("来源：{}", source.label));
                    }
                    Ok(CommandResult::Text(lines.join("\n")))
                }
                ConfigCommand::Info => Ok(CommandResult::Text(config_info(&effective))),
            }
        }
        Command::Run(args) => {
            let prompt = args
                .prompt
                .clone()
                .or(stdin_prompt)
                .ok_or(CliFailure::PromptMissing)?;
            if prompt.trim().is_empty() {
                return Err(CliFailure::PromptMissing);
            }
            let assembled = assemble(&cli, env)?;
            let request = TurnRequest::new(prompt)
                .with_model(assembled.model.clone())
                .with_budget(assembled.budget.clone())
                .with_purpose("cli_run")
                .with_cancel(cancel);
            let outcome = assembled.runtime.run_turn(request).await.map_err(|err| {
                if err.is_cancelled() {
                    CliFailure::Cancelled
                } else {
                    CliFailure::Run(err)
                }
            })?;
            if outcome.error().is_some_and(AgentError::is_cancelled) {
                return Err(CliFailure::Cancelled);
            }
            Ok(CommandResult::Turn(Box::new(outcome)))
        }
    }
}

/// 脱敏后的配置摘要（不含密钥、prompt、响应原文）。
fn config_info(effective: &EffectiveConfig) -> String {
    let config = effective.config();
    let resolved = effective.resolved_model();
    let model = resolved
        .as_ref()
        .map(|r| r.canonical.to_string())
        .unwrap_or_else(|| config.llm.model.clone());
    let base_url = effective
        .effective_base_url()
        .unwrap_or_else(|| "<unknown>".into());
    let tools = if config.tools.enabled {
        builtin_tools()
            .iter()
            .map(|tool| tool.spec().name.clone())
            .collect::<Vec<_>>()
            .join(", ")
    } else {
        "<disabled>".to_string()
    };
    format!(
        "provider = {}\nmodel = {}（请求名 {}）\nbase_url = {}\n权限模式 = {:?}（D9：只读 Auto / 写 Ask / 不可逆 Ask）\n审批超时 = {} ms\n工具 = {}\n日志级别 = {}（可在运行时用 RUST_LOG 覆盖）\n审计 = append-only JSONL\n\n注意：{}",
        config.llm.provider,
        model,
        config.llm.model,
        base_url,
        config.permissions.mode,
        config.permissions.ask_timeout_ms,
        tools,
        config.telemetry.log_level,
        providers::PRICE_PLACEHOLDER_NOTICE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::RunArgs;
    use clap::Parser;

    fn run_cli(args: &[&str]) -> Cli {
        Cli::try_parse_from(args).expect("test cli parse")
    }

    #[tokio::test]
    async fn missing_api_key_has_clear_error_and_no_secret_leak() {
        let cli = run_cli(&["agent", "run", "--prompt", "hello"]);
        let err = run_command(cli, &CliEnv::default(), None, CancelToken::new())
            .await
            .expect_err("must fail without api key");
        let msg = err.user_message();
        assert!(msg.contains("DEEPSEEK_API_KEY"), "{msg}");
        assert!(msg.contains("API Key"), "{msg}");
        assert!(!msg.contains("sk-"), "{msg}");
        assert_eq!(err.exit_code(), 2);
    }

    #[tokio::test]
    async fn prompt_can_come_from_stdin() {
        let cli = run_cli(&["agent", "run"]);
        let err = run_command(
            cli,
            &CliEnv::default(),
            Some("   ".to_string()),
            CancelToken::new(),
        )
        .await
        .expect_err("blank stdin prompt must fail before api key");
        assert!(matches!(err, CliFailure::PromptMissing));
        assert_eq!(err.exit_code(), 2);
    }

    #[test]
    fn d9_policy_uses_default_decision_for_empty_rules() {
        let policy = build_policy(&Config::default()).expect("policy");
        assert!(policy.rules.is_empty());
        assert!(
            policy
                .description
                .as_deref()
                .is_some_and(|s| s.contains("D9"))
        );
    }

    #[test]
    fn ask_mode_adds_global_ask_rule() {
        let mut config = Config::default();
        config.permissions.mode = PermissionMode::Ask;
        let policy = build_policy(&config).expect("policy");
        assert_eq!(policy.rules.len(), 1);
        assert_eq!(policy.rules[0].effect, RuleEffect::Ask);
    }

    #[test]
    fn cli_overrides_are_applied_to_config() {
        let cli = Cli {
            config: None,
            log_level: None,
            command: Command::Run(RunArgs {
                model: Some("deepseek-v4-flash".into()),
                prompt: Some("hi".into()),
                max_steps: Some(3),
                budget: Some(1.25),
            }),
        };
        let effective = load_config(&cli, &CliEnv::default()).expect("load");
        assert_eq!(effective.config().llm.model, "deepseek-v4-flash");
        assert_eq!(effective.config().limits.budget.max_steps, Some(3));
        assert_eq!(effective.config().limits.budget.max_cost_cny, Some(1.25));
    }

    #[test]
    fn exit_codes_are_stable() {
        assert_eq!(exit_code_for_error(&AgentError::config("x")), 2);
        assert_eq!(
            exit_code_for_error(&AgentError::permission_denied("t", "r")),
            3
        );
        assert_eq!(
            exit_code_for_error(&AgentError::BudgetExceeded {
                used: 1.0,
                limit: 0.5,
                unit: "x".into()
            }),
            4
        );
        assert_eq!(exit_code_for_error(&AgentError::cancelled("x")), 130);
    }
}
