//! 强类型配置树（CFG-01）。
//!
//! 约定：
//! - 所有结构体都带 `#[serde(deny_unknown_fields)]`：写错字段名必须启动失败（CFG-01 验收）。
//!   未知字段的**路径级报错**由 [`crate::spec`] 的 schema 描述提供（serde 自身不带路径）。
//! - 不使用 `skip_serializing_if`：默认配置必须能完整序列化，供
//!   [`crate::layer::defaults_table`] 生成「内置默认层」与 schema 漂移测试使用。
//! - **配置树里永远不出现明文密钥**：只出现 [`SecretRef`]（指向来源），密钥值由
//!   [`crate::secrets`] 在运行期解析（CFG-03、XC-01）。

use std::collections::BTreeMap;

use agent_core::capabilities::{ReasoningEffort, ThinkingConfig};
use agent_core::traits::tool::SideEffect;
use serde::{Deserialize, Serialize};

/// 当前配置 schema 版本。破坏性变更必须递增并提供迁移路径（XC-05）。
pub const CONFIG_SCHEMA_VERSION: u32 = 1;

/// 根配置。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// 必须等于 [`CONFIG_SCHEMA_VERSION`]。
    pub schema_version: u32,
    pub llm: LlmConfig,
    pub request: RequestConfig,
    pub limits: LimitsConfig,
    pub context: ContextConfig,
    pub tools: ToolsConfig,
    pub permissions: PermissionsConfig,
    pub telemetry: TelemetryConfig,
    pub secrets: SecretsConfig,
    pub pricing: PricingConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            schema_version: CONFIG_SCHEMA_VERSION,
            llm: LlmConfig::default(),
            request: RequestConfig::default(),
            limits: LimitsConfig::default(),
            context: ContextConfig::default(),
            tools: ToolsConfig::default(),
            permissions: PermissionsConfig::default(),
            telemetry: TelemetryConfig::default(),
            secrets: SecretsConfig::default(),
            pricing: PricingConfig::default(),
        }
    }
}

// ── LLM ────────────────────────────────────────────────────────────────────

/// 模型与采样参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmConfig {
    /// provider 名（见 [`crate::providers`]）。默认 `deepseek`。
    pub provider: String,
    /// 模型名或别名（别名由 provider 事实表解析）。
    pub model: String,
    /// 覆盖 provider 默认 base_url。`strict_tools = true` 时必须指向 `/beta`。
    pub base_url: Option<String>,
    /// 是否启用 strict 工具 schema（DeepSeek 为 Beta，需 `/beta` base_url）。
    pub strict_tools: bool,
    /// 思考模式。**provider 默认开启**，本配置默认显式关闭以控成本（REQ-05）。
    pub thinking: ThinkingSettings,
    /// 思考开启时该参数静默失效（见能力矩阵），会被剔除并留痕。
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    /// 单次最大输出 token；`None` 表示按 provider 上限由请求侧决定。
    pub max_output_tokens: Option<u32>,
    pub stream: bool,
    /// provider 侧内容安全 / KVCache / 调度隔离分桶键。
    pub user_id: Option<String>,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            provider: "deepseek".to_string(),
            model: "deepseek-flash".to_string(),
            base_url: None,
            strict_tools: false,
            thinking: ThinkingSettings::default(),
            temperature: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            max_output_tokens: None,
            stream: true,
            user_id: None,
        }
    }
}

/// 思考模式设置（本地镜像类型，避免配置层直接依赖契约层细节）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThinkingSettings {
    pub enabled: bool,
    pub effort: Option<ReasoningEffort>,
}

impl ThinkingSettings {
    pub fn to_core(self) -> ThinkingConfig {
        ThinkingConfig {
            enabled: self.enabled,
            effort: self.effort,
        }
    }
}

impl Default for ThinkingSettings {
    /// 显式关闭：DeepSeek 思考默认开启会显著抬高成本与延迟，必须由参数档位显式打开（REQ-05）。
    fn default() -> Self {
        Self {
            enabled: false,
            effort: None,
        }
    }
}

// ── 请求 ──────────────────────────────────────────────────────────────────

/// 单次请求的超时与重试。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestConfig {
    pub timeout_ms: u64,
    pub connect_timeout_ms: u64,
    /// 流式空闲超时。**必须 < 600_000**：DeepSeek 10 分钟未开始推理会服务端断连。
    pub stream_idle_timeout_ms: u64,
    pub max_retries: u32,
    pub retry_initial_backoff_ms: u64,
    pub retry_max_backoff_ms: u64,
}

impl Default for RequestConfig {
    fn default() -> Self {
        Self {
            timeout_ms: 120_000,
            connect_timeout_ms: 10_000,
            stream_idle_timeout_ms: 300_000,
            max_retries: 3,
            retry_initial_backoff_ms: 500,
            retry_max_backoff_ms: 30_000,
        }
    }
}

// ── 限流与预算 ────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LimitsConfig {
    /// 本地并发上限；`None` 表示用 provider 账号级上限。
    pub max_concurrency: Option<u32>,
    /// 本地 QPS 上限；`None` 表示不额外限制。
    pub qps: Option<u32>,
    pub budget: BudgetSettings,
}

impl Default for LimitsConfig {
    fn default() -> Self {
        Self {
            max_concurrency: None,
            qps: None,
            budget: BudgetSettings::default(),
        }
    }
}

/// 预算熔断阈值（占位默认值，按部署规模调整）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BudgetSettings {
    /// 成本上限（元）。账本内部仍用微元整数（REQ-07）。
    pub max_cost_cny: Option<f64>,
    pub max_tokens: Option<u64>,
    pub max_steps: Option<u32>,
    pub max_duration_ms: Option<u64>,
}

impl Default for BudgetSettings {
    fn default() -> Self {
        Self {
            max_cost_cny: Some(20.0),
            max_tokens: Some(2_000_000),
            max_steps: Some(50),
            max_duration_ms: Some(900_000),
        }
    }
}

// ── 上下文 ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextConfig {
    /// 单次输入 token 上限；`None` 表示 `context_window - reserve_output_tokens`。
    pub max_input_tokens: Option<u32>,
    pub reserve_output_tokens: u32,
    /// 触发压缩的占用比（0.5–1.0）。
    pub compaction_trigger_ratio: f64,
    pub keep_recent_turns: u32,
    /// 上下文组装必须「稳定前缀在前、只追加不回改」。**禁止关闭**（前缀缓存红线）。
    pub stable_prefix: bool,
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            max_input_tokens: None,
            reserve_output_tokens: 32_768,
            compaction_trigger_ratio: 0.85,
            keep_recent_turns: 6,
            stable_prefix: true,
        }
    }
}

// ── 工具 ──────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolsConfig {
    pub enabled: bool,
    pub parallel_tool_calls: bool,
    /// 延迟加载工具（defer_loading / tool_search）。**Chat Completions 不支持**，开启即报错（D3）。
    pub deferred_loading: bool,
    pub max_tool_result_bytes: u64,
    pub tool_timeout_ms: u64,
    /// 单 turn 内最大工具循环步数（防死循环）。
    pub max_iterations: u32,
}

impl Default for ToolsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            parallel_tool_calls: true,
            deferred_loading: false,
            max_tool_result_bytes: 1_048_576,
            tool_timeout_ms: 120_000,
            max_iterations: 32,
        }
    }
}

// ── 权限 ──────────────────────────────────────────────────────────────────

/// 全局权限模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionMode {
    /// 交由 `agent_core::traits::permission::default_decision`（D9：只读 Auto + 写 Ask）。
    Default,
    /// 全局自动放行。**不允许**：会绕过 D9/PERM-14 红线。
    Auto,
    Ask,
    Deny,
}

/// 单条权限规则。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PermissionRule {
    /// 工具名（精确匹配或 `*` 后缀通配，如 `fs_*`）。
    pub tool: String,
    pub side_effect: SideEffect,
    /// 必须显式（`default` 非法）；不可逆副作用禁止 `auto`。
    pub decision: PermissionMode,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PermissionsConfig {
    pub mode: PermissionMode,
    pub ask_timeout_ms: u64,
    /// 是否允许「本会话内始终允许」（不可逆操作永不提供）。
    pub allow_session_grant: bool,
    pub rules: Vec<PermissionRule>,
}

impl Default for PermissionsConfig {
    fn default() -> Self {
        Self {
            mode: PermissionMode::Default,
            ask_timeout_ms: 60_000,
            allow_session_grant: true,
            rules: Vec::new(),
        }
    }
}

// ── 可观测性 ──────────────────────────────────────────────────────────────

/// 脱敏模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RedactionMode {
    /// 全量脱敏（唯一允许的生产取值）。
    Full,
    /// 关闭脱敏。**禁止**（XC-01 安全基线）。
    Off,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TelemetryConfig {
    pub enabled: bool,
    /// `error` / `warn` / `info` / `debug` / `trace`。
    pub log_level: String,
    pub persist_events: bool,
    pub redaction: RedactionMode,
    pub jsonl_path: Option<String>,
    pub max_payload_bytes: u64,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            log_level: "info".to_string(),
            persist_events: true,
            redaction: RedactionMode::Full,
            jsonl_path: None,
            max_payload_bytes: 262_144,
        }
    }
}

// ── 密钥 ──────────────────────────────────────────────────────────────────

/// 密钥来源引用。**配置里只有引用，没有明文**。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SecretRef {
    /// 读环境变量。
    Env { var: String },
    /// 读系统 keyring（feature `keyring`，默认关闭）。
    Keyring { service: String, account: String },
    /// 调外部命令取 stdout（如 `op read`、`security find-generic-password -w`）。
    Command { argv: Vec<String> },
}

impl SecretRef {
    /// 不含密钥值的可日志化描述。
    pub fn describe(&self) -> String {
        match self {
            Self::Env { var } => format!("env:{var}"),
            Self::Keyring { service, account } => format!("keyring:{service}/{account}"),
            Self::Command { argv } => {
                let head = argv.first().map(String::as_str).unwrap_or("<empty>");
                format!("command:{head} ({} args)", argv.len())
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SecretsConfig {
    pub api_key: SecretRef,
    /// 允许配置文件内出现明文密钥。**必须为 false**（XC-01）。
    pub allow_plaintext: bool,
}

impl Default for SecretsConfig {
    fn default() -> Self {
        Self {
            api_key: SecretRef::Env {
                var: "DEEPSEEK_API_KEY".to_string(),
            },
            allow_plaintext: false,
        }
    }
}

// ── 价目 ──────────────────────────────────────────────────────────────────

/// 单价（微元 / 每百万 token）。语义与 `agent_core::pricing::TokenPrice` 一致。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenPriceSpec {
    pub input_miss: u64,
    pub input_hit: u64,
    pub output: u64,
}

impl TokenPriceSpec {
    pub fn to_core(self) -> agent_core::pricing::TokenPrice {
        agent_core::pricing::TokenPrice {
            input_miss: self.input_miss,
            input_hit: self.input_hit,
            output: self.output,
        }
    }
}

/// 价目覆盖条目。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PriceOverride {
    pub model: String,
    pub peak: TokenPriceSpec,
    pub off_peak: TokenPriceSpec,
    /// `YYYY-MM-DD`。
    pub effective_from: String,
}

impl PriceOverride {
    pub fn to_core(&self) -> agent_core::pricing::ModelPricing {
        agent_core::pricing::ModelPricing {
            model: self.model.clone(),
            peak: self.peak.to_core(),
            off_peak: self.off_peak.to_core(),
            effective_from: self.effective_from.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PricingConfig {
    /// 是否允许使用内置**占位**单价。生产账本必须置 false 并提供 `overrides`。
    pub use_placeholder_prices: bool,
    pub overrides: Vec<PriceOverride>,
    /// 附加计费单价覆盖（键：`document_parse` / `search` / `fetch` / `tts` / `asr`）。
    /// 单位见 [`crate::providers::SURCHARGE_UNITS`]。
    pub surcharges: BTreeMap<String, u64>,
}

impl Default for PricingConfig {
    fn default() -> Self {
        Self {
            use_placeholder_prices: true,
            overrides: Vec::new(),
            surcharges: BTreeMap::new(),
        }
    }
}
