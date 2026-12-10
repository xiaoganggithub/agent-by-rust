//! DeepSeek 适配器配置（LLM-03）。
//!
//! **本 crate 不依赖 `agent-config`**：装配（读 TOML / 环境变量 / 热更新）由 CLI 在 Wave 2 完成。
//! 这里只定义「适配器需要的全部 provider 事实」，且**所有 provider 差异都必须来自配置**
//! （`ModelCapabilities` + 价目表），库内禁止出现 `if model == "deepseek-..."`。
//!
//! [`defaults`] 提供一组**待 CFG 覆盖**的基线值（能力矩阵 / 别名 / 占位价目），
//! 便于测试与首次装配；生产值必须由 CFG-01 集中配置。

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use agent_core::{AgentError, ModelCapabilities, PriceTable, Result, Timeouts};

/// DeepSeek 适配器配置。
#[derive(Clone)]
pub struct DeepSeekConfig {
    /// 基础地址，如 `https://api.deepseek.com/v1`；strict 工具需 `/beta`（如 `https://api.deepseek.com/beta`）。
    pub base_url: String,
    /// API Key。**不会**出现在 `Debug` 输出里。
    pub api_key: String,
    /// 模型能力表（键为 provider 内模型名）。
    pub models: BTreeMap<String, ModelCapabilities>,
    /// 模型别名表（历史别名 → 现行模型名）。
    pub aliases: BTreeMap<String, String>,
    /// 价目表（按模型 + 生效日期）。未知模型 → 成本 `None`，**禁止静默按 0 计**。
    pub prices: PriceTable,
    /// 三段超时（建连 / 首字节 / 整体）。
    pub timeouts: Timeouts,
    /// strict 工具全局开关（LLM-08）。需 `/beta` base_url 且所有 function 同时开启。
    pub strict_tools: bool,
    /// 携带 tools 且历史 assistant 消息缺 `reasoning_content` 时，是否**前置拦截**
    /// （true = 直接返回 `InvalidArgument`，false = 留痕告警并照发，由 provider 400 兜底）。
    pub strict_reasoning_roundtrip: bool,
    /// 是否把流式增量发成 `LlmDelta` 事件（默认 false：`LlmDelta` 不落盘，仅实时 UI 需要）。
    pub emit_delta_events: bool,
    /// 法定节假日（北京时间 `YYYY-MM-DD`），用于峰谷判定覆盖。
    pub holidays: BTreeSet<String>,
}

impl fmt::Debug for DeepSeekConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeepSeekConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &"<redacted>")
            .field("models", &self.models.keys().collect::<Vec<_>>())
            .field("aliases", &self.aliases)
            .field("prices", &self.prices.models.keys().collect::<Vec<_>>())
            .field("timeouts", &self.timeouts)
            .field("strict_tools", &self.strict_tools)
            .field(
                "strict_reasoning_roundtrip",
                &self.strict_reasoning_roundtrip,
            )
            .field("emit_delta_events", &self.emit_delta_events)
            .field("holidays", &self.holidays)
            .finish()
    }
}

impl DeepSeekConfig {
    /// 空表配置（能力表 / 价目表需调用方填充）。
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            api_key: api_key.into(),
            models: BTreeMap::new(),
            aliases: BTreeMap::new(),
            prices: PriceTable::default(),
            timeouts: Timeouts::default(),
            strict_tools: false,
            strict_reasoning_roundtrip: false,
            emit_delta_events: false,
            holidays: BTreeSet::new(),
        }
    }

    /// 带 DeepSeek 基线事实的配置（能力矩阵 + 别名 + 占位价目）。生产环境应由 CFG 覆盖。
    pub fn with_deepseek_defaults(base_url: impl Into<String>, api_key: impl Into<String>) -> Self {
        let mut cfg = Self::new(base_url, api_key);
        cfg.models = defaults::model_capabilities();
        cfg.aliases = defaults::model_aliases();
        cfg.prices = defaults::price_table();
        cfg.holidays = defaults::holidays();
        cfg
    }

    /// Chat Completions 端点。
    pub fn endpoint(&self) -> String {
        format!(
            "{}{}",
            self.base_url.trim_end_matches('/'),
            crate::wire::CHAT_COMPLETIONS_PATH
        )
    }

    /// 是否为 strict Beta 端点（`/beta`）。
    pub fn is_beta_endpoint(&self) -> bool {
        self.base_url.trim_end_matches('/').contains("/beta")
    }

    /// 别名解析后的 provider 模型名。
    pub fn resolve_model(&self, model: &str) -> String {
        self.aliases
            .get(model)
            .cloned()
            .unwrap_or_else(|| model.to_string())
    }

    /// 查询模型能力。未知模型返回 `None`（调用方必须显式处理，禁止静默降级）。
    pub fn capabilities(&self, model: &str) -> Option<Arc<ModelCapabilities>> {
        let resolved = self.resolve_model(model);
        self.models.get(&resolved).cloned().map(Arc::new)
    }

    /// 启动期校验。
    pub fn validate(&self) -> Result<()> {
        if self.base_url.trim().is_empty() {
            return Err(AgentError::config("DeepSeekConfig.base_url 不能为空"));
        }
        if !(self.base_url.starts_with("http://") || self.base_url.starts_with("https://")) {
            return Err(AgentError::config(format!(
                "DeepSeekConfig.base_url 必须以 http:// 或 https:// 开头，实际：{}",
                self.base_url
            )));
        }
        if self.api_key.trim().is_empty() {
            return Err(AgentError::config("DeepSeekConfig.api_key 不能为空"));
        }
        if self.models.is_empty() {
            return Err(AgentError::config(
                "DeepSeekConfig.models 为空：能力矩阵必须由配置提供（禁止隐式默认）",
            ));
        }
        for (name, caps) in &self.models {
            if &caps.model != name {
                return Err(AgentError::config(format!(
                    "能力表键 `{name}` 与 ModelCapabilities.model `{}` 不一致",
                    caps.model
                )));
            }
        }
        if self.strict_tools && !self.is_beta_endpoint() {
            return Err(AgentError::config(
                "strict 工具为 Beta：base_url 必须包含 /beta（或关闭 strict_tools）",
            ));
        }
        Ok(())
    }
}

/// DeepSeek 基线事实（2026-12-09 官方文档核对，见 `docs/development-task-list.md` 附录 A）。
///
/// **这些是待 CFG-01 覆盖的默认值**，不是硬编码的业务分支：适配器只读 `ModelCapabilities`。
pub mod defaults {
    use super::*;
    use agent_core::Range;
    use agent_core::pricing::{ModelPricing, TokenPrice};

    /// 现行模型名。
    pub const MODEL_FLASH: &str = "deepseek-flash";
    pub const MODEL_PRO: &str = "deepseek-v4-pro";

    fn flash() -> ModelCapabilities {
        ModelCapabilities {
            model: MODEL_FLASH.into(),
            context_window: 1_000_000,
            max_output_tokens: 384_000,
            max_concurrency: 2_500,
            supports_tools: true,
            supports_parallel_tool_calls: true,
            supports_strict_tools: true,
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
            // flash：思考模式下 top_p 才生效，且范围 0.95–1.0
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

    fn pro() -> ModelCapabilities {
        ModelCapabilities {
            model: MODEL_PRO.into(),
            context_window: 1_000_000,
            max_output_tokens: 384_000,
            max_concurrency: 500,
            supports_tools: true,
            supports_parallel_tool_calls: true,
            supports_strict_tools: true,
            supports_deferred_tool_loading: false,
            requires_reasoning_roundtrip_with_tools: true,
            supports_thinking: true,
            thinking_enabled_by_default: true,
            supports_reasoning_effort: true,
            // pro：思考模式忽略 top_p（启用工具时固定 0.95，由 provider 侧决定）
            params_ignored_when_thinking: vec![
                "temperature".into(),
                "presence_penalty".into(),
                "frequency_penalty".into(),
                "top_p".into(),
            ],
            top_p_range_when_thinking: None,
            supports_temperature: true,
            supports_top_p: true,
            supports_presence_penalty: true,
            supports_frequency_penalty: true,
            temperature_range: Some(Range { min: 0.0, max: 2.0 }),
            // 图像理解仅 flash 支持
            supports_vision: false,
            supports_documents: true,
            max_documents_per_request: 20,
            supports_json_mode: true,
            supports_prefix_cache: true,
            cache_block_tokens: 64,
        }
    }

    /// 能力矩阵基线。
    pub fn model_capabilities() -> BTreeMap<String, ModelCapabilities> {
        let mut m = BTreeMap::new();
        m.insert(MODEL_FLASH.into(), flash());
        m.insert(MODEL_PRO.into(), pro());
        m
    }

    /// 历史别名（仍可调用，由 V4.1-Flash 服务）。
    pub fn model_aliases() -> BTreeMap<String, String> {
        let mut m = BTreeMap::new();
        m.insert("deepseek-v4-flash".into(), MODEL_FLASH.into());
        m.insert("deepseek-v4-flash-vision-exp".into(), MODEL_FLASH.into());
        m
    }

    /// **占位价目**：取自契约层测试样例，仅用于打通链路。
    /// 生产必须由 CFG-01 提供真实价目（带生效日期），否则成本核算不可信。
    /// `deepseek-v4-pro` 未内置价目 → 成本返回 `None` 并告警（禁止静默按 0 计）。
    pub fn price_table() -> PriceTable {
        let mut t = PriceTable::default();
        t.insert(ModelPricing {
            model: MODEL_FLASH.into(),
            peak: TokenPrice {
                input_miss: 2_000,
                input_hit: 40,
                output: 8_000,
            },
            off_peak: TokenPrice {
                input_miss: 1_000,
                input_hit: 20,
                output: 4_000,
            },
            effective_from: "2026-01-01".into(),
        });
        t.insert(ModelPricing {
            model: MODEL_FLASH.into(),
            peak: TokenPrice {
                input_miss: 1_000,
                input_hit: 20,
                output: 4_000,
            },
            off_peak: TokenPrice {
                input_miss: 500,
                input_hit: 10,
                output: 2_000,
            },
            effective_from: "2026-11-01".into(),
        });
        t
    }

    /// 法定节假日（北京时间）。默认为空：必须由 CFG 配置，否则峰谷判定按工作日处理。
    pub fn holidays() -> BTreeSet<String> {
        BTreeSet::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_and_beta_detection() {
        let cfg = DeepSeekConfig::new("https://api.deepseek.com/v1/", "k");
        assert_eq!(
            cfg.endpoint(),
            "https://api.deepseek.com/v1/chat/completions"
        );
        assert!(!cfg.is_beta_endpoint());
        let beta = DeepSeekConfig::new("https://api.deepseek.com/beta", "k");
        assert!(beta.is_beta_endpoint());
        assert_eq!(
            beta.endpoint(),
            "https://api.deepseek.com/beta/chat/completions"
        );
    }

    #[test]
    fn aliases_resolve_to_current_model() {
        let cfg = DeepSeekConfig::with_deepseek_defaults("https://x", "k");
        assert_eq!(cfg.resolve_model("deepseek-v4-flash"), "deepseek-flash");
        assert!(cfg.capabilities("deepseek-v4-flash").is_some());
        assert!(cfg.capabilities("unknown-model").is_none());
    }

    #[test]
    fn debug_never_leaks_api_key() {
        let cfg = DeepSeekConfig::with_deepseek_defaults("https://x", "super-secret");
        let s = format!("{cfg:?}");
        assert!(!s.contains("super-secret"));
        assert!(s.contains("redacted"));
    }

    #[test]
    fn validate_rejects_bad_configs() {
        let mut cfg = DeepSeekConfig::with_deepseek_defaults("https://x", "k");
        assert!(cfg.validate().is_ok());

        cfg.api_key = String::new();
        assert!(cfg.validate().is_err());

        let mut cfg = DeepSeekConfig::with_deepseek_defaults("https://x", "k");
        cfg.models.clear();
        assert!(cfg.validate().is_err());

        let mut cfg = DeepSeekConfig::with_deepseek_defaults("https://x", "k");
        cfg.strict_tools = true;
        assert!(cfg.validate().is_err(), "strict 需要 /beta base_url");
    }

    #[test]
    fn flash_and_pro_differ_in_vision_and_top_p() {
        let caps = defaults::model_capabilities();
        let flash = caps.get(defaults::MODEL_FLASH).unwrap();
        let pro = caps.get(defaults::MODEL_PRO).unwrap();
        assert!(flash.supports_vision);
        assert!(!pro.supports_vision);
        assert!(flash.top_p_range_when_thinking.is_some());
        assert!(pro.top_p_range_when_thinking.is_none());
        assert!(
            pro.params_ignored_when_thinking
                .contains(&"top_p".to_string())
        );
    }
}
