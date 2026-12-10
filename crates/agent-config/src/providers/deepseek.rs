//! DeepSeek 事实表（`docs/development-task-list.md` 附录 A，2026-12-09 官方文档核对）。
//!
//! 事实与设计影响：
//! - 模型：`deepseek-flash`（V4.1-Flash-1017）、`deepseek-v4-pro`（V4-Pro-0813）；
//!   旧名 `deepseek-v4-flash` / `deepseek-v4-flash-vision-exp` 仍可调用，由 V4.1-Flash 服务。
//! - 上下文 1M、最大输出 384K；账号级并发上限 flash 2500 / pro 500（超限 429）。
//! - **思考模式默认开启**，effort 默认 `high`；必须显式管理（REQ-05）。
//! - 思考模式下 `temperature` / `presence_penalty` / `frequency_penalty` **传了不报错但不生效**。
//! - `top_p`：flash 仅思考模式生效且范围 0.95–1.0；pro 思考模式忽略（启用工具时固定 0.95）。
//! - **携带 tools 时必须完整回传历史 `reasoning_content`，否则 400**。
//! - `strict` 为 Beta（需 `/beta` base_url）。
//! - **Chat Completions 不支持延迟加载工具**（D3 → SKILL-03 自建）。
//! - 上下文硬盘缓存：前缀匹配、64 token 粒度、命中价约为未命中的 1/50。
//! - 峰谷：北京时间工作日 9:00–12:00、14:00–18:00 高峰，其余半价。
//! - 每请求最多 20 个文档；图像理解仅 flash 支持。
//! - **不提供 embeddings / rerank**（RAG 需外部方案，D16）。

use std::collections::BTreeMap;
use std::sync::LazyLock;

use agent_core::capabilities::{ModelCapabilities, Range};

use super::{ModelFacts, ProviderFacts};

/// provider 名。
pub const NAME: &str = "deepseek";

/// 常规 base_url。
pub const BASE_URL: &str = "https://api.deepseek.com";

/// strict（Beta）base_url。
pub const BETA_BASE_URL: &str = "https://api.deepseek.com/beta";

/// 上下文窗口（token）。
pub const CONTEXT_WINDOW: usize = 1_000_000;

/// 最大输出 token。
pub const MAX_OUTPUT_TOKENS: usize = 384_000;

/// 缓存前缀匹配粒度（token）。
pub const CACHE_BLOCK_TOKENS: usize = 64;

/// 每请求最多文档数。
pub const MAX_DOCUMENTS_PER_REQUEST: u32 = 20;

/// 规范模型名。
pub const MODEL_FLASH: &str = "deepseek-flash";
/// 规范模型名。
pub const MODEL_PRO: &str = "deepseek-v4-pro";

/// 旧别名（仍可调用，由 V4.1-Flash 服务）。
pub const ALIASES: &[(&str, &str)] = &[
    ("deepseek-v4-flash", MODEL_FLASH),
    ("deepseek-v4-flash-vision-exp", MODEL_FLASH),
];

/// 占位单价（微元 / 百万 token）。
///
/// 推导依据（附录 A.3 成本量级，**非官方价目**）：
/// 10 步任务、每步输入 30K（25K 命中 + 5K 未命中）、输出含思考 3K，
/// flash 高峰每步 ≈ ¥0.035。设未命中单价 `p`、命中 `p/50`、输出 `4p`：
/// `0.005p + 0.0005p + 0.012p = 0.035` → `p = 2.0` 元/百万；pro 按「约 4 倍」取 8.0。
pub mod placeholder_price {
    use agent_core::pricing::TokenPrice;

    /// flash 高峰：未命中 2.0 元、命中 0.04 元、输出 8.0 元（每百万 token）。
    pub const FLASH_PEAK: TokenPrice = TokenPrice {
        input_miss: 2_000_000,
        input_hit: 40_000,
        output: 8_000_000,
    };
    /// flash 空闲（半价）。
    pub const FLASH_OFF_PEAK: TokenPrice = TokenPrice {
        input_miss: 1_000_000,
        input_hit: 20_000,
        output: 4_000_000,
    };
    /// pro 高峰（≈ flash 的 4 倍）。
    pub const PRO_PEAK: TokenPrice = TokenPrice {
        input_miss: 8_000_000,
        input_hit: 160_000,
        output: 32_000_000,
    };
    /// pro 空闲（半价）。
    pub const PRO_OFF_PEAK: TokenPrice = TokenPrice {
        input_miss: 4_000_000,
        input_hit: 80_000,
        output: 16_000_000,
    };
}

/// 附加计费单价（附录 A.2，单位见 [`super::SURCHARGE_UNITS`]）。
fn surcharges() -> BTreeMap<String, u64> {
    BTreeMap::from([
        // 1.5 元 / 千页
        ("document_parse".to_string(), 1_500_000),
        // 5 元 / 千次成功请求
        ("search".to_string(), 5_000_000),
        ("fetch".to_string(), 5_000_000),
        // 3 元 / 万字符（限时 5 折 1.5 元）
        ("tts".to_string(), 3_000_000),
        // 0.78 元 / 小时（限时 0.39 元）
        ("asr".to_string(), 780_000),
    ])
}

/// 思考开启时静默失效的参数。
fn params_ignored_when_thinking() -> Vec<String> {
    vec![
        "temperature".to_string(),
        "presence_penalty".to_string(),
        "frequency_penalty".to_string(),
    ]
}

fn base_capabilities(model: &str, max_concurrency: u32) -> ModelCapabilities {
    ModelCapabilities {
        model: model.to_string(),
        context_window: CONTEXT_WINDOW,
        max_output_tokens: MAX_OUTPUT_TOKENS,
        max_concurrency,
        supports_tools: true,
        supports_parallel_tool_calls: true,
        supports_strict_tools: true,
        supports_deferred_tool_loading: false,
        requires_reasoning_roundtrip_with_tools: true,
        supports_thinking: true,
        thinking_enabled_by_default: true,
        supports_reasoning_effort: true,
        params_ignored_when_thinking: params_ignored_when_thinking(),
        top_p_range_when_thinking: None,
        supports_temperature: true,
        supports_top_p: true,
        supports_presence_penalty: true,
        supports_frequency_penalty: true,
        temperature_range: Some(Range { min: 0.0, max: 2.0 }),
        supports_vision: false,
        supports_documents: true,
        max_documents_per_request: MAX_DOCUMENTS_PER_REQUEST,
        supports_json_mode: true,
        supports_prefix_cache: true,
        cache_block_tokens: CACHE_BLOCK_TOKENS,
    }
}

/// flash 能力矩阵。
pub fn flash_capabilities() -> ModelCapabilities {
    ModelCapabilities {
        // flash：`top_p` 仅思考模式生效且范围 0.95–1.0。
        top_p_range_when_thinking: Some(Range {
            min: 0.95,
            max: 1.0,
        }),
        supports_vision: true,
        ..base_capabilities(MODEL_FLASH, 2500)
    }
}

/// pro 能力矩阵。
pub fn pro_capabilities() -> ModelCapabilities {
    ModelCapabilities {
        // pro：思考模式忽略 `top_p`（启用工具时固定 0.95），因此范围为 None。
        top_p_range_when_thinking: None,
        // 图像理解仅 flash 支持（附录 A.2）。
        supports_vision: false,
        // 官方文档未明确 pro 的并行工具调用；保守置 false，待 LLM-10 冒烟复核。
        supports_parallel_tool_calls: false,
        ..base_capabilities(MODEL_PRO, 500)
    }
}

/// 构造 DeepSeek 事实表。
pub fn facts() -> ProviderFacts {
    let mut models = BTreeMap::new();
    models.insert(
        MODEL_FLASH.to_string(),
        ModelFacts {
            canonical: MODEL_FLASH.to_string(),
            snapshot: "V4.1-Flash-1017".to_string(),
            capabilities: flash_capabilities(),
            peak: placeholder_price::FLASH_PEAK,
            off_peak: placeholder_price::FLASH_OFF_PEAK,
            price_effective_from: super::PLACEHOLDER_EFFECTIVE_FROM.to_string(),
            price_is_placeholder: true,
        },
    );
    models.insert(
        MODEL_PRO.to_string(),
        ModelFacts {
            canonical: MODEL_PRO.to_string(),
            snapshot: "V4-Pro-0813".to_string(),
            capabilities: pro_capabilities(),
            peak: placeholder_price::PRO_PEAK,
            off_peak: placeholder_price::PRO_OFF_PEAK,
            price_effective_from: super::PLACEHOLDER_EFFECTIVE_FROM.to_string(),
            price_is_placeholder: true,
        },
    );

    let aliases = ALIASES
        .iter()
        .map(|(alias, canonical)| (alias.to_string(), canonical.to_string()))
        .collect();

    ProviderFacts {
        name: NAME.to_string(),
        base_url: BASE_URL.to_string(),
        beta_base_url: BETA_BASE_URL.to_string(),
        models,
        aliases,
        surcharges: surcharges(),
    }
}

static FACTS: LazyLock<ProviderFacts> = LazyLock::new(facts);

/// 取 DeepSeek 事实（进程内单例）。
pub fn facts_ref() -> &'static ProviderFacts {
    &FACTS
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::capabilities::{ReasoningEffort, ThinkingConfig};

    #[test]
    fn aliases_map_to_flash() {
        let f = facts_ref();
        for (alias, canonical) in ALIASES {
            let resolved = f.resolve(alias).expect("alias must resolve");
            assert_eq!(resolved.canonical, *canonical);
            assert!(resolved.via_alias);
        }
        assert!(!f.resolve(MODEL_FLASH).expect("canonical").via_alias);
        assert!(f.resolve("gpt-4").is_none());
    }

    #[test]
    fn capability_facts_match_appendix_a() {
        let flash = flash_capabilities();
        let pro = pro_capabilities();
        assert_eq!(flash.context_window, 1_000_000);
        assert_eq!(flash.max_output_tokens, 384_000);
        assert_eq!(flash.max_concurrency, 2500);
        assert_eq!(pro.max_concurrency, 500);
        assert!(flash.supports_vision && !pro.supports_vision);
        assert!(flash.thinking_enabled_by_default && pro.thinking_enabled_by_default);
        assert!(!flash.supports_deferred_tool_loading);
        assert!(flash.requires_reasoning_roundtrip_with_tools);
        assert!(flash.supports_strict_tools);
        assert_eq!(flash.cache_block_tokens, 64);
        assert_eq!(flash.max_documents_per_request, 20);
    }

    #[test]
    fn thinking_silently_ignores_sampling_params() {
        let flash = flash_capabilities();
        let thinking = ThinkingConfig::on(ReasoningEffort::High);
        for param in ["temperature", "presence_penalty", "frequency_penalty"] {
            assert!(!flash.param_effective(param, thinking), "{param}");
        }
        // flash 思考时 top_p 仍生效但限 0.95–1.0
        assert!(flash.param_effective("top_p", thinking));
        assert!(flash.param_in_range("top_p", 0.98, thinking));
        assert!(!flash.param_in_range("top_p", 0.5, thinking));
        // pro 思考时忽略 top_p
        let pro = pro_capabilities();
        assert!(!pro.param_effective("top_p", thinking));
        // 思考关闭时全部生效
        let off = ThinkingConfig::off();
        assert!(flash.param_effective("temperature", off));
        assert!(pro.param_effective("top_p", off));
    }

    #[test]
    fn placeholder_prices_follow_cache_and_offpeak_rules() {
        let f = facts_ref();
        let flash = f.models.get(MODEL_FLASH).expect("flash");
        // 命中价约为未命中的 1/50
        assert_eq!(flash.peak.input_miss / flash.peak.input_hit, 50);
        // 空闲半价
        assert_eq!(flash.peak.input_miss, flash.off_peak.input_miss * 2);
        assert_eq!(flash.peak.output, flash.off_peak.output * 2);
        assert!(flash.price_is_placeholder);
        // pro ≈ flash 的 4 倍
        let pro = f.models.get(MODEL_PRO).expect("pro");
        assert_eq!(pro.peak.input_miss, flash.peak.input_miss * 4);
    }

    #[test]
    fn surcharge_units_are_registered() {
        let f = facts_ref();
        for (name, _) in super::super::SURCHARGE_UNITS {
            assert!(f.surcharges.contains_key(*name), "{name} 缺少单价");
        }
    }
}
