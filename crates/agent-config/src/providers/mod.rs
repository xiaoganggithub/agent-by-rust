//! provider 事实表（CFG-01）。
//!
//! **所有 provider 事实必须集中在这里**：模型名与别名、base_url、上下文/输出上限、
//! 并发上限、能力矩阵、价目与生效日期。业务代码禁止出现 `if model == "deepseek-..."`，
//! 一律经 [`ModelFacts::capabilities`]（`agent_core::ModelCapabilities`）判断。
//!
//! 核对日期：见 [`FACTS_VERIFIED_AT`]。**实现前需复核**（LLM-10 定期冒烟）。
//!
//! ⚠️ 价目说明：官方价目页未逐项核对到单价，本表单价是**占位值**，
//! 由 `docs/development-task-list.md` 附录 A.3 的成本量级估算反推，
//! **不可用于生产账本**；生产必须在 `pricing.overrides` 里用官方价目覆盖。
//! 见 [`PRICE_PLACEHOLDER_NOTICE`]。

pub mod deepseek;

use std::collections::BTreeMap;
use std::sync::LazyLock;

use agent_core::capabilities::ModelCapabilities;
use agent_core::pricing::{ModelPricing, PriceTable, TokenPrice};

/// 事实核对日期（官方文档）。
pub const FACTS_VERIFIED_AT: &str = "2026-12-09";

/// 内置占位单价的生效日期。
///
/// 占位价是「始终可用的基线」，不是官方文档在核对日发布的价格；
/// 用户提供的 `pricing.overrides` 只要生效日期晚于它就会自动接管历史账本。
pub const PLACEHOLDER_EFFECTIVE_FROM: &str = "2020-01-01";

/// 占位价目警示。必须随任何价目导出一起出现。
pub const PRICE_PLACEHOLDER_NOTICE: &str = "内置单价为占位值（由 docs/development-task-list.md 附录 A.3 成本量级估算反推，非官方价目页逐项单价）；\
生产账本必须以官方价目页为准，并通过 pricing.overrides 覆盖。";

/// 附加计费项的单价单位（`PriceTable::surcharges` 的值语义）。
pub const SURCHARGE_UNITS: &[(&str, &str)] = &[
    ("document_parse", "微元 / 千页"),
    ("search", "微元 / 千次成功请求"),
    ("fetch", "微元 / 千次成功请求"),
    ("tts", "微元 / 万字符"),
    ("asr", "微元 / 小时"),
];

/// 单个模型的事实。
#[derive(Debug, Clone, PartialEq)]
pub struct ModelFacts {
    /// provider 内规范模型名。
    pub canonical: String,
    /// 官方快照版本（如 `V4.1-Flash-1017`）。
    pub snapshot: String,
    /// 能力矩阵（唯一判断依据）。
    pub capabilities: ModelCapabilities,
    /// 高峰单价（微元 / 百万 token）。**占位值**。
    pub peak: TokenPrice,
    /// 空闲单价（微元 / 百万 token）。**占位值**。
    pub off_peak: TokenPrice,
    /// 价目生效日期（`YYYY-MM-DD`）。
    pub price_effective_from: String,
    /// 单价是否为占位值。
    pub price_is_placeholder: bool,
}

impl ModelFacts {
    pub fn pricing(&self) -> ModelPricing {
        ModelPricing {
            model: self.canonical.clone(),
            peak: self.peak,
            off_peak: self.off_peak,
            effective_from: self.price_effective_from.clone(),
        }
    }
}

/// provider 事实。
#[derive(Debug, Clone, PartialEq)]
pub struct ProviderFacts {
    pub name: String,
    /// 常规 base_url。
    pub base_url: String,
    /// strict 模式（Beta）base_url。
    pub beta_base_url: String,
    /// 规范模型名 → 事实。
    pub models: BTreeMap<String, ModelFacts>,
    /// 旧别名 → 规范模型名。
    pub aliases: BTreeMap<String, String>,
    /// 附加计费单价（单位见 [`SURCHARGE_UNITS`]）。
    pub surcharges: BTreeMap<String, u64>,
}

impl ProviderFacts {
    /// 解析模型名或别名。
    pub fn resolve(&self, name: &str) -> Option<ResolvedModel<'_>> {
        if let Some(facts) = self.models.get(name) {
            return Some(ResolvedModel {
                requested: name.to_string(),
                canonical: facts.canonical.as_str(),
                facts,
                via_alias: false,
            });
        }
        let canonical = self.aliases.get(name)?;
        let facts = self.models.get(canonical)?;
        Some(ResolvedModel {
            requested: name.to_string(),
            canonical: facts.canonical.as_str(),
            facts,
            via_alias: true,
        })
    }

    /// 全部可接受的模型名（规范名 + 别名），排序后用于错误提示。
    pub fn known_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.models.keys().cloned().collect();
        names.extend(self.aliases.keys().cloned());
        names.sort();
        names
    }

    /// 内置（占位）价目表。
    pub fn price_table(&self) -> PriceTable {
        let mut table = PriceTable::default();
        for facts in self.models.values() {
            table.insert(facts.pricing());
        }
        table.surcharges = self.surcharges.clone();
        table
    }
}

/// 模型解析结果。
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedModel<'a> {
    /// 请求里写的名字（可能是别名）。
    pub requested: String,
    /// 规范模型名。
    pub canonical: &'a str,
    pub facts: &'a ModelFacts,
    /// 是否经别名映射。
    pub via_alias: bool,
}

/// 已注册的 provider 事实。
static PROVIDERS: LazyLock<BTreeMap<String, ProviderFacts>> = LazyLock::new(|| {
    let mut map = BTreeMap::new();
    map.insert(deepseek::NAME.to_string(), deepseek::facts());
    map
});

/// 按名字取 provider 事实。
pub fn provider(name: &str) -> Option<&'static ProviderFacts> {
    PROVIDERS.get(name)
}

/// 全部 provider 名。
pub fn provider_names() -> Vec<String> {
    PROVIDERS.keys().cloned().collect()
}

/// 解析 provider + 模型名/别名。
pub fn resolve_model(provider_name: &str, model: &str) -> Option<ResolvedModel<'static>> {
    provider(provider_name)?.resolve(model)
}

/// DeepSeek 事实（便捷入口）。
pub fn deepseek_facts() -> &'static ProviderFacts {
    deepseek::facts_ref()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_registry_contains_deepseek() {
        assert!(provider("deepseek").is_some());
        assert!(provider("openai").is_none());
        assert_eq!(provider_names(), vec!["deepseek".to_string()]);
    }

    #[test]
    fn price_table_is_placeholder_and_marked() {
        let facts = deepseek_facts();
        let table = facts.price_table();
        for model in facts.models.keys() {
            let entry = table.lookup(model, FACTS_VERIFIED_AT).expect("entry");
            assert!(entry.peak.input_hit < entry.peak.input_miss);
        }
        assert!(PRICE_PLACEHOLDER_NOTICE.contains("占位"));
    }
}
