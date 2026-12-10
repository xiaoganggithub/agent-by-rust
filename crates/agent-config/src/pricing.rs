//! 价目表装配（CFG-01 / REQ-07）。
//!
//! ⚠️ **占位单价警告**：内置单价由成本量级估算反推，不是官方价目页逐项单价。
//! 生产账本必须：`pricing.use_placeholder_prices = false` 并在 `pricing.overrides`
//! 中提供官方价目（含 `effective_from`，避免价格变更导致历史账本错乱）。
//! 见 [`crate::providers::PRICE_PLACEHOLDER_NOTICE`]。

use agent_core::pricing::PriceTable;

use crate::error::{ConfigIssue, codes};
use crate::providers;
use crate::schema::{Config, PricingConfig};

/// 按配置装配价目表（内置占位 + 覆盖）。
pub fn price_table(cfg: &PricingConfig) -> PriceTable {
    price_table_for_provider(None, cfg)
}

/// 按配置 + 指定 provider 装配价目表。
pub fn price_table_for_provider(provider: Option<&str>, cfg: &PricingConfig) -> PriceTable {
    let mut table = match provider.and_then(providers::provider) {
        Some(facts) => facts.price_table(),
        None => {
            let mut merged = PriceTable::default();
            for name in providers::provider_names() {
                if let Some(facts) = providers::provider(&name) {
                    for facts in facts.models.values() {
                        merged.insert(facts.pricing());
                    }
                    for (k, v) in &facts.surcharges {
                        merged.surcharges.insert(k.clone(), *v);
                    }
                }
            }
            merged
        }
    };

    for over in &cfg.overrides {
        table.insert(over.to_core());
    }
    for (k, v) in &cfg.surcharges {
        table.surcharges.insert(k.clone(), *v);
    }
    table
}

/// 从完整配置装配价目表。
pub fn price_table_for_config(cfg: &Config) -> PriceTable {
    price_table_for_provider(Some(&cfg.llm.provider), &cfg.pricing)
}

/// 校验价目配置（区间 / 跨字段 / 占位值使用）。
pub fn validate_pricing(cfg: &PricingConfig, provider: Option<&str>) -> Vec<ConfigIssue> {
    let mut issues = Vec::new();
    let known: Vec<String> = match provider.and_then(providers::provider) {
        Some(facts) => facts.known_names(),
        None => providers::provider_names()
            .iter()
            .filter_map(|p| providers::provider(p).map(|f| f.known_names()))
            .flatten()
            .collect(),
    };

    if !cfg.use_placeholder_prices && cfg.overrides.is_empty() {
        issues.push(ConfigIssue::error(
            codes::CROSS_FIELD,
            "pricing.use_placeholder_prices",
            "false",
            "true，或提供 pricing.overrides 覆盖全部模型",
            "关闭占位单价后必须提供官方价目覆盖，否则成本账本无单价可用",
        ));
    }

    for (i, over) in cfg.overrides.iter().enumerate() {
        let base = format!("pricing.overrides[{i}]");
        if !known.contains(&over.model) {
            issues.push(ConfigIssue::error(
                codes::UNKNOWN_MODEL,
                format!("{base}.model"),
                over.model.clone(),
                format!("合法模型名/别名：{}", known.join(", ")),
                "价目覆盖指向未知模型",
            ));
        }
        if !is_iso_date(&over.effective_from) {
            issues.push(ConfigIssue::error(
                codes::OUT_OF_RANGE,
                format!("{base}.effective_from"),
                over.effective_from.clone(),
                "YYYY-MM-DD",
                "生效日期格式非法",
            ));
        }
        for (label, price) in [("peak", over.peak), ("off_peak", over.off_peak)] {
            if price.input_hit > price.input_miss {
                issues.push(ConfigIssue::error(
                    codes::CROSS_FIELD,
                    format!("{base}.{label}.input_hit"),
                    price.input_hit.to_string(),
                    format!("<= {label}.input_miss（{}）", price.input_miss),
                    "缓存命中单价不应高于未命中单价",
                ));
            }
            if price.output == 0 {
                issues.push(ConfigIssue::error(
                    codes::OUT_OF_RANGE,
                    format!("{base}.{label}.output"),
                    "0",
                    ">= 1（微元 / 百万 token）",
                    "输出单价为 0 会让成本被严重低估",
                ));
            }
        }
    }

    let known_surcharges: Vec<&str> = providers::SURCHARGE_UNITS.iter().map(|(n, _)| *n).collect();
    for (name, value) in &cfg.surcharges {
        if !known_surcharges.contains(&name.as_str()) {
            issues.push(ConfigIssue::warning(
                codes::UNKNOWN_FIELD,
                format!("pricing.surcharges.{name}"),
                value.to_string(),
                format!("已知计费项：{}", known_surcharges.join(", ")),
                "未知附加计费项（将不会进入账本，除非消费方显式读取）",
            ));
        }
    }

    issues
}

/// `YYYY-MM-DD` 且月日合法。
pub fn is_iso_date(s: &str) -> bool {
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() != 3 || parts[0].len() != 4 || parts[1].len() != 2 || parts[2].len() != 2 {
        return false;
    }
    if !parts.iter().all(|p| p.chars().all(|c| c.is_ascii_digit())) {
        return false;
    }
    let Ok(month) = parts[1].parse::<u32>() else {
        return false;
    };
    let Ok(day) = parts[2].parse::<u32>() else {
        return false;
    };
    (1..=12).contains(&month) && (1..=31).contains(&day)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{PriceOverride, TokenPriceSpec};

    fn override_entry(model: &str) -> PriceOverride {
        PriceOverride {
            model: model.to_string(),
            peak: TokenPriceSpec {
                input_miss: 3_000_000,
                input_hit: 60_000,
                output: 9_000_000,
            },
            off_peak: TokenPriceSpec {
                input_miss: 1_500_000,
                input_hit: 30_000,
                output: 4_500_000,
            },
            effective_from: "2026-12-01".to_string(),
        }
    }

    #[test]
    fn overrides_replace_builtin_placeholder() {
        let cfg = PricingConfig {
            use_placeholder_prices: false,
            overrides: vec![override_entry("deepseek-flash")],
            surcharges: Default::default(),
        };
        let table = price_table_for_provider(Some("deepseek"), &cfg);
        let entry = table.lookup("deepseek-flash", "2026-12-09").expect("entry");
        assert_eq!(entry.peak.input_miss, 3_000_000);
        assert_eq!(entry.effective_from, "2026-12-01");
    }

    #[test]
    fn effective_date_selects_latest_applicable_price() {
        // 占位价是早期基线（2020-01-01），覆盖从 2026-12-01 起生效。
        // 查询 2026-11-30 应得到占位价，查询 2026-12-01 起得到覆盖价——
        // 这样历史账本可复现且不会被新覆盖价篡改。
        let cfg = PricingConfig {
            use_placeholder_prices: true,
            overrides: vec![override_entry("deepseek-flash")],
            surcharges: Default::default(),
        };
        let table = price_table_for_provider(Some("deepseek"), &cfg);
        let before = table
            .lookup("deepseek-flash", "2026-11-30")
            .expect("before");
        assert_eq!(before.peak.input_miss, 2_000_000);
        let after = table.lookup("deepseek-flash", "2026-12-01").expect("after");
        assert_eq!(after.peak.input_miss, 3_000_000);
    }

    #[test]
    fn iso_date_validation() {
        assert!(is_iso_date("2026-12-09"));
        assert!(!is_iso_date("2026-13-01"));
        assert!(!is_iso_date("2026/12/09"));
        assert!(!is_iso_date("26-12-09"));
    }

    #[test]
    fn disabling_placeholder_without_override_is_error() {
        let cfg = PricingConfig {
            use_placeholder_prices: false,
            overrides: vec![],
            surcharges: Default::default(),
        };
        let issues = validate_pricing(&cfg, Some("deepseek"));
        assert!(issues.iter().any(|i| i.code == codes::CROSS_FIELD));
    }
}
