//! 用量、缓存命中率与成本（LLM-06 / LLM-07）。
//!
//! - 缓存命中率**单独出指标**（[`CacheMetrics`]），供 EVAL 看板与告警使用；
//! - 成本用 [`agent_core::pricing::PriceTable`] 计算，峰谷按**北京时间**工作日
//!   9:00–12:00 / 14:00–18:00 判定（法定节假日可配置覆盖）；
//! - 价目缺失时返回 `None`（`pricing_found=false`），**禁止静默按 0 计**。

use std::collections::BTreeSet;

use serde::Serialize;

use agent_core::Usage;
use agent_core::pricing::{PriceTable, PriceTier};

/// 北京时间偏移（UTC+8，毫秒）。
const BEIJING_OFFSET_MS: i64 = 8 * 3_600_000;
const MS_PER_DAY: i64 = 86_400_000;

/// 缓存命中率指标（LLM-07）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct CacheMetrics {
    pub hit_tokens: u64,
    pub miss_tokens: u64,
    /// 0.0–1.0。
    pub hit_ratio: f64,
    /// 基点（0–10000），整数便于聚合与告警阈值。
    pub hit_ratio_bps: u32,
    /// 缓存前缀匹配的最小粒度（token），来自能力矩阵。
    pub block_tokens: usize,
}

/// 计算缓存命中率指标。
pub fn cache_metrics(usage: &Usage, block_tokens: usize) -> CacheMetrics {
    let hit = usage.prompt_cache_hit_tokens;
    let miss = usage.prompt_cache_miss_tokens;
    let total = hit + miss;
    let hit_ratio = usage.cache_hit_ratio();
    let hit_ratio_bps = if total == 0 {
        0
    } else {
        ((hit as u128 * 10_000) / total as u128) as u32
    };
    CacheMetrics {
        hit_tokens: hit,
        miss_tokens: miss,
        hit_ratio,
        hit_ratio_bps,
        block_tokens,
    }
}

/// 单次调用成本。
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CostReport {
    /// 计费日期（北京时间 `YYYY-MM-DD`）。
    pub date: String,
    pub tier: PriceTier,
    /// token 成本（微元）。价目缺失时为 `None`。
    pub token_cost_micro_cny: Option<u64>,
    /// 是否查到价目。`false` 时必须告警（禁止静默按 0 计）。
    pub pricing_found: bool,
}

/// 计算成本。
pub fn compute_cost(
    prices: &PriceTable,
    model: &str,
    now_ms: i64,
    holidays: &BTreeSet<String>,
    usage: &Usage,
) -> CostReport {
    let date = beijing_date_string(now_ms);
    let tier = price_tier_at(now_ms, holidays);
    let cost = prices.token_cost_micro_cny(model, &date, tier, usage);
    CostReport {
        date,
        tier,
        token_cost_micro_cny: cost,
        pricing_found: cost.is_some(),
    }
}

/// 北京时间日期时间：`(year, month, day, hour, minute, weekday)`，weekday 0=周一。
pub fn beijing_datetime(now_ms: i64) -> (i64, u32, u32, u32, u32, u32) {
    let local = now_ms + BEIJING_OFFSET_MS;
    let days = local.div_euclid(MS_PER_DAY);
    let ms_of_day = local.rem_euclid(MS_PER_DAY);
    let (y, m, d) = civil_from_days(days);
    let hour = (ms_of_day / 3_600_000) as u32;
    let minute = ((ms_of_day % 3_600_000) / 60_000) as u32;
    // 1970-01-01 是周四（weekday=3，0=周一）
    let weekday = (days + 3).rem_euclid(7) as u32;
    (y, m, d, hour, minute, weekday)
}

/// 北京时间日期字符串 `YYYY-MM-DD`。
pub fn beijing_date_string(now_ms: i64) -> String {
    let (y, m, d, _, _, _) = beijing_datetime(now_ms);
    format!("{y:04}-{m:02}-{d:02}")
}

/// 峰谷判定：北京时间工作日 9:00–12:00、14:00–18:00 为高峰（法定节假日除外）。
pub fn price_tier_at(now_ms: i64, holidays: &BTreeSet<String>) -> PriceTier {
    let (y, m, d, hour, _, weekday) = beijing_datetime(now_ms);
    let date = format!("{y:04}-{m:02}-{d:02}");
    let is_workday = weekday < 5;
    let in_peak_window = (9..12).contains(&hour) || (14..18).contains(&hour);
    if is_workday && in_peak_window && !holidays.contains(&date) {
        PriceTier::Peak
    } else {
        PriceTier::OffPeak
    }
}

/// days since 1970-01-01 → `(year, month, day)`（Howard Hinnant 算法）。
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as i64; // [0, 146096]
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use agent_core::pricing::{ModelPricing, TokenPrice};

    fn ms(y: i64, mo: u32, d: u32, h: u32, mi: u32) -> i64 {
        // 用 civil → days 反向构造：直接按 UTC 构造再减去偏移
        let days = days_from_civil(y, mo, d);
        (days * MS_PER_DAY + (h as i64) * 3_600_000 + (mi as i64) * 60_000) - BEIJING_OFFSET_MS
    }

    fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
        let y = if m <= 2 { y - 1 } else { y };
        let era = if y >= 0 { y } else { y - 399 } / 400;
        let yoe = y - era * 400;
        let mp = if m > 2 { m - 3 } else { m + 9 } as i64;
        let doy = (153 * mp + 2) / 5 + d as i64 - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        era * 146_097 + doe - 719_468
    }

    fn table() -> PriceTable {
        let mut t = PriceTable::default();
        t.insert(ModelPricing {
            model: "deepseek-flash".into(),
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
            effective_from: "2026-01-01".into(),
        });
        t
    }

    #[test]
    fn date_math_roundtrips() {
        for (y, mo, d) in [(1970, 1, 1), (2026, 12, 9), (2000, 2, 29), (2024, 12, 31)] {
            let days = days_from_civil(y, mo, d);
            assert_eq!(civil_from_days(days), (y, mo, d), "{y}-{mo}-{d}");
        }
    }

    #[test]
    fn beijing_date_and_weekday() {
        // 2026-12-09 是周三
        let t = ms(2026, 12, 9, 10, 0);
        let (y, m, d, h, _, wd) = beijing_datetime(t);
        assert_eq!((y, m, d, h, wd), (2026, 12, 9, 10, 2));
        assert_eq!(beijing_date_string(t), "2026-12-09");
    }

    #[test]
    fn peak_windows_are_workday_9_12_and_14_18_beijing() {
        let empty = BTreeSet::new();
        assert_eq!(
            price_tier_at(ms(2026, 12, 9, 9, 0), &empty),
            PriceTier::Peak
        );
        assert_eq!(
            price_tier_at(ms(2026, 12, 9, 11, 59), &empty),
            PriceTier::Peak
        );
        assert_eq!(
            price_tier_at(ms(2026, 12, 9, 12, 0), &empty),
            PriceTier::OffPeak
        );
        assert_eq!(
            price_tier_at(ms(2026, 12, 9, 14, 0), &empty),
            PriceTier::Peak
        );
        assert_eq!(
            price_tier_at(ms(2026, 12, 9, 18, 0), &empty),
            PriceTier::OffPeak
        );
        // 周六（2026-12-12）全天非高峰
        assert_eq!(
            price_tier_at(ms(2026, 12, 12, 10, 0), &empty),
            PriceTier::OffPeak
        );
    }

    #[test]
    fn holidays_override_peak() {
        let mut holidays = BTreeSet::new();
        holidays.insert("2026-12-09".to_string());
        assert_eq!(
            price_tier_at(ms(2026, 12, 9, 10, 0), &holidays),
            PriceTier::OffPeak
        );
    }

    #[test]
    fn cache_metrics_report_ratio_and_bps() {
        let usage = Usage {
            prompt_tokens: 100,
            completion_tokens: 10,
            prompt_cache_hit_tokens: 90,
            prompt_cache_miss_tokens: 10,
            reasoning_tokens: 0,
        };
        let m = cache_metrics(&usage, 64);
        assert_eq!(m.hit_ratio_bps, 9_000);
        assert!((m.hit_ratio - 0.9).abs() < 1e-9);
        assert_eq!(m.block_tokens, 64);

        let zero = cache_metrics(&Usage::default(), 64);
        assert_eq!(zero.hit_ratio_bps, 0);
        assert_eq!(zero.hit_ratio, 0.0);
    }

    #[test]
    fn cost_uses_tier_and_reports_missing_pricing() {
        let usage = Usage {
            prompt_tokens: 1_000_000,
            completion_tokens: 0,
            prompt_cache_hit_tokens: 0,
            prompt_cache_miss_tokens: 1_000_000,
            reasoning_tokens: 0,
        };
        let peak = compute_cost(
            &table(),
            "deepseek-flash",
            ms(2026, 12, 9, 10, 0),
            &BTreeSet::new(),
            &usage,
        );
        assert!(peak.pricing_found);
        assert_eq!(peak.tier, PriceTier::Peak);
        assert_eq!(peak.token_cost_micro_cny, Some(1_000));

        let off = compute_cost(
            &table(),
            "deepseek-flash",
            ms(2026, 12, 9, 20, 0),
            &BTreeSet::new(),
            &usage,
        );
        assert_eq!(off.tier, PriceTier::OffPeak);
        assert_eq!(off.token_cost_micro_cny, Some(500));

        let unknown = compute_cost(
            &table(),
            "deepseek-v4-pro",
            ms(2026, 12, 9, 10, 0),
            &BTreeSet::new(),
            &usage,
        );
        assert!(!unknown.pricing_found);
        assert_eq!(
            unknown.token_cost_micro_cny, None,
            "未知模型禁止静默按 0 计"
        );
    }

    #[test]
    fn cache_hit_is_cheaper_than_miss() {
        let hit = Usage {
            prompt_tokens: 1_000_000,
            completion_tokens: 0,
            prompt_cache_hit_tokens: 1_000_000,
            prompt_cache_miss_tokens: 0,
            reasoning_tokens: 0,
        };
        let miss = Usage {
            prompt_cache_hit_tokens: 0,
            prompt_cache_miss_tokens: 1_000_000,
            ..hit
        };
        let t = ms(2026, 12, 9, 10, 0);
        let c_hit = compute_cost(&table(), "deepseek-flash", t, &BTreeSet::new(), &hit);
        let c_miss = compute_cost(&table(), "deepseek-flash", t, &BTreeSet::new(), &miss);
        assert!(c_hit.token_cost_micro_cny < c_miss.token_cost_micro_cny);
    }
}
