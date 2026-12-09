//! 成本核算契约（REQ-07）。
//!
//! 成本账本必须覆盖**所有计费维度**，否则成本会被严重低估：
//! - 输入 token（区分缓存命中/未命中，命中价约为未命中的 1/50）
//! - 输出 token（含思考 token）
//! - 附加计费项：文档解析（按页）、Search/Fetch（按次）、语音（按字符/小时）
//!
//! 金额统一用**微元**（1 元 = 1_000_000 微元）整数表示，避免浮点累计误差。

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::message::Usage;

/// 微元换算：1 元 = 1e6 微元。
pub const MICRO_CNY_PER_CNY: u64 = 1_000_000;

/// 单价（微元 / 每百万 token）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenPrice {
    /// 输入（缓存未命中）。
    pub input_miss: u64,
    /// 输入（缓存命中）。
    pub input_hit: u64,
    /// 输出。
    pub output: u64,
}

impl TokenPrice {
    /// 按 usage 计算 token 成本（微元）。
    pub fn cost_micro_cny(&self, usage: &Usage) -> u64 {
        let hit = usage.prompt_cache_hit_tokens;
        // 未命中 token：优先用 provider 给的 miss；否则用 prompt - hit 兜底
        let miss = if usage.prompt_cache_miss_tokens > 0 {
            usage.prompt_cache_miss_tokens
        } else {
            usage.prompt_tokens.saturating_sub(hit)
        };
        let per_token = |price_per_million: u64, tokens: u64| -> u64 {
            // 先乘后除，保留精度；u128 防溢出
            ((price_per_million as u128 * tokens as u128) / 1_000_000u128) as u64
        };
        per_token(self.input_hit, hit)
            + per_token(self.input_miss, miss)
            + per_token(self.output, usage.completion_tokens)
    }
}

/// 峰谷时段。DeepSeek：北京时间工作日 9:00–12:00、14:00–18:00 为高峰，其余半价。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PriceTier {
    Peak,
    OffPeak,
}

/// 附加计费项（不按 token）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Surcharge {
    /// 文档解析：按页计费（微元/千页）。
    DocumentPages {
        pages: u64,
        micro_cny_per_1000_pages: u64,
    },
    /// Search/Fetch：按成功请求次数计费（微元/千次）。
    Requests { count: u64, micro_cny_per_1000: u64 },
    /// 语音合成：按字符（微元/万字符）。
    TtsChars {
        chars: u64,
        micro_cny_per_10k_chars: u64,
    },
    /// 语音识别：按小时（微元/小时）。
    AsrHours {
        millis: u64,
        micro_cny_per_hour: u64,
    },
}

impl Surcharge {
    pub fn cost_micro_cny(&self) -> u64 {
        let calc = |amount: u64, price: u64, unit: u64| -> u64 {
            ((amount as u128 * price as u128) / unit as u128) as u64
        };
        match self {
            Self::DocumentPages {
                pages,
                micro_cny_per_1000_pages,
            } => calc(*pages, *micro_cny_per_1000_pages, 1_000),
            Self::Requests {
                count,
                micro_cny_per_1000,
            } => calc(*count, *micro_cny_per_1000, 1_000),
            Self::TtsChars {
                chars,
                micro_cny_per_10k_chars,
            } => calc(*chars, *micro_cny_per_10k_chars, 10_000),
            Self::AsrHours {
                millis,
                micro_cny_per_hour,
            } => calc(*millis, *micro_cny_per_hour, 3_600_000),
        }
    }
}

/// 模型价目（分档）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelPricing {
    pub model: String,
    pub peak: TokenPrice,
    pub off_peak: TokenPrice,
    /// 生效日期（`YYYY-MM-DD`）。价格变更时新增条目，避免历史账本错乱（CFG-01）。
    pub effective_from: String,
}

impl ModelPricing {
    pub fn price_for(&self, tier: PriceTier) -> TokenPrice {
        match tier {
            PriceTier::Peak => self.peak,
            PriceTier::OffPeak => self.off_peak,
        }
    }
}

/// 价目表。按模型名 + 生效日期查询。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PriceTable {
    /// 模型名 → 该模型的历次价目（按 `effective_from` 升序）。
    pub models: BTreeMap<String, Vec<ModelPricing>>,
    /// 附加计费单价表（键为计费项名，如 `document_parse` / `search` / `fetch`）。
    #[serde(default)]
    pub surcharges: BTreeMap<String, u64>,
}

impl PriceTable {
    pub fn insert(&mut self, pricing: ModelPricing) {
        let entry = self.models.entry(pricing.model.clone()).or_default();
        entry.push(pricing);
        entry.sort_by(|a, b| a.effective_from.cmp(&b.effective_from));
    }

    /// 查询在给定日期生效的价目。未知模型返回 `None`（调用方必须显式处理，禁止静默按 0 计）。
    pub fn lookup(&self, model: &str, date: &str) -> Option<&ModelPricing> {
        self.models
            .get(model)?
            .iter()
            .filter(|p| p.effective_from.as_str() <= date)
            .next_back()
    }

    /// 计算一次调用的 token 成本（微元）。
    pub fn token_cost_micro_cny(
        &self,
        model: &str,
        date: &str,
        tier: PriceTier,
        usage: &Usage,
    ) -> Option<u64> {
        self.lookup(model, date)
            .map(|p| p.price_for(tier).cost_micro_cny(usage))
    }
}

/// 成本账本条目（按维度归因：session/task/user/工具/用途）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CostEntry {
    pub model: String,
    /// 用途（`agent_step` / `summarize` / `intent_classify` ...）。
    pub purpose: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    pub usage: Usage,
    pub tier: PriceTier,
    /// token 成本（微元）。
    pub token_cost_micro_cny: u64,
    /// 附加成本（微元）。
    #[serde(default)]
    pub surcharge_micro_cny: u64,
    /// 记录时间（Unix ms）。
    pub ts_ms: i64,
}

impl CostEntry {
    pub fn total_micro_cny(&self) -> u64 {
        self.token_cost_micro_cny + self.surcharge_micro_cny
    }

    /// 元（浮点，仅用于展示）。
    pub fn total_cny(&self) -> f64 {
        self.total_micro_cny() as f64 / MICRO_CNY_PER_CNY as f64
    }
}

/// 成本汇总。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CostSummary {
    pub total_micro_cny: u64,
    pub total_tokens: u64,
    pub calls: u64,
    /// 缓存命中率（0.0–1.0）。
    pub cache_hit_ratio_bps: u32,
}

impl CostSummary {
    pub fn from_entries<'a>(entries: impl IntoIterator<Item = &'a CostEntry>) -> Self {
        let mut s = Self::default();
        let (mut hit, mut miss) = (0u64, 0u64);
        for e in entries {
            s.total_micro_cny += e.total_micro_cny();
            s.total_tokens += e.usage.total_tokens();
            s.calls += 1;
            hit += e.usage.prompt_cache_hit_tokens;
            miss += e.usage.prompt_cache_miss_tokens;
        }
        let total = hit + miss;
        s.cache_hit_ratio_bps = if total == 0 {
            0
        } else {
            ((hit as u128 * 10_000) / total as u128) as u32
        };
        s
    }

    pub fn total_cny(&self) -> f64 {
        self.total_micro_cny as f64 / MICRO_CNY_PER_CNY as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> PriceTable {
        let mut t = PriceTable::default();
        t.insert(ModelPricing {
            model: "deepseek-flash".into(),
            peak: TokenPrice {
                input_miss: 2_000, // 2 元/百万
                input_hit: 40,     // 0.04 元/百万（约 1/50）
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
            effective_from: "2026-11-01".into(),
        });
        t
    }

    #[test]
    fn effective_date_selects_latest_price() {
        let t = table();
        let old = t.lookup("deepseek-flash", "2026-06-01").expect("old");
        assert_eq!(old.peak.input_miss, 2_000);
        let new = t.lookup("deepseek-flash", "2026-12-09").expect("new");
        assert_eq!(new.peak.input_miss, 1_000);
    }

    #[test]
    fn unknown_model_or_early_date_returns_none() {
        let t = table();
        assert!(t.lookup("deepseek-v4-pro", "2026-12-09").is_none());
        assert!(t.lookup("deepseek-flash", "2025-12-31").is_none());
    }

    #[test]
    fn cache_hit_is_cheaper_than_miss() {
        let t = table();
        let usage = Usage {
            prompt_tokens: 1_000_000,
            completion_tokens: 0,
            prompt_cache_hit_tokens: 1_000_000,
            prompt_cache_miss_tokens: 0,
            reasoning_tokens: 0,
        };
        let hit = t
            .token_cost_micro_cny("deepseek-flash", "2026-12-09", PriceTier::Peak, &usage)
            .unwrap();
        let miss = t
            .token_cost_micro_cny(
                "deepseek-flash",
                "2026-12-09",
                PriceTier::Peak,
                &Usage {
                    prompt_cache_hit_tokens: 0,
                    prompt_cache_miss_tokens: 1_000_000,
                    ..usage
                },
            )
            .unwrap();
        assert!(hit < miss);
        assert_eq!(miss, 1_000); // 1 元 = 1e6 微元 / 百万 token * 1e6 token
        assert_eq!(hit, 20);
    }

    #[test]
    fn off_peak_is_half_price() {
        let t = table();
        let usage = Usage {
            prompt_tokens: 1_000_000,
            completion_tokens: 0,
            prompt_cache_hit_tokens: 0,
            prompt_cache_miss_tokens: 1_000_000,
            reasoning_tokens: 0,
        };
        let peak = t
            .token_cost_micro_cny("deepseek-flash", "2026-12-09", PriceTier::Peak, &usage)
            .unwrap();
        let off = t
            .token_cost_micro_cny("deepseek-flash", "2026-12-09", PriceTier::OffPeak, &usage)
            .unwrap();
        assert_eq!(peak, off * 2);
    }

    #[test]
    fn surcharges_are_billed() {
        // 文档解析 1.5 元/千页
        let pages = Surcharge::DocumentPages {
            pages: 1_000,
            micro_cny_per_1000_pages: 1_500_000,
        };
        assert_eq!(pages.cost_micro_cny(), 1_500_000);
        // Search 5 元/千次
        let search = Surcharge::Requests {
            count: 10,
            micro_cny_per_1000: 5_000_000,
        };
        assert_eq!(search.cost_micro_cny(), 50_000);
        // ASR 0.78 元/小时
        let asr = Surcharge::AsrHours {
            millis: 3_600_000,
            micro_cny_per_hour: 780_000,
        };
        assert_eq!(asr.cost_micro_cny(), 780_000);
    }

    #[test]
    fn summary_aggregates_and_reports_cache_ratio() {
        let e = CostEntry {
            model: "deepseek-flash".into(),
            purpose: "agent_step".into(),
            task_id: None,
            session_id: None,
            tool_name: None,
            usage: Usage {
                prompt_tokens: 100,
                completion_tokens: 10,
                prompt_cache_hit_tokens: 90,
                prompt_cache_miss_tokens: 10,
                reasoning_tokens: 0,
            },
            tier: PriceTier::Peak,
            token_cost_micro_cny: 1_000,
            surcharge_micro_cny: 500,
            ts_ms: 0,
        };
        let s = CostSummary::from_entries([&e, &e]);
        assert_eq!(s.calls, 2);
        assert_eq!(s.total_micro_cny, 3_000);
        assert_eq!(s.cache_hit_ratio_bps, 9_000);
    }
}
