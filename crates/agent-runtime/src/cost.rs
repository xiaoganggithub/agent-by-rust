//! 成本账本与预算熔断（REQ-07）。
//!
//! - 每次 LLM 调用记录一条 [`CostEntry`]（模型 / 用途 / 任务 / 工具维度，缓存命中与未命中分开）。
//! - 工具附加计费（Search/Fetch 按次、文档解析按页等）单独入账，避免成本被低估。
//! - 任一预算维度超限即返回 [`BudgetViolation`]，由循环以
//!   `AgentError::BudgetExceeded` + `StopReason::BudgetExceeded` 收敛。

use std::collections::BTreeMap;

use agent_core::error::AgentError;
use agent_core::message::Usage;
use agent_core::pricing::{CostEntry, CostSummary, PriceTable, PriceTier};
use agent_core::task::Budget;
use serde::{Deserialize, Serialize};

/// 预算维度。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetDimension {
    Cost,
    Tokens,
    Steps,
    Duration,
}

/// 预算超限详情。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BudgetViolation {
    pub dimension: BudgetDimension,
    pub used: f64,
    pub limit: f64,
    pub unit: String,
}

impl BudgetViolation {
    /// 转成统一错误类型（REQ-07 要求 `AgentError::BudgetExceeded`）。
    pub fn to_error(&self) -> AgentError {
        AgentError::BudgetExceeded {
            used: self.used,
            limit: self.limit,
            unit: self.unit.clone(),
        }
    }
}

/// 预算追踪器。一个 turn 一个实例。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BudgetTracker {
    budget: Budget,
    started_ms: i64,
    steps: u32,
    tokens: u64,
    cost_micro_cny: u64,
}

impl BudgetTracker {
    pub fn new(budget: Budget, started_ms: i64) -> Self {
        Self {
            budget,
            started_ms,
            steps: 0,
            tokens: 0,
            cost_micro_cny: 0,
        }
    }

    pub fn budget(&self) -> &Budget {
        &self.budget
    }

    pub fn steps(&self) -> u32 {
        self.steps
    }

    pub fn tokens(&self) -> u64 {
        self.tokens
    }

    pub fn cost_micro_cny(&self) -> u64 {
        self.cost_micro_cny
    }

    pub fn elapsed_ms(&self, now_ms: i64) -> i64 {
        now_ms.saturating_sub(self.started_ms)
    }

    /// 记一步（一次 ReAct 步 = 一次 LLM 调用）。
    pub fn record_step(&mut self) {
        self.steps = self.steps.saturating_add(1);
    }

    /// 记一次用量与成本。
    pub fn record_usage(&mut self, usage: &Usage, cost_micro_cny: u64) {
        self.tokens = self.tokens.saturating_add(usage.total_tokens());
        self.cost_micro_cny = self.cost_micro_cny.saturating_add(cost_micro_cny);
    }

    /// 只记成本（工具附加计费）。
    pub fn record_cost(&mut self, cost_micro_cny: u64) {
        self.cost_micro_cny = self.cost_micro_cny.saturating_add(cost_micro_cny);
    }

    /// 检查是否超限。返回第一个超限维度（顺序：成本 → token → 步数 → 时长）。
    pub fn check(&self, now_ms: i64) -> Option<BudgetViolation> {
        if let Some(limit) = self.budget.max_cost_micro_cny
            && self.cost_micro_cny > limit
        {
            return Some(BudgetViolation {
                dimension: BudgetDimension::Cost,
                used: self.cost_micro_cny as f64,
                limit: limit as f64,
                unit: "micro_cny".into(),
            });
        }
        if let Some(limit) = self.budget.max_tokens
            && self.tokens > limit
        {
            return Some(BudgetViolation {
                dimension: BudgetDimension::Tokens,
                used: self.tokens as f64,
                limit: limit as f64,
                unit: "tokens".into(),
            });
        }
        if let Some(limit) = self.budget.max_steps
            && self.steps > limit
        {
            return Some(BudgetViolation {
                dimension: BudgetDimension::Steps,
                used: self.steps as f64,
                limit: limit as f64,
                unit: "steps".into(),
            });
        }
        if let Some(limit) = self.budget.max_duration_ms
            && self.elapsed_ms(now_ms) as u64 > limit
        {
            return Some(BudgetViolation {
                dimension: BudgetDimension::Duration,
                used: self.elapsed_ms(now_ms) as f64,
                limit: limit as f64,
                unit: "ms".into(),
            });
        }
        None
    }

    /// 检查并在超限时返回 `AgentError::BudgetExceeded`。
    pub fn check_result(&self, now_ms: i64) -> agent_core::error::Result<()> {
        match self.check(now_ms) {
            Some(v) => Err(v.to_error()),
            None => Ok(()),
        }
    }
}

/// 成本账本：只追加，按维度可聚合。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CostLedger {
    entries: Vec<CostEntry>,
}

impl CostLedger {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, entry: CostEntry) {
        self.entries.push(entry);
    }

    pub fn entries(&self) -> &[CostEntry] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn total_micro_cny(&self) -> u64 {
        self.entries.iter().map(CostEntry::total_micro_cny).sum()
    }

    pub fn total_tokens(&self) -> u64 {
        self.entries.iter().map(|e| e.usage.total_tokens()).sum()
    }

    pub fn summary(&self) -> CostSummary {
        CostSummary::from_entries(self.entries.iter())
    }

    /// 按模型聚合。
    pub fn by_model(&self) -> BTreeMap<String, CostSummary> {
        self.group_by(|e| e.model.clone())
    }

    /// 按用途聚合。
    pub fn by_purpose(&self) -> BTreeMap<String, CostSummary> {
        self.group_by(|e| e.purpose.clone())
    }

    /// 按任务聚合（无任务归属的归到 `-`）。
    pub fn by_task(&self) -> BTreeMap<String, CostSummary> {
        self.group_by(|e| e.task_id.clone().unwrap_or_else(|| "-".into()))
    }

    /// 按工具聚合（无工具归属的归到 `-`）。
    pub fn by_tool(&self) -> BTreeMap<String, CostSummary> {
        self.group_by(|e| e.tool_name.clone().unwrap_or_else(|| "-".into()))
    }

    fn group_by<F>(&self, key: F) -> BTreeMap<String, CostSummary>
    where
        F: Fn(&CostEntry) -> String,
    {
        let mut buckets: BTreeMap<String, Vec<&CostEntry>> = BTreeMap::new();
        for e in &self.entries {
            buckets.entry(key(e)).or_default().push(e);
        }
        buckets
            .into_iter()
            .map(|(k, v)| (k, CostSummary::from_entries(v)))
            .collect()
    }
}

/// 价目查询结果：缺价时必须显式处理（禁止静默按 0 计）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriceLookup {
    Priced(u64),
    /// 价目表里没有该模型/日期的条目。
    Missing,
}

impl PriceLookup {
    pub fn cost_or_zero(self) -> u64 {
        match self {
            Self::Priced(v) => v,
            Self::Missing => 0,
        }
    }

    pub fn is_missing(&self) -> bool {
        matches!(self, Self::Missing)
    }
}

/// 按模型 + 当前日期 + 峰谷档计算 token 成本。
pub fn token_cost(prices: &PriceTable, model: &str, now_ms: i64, usage: &Usage) -> PriceLookup {
    let date = beijing_date_string(now_ms);
    let tier = beijing_price_tier(now_ms);
    match prices.token_cost_micro_cny(model, &date, tier, usage) {
        Some(v) => PriceLookup::Priced(v),
        None => PriceLookup::Missing,
    }
}

const BEIJING_OFFSET_MS: i64 = 8 * 3_600_000;
const DAY_MS: i64 = 86_400_000;

/// 北京时间日期字符串（`YYYY-MM-DD`），用于价目表生效日期查询。
pub fn beijing_date_string(now_ms: i64) -> String {
    let local = now_ms.saturating_add(BEIJING_OFFSET_MS);
    let days = local.div_euclid(DAY_MS);
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}")
}

/// 峰谷档位（附录 A.1）：北京时间工作日 9:00–12:00、14:00–18:00 为高峰，其余半价。
pub fn beijing_price_tier(now_ms: i64) -> PriceTier {
    let local = now_ms.saturating_add(BEIJING_OFFSET_MS);
    let days = local.div_euclid(DAY_MS);
    let ms_of_day = local.rem_euclid(DAY_MS);
    let hour = ms_of_day / 3_600_000;
    // 1970-01-01 是周四（4）；0=周日 … 6=周六
    let weekday = (days + 4).rem_euclid(7);
    let workday = (1..=5).contains(&weekday);
    if workday && ((9..12).contains(&hour) || (14..18).contains(&hour)) {
        PriceTier::Peak
    } else {
        PriceTier::OffPeak
    }
}

/// Howard Hinnant 的 `civil_from_days`（days since 1970-01-01 → 年月日）。
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::pricing::{ModelPricing, TokenPrice};

    fn usage(prompt: u64, completion: u64, hit: u64, miss: u64) -> Usage {
        Usage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            prompt_cache_hit_tokens: hit,
            prompt_cache_miss_tokens: miss,
            reasoning_tokens: 0,
        }
    }

    fn entry(model: &str, purpose: &str, tool: Option<&str>, cost: u64) -> CostEntry {
        CostEntry {
            model: model.into(),
            purpose: purpose.into(),
            task_id: Some("task_1".into()),
            session_id: None,
            tool_name: tool.map(str::to_string),
            usage: usage(100, 10, 90, 10),
            tier: PriceTier::Peak,
            token_cost_micro_cny: cost,
            surcharge_micro_cny: 0,
            ts_ms: 0,
        }
    }

    #[test]
    fn budget_cost_dimension_trips() {
        let mut t = BudgetTracker::new(
            Budget {
                max_cost_micro_cny: Some(100),
                ..Budget::default()
            },
            0,
        );
        t.record_usage(&usage(1, 1, 0, 1), 60);
        assert!(t.check(0).is_none());
        t.record_usage(&usage(1, 1, 0, 1), 60);
        let v = t.check(0).expect("超限");
        assert_eq!(v.dimension, BudgetDimension::Cost);
        assert!(v.to_error().to_string().contains("budget_exceeded"));
    }

    #[test]
    fn budget_token_dimension_trips() {
        let mut t = BudgetTracker::new(
            Budget {
                max_tokens: Some(10),
                ..Budget::default()
            },
            0,
        );
        t.record_usage(&usage(8, 5, 0, 8), 0);
        let v = t.check(0).expect("超限");
        assert_eq!(v.dimension, BudgetDimension::Tokens);
        assert_eq!(v.used, 13.0);
    }

    #[test]
    fn budget_step_dimension_trips() {
        let mut t = BudgetTracker::new(
            Budget {
                max_steps: Some(2),
                ..Budget::default()
            },
            0,
        );
        t.record_step();
        t.record_step();
        assert!(t.check(0).is_none());
        t.record_step();
        let v = t.check(0).expect("超限");
        assert_eq!(v.dimension, BudgetDimension::Steps);
    }

    #[test]
    fn budget_duration_dimension_trips() {
        let t = BudgetTracker::new(
            Budget {
                max_duration_ms: Some(1_000),
                ..Budget::default()
            },
            0,
        );
        assert!(t.check(999).is_none());
        let v = t.check(1_001).expect("超限");
        assert_eq!(v.dimension, BudgetDimension::Duration);
        assert_eq!(v.unit, "ms");
    }

    #[test]
    fn unlimited_budget_never_trips() {
        let mut t = BudgetTracker::new(Budget::default(), 0);
        t.record_step();
        t.record_usage(&usage(1_000_000, 1_000_000, 0, 1), u64::MAX / 2);
        assert!(t.check(i64::MAX / 2).is_none());
    }

    #[test]
    fn ledger_aggregates_by_dimension() {
        let mut l = CostLedger::new();
        l.record(entry("flash", "agent_step", None, 100));
        l.record(entry("flash", "summarize", None, 50));
        l.record(entry("pro", "agent_step", None, 400));
        l.record(CostEntry {
            tool_name: Some("web_search".into()),
            purpose: "tool_surcharge".into(),
            token_cost_micro_cny: 0,
            surcharge_micro_cny: 25,
            ..entry("flash", "tool_surcharge", Some("web_search"), 0)
        });

        assert_eq!(l.len(), 4);
        assert_eq!(l.total_micro_cny(), 575);
        assert_eq!(l.by_model()["flash"].calls, 3);
        assert_eq!(l.by_purpose()["agent_step"].total_micro_cny, 500);
        assert_eq!(l.by_task()["task_1"].calls, 4);
        assert_eq!(l.by_tool()["web_search"].total_micro_cny, 25);
        assert_eq!(l.by_tool()["-"].calls, 3);
    }

    #[test]
    fn cache_hit_and_miss_are_billed_separately() {
        let mut prices = PriceTable::default();
        prices.insert(ModelPricing {
            model: "flash".into(),
            peak: TokenPrice {
                input_miss: 1_000,
                input_hit: 20,
                output: 8_000,
            },
            off_peak: TokenPrice {
                input_miss: 500,
                input_hit: 10,
                output: 4_000,
            },
            effective_from: "2020-01-01".into(),
        });
        // 2026-12-09 10:00 北京时间（周三）→ 高峰
        let now = 1_796_781_600_000i64;
        let hit = token_cost(&prices, "flash", now, &usage(1_000_000, 0, 1_000_000, 0));
        let miss = token_cost(&prices, "flash", now, &usage(1_000_000, 0, 0, 1_000_000));
        assert_eq!(hit, PriceLookup::Priced(20));
        assert_eq!(miss, PriceLookup::Priced(1_000));
        assert!(token_cost(&prices, "unknown", now, &usage(1, 1, 0, 1)).is_missing());
    }

    #[test]
    fn beijing_date_and_tier() {
        // 2026-12-09T02:00:00Z = 北京 10:00（周三，高峰）
        let peak = 1_796_781_600_000i64;
        assert_eq!(beijing_date_string(peak), "2026-12-09");
        assert_eq!(beijing_price_tier(peak), PriceTier::Peak);
        // 北京 13:00（午休）→ 谷
        assert_eq!(beijing_price_tier(peak + 3 * 3_600_000), PriceTier::OffPeak);
        // 北京 20:00 → 谷
        assert_eq!(
            beijing_price_tier(peak + 10 * 3_600_000),
            PriceTier::OffPeak
        );
        // 周六 10:00 → 谷
        assert_eq!(
            beijing_price_tier(peak + 3 * 86_400_000),
            PriceTier::OffPeak
        );
        // epoch
        assert_eq!(beijing_date_string(0), "1970-01-01");
    }
}
