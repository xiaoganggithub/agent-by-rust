//! EVAL-02：事件聚合器（`EventSubscriber` 实现）与 turn 级汇总。
//!
//! 唯一数据源是 `agent_core::event::AgentEvent`。聚合器不发布任何事件、不调用运行时，
//! 只消费事件；未知种类、缺字段、空事件流都必须被容忍。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use agent_core::error::{AgentError, Result};
use agent_core::event::{AgentEvent, EventKind, EventSubscriber};
use agent_core::ids::{StepId, TurnId};
use agent_core::message::Usage;
use agent_core::pricing::{CostEntry, CostSummary, PriceTable, PriceTier, Surcharge};
use agent_core::task::StopReason;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 聚合器配置：定价信息显式注入，未知模型不会静默按 0 计费。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AggregatorConfig {
    pub price_table: PriceTable,
    pub price_tier: PriceTier,
    /// 价目生效日期（`YYYY-MM-DD`），传给 `PriceTable::token_cost_micro_cny`。
    pub pricing_date: String,
    /// 事件 payload 未带 `model` 时使用的兜底模型名。
    #[serde(default)]
    pub default_model: String,
}

impl Default for AggregatorConfig {
    fn default() -> Self {
        Self {
            price_table: PriceTable::default(),
            price_tier: PriceTier::Peak,
            pricing_date: String::new(),
            default_model: String::new(),
        }
    }
}

impl AggregatorConfig {
    pub fn new(
        price_table: PriceTable,
        price_tier: PriceTier,
        pricing_date: impl Into<String>,
    ) -> Self {
        Self {
            price_table,
            price_tier,
            pricing_date: pricing_date.into(),
            default_model: String::new(),
        }
    }

    pub fn default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = model.into();
        self
    }

    /// 该配置下是否能算出成本（价目表为空或日期为空时不能）。
    pub fn can_price(&self) -> bool {
        !self.pricing_date.is_empty() && !self.price_table.models.is_empty()
    }
}

/// 一个 turn 的完整汇总。字段全部可由事件重算，不依赖运行时状态。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TurnSummary {
    pub turn_id: Option<TurnId>,
    pub started_ms: Option<i64>,
    pub finished_ms: Option<i64>,
    pub duration_ms: u64,
    /// 步数：优先按 `step_id` 去重；没有 step_id 时退化为 LLM/工具/认知任务启动次数。
    pub steps: u32,
    pub tool_calls: u32,
    pub tool_results: u32,
    pub tool_successes: u32,
    pub tool_failures: u32,
    /// 有结果但未声明成功与否的调用（缺失 `success` 字段），不进入成功率分母。
    pub tool_results_unknown: u32,
    pub tool_restarts: u32,
    /// 成功率（万分比，10_000 = 100%）。
    pub tool_success_ratio_bps: u32,
    /// 每次工具调用的耗时（ms），用于 p95；缺失耗时不记录。
    pub tool_latencies_ms: Vec<u64>,
    /// 按工具名统计的启动次数（缺工具名归入 `"unknown"`）。
    pub tool_calls_by_name: BTreeMap<String, u32>,
    /// 按工具名统计的完成次数（用于只有 finished 事件的回放）。
    pub tool_results_by_name: BTreeMap<String, u32>,
    pub llm_calls: u32,
    pub usage: Usage,
    /// 按 `agent_core::pricing` 计算的成本。
    pub cost: CostSummary,
    /// 找不到适用价目的调用次数（显式可见，禁止静默按 0 计）。
    pub unpriced_calls: u32,
    pub surcharge_micro_cny: u64,
    pub errors: u32,
    /// 错误码分布：`sub_code` 优先，缺失时为一级 code，再缺失为 `"unknown"`。
    pub error_codes: BTreeMap<String, u32>,
    pub permission_asked: u32,
    pub permission_approved: u32,
    pub permission_denied: u32,
    pub stop_reason: Option<StopReason>,
    /// 未能识别/本模块不消费的事件数（含 `EventKind::Other`）。
    pub ignored_events: u32,
    /// 已知字段存在但格式非法、被跳过的次数。
    pub malformed_fields: u32,
    /// 终态事件携带的最终回答（若事件里有）。
    pub final_answer: Option<String>,
}

impl TurnSummary {
    pub fn tool_success_ratio(&self) -> f64 {
        f64::from(self.tool_success_ratio_bps) / 10_000.0
    }

    pub fn cache_hit_ratio(&self) -> f64 {
        f64::from(self.cost.cache_hit_ratio_bps) / 10_000.0
    }

    /// 成功终止的 turn（评测中的「任务成功」口径）。
    pub fn succeeded(&self) -> bool {
        self.stop_reason == Some(StopReason::FinalAnswer)
    }

    pub fn to_json(&self) -> Result<Value> {
        serde_json::to_value(self)
            .map_err(|e| AgentError::internal(format!("turn 汇总序列化失败：{e}")).with_source(e))
    }
}

#[derive(Debug, Default, Clone)]
struct TurnAccumulator {
    turn_id: Option<TurnId>,
    first_ms: Option<i64>,
    last_ms: Option<i64>,
    started_ms: Option<i64>,
    finished_ms: Option<i64>,
    step_ids: BTreeSet<StepId>,
    unstructured_steps: u32,
    tool_calls: u32,
    tool_results: u32,
    tool_successes: u32,
    tool_failures: u32,
    tool_results_unknown: u32,
    tool_restarts: u32,
    tool_latencies_ms: Vec<u64>,
    tool_calls_by_name: BTreeMap<String, u32>,
    tool_results_by_name: BTreeMap<String, u32>,
    llm_calls: u32,
    usage: Usage,
    cost_entries: Vec<CostEntry>,
    unpriced_calls: u32,
    surcharge_micro_cny: u64,
    errors: u32,
    error_codes: BTreeMap<String, u32>,
    permission_asked: u32,
    permission_approved: u32,
    permission_denied: u32,
    stop_reason: Option<StopReason>,
    ignored_events: u32,
    malformed_fields: u32,
    final_answer: Option<String>,
}

impl TurnAccumulator {
    fn finish(mut self) -> TurnSummary {
        let duration_ms = match (self.started_ms, self.finished_ms) {
            (Some(a), Some(b)) => b.saturating_sub(a) as u64,
            _ => match (self.first_ms, self.last_ms) {
                (Some(a), Some(b)) => b.saturating_sub(a) as u64,
                _ => 0,
            },
        };
        let steps = if self.step_ids.is_empty() {
            self.unstructured_steps
        } else {
            self.step_ids.len() as u32
        };
        let known_results = self.tool_successes + self.tool_failures;
        let tool_success_ratio_bps = if known_results == 0 {
            0
        } else {
            ((u64::from(self.tool_successes) * 10_000) / u64::from(known_results)) as u32
        };
        self.tool_latencies_ms.sort_unstable();

        TurnSummary {
            turn_id: self.turn_id,
            started_ms: self.started_ms,
            finished_ms: self.finished_ms,
            duration_ms,
            steps,
            tool_calls: self.tool_calls,
            tool_results: self.tool_results,
            tool_successes: self.tool_successes,
            tool_failures: self.tool_failures,
            tool_results_unknown: self.tool_results_unknown,
            tool_restarts: self.tool_restarts,
            tool_success_ratio_bps,
            tool_latencies_ms: self.tool_latencies_ms,
            tool_calls_by_name: self.tool_calls_by_name,
            tool_results_by_name: self.tool_results_by_name,
            llm_calls: self.llm_calls,
            usage: self.usage,
            cost: CostSummary::from_entries(self.cost_entries.iter()),
            unpriced_calls: self.unpriced_calls,
            surcharge_micro_cny: self.surcharge_micro_cny,
            errors: self.errors,
            error_codes: self.error_codes,
            permission_asked: self.permission_asked,
            permission_approved: self.permission_approved,
            permission_denied: self.permission_denied,
            stop_reason: self.stop_reason,
            ignored_events: self.ignored_events,
            malformed_fields: self.malformed_fields,
            final_answer: self.final_answer,
        }
    }
}

fn parse_usage(payload: &Value, malformed: &mut u32) -> Option<Usage> {
    let candidate = match payload.get("usage") {
        Some(v) if v.is_object() => v.clone(),
        _ => payload.clone(),
    };
    const TOKEN_FIELDS: [&str; 5] = [
        "prompt_tokens",
        "completion_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
        "reasoning_tokens",
    ];
    if !TOKEN_FIELDS.iter().any(|k| candidate.get(*k).is_some()) {
        return None;
    }
    match serde_json::from_value::<Usage>(candidate) {
        Ok(u) => Some(u),
        Err(_) => {
            *malformed += 1;
            None
        }
    }
}

fn parse_stop_reason(payload: &Value, malformed: &mut u32) -> Option<StopReason> {
    let value = payload.get("stop_reason")?;
    if value.is_null() {
        return None;
    }
    match serde_json::from_value::<StopReason>(value.clone()) {
        Ok(r) => Some(r),
        Err(_) => {
            *malformed += 1;
            None
        }
    }
}

fn parse_error_code(payload: &Value) -> String {
    let nested = payload.get("error").filter(|v| v.is_object());
    let candidates = [
        payload.get("sub_code").and_then(Value::as_str),
        payload.get("code").and_then(Value::as_str),
        nested
            .and_then(|v| v.get("sub_code"))
            .and_then(Value::as_str),
        nested.and_then(|v| v.get("code")).and_then(Value::as_str),
    ];
    candidates
        .into_iter()
        .flatten()
        .find(|s| !s.is_empty())
        .unwrap_or("unknown")
        .to_string()
}

fn parse_final_answer(payload: &Value) -> Option<String> {
    for key in ["final_answer", "answer", "output", "content"] {
        if let Some(s) = payload.get(key).and_then(Value::as_str) {
            return Some(s.to_string());
        }
    }
    None
}

fn parse_duration_ms(payload: &Value) -> Option<u64> {
    for key in ["duration_ms", "latency_ms", "elapsed_ms"] {
        if let Some(v) = payload.get(key).and_then(Value::as_u64) {
            return Some(v);
        }
    }
    None
}

fn tool_name(payload: &Value) -> &str {
    payload
        .get("tool")
        .and_then(Value::as_str)
        .or_else(|| payload.get("tool_name").and_then(Value::as_str))
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown")
}

fn is_approval(value: &Value) -> Option<bool> {
    if let Some(v) = value.get("granted").and_then(Value::as_bool) {
        return Some(v);
    }
    if let Some(v) = value.get("approved").and_then(Value::as_bool) {
        return Some(v);
    }
    match value.get("decision").and_then(Value::as_str) {
        Some(s)
            if s.eq_ignore_ascii_case("allow")
                || s.eq_ignore_ascii_case("approved")
                || s == "grant" =>
        {
            Some(true)
        }
        Some(s)
            if s.eq_ignore_ascii_case("deny")
                || s.eq_ignore_ascii_case("denied")
                || s.eq_ignore_ascii_case("rejected") =>
        {
            Some(false)
        }
        _ => None,
    }
}

/// 事件聚合器。可直接作为 `Arc<dyn EventSubscriber>` 挂到事件总线上。
#[derive(Debug)]
pub struct EventAggregator {
    cfg: AggregatorConfig,
    turns: Mutex<BTreeMap<TurnId, TurnAccumulator>>,
    orphan_events: AtomicU64,
}

impl EventAggregator {
    pub fn new(cfg: AggregatorConfig) -> Self {
        Self {
            cfg,
            turns: Mutex::new(BTreeMap::new()),
            orphan_events: AtomicU64::new(0),
        }
    }

    pub fn config(&self) -> &AggregatorConfig {
        &self.cfg
    }

    /// 无 `turn_id` 的事件数（这类事件无法归到任何 turn）。
    pub fn orphan_events(&self) -> u64 {
        self.orphan_events.load(Ordering::Relaxed)
    }

    /// 同步消费一条事件，便于离线重放（EVAL-05）。
    pub fn ingest(&self, event: &AgentEvent) {
        let Some(turn_id) = event.ctx.turn_id else {
            self.orphan_events.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let mut guard = self.turns.lock().unwrap_or_else(|e| e.into_inner());
        let acc = guard.entry(turn_id).or_insert_with(|| TurnAccumulator {
            turn_id: Some(turn_id),
            ..TurnAccumulator::default()
        });
        let ts = event.ts_ms;
        acc.first_ms = Some(acc.first_ms.map_or(ts, |v| v.min(ts)));
        acc.last_ms = Some(acc.last_ms.map_or(ts, |v| v.max(ts)));
        self.ingest_into(acc, event);
    }

    fn ingest_into(&self, acc: &mut TurnAccumulator, event: &AgentEvent) {
        let payload = &event.payload;
        if let Some(id) = event.ctx.step_id {
            acc.step_ids.insert(id);
        }
        match &event.kind {
            EventKind::TurnStarted => {
                acc.started_ms = Some(event.ts_ms);
                if acc.final_answer.is_none() {
                    acc.final_answer = parse_final_answer(payload);
                }
            }
            EventKind::TurnFinished => {
                acc.finished_ms = Some(event.ts_ms);
                if let Some(r) = parse_stop_reason(payload, &mut acc.malformed_fields) {
                    acc.stop_reason = Some(r);
                }
                if let Some(answer) = parse_final_answer(payload) {
                    acc.final_answer = Some(answer);
                }
            }
            EventKind::LlmRequestStarted => acc.unstructured_steps += 1,
            EventKind::LlmRequestFinished => {
                acc.llm_calls += 1;
                let Some(usage) = parse_usage(payload, &mut acc.malformed_fields) else {
                    return;
                };
                acc.usage.merge(usage);
                let model = payload
                    .get("model")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(self.cfg.default_model.as_str())
                    .to_string();
                let purpose = payload
                    .get("purpose")
                    .and_then(Value::as_str)
                    .unwrap_or("agent_step")
                    .to_string();
                let surcharge = self.surcharge_micro_cny(payload, acc);
                let token_cost = match self.cfg.price_table.token_cost_micro_cny(
                    &model,
                    &self.cfg.pricing_date,
                    self.cfg.price_tier,
                    &usage,
                ) {
                    Some(c) => c,
                    None => {
                        acc.unpriced_calls += 1;
                        tracing::warn!(model = %model, date = %self.cfg.pricing_date, "未找到适用价目，成本按 0 计入并标记为 unpriced_calls");
                        0
                    }
                };
                acc.surcharge_micro_cny += surcharge;
                acc.cost_entries.push(CostEntry {
                    model,
                    purpose,
                    task_id: event.ctx.task_id.map(|id| id.to_string()),
                    session_id: None,
                    tool_name: payload
                        .get("tool")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    usage,
                    tier: self.cfg.price_tier,
                    token_cost_micro_cny: token_cost,
                    surcharge_micro_cny: surcharge,
                    ts_ms: event.ts_ms,
                });
            }
            EventKind::ToolCallStarted => {
                acc.tool_calls += 1;
                let name = tool_name(payload).to_string();
                *acc.tool_calls_by_name.entry(name).or_insert(0) += 1;
                acc.unstructured_steps += 1;
            }
            EventKind::ToolCallFinished => {
                acc.tool_results += 1;
                let name = tool_name(payload).to_string();
                *acc.tool_results_by_name.entry(name).or_insert(0) += 1;
                match payload.get("success").and_then(Value::as_bool) {
                    Some(true) => acc.tool_successes += 1,
                    Some(false) => acc.tool_failures += 1,
                    None => acc.tool_results_unknown += 1,
                }
                if let Some(ms) = parse_duration_ms(payload) {
                    acc.tool_latencies_ms.push(ms);
                }
            }
            EventKind::ToolRestarted => acc.tool_restarts += 1,
            EventKind::PermissionAsked => acc.permission_asked += 1,
            EventKind::PermissionDecided => match is_approval(payload) {
                Some(true) => acc.permission_approved += 1,
                Some(false) => acc.permission_denied += 1,
                None => acc.malformed_fields += 1,
            },
            EventKind::Error => {
                acc.errors += 1;
                let code = parse_error_code(payload);
                *acc.error_codes.entry(code).or_insert(0) += 1;
            }
            EventKind::CognitiveTaskRun => acc.unstructured_steps += 1,
            EventKind::TaskStateChanged => {
                if let Some(r) = parse_stop_reason(payload, &mut acc.malformed_fields) {
                    acc.stop_reason = Some(r);
                }
            }
            EventKind::LlmDelta
            | EventKind::IntentResolved
            | EventKind::ContextAssembled
            | EventKind::ContextCompacted
            | EventKind::ConnectorCalled
            | EventKind::DocumentParsed
            | EventKind::MemoryWritten
            | EventKind::MemoryRetrieved
            | EventKind::KnowledgeRetrieved
            | EventKind::SkillLoaded
            | EventKind::SubAgentDelegated => acc.ignored_events += 1,
            EventKind::Other(_) => acc.ignored_events += 1,
        }
    }

    fn surcharge_micro_cny(&self, payload: &Value, acc: &mut TurnAccumulator) -> u64 {
        let mut total = payload
            .get("surcharge_micro_cny")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if let Some(items) = payload.get("surcharges").and_then(Value::as_array) {
            for item in items {
                match serde_json::from_value::<Surcharge>(item.clone()) {
                    Ok(s) => total = total.saturating_add(s.cost_micro_cny()),
                    Err(_) => acc.malformed_fields += 1,
                }
            }
        }
        total
    }

    pub fn ingest_all<'a>(&self, events: impl IntoIterator<Item = &'a AgentEvent>) {
        for event in events {
            self.ingest(event);
        }
    }

    pub fn turn_ids(&self) -> Vec<TurnId> {
        let guard = self.turns.lock().unwrap_or_else(|e| e.into_inner());
        guard.keys().copied().collect()
    }

    pub fn summary(&self, turn: TurnId) -> Option<TurnSummary> {
        let mut guard = self.turns.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(&turn).map(TurnAccumulator::finish)
    }

    /// 取出所有 turn 的汇总并清空内部状态。
    pub fn drain_summaries(&self) -> Vec<TurnSummary> {
        let mut guard = self.turns.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
            .into_values()
            .map(TurnAccumulator::finish)
            .collect()
    }

    /// 查看但不消费。
    pub fn summaries(&self) -> Vec<TurnSummary> {
        let guard = self.turns.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .values()
            .cloned()
            .map(TurnAccumulator::finish)
            .collect()
    }
}

#[async_trait::async_trait]
impl EventSubscriber for EventAggregator {
    async fn on_event(&self, event: &AgentEvent) {
        self.ingest(event);
    }
}

/// 从事件切片直接算出全部 turn 汇总（供评测运行器/重放使用）。
pub fn summarize_events(events: &[AgentEvent], cfg: &AggregatorConfig) -> Vec<TurnSummary> {
    let aggregator = EventAggregator::new(cfg.clone());
    aggregator.ingest_all(events.iter());
    aggregator.drain_summaries()
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::ids::TaskId;
    use agent_core::ids::TurnId;
    use agent_core::pricing::{ModelPricing, TokenPrice};
    use serde_json::json;

    fn cfg() -> AggregatorConfig {
        let mut table = PriceTable::default();
        table.insert(ModelPricing {
            model: "m".into(),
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
        AggregatorConfig::new(table, PriceTier::Peak, "2026-12-10").default_model("m")
    }

    fn ev(kind: EventKind, turn: TurnId, ts: i64, payload: Value) -> AgentEvent {
        AgentEvent::builder(kind)
            .turn(turn)
            .task(TaskId::new())
            .payload(payload)
            .build(ts)
    }

    #[tokio::test]
    async fn aggregates_tokens_cost_tools_and_stop_reason() {
        let turn = TurnId::new();
        let usage = json!({
            "prompt_tokens": 1_000_000, "completion_tokens": 100_000,
            "prompt_cache_hit_tokens": 500_000, "prompt_cache_miss_tokens": 500_000,
            "reasoning_tokens": 20_000
        });
        let events = vec![
            ev(EventKind::TurnStarted, turn, 1_000, json!({})),
            ev(EventKind::LlmRequestStarted, turn, 1_010, json!({})),
            ev(
                EventKind::LlmRequestFinished,
                turn,
                1_100,
                json!({"usage": usage}),
            ),
            ev(
                EventKind::ToolCallStarted,
                turn,
                1_110,
                json!({"tool": "read_file"}),
            ),
            ev(
                EventKind::ToolCallFinished,
                turn,
                1_160,
                json!({"success": true, "duration_ms": 50}),
            ),
            ev(EventKind::ToolRestarted, turn, 1_170, json!({})),
            ev(
                EventKind::PermissionAsked,
                turn,
                1_180,
                json!({"tool": "write_file"}),
            ),
            ev(
                EventKind::PermissionDecided,
                turn,
                1_190,
                json!({"decision": "deny"}),
            ),
            ev(
                EventKind::Error,
                turn,
                1_200,
                json!({"sub_code": "tool.timeout"}),
            ),
            ev(
                EventKind::TurnFinished,
                turn,
                1_300,
                json!({"stop_reason": "final_answer", "final_answer": "ok"}),
            ),
        ];
        let agg = EventAggregator::new(cfg());
        for e in &events {
            agg.on_event(e).await;
        }
        let s = agg.summary(turn).unwrap_or_else(|| panic!("应有汇总"));
        assert_eq!(s.duration_ms, 300);
        assert_eq!(s.llm_calls, 1);
        assert_eq!(s.usage.prompt_tokens, 1_000_000);
        assert_eq!(s.usage.reasoning_tokens, 20_000);
        assert_eq!(s.cost.cache_hit_ratio_bps, 5_000);
        // 单价为微元/百万 token：500k*40/1e6 + 500k*2000/1e6 + 100k*8000/1e6 = 20+1000+800
        assert_eq!(s.cost.total_micro_cny, 1_820);
        assert_eq!(s.unpriced_calls, 0);
        assert_eq!(s.tool_calls, 1);
        assert_eq!(s.tool_successes, 1);
        assert_eq!(s.tool_success_ratio_bps, 10_000);
        assert_eq!(s.tool_latencies_ms, vec![50]);
        assert_eq!(s.tool_restarts, 1);
        assert_eq!(s.permission_asked, 1);
        assert_eq!(s.permission_denied, 1);
        assert_eq!(s.error_codes.get("tool.timeout").copied(), Some(1));
        assert_eq!(s.stop_reason, Some(StopReason::FinalAnswer));
        assert_eq!(s.final_answer.as_deref(), Some("ok"));
        assert_eq!(agg.orphan_events(), 0);
    }

    #[test]
    fn tolerates_unknown_kinds_missing_fields_and_empty_stream() {
        let turn = TurnId::new();
        let events = vec![
            AgentEvent::builder(EventKind::Other("future_kind".into()))
                .turn(turn)
                .build(1),
            ev(EventKind::ToolCallStarted, turn, 2, json!({})),
            ev(
                EventKind::ToolCallFinished,
                turn,
                3,
                json!({"success": "not-a-bool"}),
            ),
            ev(
                EventKind::LlmRequestFinished,
                turn,
                4,
                json!({"usage": {"prompt_tokens": "bad"}}),
            ),
            ev(
                EventKind::TurnFinished,
                turn,
                5,
                json!({"stop_reason": "not_a_reason"}),
            ),
            ev(EventKind::Error, turn, 6, json!({})),
            AgentEvent::builder(EventKind::TurnStarted).build(7),
        ];
        let summaries = summarize_events(&events, &cfg());
        assert_eq!(summaries.len(), 1);
        let s = &summaries[0];
        assert_eq!(s.ignored_events, 1);
        assert_eq!(s.tool_results_unknown, 1);
        assert_eq!(s.malformed_fields, 2);
        assert_eq!(s.error_codes.get("unknown").copied(), Some(1));
        assert!(s.stop_reason.is_none());
        assert!(summarize_events(&[], &cfg()).is_empty());
        assert_eq!(EventAggregator::new(cfg()).orphan_events(), 0);
    }

    #[test]
    fn unknown_model_is_counted_not_silently_free() {
        let turn = TurnId::new();
        let events = vec![ev(
            EventKind::LlmRequestFinished,
            turn,
            1,
            json!({"model": "unpriced-model", "usage": {"prompt_tokens": 100}}),
        )];
        let s = &summarize_events(&events, &cfg())[0];
        assert_eq!(s.unpriced_calls, 1);
        assert_eq!(s.cost.total_micro_cny, 0);
    }

    #[test]
    fn steps_fall_back_to_started_events_when_no_step_ids() {
        let turn = TurnId::new();
        let events = vec![
            ev(EventKind::LlmRequestStarted, turn, 1, json!({})),
            ev(EventKind::ToolCallStarted, turn, 2, json!({})),
            ev(EventKind::CognitiveTaskRun, turn, 3, json!({})),
        ];
        let s = &summarize_events(&events, &cfg())[0];
        assert_eq!(s.steps, 3);
    }

    #[test]
    fn surcharges_are_included_in_cost() {
        let turn = TurnId::new();
        let events = vec![ev(
            EventKind::LlmRequestFinished,
            turn,
            1,
            json!({
                "surcharge_micro_cny": 10,
                "surcharges": [{"kind": "requests", "count": 10, "micro_cny_per_1000": 5_000_000}],
                "usage": {"prompt_tokens": 10}
            }),
        )];
        let s = &summarize_events(&events, &cfg())[0];
        // token: 10 * 2000 / 1e6 = 0；附加：10 + 50_000
        assert_eq!(s.surcharge_micro_cny, 50_010);
        assert_eq!(s.cost.total_micro_cny, 50_010);
    }

    #[test]
    fn summary_json_roundtrip() {
        let turn = TurnId::new();
        let events = vec![ev(
            EventKind::TurnFinished,
            turn,
            1,
            json!({"stop_reason": "max_steps"}),
        )];
        let s = &summarize_events(&events, &cfg())[0];
        let value = s.to_json().unwrap_or_else(|e| panic!("{e}"));
        let back: TurnSummary = serde_json::from_value(value).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(back.stop_reason, Some(StopReason::MaxSteps));
        assert_eq!(back.duration_ms, 0);
    }
}
