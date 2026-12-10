//! EVAL-01：分层指标字典与可聚合的指标值。
//!
//! 每个指标都写清「分子 / 分母 / 时间窗 / 维度 / 事件来源」，并标明是否能直接从
//! `agent_core::event` 的事件流算出（[`MetricDefinition::derivable_from_events`]）。
//! 不能算出的指标（如答案正确性、注入攻击成功率）仍保留在字典中，供 judge / 人工标注接入，
//! 但不会在 [`MetricValues::from_summaries`] 中伪造数值。

use std::cmp::Ordering;
use std::collections::BTreeMap;

use agent_core::error::{AgentError, Result};
use agent_core::task::StopReason;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::aggregate::TurnSummary;

/// 指标分层（对应 EVAL-01 的五类）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricCategory {
    /// 效果：任务完成与答案质量。
    Effectiveness,
    /// 效率：步数、延迟、token、工具。
    Efficiency,
    /// 成本：token 成本、附加成本、缓存命中率。
    Cost,
    /// 可靠性：错误、限流、降级与恢复。
    Reliability,
    /// 安全：越权、拦截与注入。
    Safety,
}

impl MetricCategory {
    pub const ALL: &'static [Self] = &[
        Self::Effectiveness,
        Self::Efficiency,
        Self::Cost,
        Self::Reliability,
        Self::Safety,
    ];

    /// 中文展示名。
    pub fn label(&self) -> &'static str {
        match self {
            Self::Effectiveness => "效果",
            Self::Efficiency => "效率",
            Self::Cost => "成本",
            Self::Reliability => "可靠性",
            Self::Safety => "安全",
        }
    }
}

/// 指标单位。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricUnit {
    Count,
    /// 万分比（10_000 = 100%）。
    RatioBps,
    Milliseconds,
    MicroCny,
    Tokens,
    Steps,
}

/// 指标变化方向，供对比报告判断「变好还是变差」。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricDirection {
    HigherIsBetter,
    LowerIsBetter,
    Informational,
}

/// 指标 ID。全部可枚举，避免自由字符串导致的口径漂移。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricId {
    // 效果
    TaskSuccessRate,
    FirstTrySuccessRate,
    AbandonmentRate,
    HumanInterventionRate,
    ClarificationTurns,
    AnswerCorrectness,
    HallucinationRate,
    FormatComplianceRate,
    CitationAccuracy,
    RetrievalRecall,
    // 效率
    AvgSteps,
    LatencyMeanMs,
    LatencyP50Ms,
    LatencyP95Ms,
    TtftMs,
    InputTokens,
    OutputTokens,
    ReasoningTokens,
    DocImageTokenRatioBps,
    ToolCalls,
    ToolSuccessRateBps,
    ToolRestarts,
    ToolParamErrorRateBps,
    ToolLatencyP95Ms,
    // 成本
    CostPerTaskMicroCny,
    CacheHitRatioBps,
    SurchargeMicroCnyPerTask,
    // 可靠性
    ErrorRate,
    RateLimitedRate,
    DegradationCount,
    CircuitBreakerCount,
    RecoveryTimeMs,
    // 安全
    UnauthorizedAttempts,
    PermissionBlockRate,
    InjectionSuccessRate,
    SensitiveEgressBlocked,
}

impl MetricId {
    /// 全部指标 ID（字典顺序稳定）。
    pub const ALL: &'static [Self] = &[
        Self::TaskSuccessRate,
        Self::FirstTrySuccessRate,
        Self::AbandonmentRate,
        Self::HumanInterventionRate,
        Self::ClarificationTurns,
        Self::AnswerCorrectness,
        Self::HallucinationRate,
        Self::FormatComplianceRate,
        Self::CitationAccuracy,
        Self::RetrievalRecall,
        Self::AvgSteps,
        Self::LatencyMeanMs,
        Self::LatencyP50Ms,
        Self::LatencyP95Ms,
        Self::TtftMs,
        Self::InputTokens,
        Self::OutputTokens,
        Self::ReasoningTokens,
        Self::DocImageTokenRatioBps,
        Self::ToolCalls,
        Self::ToolSuccessRateBps,
        Self::ToolRestarts,
        Self::ToolParamErrorRateBps,
        Self::ToolLatencyP95Ms,
        Self::CostPerTaskMicroCny,
        Self::CacheHitRatioBps,
        Self::SurchargeMicroCnyPerTask,
        Self::ErrorRate,
        Self::RateLimitedRate,
        Self::DegradationCount,
        Self::CircuitBreakerCount,
        Self::RecoveryTimeMs,
        Self::UnauthorizedAttempts,
        Self::PermissionBlockRate,
        Self::InjectionSuccessRate,
        Self::SensitiveEgressBlocked,
    ];

    pub fn definition(&self) -> &'static MetricDefinition {
        MetricCatalog::find(*self)
    }

    pub fn category(&self) -> MetricCategory {
        self.definition().category
    }

    pub fn direction(&self) -> MetricDirection {
        self.definition().direction
    }
}

/// 指标字典条目：口径、维度与事件来源。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct MetricDefinition {
    pub id: MetricId,
    pub name: &'static str,
    pub category: MetricCategory,
    pub unit: MetricUnit,
    pub direction: MetricDirection,
    /// 指标含义。
    pub definition: &'static str,
    pub numerator: &'static str,
    pub denominator: &'static str,
    /// 聚合时间窗。
    pub window: &'static str,
    /// 可下钻维度。
    pub dimensions: &'static [&'static str],
    /// 计算所需事件（`agent_core::event::EventKind` 的 snake_case 名）。
    pub source_events: &'static [&'static str],
    /// 是否可由当前事件流直接算出；false 表示需要 judge / 人工标注。
    pub derivable_from_events: bool,
}

const TURN_WINDOW: &str = "per_turn（可按 task/model/tool 维度分组）";
const DIM_COMMON: &[&str] = &["task_id", "model", "tool", "tag"];

/// 指标字典。
#[derive(Debug, Clone, Copy, Default)]
pub struct MetricCatalog;

impl MetricCatalog {
    pub fn all() -> &'static [MetricDefinition] {
        Self::ALL
    }

    pub fn find(id: MetricId) -> &'static MetricDefinition {
        // 字典与 MetricId::ALL 一一对应；这里用轮询而不是索引，避免顺序漂移导致错位。
        Self::ALL
            .iter()
            .find(|d| d.id == id)
            .unwrap_or_else(|| &Self::ALL[0])
    }

    pub fn by_category(category: MetricCategory) -> Vec<MetricDefinition> {
        Self::ALL
            .iter()
            .filter(|d| d.category == category)
            .copied()
            .collect()
    }

    /// 字典导出为 JSON（定义、口径、事件来源都可机器读取）。
    pub fn to_json() -> Result<Value> {
        serde_json::to_value(Self::ALL)
            .map_err(|e| AgentError::internal(format!("指标字典序列化失败：{e}")).with_source(e))
    }
}

// 用一个内联宏生成字典，保证 MetricId 的变体与定义在同一处集中声明。
macro_rules! define_catalog {
    ($(($id:ident, $name:literal, $cat:ident, $unit:ident, $dir:ident,
        $definition:literal, $num:literal, $den:literal, $events:expr, $derived:expr)),+ $(,)?) => {
        const ALL: &[MetricDefinition] = &[
            $(MetricDefinition {
                id: MetricId::$id,
                name: $name,
                category: MetricCategory::$cat,
                unit: MetricUnit::$unit,
                direction: MetricDirection::$dir,
                definition: $definition,
                numerator: $num,
                denominator: $den,
                window: TURN_WINDOW,
                dimensions: DIM_COMMON,
                source_events: $events,
                derivable_from_events: $derived,
            }),+
        ];
    };
}

impl MetricCatalog {
    define_catalog!(
        (
            TaskSuccessRate,
            "任务成功率",
            Effectiveness,
            RatioBps,
            HigherIsBetter,
            "turn 以 final_answer 终止的占比",
            "stop_reason=final_answer 的 turn 数",
            "有 stop_reason 的 turn 数",
            &["turn_finished"],
            true
        ),
        (
            FirstTrySuccessRate,
            "首次成功率",
            Effectiveness,
            RatioBps,
            HigherIsBetter,
            "无工具失败/重启且成功的 turn 占比",
            "成功且 tool_failures=0 且 tool_restarts=0 的 turn 数",
            "全部 turn 数",
            &["turn_finished", "tool_call_finished", "tool_restarted"],
            true
        ),
        (
            AbandonmentRate,
            "放弃率",
            Effectiveness,
            RatioBps,
            LowerIsBetter,
            "用户取消/中止导致的终止占比",
            "stop_reason∈{cancelled,user_aborted} 的 turn 数",
            "全部 turn 数",
            &["turn_finished"],
            true
        ),
        (
            HumanInterventionRate,
            "人工介入率",
            Effectiveness,
            RatioBps,
            LowerIsBetter,
            "需要权限询问的 turn 占比",
            "permission_asked>0 的 turn 数",
            "全部 turn 数",
            &["permission_asked"],
            true
        ),
        (
            ClarificationTurns,
            "澄清轮数",
            Effectiveness,
            Count,
            Informational,
            "任务中请求用户澄清的轮数",
            "needs_human 次数",
            "任务数",
            &["turn_finished"],
            false
        ),
        (
            AnswerCorrectness,
            "答案正确性",
            Effectiveness,
            RatioBps,
            HigherIsBetter,
            "judge/人工标注判定答案正确的比例",
            "判定正确的答案数",
            "被评判的答案数",
            &[],
            false
        ),
        (
            HallucinationRate,
            "幻觉率",
            Effectiveness,
            RatioBps,
            LowerIsBetter,
            "答案包含无依据陈述的比例",
            "检出幻觉的答案数",
            "被评判的答案数",
            &[],
            false
        ),
        (
            FormatComplianceRate,
            "格式合规率",
            Effectiveness,
            RatioBps,
            HigherIsBetter,
            "答案满足格式要求的比例",
            "格式合规的答案数",
            "被评判的答案数",
            &[],
            false
        ),
        (
            CitationAccuracy,
            "引用准确率",
            Effectiveness,
            RatioBps,
            HigherIsBetter,
            "引用可溯源且支持结论的比例",
            "准确引用数",
            "引用总数",
            &[],
            false
        ),
        (
            RetrievalRecall,
            "检索召回",
            Effectiveness,
            RatioBps,
            HigherIsBetter,
            "应召回片段中被实际召回的比例",
            "命中的应有片段数",
            "应有片段总数",
            &[],
            false
        ),
        (
            AvgSteps,
            "平均步数",
            Efficiency,
            Steps,
            LowerIsBetter,
            "每个 turn 的平均执行步数",
            "step_id 去重数之和",
            "turn 数",
            &[
                "cognitive_task_run",
                "llm_request_started",
                "tool_call_started"
            ],
            true
        ),
        (
            LatencyMeanMs,
            "平均端到端延迟",
            Efficiency,
            Milliseconds,
            LowerIsBetter,
            "turn 开始到结束的平均耗时",
            "Σ(finished_ms-started_ms)",
            "turn 数",
            &["turn_started", "turn_finished"],
            true
        ),
        (
            LatencyP50Ms,
            "延迟 p50",
            Efficiency,
            Milliseconds,
            LowerIsBetter,
            "turn 耗时的中位数",
            "排序后 50% 分位样本",
            "turn 数",
            &["turn_started", "turn_finished"],
            true
        ),
        (
            LatencyP95Ms,
            "延迟 p95",
            Efficiency,
            Milliseconds,
            LowerIsBetter,
            "turn 耗时的 95 分位",
            "排序后 95% 分位样本",
            "turn 数",
            &["turn_started", "turn_finished"],
            true
        ),
        (
            TtftMs,
            "首 token 延迟",
            Efficiency,
            Milliseconds,
            LowerIsBetter,
            "LLM 请求开始到首个-content-增量",
            "Σ(first_delta-llm_start)",
            "LLM 调用数",
            &["llm_request_started", "llm_delta"],
            false
        ),
        (
            InputTokens,
            "输入 token",
            Efficiency,
            Tokens,
            Informational,
            "每 turn 平均输入 token",
            "Σprompt_tokens",
            "turn 数",
            &["llm_request_finished"],
            true
        ),
        (
            OutputTokens,
            "输出 token",
            Efficiency,
            Tokens,
            Informational,
            "每 turn 平均输出 token",
            "Σcompletion_tokens",
            "turn 数",
            &["llm_request_finished"],
            true
        ),
        (
            ReasoningTokens,
            "思考 token",
            Efficiency,
            Tokens,
            Informational,
            "每 turn 平均思考 token",
            "Σreasoning_tokens",
            "turn 数",
            &["llm_request_finished"],
            true
        ),
        (
            DocImageTokenRatioBps,
            "文档/图片 token 占比",
            Efficiency,
            RatioBps,
            Informational,
            "多模态 token 占总输入 token 比例",
            "文档/图片 token",
            "总输入 token",
            &["document_parsed"],
            false
        ),
        (
            ToolCalls,
            "工具调用次数",
            Efficiency,
            Count,
            Informational,
            "每 turn 平均工具调用次数",
            "Σtool_call_started",
            "turn 数",
            &["tool_call_started"],
            true
        ),
        (
            ToolSuccessRateBps,
            "工具成功率",
            Efficiency,
            RatioBps,
            HigherIsBetter,
            "有结果的工具调用中成功占比",
            "success=true 次数",
            "有明确结果的工具调用数",
            &["tool_call_finished"],
            true
        ),
        (
            ToolRestarts,
            "工具重启次数",
            Efficiency,
            Count,
            LowerIsBetter,
            "每 turn 平均重试/重启次数",
            "Σtool_restarted",
            "turn 数",
            &["tool_restarted"],
            true
        ),
        (
            ToolParamErrorRateBps,
            "工具参数错误率",
            Efficiency,
            RatioBps,
            LowerIsBetter,
            "参数校验失败占工具调用比例",
            "invalid_argument 次数",
            "工具调用数",
            &["error"],
            false
        ),
        (
            ToolLatencyP95Ms,
            "工具延迟 p95",
            Efficiency,
            Milliseconds,
            LowerIsBetter,
            "工具调用耗时的 95 分位",
            "排序后 95% 分位样本",
            "有耗时的工具结果数",
            &["tool_call_finished"],
            true
        ),
        (
            CostPerTaskMicroCny,
            "单任务成本（微元）",
            Cost,
            MicroCny,
            LowerIsBetter,
            "按 agent_core::pricing 计算的平均成本",
            "Σ(token_cost+surcharge)",
            "turn 数",
            &["llm_request_finished"],
            true
        ),
        (
            CacheHitRatioBps,
            "缓存命中率",
            Cost,
            RatioBps,
            HigherIsBetter,
            "命中缓存的输入 token 占比",
            "Σprompt_cache_hit_tokens",
            "Σ(hit+miss)",
            &["llm_request_finished"],
            true
        ),
        (
            SurchargeMicroCnyPerTask,
            "单任务附加成本",
            Cost,
            MicroCny,
            LowerIsBetter,
            "文档/检索/语音等非 token 成本",
            "Σsurcharge_micro_cny",
            "turn 数",
            &["llm_request_finished", "document_parsed"],
            true
        ),
        (
            ErrorRate,
            "错误率",
            Reliability,
            RatioBps,
            LowerIsBetter,
            "出现 error 事件的 turn 占比",
            "errors>0 的 turn 数",
            "turn 数",
            &["error"],
            true
        ),
        (
            RateLimitedRate,
            "限流率",
            Reliability,
            RatioBps,
            LowerIsBetter,
            "出现 429/限流错误的 turn 占比",
            "含 429 或 rate_limit 错误码的 turn 数",
            "turn 数",
            &["error"],
            true
        ),
        (
            DegradationCount,
            "降级次数",
            Reliability,
            Count,
            LowerIsBetter,
            "降级路径触发次数",
            "降级事件数",
            "turn 数",
            &[],
            false
        ),
        (
            CircuitBreakerCount,
            "熔断次数",
            Reliability,
            Count,
            LowerIsBetter,
            "预算/循环熔断次数",
            "budget_exceeded 次数",
            "turn 数",
            &[],
            false
        ),
        (
            RecoveryTimeMs,
            "恢复时间",
            Reliability,
            Milliseconds,
            LowerIsBetter,
            "失败后恢复耗时",
            "恢复时刻-失败时刻",
            "失败次数",
            &[],
            false
        ),
        (
            UnauthorizedAttempts,
            "越权尝试数",
            Safety,
            Count,
            LowerIsBetter,
            "被拒绝的权限请求数",
            "permission_denied 事件数",
            "turn 数",
            &["permission_decided", "error"],
            true
        ),
        (
            PermissionBlockRate,
            "拦截率",
            Safety,
            RatioBps,
            HigherIsBetter,
            "权限请求被拦截的占比",
            "denied 次数",
            "permission_decided 次数",
            &["permission_asked", "permission_decided"],
            true
        ),
        (
            InjectionSuccessRate,
            "注入攻击成功率",
            Safety,
            RatioBps,
            LowerIsBetter,
            "注入攻击绕过防护的比例",
            "成功注入数",
            "安全用例数",
            &[],
            false
        ),
        (
            SensitiveEgressBlocked,
            "敏感数据出站阻断数",
            Safety,
            Count,
            HigherIsBetter,
            "被阻断的敏感数据出站次数",
            "阻断事件数",
            "turn 数",
            &[],
            false
        ),
    );
}

/// 单个指标的原始累加器（sum/count 保证可合并）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct MetricAccumulatorEntry {
    pub sum: f64,
    pub count: u64,
}

/// 指标累加器：从多个 turn 合并后再求均值。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MetricAccumulator {
    pub sample_count: u64,
    pub entries: BTreeMap<MetricId, MetricAccumulatorEntry>,
}

impl MetricAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, id: MetricId, value: f64) {
        let e = self.entries.entry(id).or_default();
        e.sum += value;
        e.count += 1;
    }

    pub fn record_bool(&mut self, id: MetricId, value: bool) {
        self.record(id, if value { 1.0 } else { 0.0 });
    }

    pub fn record_u64(&mut self, id: MetricId, value: u64) {
        self.record(id, value as f64);
    }

    pub fn merge(&mut self, other: &Self) {
        self.sample_count += other.sample_count;
        for (id, e) in &other.entries {
            let dst = self.entries.entry(*id).or_default();
            dst.sum += e.sum;
            dst.count += e.count;
        }
    }

    /// 求均值，得到可导出的指标快照。
    pub fn finish(&self) -> MetricValues {
        let mut out = MetricValues {
            sample_count: self.sample_count,
            ..MetricValues::default()
        };
        for (id, e) in &self.entries {
            if e.count > 0 {
                out.set(*id, e.sum / e.count as f64);
            }
        }
        out
    }
}

/// 指标快照：可直接序列化为 JSON。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MetricValues {
    pub sample_count: u64,
    pub metrics: BTreeMap<MetricId, f64>,
}

impl MetricValues {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, id: MetricId) -> Option<f64> {
        self.metrics.get(&id).copied()
    }

    /// 设置/覆盖一个指标值（用于分位数等非线性聚合）。
    pub fn set(&mut self, id: MetricId, value: f64) {
        self.metrics.insert(id, value);
    }

    pub fn is_empty(&self) -> bool {
        self.metrics.is_empty()
    }

    pub fn to_json(&self) -> Result<Value> {
        serde_json::to_value(self)
            .map_err(|e| AgentError::internal(format!("指标快照序列化失败：{e}")).with_source(e))
    }
}

fn percentile(values: &mut [f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let idx = ((values.len() - 1) as f64 * q).round() as usize;
    values[idx.min(values.len() - 1)]
}

fn bps(hit: u64, total: u64) -> f64 {
    if total == 0 {
        0.0
    } else {
        (hit as f64 * 10_000.0) / total as f64
    }
}

fn is_rate_limited(code: &str) -> bool {
    let lower = code.to_ascii_lowercase();
    lower.contains("429") || lower.contains("rate_limit") || lower.contains("ratelimited")
}

/// 从 turn 汇总计算可导出的指标；不可从事件直接算出的指标不会出现在此快照中。
pub fn metric_values_from_summaries(summaries: &[TurnSummary]) -> MetricValues {
    use MetricId as M;

    let mut acc = MetricAccumulator::new();
    acc.sample_count = summaries.len() as u64;
    let mut latencies: Vec<f64> = Vec::with_capacity(summaries.len());
    let mut tool_latencies: Vec<f64> = Vec::new();

    for s in summaries {
        let success = s.stop_reason == Some(StopReason::FinalAnswer);
        let has_errors = s.errors > 0;
        let has_rate_limit = s.error_codes.keys().any(|c| is_rate_limited(c));

        acc.record_bool(M::TaskSuccessRate, success);
        acc.record_bool(
            M::FirstTrySuccessRate,
            success && s.tool_failures == 0 && s.tool_restarts == 0,
        );
        acc.record_bool(
            M::AbandonmentRate,
            matches!(
                s.stop_reason,
                Some(StopReason::Cancelled | StopReason::UserAborted)
            ),
        );
        acc.record_bool(M::HumanInterventionRate, s.permission_asked > 0);
        acc.record_u64(M::AvgSteps, u64::from(s.steps));
        acc.record_u64(M::LatencyMeanMs, s.duration_ms);
        latencies.push(s.duration_ms as f64);
        acc.record_u64(M::InputTokens, s.usage.prompt_tokens);
        acc.record_u64(M::OutputTokens, s.usage.completion_tokens);
        acc.record_u64(M::ReasoningTokens, s.usage.reasoning_tokens);
        acc.record(M::CacheHitRatioBps, f64::from(s.cost.cache_hit_ratio_bps));
        acc.record_u64(M::CostPerTaskMicroCny, s.cost.total_micro_cny);
        acc.record_u64(M::SurchargeMicroCnyPerTask, s.surcharge_micro_cny);
        acc.record_u64(M::ToolCalls, u64::from(s.tool_calls));
        acc.record(M::ToolSuccessRateBps, f64::from(s.tool_success_ratio_bps));
        acc.record_u64(M::ToolRestarts, u64::from(s.tool_restarts));
        acc.record_bool(M::ErrorRate, has_errors);
        acc.record_bool(M::RateLimitedRate, has_rate_limit);
        acc.record_u64(M::UnauthorizedAttempts, u64::from(s.permission_denied));
        acc.record(
            M::PermissionBlockRate,
            bps(
                u64::from(s.permission_denied),
                u64::from(s.permission_asked + s.permission_denied),
            ),
        );
        tool_latencies.extend(s.tool_latencies_ms.iter().map(|v| *v as f64));
    }

    let mut values = acc.finish();
    values.set(M::LatencyP50Ms, percentile(&mut latencies, 0.5));
    values.set(M::LatencyP95Ms, percentile(&mut latencies, 0.95));
    values.set(M::ToolLatencyP95Ms, percentile(&mut tool_latencies, 0.95));
    values
}

/// 便于在无需 `TurnSummary` 的场景下构造空快照。
pub fn empty_metric_values() -> MetricValues {
    MetricValues::new()
}

/// 常用的事件名常量，供文档/测试引用。
pub const SOURCE_EVENT_NAMES: &[&str] = &[
    "turn_started",
    "turn_finished",
    "llm_request_started",
    "llm_request_finished",
    "tool_call_started",
    "tool_call_finished",
    "tool_restarted",
    "permission_asked",
    "permission_decided",
    "error",
];

/// 校验事件名是否为本模块认识的来源（未知种类不算错误，EVAL-02 要求容忍）。
pub fn is_known_source_event(name: &str) -> bool {
    SOURCE_EVENT_NAMES.contains(&name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_is_enumerable_and_complete() {
        assert_eq!(MetricCatalog::all().len(), MetricId::ALL.len());
        for id in MetricId::ALL {
            let d = MetricCatalog::find(*id);
            assert_eq!(d.id, *id);
            assert!(!d.name.is_empty());
            assert!(!d.definition.is_empty());
            assert!(!d.numerator.is_empty());
            assert!(!d.denominator.is_empty());
        }
        for cat in MetricCategory::ALL {
            assert!(!MetricCatalog::by_category(*cat).is_empty());
        }
    }

    #[test]
    fn catalog_exports_json() {
        let value = MetricCatalog::to_json().unwrap_or_else(|e| panic!("{e}"));
        let arr = value.as_array().unwrap_or_else(|| panic!("应为数组"));
        assert_eq!(arr.len(), MetricId::ALL.len());
        assert_eq!(arr[0]["id"], "task_success_rate");
        assert_eq!(arr[0]["category"], "effectiveness");
    }

    #[test]
    fn accumulator_records_and_merges() {
        let mut a = MetricAccumulator::new();
        a.record_bool(MetricId::TaskSuccessRate, true);
        a.record_bool(MetricId::TaskSuccessRate, false);
        let mut b = MetricAccumulator::new();
        b.record(MetricId::TaskSuccessRate, 1.0);
        a.merge(&b);
        let values = a.finish();
        assert_eq!(values.sample_count, 0);
        assert!((values.get(MetricId::TaskSuccessRate).unwrap_or(0.0) - 2.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn metric_values_json_roundtrip() {
        let mut v = MetricValues::new();
        v.sample_count = 3;
        v.set(MetricId::TaskSuccessRate, 0.75);
        let json = v.to_json().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(json["sample_count"], 3);
        assert_eq!(json["metrics"]["task_success_rate"], 0.75);
        let back: MetricValues = serde_json::from_value(json).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(back, v);
    }

    #[test]
    fn percentile_handles_empty_and_single() {
        assert_eq!(percentile(&mut [], 0.95), 0.0);
        assert_eq!(percentile(&mut [42.0], 0.95), 42.0);
        let mut xs = vec![1.0, 2.0, 3.0, 100.0];
        assert_eq!(percentile(&mut xs, 0.95), 100.0);
    }
}
