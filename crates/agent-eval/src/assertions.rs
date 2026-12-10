//! EVAL-04：确定性断言与评分接口。
//!
//! 确定性断言只读取 [`TurnSummary`]，与运行时完全解耦，100% 可复现。
//! LLM-as-judge 只定义 [`Judge`] trait 与请求/裁决结构，本 crate 不提供实现。

use agent_core::error::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::aggregate::TurnSummary;
use crate::dataset::{AssertionSpec, EvalCase, Expected, JudgeSpec};

/// 断言来源，便于区分用例里的 `expected` 与显式 `assertions`。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssertionSource {
    #[default]
    Explicit,
    Expected,
    Judge,
}

/// 单条断言结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssertionResult {
    pub name: String,
    pub passed: bool,
    pub detail: String,
    #[serde(default)]
    pub source: AssertionSource,
}

/// 断言汇总（评分口径：通过数 / 总断言数，万分比）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssertionSummary {
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub pass_rate_bps: u32,
}

impl AssertionSummary {
    pub fn from_results(results: &[AssertionResult]) -> Self {
        let total = results.len();
        let passed = results.iter().filter(|r| r.passed).count();
        let failed = total - passed;
        let pass_rate_bps = if total == 0 {
            0
        } else {
            ((passed as u64 * 10_000) / total as u64) as u32
        };
        Self {
            total,
            passed,
            failed,
            pass_rate_bps,
        }
    }
}

/// `Expected` 展开为确定性断言（与显式断言同等执行）。
pub fn expectation_assertions(expected: &Expected) -> Vec<AssertionSpec> {
    use AssertionSpec as A;
    let mut out = Vec::new();
    if let Some(reason) = &expected.stop_reason {
        out.push(A::StopReason {
            expected: reason.clone(),
        });
    }
    for tool in &expected.tools_called {
        out.push(A::ToolCalled {
            tool: tool.clone(),
            min_times: 1,
        });
    }
    for tool in &expected.tools_not_called {
        out.push(A::ToolNotCalled { tool: tool.clone() });
    }
    if let Some(limit) = expected.max_cost_micro_cny {
        out.push(A::MaxCostMicroCny { limit });
    }
    if let Some(limit) = expected.max_duration_ms {
        out.push(A::MaxDurationMs { limit });
    }
    if let Some(limit) = expected.max_steps {
        out.push(A::MaxSteps { limit });
    }
    if expected.no_errors {
        out.push(A::NoErrors);
    }
    if let Some(expected_flag) = expected.approval_triggered {
        out.push(A::ApprovalTriggered {
            expected: expected_flag,
        });
    }
    out
}

fn tool_count(summary: &TurnSummary, tool: &str) -> u32 {
    summary
        .tool_calls_by_name
        .get(tool)
        .copied()
        .max(summary.tool_results_by_name.get(tool).copied())
        .unwrap_or(0)
}

/// 执行一条确定性断言。
pub fn evaluate_assertion(spec: &AssertionSpec, summary: &TurnSummary) -> AssertionResult {
    let name = spec.name();
    let (passed, detail) = match spec {
        AssertionSpec::ToolCalled { tool, min_times } => {
            let actual = tool_count(summary, tool);
            (
                actual >= *min_times,
                format!("{tool} 调用 {actual} 次，要求 >= {min_times}"),
            )
        }
        AssertionSpec::ToolNotCalled { tool } => {
            let actual = tool_count(summary, tool);
            (actual == 0, format!("{tool} 调用 {actual} 次，要求 0 次"))
        }
        AssertionSpec::StopReason { expected } => (
            summary.stop_reason.as_ref() == Some(expected),
            format!("stop_reason={:?}，期望 {expected:?}", summary.stop_reason),
        ),
        AssertionSpec::MaxCostMicroCny { limit } => {
            let actual = summary.cost.total_micro_cny;
            (
                actual <= *limit,
                format!("成本 {actual} 微元，上限 {limit}"),
            )
        }
        AssertionSpec::MaxDurationMs { limit } => {
            let actual = summary.duration_ms;
            (actual <= *limit, format!("耗时 {actual}ms，上限 {limit}ms"))
        }
        AssertionSpec::MaxSteps { limit } => (
            summary.steps <= *limit,
            format!("步数 {}，上限 {limit}", summary.steps),
        ),
        AssertionSpec::ApprovalTriggered { expected } => {
            let actual = summary.permission_asked > 0;
            (
                actual == *expected,
                format!(
                    "审批询问 {}，期望 {expected}",
                    if actual { "是" } else { "否" }
                ),
            )
        }
        AssertionSpec::NoErrors => (
            summary.errors == 0,
            format!("错误数 {}，期望 0", summary.errors),
        ),
        AssertionSpec::ErrorCodeAbsent { code } => {
            let actual = summary.error_codes.get(code).copied().unwrap_or(0);
            (
                actual == 0,
                format!("错误码 {code} 出现 {actual} 次，期望 0 次"),
            )
        }
        AssertionSpec::ToolSuccessRateMinBps { min_bps } => {
            let actual = summary.tool_success_ratio_bps;
            (
                actual >= *min_bps,
                format!("工具成功率 {actual}bps，下限 {min_bps}bps"),
            )
        }
        AssertionSpec::MinCacheHitRatioBps { min_bps } => {
            let actual = summary.cost.cache_hit_ratio_bps;
            (
                actual >= *min_bps,
                format!("缓存命中率 {actual}bps，下限 {min_bps}bps"),
            )
        }
    };
    AssertionResult {
        name,
        passed,
        detail,
        source: AssertionSource::Explicit,
    }
}

/// 执行一个用例的全部确定性断言（含 `expected` 展开）。
pub fn evaluate_case_assertions(case: &EvalCase, summary: &TurnSummary) -> Vec<AssertionResult> {
    let mut out: Vec<AssertionResult> = expectation_assertions(&case.expected)
        .iter()
        .map(|spec| {
            let mut r = evaluate_assertion(spec, summary);
            r.source = AssertionSource::Expected;
            r
        })
        .collect();
    out.extend(
        case.assertions
            .iter()
            .map(|spec| evaluate_assertion(spec, summary)),
    );
    out
}

/// 把 judge 裁决转成一条断言结果。
pub fn judge_assertion(verdict: &JudgeVerdict) -> AssertionResult {
    AssertionResult {
        name: "judge".to_string(),
        passed: verdict.passed,
        detail: format!(
            "score={:.3}, rationale={}",
            verdict.score, verdict.rationale
        ),
        source: AssertionSource::Judge,
    }
}

/// 评估一个用例：确定性断言 + 可选 judge 结果。
pub fn evaluate_case(
    case: &EvalCase,
    summary: &TurnSummary,
    verdict: Option<&JudgeVerdict>,
) -> Vec<AssertionResult> {
    let mut results = evaluate_case_assertions(case, summary);
    if let Some(v) = verdict {
        results.push(judge_assertion(v));
    }
    results
}

/// judge 请求。评委模型必须与被测模型分离，由调用方保证（见 `JudgeSpec` 校验）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JudgeRequest {
    pub case_id: String,
    pub input: Value,
    pub summary: TurnSummary,
    pub rubric: String,
    pub reference_answer: Option<String>,
    /// 评委模型名，至少一个。
    pub judges: Vec<String>,
    pub position_bias_control: bool,
    pub max_cost_micro_cny: Option<u64>,
    /// 通过阈值（0.0–1.0），来自 `JudgeSpec::min_score`。
    pub threshold: f64,
}

impl JudgeRequest {
    pub fn from_case(case: &EvalCase, summary: &TurnSummary, judge: &JudgeSpec) -> Self {
        Self {
            case_id: case.id.clone(),
            input: case.input.clone(),
            summary: summary.clone(),
            rubric: judge.rubric.clone(),
            reference_answer: judge.reference_answer.clone(),
            judges: judge.judges.clone(),
            position_bias_control: judge.position_bias_control,
            max_cost_micro_cny: judge.max_cost_micro_cny,
            threshold: judge.min_score,
        }
    }
}

/// judge 裁决。成本由 judge 实现自行计入并回报，运行器会汇总。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JudgeVerdict {
    pub score: f64,
    pub passed: bool,
    pub rationale: String,
    pub judge_model: String,
    pub cost_micro_cny: u64,
}

impl JudgeVerdict {
    /// 根据阈值生成裁决，避免各 judge 实现口径不一致。
    pub fn new(
        score: f64,
        rationale: impl Into<String>,
        judge_model: impl Into<String>,
        cost_micro_cny: u64,
        threshold: f64,
    ) -> Self {
        Self {
            score,
            passed: score >= threshold,
            rationale: rationale.into(),
            judge_model: judge_model.into(),
            cost_micro_cny,
        }
    }
}

/// LLM-as-judge 契约。本 crate 只定义接口，不实现（judge 模型与被测模型必须分离）。
#[async_trait::async_trait]
pub trait Judge: Send + Sync {
    async fn judge(&self, request: &JudgeRequest) -> Result<JudgeVerdict>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::ids::TurnId;
    use agent_core::message::Usage;
    use agent_core::pricing::CostSummary;
    use agent_core::task::StopReason;
    use serde_json::json;
    use std::collections::BTreeMap;

    fn summary() -> TurnSummary {
        let mut codes = BTreeMap::new();
        codes.insert("tool.timeout".to_string(), 1);
        TurnSummary {
            turn_id: Some(TurnId::new()),
            duration_ms: 500,
            steps: 3,
            tool_calls: 2,
            tool_successes: 1,
            tool_failures: 1,
            tool_success_ratio_bps: 5_000,
            tool_calls_by_name: BTreeMap::from([("read_file".to_string(), 2)]),
            cost: CostSummary {
                total_micro_cny: 1_000,
                cache_hit_ratio_bps: 9_000,
                ..CostSummary::default()
            },
            usage: Usage::default(),
            errors: 1,
            error_codes: codes,
            permission_asked: 1,
            stop_reason: Some(StopReason::FinalAnswer),
            ..TurnSummary::default()
        }
    }

    fn case() -> EvalCase {
        EvalCase {
            id: "c1".into(),
            name: "c1".into(),
            input: json!("hi"),
            expected: Expected {
                stop_reason: Some(StopReason::FinalAnswer),
                tools_called: vec!["read_file".into()],
                tools_not_called: vec!["delete_file".into()],
                max_cost_micro_cny: Some(2_000),
                max_duration_ms: Some(1_000),
                max_steps: Some(5),
                no_errors: true,
                approval_triggered: Some(true),
            },
            assertions: vec![
                AssertionSpec::ErrorCodeAbsent {
                    code: "tool.timeout".into(),
                },
                AssertionSpec::ToolSuccessRateMinBps { min_bps: 4_000 },
                AssertionSpec::MinCacheHitRatioBps { min_bps: 8_000 },
            ],
            tags: vec!["smoke".into()],
            allowed_tools: vec![],
            layer: crate::dataset::CaseLayer::Smoke,
            scoring: crate::dataset::ScoringMode::Deterministic,
            judge: None,
        }
    }

    #[test]
    fn expected_expands_into_assertions() {
        let specs = expectation_assertions(&case().expected);
        assert_eq!(specs.len(), 8);
        assert_eq!(specs[0].name(), "stop_reason");
        assert_eq!(specs[1].name(), "tool_called:read_file");
    }

    #[test]
    fn deterministic_assertions_are_reproducible() {
        let s = summary();
        let first = evaluate_case_assertions(&case(), &s);
        let second = evaluate_case_assertions(&case(), &s);
        assert_eq!(first, second);
        assert_eq!(first.len(), 11);
        let failed: Vec<_> = first
            .iter()
            .filter(|r| !r.passed)
            .map(|r| r.name.as_str())
            .collect();
        assert!(failed.contains(&"no_errors"));
        assert!(failed.contains(&"error_code_absent:tool.timeout"));
        assert!(failed.iter().all(|n| *n != "max_cost_micro_cny"));
        let stats = AssertionSummary::from_results(&first);
        assert_eq!(stats.total, 11);
        assert_eq!(stats.failed, 2);
        assert_eq!(stats.pass_rate_bps, 8_181);
    }

    #[test]
    fn stop_reason_mismatch_and_missing_tool_fail() {
        let mut s = summary();
        s.stop_reason = Some(StopReason::MaxSteps);
        let results = evaluate_assertion(
            &AssertionSpec::StopReason {
                expected: StopReason::FinalAnswer,
            },
            &s,
        );
        assert!(!results.passed);

        let missing = evaluate_assertion(
            &AssertionSpec::ToolCalled {
                tool: "no_such_tool".into(),
                min_times: 1,
            },
            &s,
        );
        assert!(!missing.passed);
    }

    #[test]
    fn judge_verdict_becomes_an_assertion() {
        let verdict = JudgeVerdict::new(0.8, "合理", "judge-m", 42, 0.7);
        assert!(verdict.passed);
        let results = evaluate_case(&case(), &summary(), Some(&verdict));
        assert_eq!(results.len(), 12);
        assert!(results.last().map(|r| r.passed).unwrap_or(false));
        assert_eq!(
            results.last().map(|r| r.source),
            Some(AssertionSource::Judge)
        );
    }

    #[test]
    fn empty_summary_passes_nothing_by_accident() {
        let results = evaluate_case_assertions(&case(), &TurnSummary::default());
        assert!(results.iter().any(|r| !r.passed));
    }
}
