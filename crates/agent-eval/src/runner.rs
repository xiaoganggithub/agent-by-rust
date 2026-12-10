//! EVAL-05：离线评测运行器与基线/候选对比报告。
//!
//! 运行器不启动 Agent，只消费已经录制/重放出来的事件流：`RunInput` 把用例 id、turn id
//! 与事件序列绑定。这样同一 fixture 的结果可复现，且 eval 不改动运行时行为。

use std::collections::BTreeMap;
use std::fmt::Write as _;

use agent_core::error::{AgentError, Result};
use agent_core::event::AgentEvent;
use agent_core::ids::TurnId;
use serde::{Deserialize, Serialize};

use crate::aggregate::{AggregatorConfig, TurnSummary, summarize_events};
use crate::assertions::{AssertionResult, Judge, JudgeRequest, JudgeVerdict, evaluate_case};
use crate::dataset::{Dataset, EvalCase, ScoringMode};
use crate::metrics::{
    MetricCategory, MetricDirection, MetricId, MetricValues, metric_values_from_summaries,
};

/// 一条用例的事件输入。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunInput {
    pub case_id: String,
    pub turn_id: TurnId,
    #[serde(default)]
    pub events: Vec<AgentEvent>,
}

/// 用例运行状态。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaseStatus {
    Passed,
    Failed,
    #[default]
    Skipped,
}

/// 单条用例的评测结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseRun {
    pub case_id: String,
    pub status: CaseStatus,
    pub summary: TurnSummary,
    pub assertions: Vec<AssertionResult>,
    pub metrics: MetricValues,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge: Option<JudgeVerdict>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skip_reason: Option<String>,
}

/// 运行汇总。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunTotals {
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub skipped: usize,
    pub pass_rate_bps: u32,
}

impl RunTotals {
    fn from_cases(cases: &[CaseRun]) -> Self {
        let total = cases.len();
        let passed = cases
            .iter()
            .filter(|c| c.status == CaseStatus::Passed)
            .count();
        let failed = cases
            .iter()
            .filter(|c| c.status == CaseStatus::Failed)
            .count();
        let skipped = cases
            .iter()
            .filter(|c| c.status == CaseStatus::Skipped)
            .count();
        let pass_rate_bps = if total == 0 {
            0
        } else {
            ((passed as u64 * 10_000) / total as u64) as u32
        };
        Self {
            total,
            passed,
            failed,
            skipped,
            pass_rate_bps,
        }
    }
}

/// 一次离线评测的完整结果（可直接导出 JSON）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalRun {
    pub name: String,
    pub dataset_version: String,
    pub dataset_fingerprint: String,
    pub cases: Vec<CaseRun>,
    pub metrics: MetricValues,
    pub totals: RunTotals,
}

impl EvalRun {
    pub fn to_json(&self) -> Result<serde_json::Value> {
        serde_json::to_value(self)
            .map_err(|e| AgentError::internal(format!("评测结果序列化失败：{e}")).with_source(e))
    }

    pub fn to_json_string(&self) -> Result<String> {
        serde_json::to_string(self)
            .map_err(|e| AgentError::internal(format!("评测结果序列化失败：{e}")).with_source(e))
    }
}

/// 离线运行器。所有输入都是已经录制好的事件流，不触碰运行时。
#[derive(Debug, Clone)]
pub struct OfflineRunner {
    cfg: AggregatorConfig,
}

impl OfflineRunner {
    pub fn new(cfg: AggregatorConfig) -> Self {
        Self { cfg }
    }

    /// 跑评测集。`judge=None` 时，标记为需要 judge 的用例会被跳过而不是误判为失败。
    pub async fn run(
        &self,
        dataset: &Dataset,
        inputs: &[RunInput],
        judge: Option<&dyn Judge>,
    ) -> Result<EvalRun> {
        dataset.validate()?;
        let mut by_case: std::collections::BTreeMap<&str, &RunInput> =
            std::collections::BTreeMap::new();
        for (i, input) in inputs.iter().enumerate() {
            if by_case.insert(input.case_id.as_str(), input).is_some() {
                return Err(AgentError::invalid_argument(
                    format!("inputs[{i}].case_id"),
                    format!("重复的输入用例 id：{}", input.case_id),
                ));
            }
        }

        let mut cases = Vec::with_capacity(dataset.cases.len());
        let mut success_summaries = Vec::new();
        for case in &dataset.cases {
            let Some(input) = by_case.get(case.id.as_str()) else {
                cases.push(skipped_case(case, "缺少对应的事件输入"));
                continue;
            };
            let summaries = summarize_events(&input.events, &self.cfg);
            let summary = summaries
                .iter()
                .find(|s| s.turn_id == Some(input.turn_id))
                .cloned()
                .unwrap_or_else(|| TurnSummary {
                    turn_id: Some(input.turn_id),
                    ..TurnSummary::default()
                });

            let needs_judge = matches!(case.scoring, ScoringMode::Judge | ScoringMode::Hybrid);
            if needs_judge && judge.is_none() {
                cases.push(skipped_case(case, "用例需要 judge，但未提供 Judge 实现"));
                continue;
            }
            let verdict = if needs_judge && let Some(j) = judge {
                let spec = case.judge.as_ref().ok_or_else(|| {
                    AgentError::invalid_argument(
                        format!("cases.{}.judge", case.id),
                        "需要 judge 的用例缺少 judge 配置",
                    )
                })?;
                let request = JudgeRequest::from_case(case, &summary, spec);
                Some(j.judge(&request).await?)
            } else {
                None
            };

            let assertions = evaluate_case(case, &summary, verdict.as_ref());
            let passed = assertions.iter().all(|r| r.passed);
            let metrics = metric_values_from_summaries(std::slice::from_ref(&summary));
            if passed {
                success_summaries.push(summary.clone());
            }
            cases.push(CaseRun {
                case_id: case.id.clone(),
                status: if passed {
                    CaseStatus::Passed
                } else {
                    CaseStatus::Failed
                },
                summary,
                assertions,
                metrics,
                judge: verdict,
                skip_reason: None,
            });
        }

        Ok(EvalRun {
            name: dataset.name.clone(),
            dataset_version: dataset.version.clone(),
            dataset_fingerprint: dataset.fingerprint()?,
            totals: RunTotals::from_cases(&cases),
            metrics: metric_values_from_summaries(&success_summaries),
            cases,
        })
    }
}

fn skipped_case(case: &EvalCase, reason: &str) -> CaseRun {
    CaseRun {
        case_id: case.id.clone(),
        status: CaseStatus::Skipped,
        summary: TurnSummary::default(),
        assertions: Vec::new(),
        metrics: MetricValues::new(),
        judge: None,
        skip_reason: Some(reason.to_string()),
    }
}

/// 指标差异。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricDiff {
    pub metric: MetricId,
    pub category: MetricCategory,
    pub direction: MetricDirection,
    pub baseline: f64,
    pub candidate: f64,
    pub delta: f64,
    /// 按指标方向判断候选是否变好（信息型指标恒为 false）。
    pub improved: bool,
    /// 相对基线恶化（用于回归门禁）。
    pub regressed: bool,
}

/// 用例状态差异。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaseDiff {
    pub case_id: String,
    pub baseline: Option<CaseStatus>,
    pub candidate: Option<CaseStatus>,
    pub changed: bool,
    pub baseline_cost_micro_cny: u64,
    pub candidate_cost_micro_cny: u64,
    pub baseline_duration_ms: u64,
    pub candidate_duration_ms: u64,
}

/// 基线 vs 候选对比报告（JSON + Markdown 双输出）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComparisonReport {
    pub baseline_name: String,
    pub candidate_name: String,
    pub baseline_totals: RunTotals,
    pub candidate_totals: RunTotals,
    pub metric_diffs: Vec<MetricDiff>,
    pub case_diffs: Vec<CaseDiff>,
}

impl ComparisonReport {
    pub fn regressions(&self) -> Vec<&MetricDiff> {
        self.metric_diffs.iter().filter(|d| d.regressed).collect()
    }

    pub fn to_json(&self) -> Result<serde_json::Value> {
        serde_json::to_value(self)
            .map_err(|e| AgentError::internal(format!("对比报告序列化失败：{e}")).with_source(e))
    }

    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# 评测对比报告");
        let _ = writeln!(out);
        let _ = writeln!(out, "- 基线：{}", self.baseline_name);
        let _ = writeln!(out, "- 候选：{}", self.candidate_name);
        let _ = writeln!(out);
        let _ = writeln!(out, "## 汇总");
        let _ = writeln!(out);
        let _ = writeln!(out, "| 项 | 基线 | 候选 | Δ |");
        let _ = writeln!(out, "| --- | ---: | ---: | ---: |");
        let b = &self.baseline_totals;
        let c = &self.candidate_totals;
        let _ = writeln!(
            out,
            "| 用例总数 | {} | {} | {} |",
            b.total,
            c.total,
            c.total as i64 - b.total as i64
        );
        let _ = writeln!(
            out,
            "| 通过 | {} | {} | {} |",
            b.passed,
            c.passed,
            c.passed as i64 - b.passed as i64
        );
        let _ = writeln!(
            out,
            "| 失败 | {} | {} | {} |",
            b.failed,
            c.failed,
            c.failed as i64 - b.failed as i64
        );
        let _ = writeln!(
            out,
            "| 跳过 | {} | {} | {} |",
            b.skipped,
            c.skipped,
            c.skipped as i64 - b.skipped as i64
        );
        let _ = writeln!(
            out,
            "| 通过率(bps) | {} | {} | {} |",
            b.pass_rate_bps,
            c.pass_rate_bps,
            c.pass_rate_bps as i64 - b.pass_rate_bps as i64
        );
        let _ = writeln!(out);
        let _ = writeln!(out, "## 指标差异");
        let _ = writeln!(out);
        let _ = writeln!(out, "| 指标 | 类别 | 基线 | 候选 | Δ | 结论 |");
        let _ = writeln!(out, "| --- | --- | ---: | ---: | ---: | --- |");
        for d in &self.metric_diffs {
            let verdict = if d.regressed {
                "回归"
            } else if d.improved {
                "改善"
            } else {
                "持平/信息"
            };
            let _ = writeln!(
                out,
                "| {} | {} | {:.4} | {:.4} | {:+.4} | {} |",
                d.metric.definition().name,
                d.category.label(),
                d.baseline,
                d.candidate,
                d.delta,
                verdict
            );
        }
        let _ = writeln!(out);
        let _ = writeln!(out, "## 用例差异");
        let _ = writeln!(out);
        let _ = writeln!(out, "| 用例 | 基线 | 候选 | 变化 | 成本(微元) | 延迟(ms) |");
        let _ = writeln!(out, "| --- | --- | --- | --- | --- | --- |");
        for d in &self.case_diffs {
            let fmt_status = |s: Option<CaseStatus>| match s {
                Some(CaseStatus::Passed) => "通过".to_string(),
                Some(CaseStatus::Failed) => "失败".to_string(),
                Some(CaseStatus::Skipped) | None => "跳过/缺失".to_string(),
            };
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {} → {} | {} → {} |",
                d.case_id,
                fmt_status(d.baseline),
                fmt_status(d.candidate),
                if d.changed { "是" } else { "否" },
                d.baseline_cost_micro_cny,
                d.candidate_cost_micro_cny,
                d.baseline_duration_ms,
                d.candidate_duration_ms
            );
        }
        let _ = writeln!(out);
        let regressions = self.regressions();
        if regressions.is_empty() {
            let _ = writeln!(out, "## 回归项\n\n- 无");
        } else {
            let _ = writeln!(out, "## 回归项\n");
            for d in regressions {
                let _ = writeln!(
                    out,
                    "- {}：{:.4} → {:.4}",
                    d.metric.definition().name,
                    d.baseline,
                    d.candidate
                );
            }
        }
        out
    }
}

/// 对比两次评测的结果。
pub fn compare(baseline: &EvalRun, candidate: &EvalRun) -> ComparisonReport {
    let mut ids: Vec<MetricId> = baseline
        .metrics
        .metrics
        .keys()
        .chain(candidate.metrics.metrics.keys())
        .copied()
        .collect();
    ids.sort_unstable();
    ids.dedup();

    let mut metric_diffs = Vec::with_capacity(ids.len());
    for id in ids {
        let baseline_value = baseline.metrics.get(id).unwrap_or(0.0);
        let candidate_value = candidate.metrics.get(id).unwrap_or(0.0);
        let delta = candidate_value - baseline_value;
        let definition = id.definition();
        let (improved, regressed) = match definition.direction {
            MetricDirection::HigherIsBetter => (delta > 0.0, delta < 0.0),
            MetricDirection::LowerIsBetter => (delta < 0.0, delta > 0.0),
            MetricDirection::Informational => (false, false),
        };
        metric_diffs.push(MetricDiff {
            metric: id,
            category: definition.category,
            direction: definition.direction,
            baseline: baseline_value,
            candidate: candidate_value,
            delta,
            improved,
            regressed,
        });
    }

    let base_cases: BTreeMap<&str, &CaseRun> = baseline
        .cases
        .iter()
        .map(|c| (c.case_id.as_str(), c))
        .collect();
    let cand_cases: BTreeMap<&str, &CaseRun> = candidate
        .cases
        .iter()
        .map(|c| (c.case_id.as_str(), c))
        .collect();
    let mut case_ids: Vec<&str> = base_cases
        .keys()
        .chain(cand_cases.keys())
        .copied()
        .collect();
    case_ids.sort_unstable();
    case_ids.dedup();
    let case_diffs = case_ids
        .into_iter()
        .map(|id| {
            let b = base_cases.get(id).copied();
            let c = cand_cases.get(id).copied();
            CaseDiff {
                case_id: id.to_string(),
                baseline: b.map(|x| x.status),
                candidate: c.map(|x| x.status),
                changed: b.map(|x| x.status) != c.map(|x| x.status),
                baseline_cost_micro_cny: b.map(|x| x.summary.cost.total_micro_cny).unwrap_or(0),
                candidate_cost_micro_cny: c.map(|x| x.summary.cost.total_micro_cny).unwrap_or(0),
                baseline_duration_ms: b.map(|x| x.summary.duration_ms).unwrap_or(0),
                candidate_duration_ms: c.map(|x| x.summary.duration_ms).unwrap_or(0),
            }
        })
        .collect();

    ComparisonReport {
        baseline_name: baseline.name.clone(),
        candidate_name: candidate.name.clone(),
        baseline_totals: baseline.totals,
        candidate_totals: candidate.totals,
        metric_diffs,
        case_diffs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{CaseLayer, Dataset, Expected, JudgeSpec, ScoringMode};
    use agent_core::event::{EventKind, EventSubscriber};
    use agent_core::message::Usage;
    use agent_core::pricing::{CostSummary, ModelPricing, PriceTable, PriceTier, TokenPrice};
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
            off_peak: TokenPrice::default(),
            effective_from: "2026-01-01".into(),
        });
        AggregatorConfig::new(table, PriceTier::Peak, "2026-12-10").default_model("m")
    }

    fn dataset() -> Dataset {
        let mut ds = Dataset::new("regression");
        ds.cases.push(EvalCase {
            id: "ok".into(),
            name: "ok".into(),
            input: json!("hi"),
            expected: Expected {
                stop_reason: Some(agent_core::StopReason::FinalAnswer),
                ..Expected::default()
            },
            assertions: vec![],
            tags: vec!["smoke".into()],
            allowed_tools: vec![],
            layer: CaseLayer::Smoke,
            scoring: ScoringMode::Deterministic,
            judge: None,
        });
        ds.cases.push(EvalCase {
            id: "bad".into(),
            name: "bad".into(),
            input: json!("bad"),
            expected: Expected {
                stop_reason: Some(agent_core::StopReason::MaxSteps),
                ..Expected::default()
            },
            assertions: vec![],
            tags: vec!["smoke".into()],
            allowed_tools: vec![],
            layer: CaseLayer::Smoke,
            scoring: ScoringMode::Deterministic,
            judge: None,
        });
        ds
    }

    fn events(turn: TurnId, reason: &str, cost: u64, latency_ms: i64) -> Vec<AgentEvent> {
        vec![
            AgentEvent::builder(EventKind::TurnStarted)
                .turn(turn)
                .payload(json!({"cost_hint": cost}))
                .build(1_000),
            AgentEvent::builder(EventKind::LlmRequestFinished)
                .turn(turn)
                .payload(json!({"prompt_tokens": 1_000_000, "cost_hint": cost}))
                .build(1_010),
            AgentEvent::builder(EventKind::TurnFinished)
                .turn(turn)
                .payload(json!({"stop_reason": reason}))
                .build(1_000 + latency_ms),
            AgentEvent::builder(EventKind::Other("future".into()))
                .turn(turn)
                .build(1_100),
        ]
    }

    #[tokio::test]
    async fn runner_evaluates_cases_and_exports_json() {
        let a = TurnId::new();
        let b = TurnId::new();
        let inputs = vec![
            RunInput {
                case_id: "ok".into(),
                turn_id: a,
                events: events(a, "final_answer", 0, 500),
            },
            RunInput {
                case_id: "bad".into(),
                turn_id: b,
                events: events(b, "max_steps", 0, 700),
            },
        ];
        let run = OfflineRunner::new(cfg())
            .run(&dataset(), &inputs, None)
            .await
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(run.totals.total, 2);
        assert_eq!(run.totals.passed, 2);
        assert_eq!(run.totals.skipped, 0);
        assert!(run.metrics.get(MetricId::TaskSuccessRate).is_some());
        let json = run.to_json().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(json["totals"]["passed"], 2);
        let _ = run.to_json_string().unwrap_or_else(|e| panic!("{e}"));
    }

    #[tokio::test]
    async fn missing_input_and_missing_judge_are_skipped() {
        let a = TurnId::new();
        let mut ds = dataset();
        ds.cases.push(EvalCase {
            id: "judged".into(),
            name: "judged".into(),
            input: json!("judge me"),
            expected: Expected::default(),
            assertions: vec![crate::dataset::AssertionSpec::NoErrors],
            tags: vec![],
            allowed_tools: vec![],
            layer: CaseLayer::Smoke,
            scoring: ScoringMode::Judge,
            judge: Some(JudgeSpec {
                rubric: "答案是否有用".into(),
                reference_answer: None,
                judges: vec!["judge-m".into()],
                min_score: 0.7,
                max_cost_micro_cny: None,
                position_bias_control: false,
            }),
        });
        let inputs = vec![RunInput {
            case_id: "ok".into(),
            turn_id: a,
            events: events(a, "final_answer", 0, 100),
        }];
        let runner = OfflineRunner::new(cfg());
        let run = runner
            .run(&ds, &inputs, None)
            .await
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(run.totals.skipped, 2);
        assert!(
            run.cases
                .iter()
                .any(|c| c.skip_reason.as_deref() == Some("缺少对应的事件输入"))
        );

        struct FixedJudge;
        #[async_trait::async_trait]
        impl Judge for FixedJudge {
            async fn judge(&self, _request: &JudgeRequest) -> Result<JudgeVerdict> {
                Ok(JudgeVerdict::new(0.9, "ok", "judge-m", 7, 0.7))
            }
        }
        let bad_turn = TurnId::new();
        let judged_turn = TurnId::new();
        let full_inputs = vec![
            inputs[0].clone(),
            RunInput {
                case_id: "bad".into(),
                turn_id: bad_turn,
                events: events(bad_turn, "max_steps", 0, 200),
            },
            RunInput {
                case_id: "judged".into(),
                turn_id: judged_turn,
                events: vec![],
            },
        ];
        let run = runner
            .run(&ds, &full_inputs, Some(&FixedJudge))
            .await
            .unwrap_or_else(|e| panic!("{e}"));
        let judged = run
            .cases
            .iter()
            .find(|c| c.case_id == "judged")
            .unwrap_or_else(|| panic!("missing"));
        assert_eq!(judged.status, CaseStatus::Passed);
        assert_eq!(judged.judge.as_ref().map(|v| v.cost_micro_cny), Some(7));
    }

    #[tokio::test]
    async fn duplicate_input_ids_are_rejected() {
        let a = TurnId::new();
        let inputs = vec![
            RunInput {
                case_id: "ok".into(),
                turn_id: a,
                events: vec![],
            },
            RunInput {
                case_id: "ok".into(),
                turn_id: a,
                events: vec![],
            },
        ];
        let err = OfflineRunner::new(cfg())
            .run(&dataset(), &inputs, None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("inputs[1].case_id"), "{err}");
    }

    fn run_with(name: &str, success_rate: f64, cost: f64) -> EvalRun {
        let mut metrics = MetricValues::new();
        metrics.sample_count = 10;
        metrics.set(MetricId::TaskSuccessRate, success_rate);
        metrics.set(MetricId::CostPerTaskMicroCny, cost);
        EvalRun {
            name: name.into(),
            dataset_version: "1".into(),
            dataset_fingerprint: "abc".into(),
            cases: vec![CaseRun {
                case_id: "ok".into(),
                status: CaseStatus::Passed,
                summary: TurnSummary {
                    cost: CostSummary {
                        total_micro_cny: cost as u64,
                        ..CostSummary::default()
                    },
                    usage: Usage::default(),
                    ..TurnSummary::default()
                },
                assertions: vec![],
                metrics: MetricValues::new(),
                judge: None,
                skip_reason: None,
            }],
            metrics,
            totals: RunTotals {
                total: 1,
                passed: 1,
                failed: 0,
                skipped: 0,
                pass_rate_bps: 10_000,
            },
        }
    }

    #[test]
    fn comparison_report_marks_regressions_and_renders_markdown() {
        let baseline = run_with("baseline", 0.9, 100.0);
        let candidate = run_with("candidate", 0.8, 200.0);
        let report = compare(&baseline, &candidate);
        let success = report
            .metric_diffs
            .iter()
            .find(|d| d.metric == MetricId::TaskSuccessRate)
            .unwrap_or_else(|| panic!("missing"));
        assert!(success.regressed);
        assert!(!success.improved);
        let cost = report
            .metric_diffs
            .iter()
            .find(|d| d.metric == MetricId::CostPerTaskMicroCny)
            .unwrap_or_else(|| panic!("missing"));
        assert!(cost.regressed);
        assert_eq!(report.regressions().len(), 2);
        let md = report.to_markdown();
        assert!(md.contains("# 评测对比报告"));
        assert!(md.contains("回归"));
        let json = report.to_json().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(json["candidate_name"], "candidate");
    }

    #[test]
    fn improvement_direction_is_metric_specific() {
        let baseline = run_with("b", 0.5, 500.0);
        let candidate = run_with("c", 0.6, 100.0);
        let report = compare(&baseline, &candidate);
        assert!(
            report
                .metric_diffs
                .iter()
                .any(|d| d.metric == MetricId::TaskSuccessRate && d.improved)
        );
        assert!(
            report
                .metric_diffs
                .iter()
                .any(|d| d.metric == MetricId::CostPerTaskMicroCny && d.improved)
        );
        assert!(report.regressions().is_empty());
    }

    #[tokio::test]
    async fn aggregator_works_as_event_subscriber() {
        let turn = TurnId::new();
        let agg = std::sync::Arc::new(crate::aggregate::EventAggregator::new(cfg()));
        let subscriber: std::sync::Arc<dyn EventSubscriber> = agg.clone();
        subscriber
            .on_event(
                &AgentEvent::builder(EventKind::TurnFinished)
                    .turn(turn)
                    .payload(json!({"stop_reason": "final_answer"}))
                    .build(1),
            )
            .await;
        let summaries = agg.summaries();
        assert_eq!(summaries.len(), 1);
        assert_eq!(
            summaries[0].stop_reason,
            Some(agent_core::StopReason::FinalAnswer)
        );
    }
}
