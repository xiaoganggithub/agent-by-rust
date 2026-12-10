//! # agent-eval
//!
//! 评估与效率指标：分层指标体系（EVAL-01）、事件聚合（EVAL-02）、
//! 评测集与断言（EVAL-03/04）、离线运行器与对比报告（EVAL-05）。
//!
//! 契约来源：`agent_core::event`（唯一数据源）与 `agent_core::pricing`（成本）。
//!
//! 边界：**不改运行时行为**，只消费事件。未知事件种类、缺字段与空事件流均可容忍。
//!
//! ## 模块
//!
//! - [`metrics`]：五类指标字典（效果 / 效率 / 成本 / 可靠性 / 安全）、累加器与 JSON 导出
//! - [`aggregate`]：`EventSubscriber` 实现与 `TurnSummary` 聚合
//! - [`dataset`]：JSON / JSONL 评测集加载与精确校验
//! - [`assertions`]：确定性断言、评分汇总与 LLM-as-judge 接口预留
//! - [`runner`]：离线运行器、基线 vs 候选对比（JSON / Markdown）

pub mod aggregate;
pub mod assertions;
pub mod dataset;
pub mod metrics;
pub mod runner;

pub use agent_core;

pub use aggregate::{AggregatorConfig, EventAggregator, TurnSummary, summarize_events};
pub use assertions::{
    AssertionResult, AssertionSource, AssertionSummary, Judge, JudgeRequest, JudgeVerdict,
    evaluate_assertion, evaluate_case, evaluate_case_assertions,
};
pub use dataset::{
    AssertionSpec, CaseLayer, Dataset, DatasetFormat, EvalCase, Expected, JudgeSpec, ScoringMode,
    load_dataset, parse_dataset,
};
pub use metrics::{
    MetricAccumulator, MetricAccumulatorEntry, MetricCatalog, MetricCategory, MetricDefinition,
    MetricDirection, MetricId, MetricUnit, MetricValues, metric_values_from_summaries,
};
pub use runner::{
    CaseDiff, CaseRun, CaseStatus, ComparisonReport, EvalRun, MetricDiff, OfflineRunner, RunInput,
    RunTotals, compare,
};
