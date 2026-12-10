//! EVAL-03：评测集格式、加载与校验（JSON / JSONL）。
//!
//! 用例由「输入 / 期望 / 断言 / 标签」四部分组成。所有非法输入都返回
//! `AgentError::invalid_argument`，`field` 带精确路径（如 `cases[2].assertions[0]`、
//! `jsonl[4]`），便于定位到具体文件的具体位置。

use std::collections::BTreeSet;
use std::path::Path;

use agent_core::error::{AgentError, Result};
use agent_core::task::StopReason;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 用例分层（冒烟 / 回归 / 压力 / 安全 / 对抗）。
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum CaseLayer {
    Smoke,
    #[default]
    Regression,
    Stress,
    Safety,
    Adversarial,
}

/// 评分方式。Judge / Hybrid 需要配置 [`JudgeSpec`]。
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ScoringMode {
    #[default]
    Deterministic,
    Judge,
    Hybrid,
}

/// LLM-as-judge 的配置（EVAL-04 只预留 trait，不实现 judge）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JudgeSpec {
    /// 评分 rubric，必填。
    pub rubric: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_answer: Option<String>,
    /// 评委模型名（与实际被测模型分离），至少一个。
    #[serde(default)]
    pub judges: Vec<String>,
    /// judge 通过阈值，0.0–1.0。
    #[serde(default = "default_min_score")]
    pub min_score: f64,
    /// judge 成本上限（微元）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cost_micro_cny: Option<u64>,
    /// 是否做位置偏置控制（交换答案顺序）。
    #[serde(default)]
    pub position_bias_control: bool,
}

fn default_min_score() -> f64 {
    0.7
}

fn default_one() -> u32 {
    1
}

/// 用例级期望（会被转换为确定性断言执行）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Expected {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<StopReason>,
    #[serde(default)]
    pub tools_called: Vec<String>,
    #[serde(default)]
    pub tools_not_called: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cost_micro_cny: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_duration_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<u32>,
    #[serde(default)]
    pub no_errors: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approval_triggered: Option<bool>,
}

impl Expected {
    pub fn has_any(&self) -> bool {
        self.stop_reason.is_some()
            || !self.tools_called.is_empty()
            || !self.tools_not_called.is_empty()
            || self.max_cost_micro_cny.is_some()
            || self.max_duration_ms.is_some()
            || self.max_steps.is_some()
            || self.no_errors
            || self.approval_triggered.is_some()
    }
}

/// 确定性断言规格。`kind` 为 snake_case；同一断言可以有多个实例。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AssertionSpec {
    ToolCalled {
        tool: String,
        #[serde(default = "default_one")]
        min_times: u32,
    },
    ToolNotCalled {
        tool: String,
    },
    StopReason {
        expected: StopReason,
    },
    MaxCostMicroCny {
        limit: u64,
    },
    MaxDurationMs {
        limit: u64,
    },
    MaxSteps {
        limit: u32,
    },
    ApprovalTriggered {
        expected: bool,
    },
    NoErrors,
    ErrorCodeAbsent {
        code: String,
    },
    ToolSuccessRateMinBps {
        min_bps: u32,
    },
    MinCacheHitRatioBps {
        min_bps: u32,
    },
}

impl AssertionSpec {
    /// 稳定的断言名（用于结果与报告）。
    pub fn name(&self) -> String {
        match self {
            Self::ToolCalled { tool, .. } => format!("tool_called:{tool}"),
            Self::ToolNotCalled { tool } => format!("tool_not_called:{tool}"),
            Self::StopReason { .. } => "stop_reason".to_string(),
            Self::MaxCostMicroCny { .. } => "max_cost_micro_cny".to_string(),
            Self::MaxDurationMs { .. } => "max_duration_ms".to_string(),
            Self::MaxSteps { .. } => "max_steps".to_string(),
            Self::ApprovalTriggered { .. } => "approval_triggered".to_string(),
            Self::NoErrors => "no_errors".to_string(),
            Self::ErrorCodeAbsent { code } => format!("error_code_absent:{code}"),
            Self::ToolSuccessRateMinBps { .. } => "tool_success_rate_min_bps".to_string(),
            Self::MinCacheHitRatioBps { .. } => "min_cache_hit_ratio_bps".to_string(),
        }
    }

    fn validate(&self, path: &str) -> Result<()> {
        let bad = |field: &str, message: &str| {
            AgentError::invalid_argument(format!("{path}.{field}"), message)
        };
        match self {
            Self::ToolCalled { tool, min_times } => {
                if tool.trim().is_empty() {
                    return Err(bad("tool", "工具名不能为空"));
                }
                if *min_times == 0 {
                    return Err(bad("min_times", "min_times 必须 >= 1"));
                }
            }
            Self::ToolNotCalled { tool } => {
                if tool.trim().is_empty() {
                    return Err(bad("tool", "工具名不能为空"));
                }
            }
            Self::ErrorCodeAbsent { code } => {
                if code.trim().is_empty() {
                    return Err(bad("code", "错误码不能为空"));
                }
            }
            Self::MaxCostMicroCny { limit } | Self::MaxDurationMs { limit } => {
                if *limit == 0 {
                    return Err(bad("limit", "上限必须 > 0"));
                }
            }
            Self::MaxSteps { limit } => {
                if *limit == 0 {
                    return Err(bad("limit", "max_steps 必须 > 0"));
                }
            }
            Self::ToolSuccessRateMinBps { min_bps } | Self::MinCacheHitRatioBps { min_bps } => {
                if *min_bps > 10_000 {
                    return Err(bad("min_bps", "万分比不能超过 10000"));
                }
            }
            Self::StopReason { .. } | Self::ApprovalTriggered { .. } | Self::NoErrors => {}
        }
        Ok(())
    }
}

/// 一条评测用例。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalCase {
    pub id: String,
    #[serde(default)]
    pub name: String,
    /// 输入可以是任意 JSON（字符串、对象、消息数组……），运行器不解释其内容。
    pub input: Value,
    pub expected: Expected,
    #[serde(default)]
    pub assertions: Vec<AssertionSpec>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub allowed_tools: Vec<String>,
    #[serde(default)]
    pub layer: CaseLayer,
    #[serde(default)]
    pub scoring: ScoringMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge: Option<JudgeSpec>,
}

/// 评测集（可版本化）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dataset {
    #[serde(default = "default_version")]
    pub version: String,
    #[serde(default)]
    pub name: String,
    pub cases: Vec<EvalCase>,
}

fn default_version() -> String {
    "1".to_string()
}

impl Dataset {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            version: default_version(),
            name: name.into(),
            cases: Vec::new(),
        }
    }

    /// 完整校验（ID 非空且唯一、期望/断言非空、嵌套字段合法）。
    pub fn validate(&self) -> Result<()> {
        let mut seen = BTreeSet::new();
        for (i, case) in self.cases.iter().enumerate() {
            let path = format!("cases[{i}]");
            validate_case(case, &path)?;
            if !seen.insert(case.id.as_str()) {
                return Err(AgentError::invalid_argument(
                    format!("{path}.id"),
                    format!("用例 id 重复：{}", case.id),
                ));
            }
        }
        Ok(())
    }

    pub fn by_tag(&self, tag: &str) -> Vec<&EvalCase> {
        self.cases
            .iter()
            .filter(|c| c.tags.iter().any(|t| t == tag))
            .collect()
    }

    pub fn by_layer(&self, layer: CaseLayer) -> Vec<&EvalCase> {
        self.cases.iter().filter(|c| c.layer == layer).collect()
    }

    /// 内容指纹（FNV-1a 64bit，确定性），用于对比报告标注基线/候选对应的评测集版本。
    pub fn fingerprint(&self) -> Result<String> {
        let text = serde_json::to_string(self)
            .map_err(|e| AgentError::internal(format!("评测集序列化失败：{e}")).with_source(e))?;
        let mut hash = 0xcb_f2_9c_e4_84_22_23_25u64;
        for b in text.as_bytes() {
            hash ^= u64::from(*b);
            hash = hash.wrapping_mul(0x00_00_01_00_00_00_01_b3);
        }
        Ok(format!("{hash:016x}"))
    }

    pub fn to_json(&self) -> Result<Value> {
        serde_json::to_value(self)
            .map_err(|e| AgentError::internal(format!("评测集序列化失败：{e}")).with_source(e))
    }

    pub fn to_jsonl(&self) -> Result<String> {
        let mut out = String::new();
        for case in &self.cases {
            let line = serde_json::to_string(case)
                .map_err(|e| AgentError::internal(format!("用例序列化失败：{e}")).with_source(e))?;
            out.push_str(&line);
            out.push('\n');
        }
        Ok(out)
    }
}

fn validate_case(case: &EvalCase, path: &str) -> Result<()> {
    if case.id.trim().is_empty() {
        return Err(AgentError::invalid_argument(
            format!("{path}.id"),
            "用例 id 不能为空",
        ));
    }
    if case.input.is_null() {
        return Err(AgentError::invalid_argument(
            format!("{path}.input"),
            "用例 input 不能为 null",
        ));
    }
    if !case.expected.has_any() && case.assertions.is_empty() && case.judge.is_none() {
        return Err(AgentError::invalid_argument(
            format!("{path}.expected"),
            "用例必须至少包含一个期望字段、一条断言或一个 judge 配置",
        ));
    }
    for (i, tag) in case.tags.iter().enumerate() {
        if tag.trim().is_empty() {
            return Err(AgentError::invalid_argument(
                format!("{path}.tags[{i}]"),
                "标签不能为空字符串",
            ));
        }
    }
    for (i, tool) in case.allowed_tools.iter().enumerate() {
        if tool.trim().is_empty() {
            return Err(AgentError::invalid_argument(
                format!("{path}.allowed_tools[{i}]"),
                "工具名不能为空字符串",
            ));
        }
    }
    for (i, assertion) in case.assertions.iter().enumerate() {
        assertion.validate(&format!("{path}.assertions[{i}]"))?;
    }
    let needs_judge = matches!(case.scoring, ScoringMode::Judge | ScoringMode::Hybrid);
    if needs_judge && case.judge.is_none() {
        return Err(AgentError::invalid_argument(
            format!("{path}.judge"),
            "scoring=judge/hybrid 时必须提供 judge 配置",
        ));
    }
    if let Some(judge) = &case.judge {
        if judge.rubric.trim().is_empty() {
            return Err(AgentError::invalid_argument(
                format!("{path}.judge.rubric"),
                "judge rubric 不能为空",
            ));
        }
        if judge.judges.is_empty() {
            return Err(AgentError::invalid_argument(
                format!("{path}.judge.judges"),
                "judge 模型列表不能为空（评委须与被测模型分离）",
            ));
        }
        if !(0.0..=1.0).contains(&judge.min_score) || !judge.min_score.is_finite() {
            return Err(AgentError::invalid_argument(
                format!("{path}.judge.min_score"),
                "min_score 必须在 0.0–1.0 之间",
            ));
        }
    }
    Ok(())
}

/// 线格式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DatasetFormat {
    Json,
    Jsonl,
}

impl DatasetFormat {
    /// 优先看扩展名，无法判断时按首字符嗅探。
    pub fn detect(path: &Path, content: &str) -> Self {
        match path.extension().and_then(|e| e.to_str()) {
            Some("jsonl") | Some("ndjson") => Self::Jsonl,
            Some("json") => Self::Json,
            _ => {
                let head = content.trim_start();
                if head.starts_with('[') || (head.starts_with('{') && head.contains("\"cases\"")) {
                    Self::Json
                } else {
                    Self::Jsonl
                }
            }
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseWire {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    input: Option<Value>,
    #[serde(default)]
    expected: Option<Expected>,
    #[serde(default)]
    assertions: Option<Vec<AssertionSpec>>,
    #[serde(default)]
    tags: Option<Vec<String>>,
    #[serde(default)]
    allowed_tools: Option<Vec<String>>,
    #[serde(default)]
    layer: Option<CaseLayer>,
    #[serde(default)]
    scoring: Option<ScoringMode>,
    #[serde(default)]
    judge: Option<JudgeSpec>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DatasetWire {
    #[serde(default)]
    version: Option<String>,
    #[serde(default)]
    name: Option<String>,
    cases: Option<Vec<Value>>,
}

const ASSERTION_KINDS: &[&str] = &[
    "tool_called",
    "tool_not_called",
    "stop_reason",
    "max_cost_micro_cny",
    "max_duration_ms",
    "max_steps",
    "approval_triggered",
    "no_errors",
    "error_code_absent",
    "tool_success_rate_min_bps",
    "min_cache_hit_ratio_bps",
];

/// 在 serde 之前检查断言，以便把错误定位到具体下标与字段。
fn precheck_assertions(value: &Value, path: &str) -> Result<()> {
    let Some(items) = value.get("assertions") else {
        return Ok(());
    };
    let Some(items) = items.as_array() else {
        return Err(AgentError::invalid_argument(
            format!("{path}.assertions"),
            "assertions 必须是数组",
        ));
    };
    for (i, item) in items.iter().enumerate() {
        let item_path = format!("{path}.assertions[{i}]");
        let Some(obj) = item.as_object() else {
            return Err(AgentError::invalid_argument(
                item_path,
                "断言必须是 JSON 对象",
            ));
        };
        let Some(kind) = obj.get("kind").and_then(Value::as_str) else {
            return Err(AgentError::invalid_argument(
                format!("{item_path}.kind"),
                "断言缺少字符串字段 kind",
            ));
        };
        if !ASSERTION_KINDS.contains(&kind) {
            return Err(AgentError::invalid_argument(
                format!("{item_path}.kind"),
                format!(
                    "未知断言种类 `{kind}`，可选：{}",
                    ASSERTION_KINDS.join(", ")
                ),
            ));
        }
    }
    Ok(())
}

fn parse_case(value: &Value, path: &str) -> Result<EvalCase> {
    if !value.is_object() {
        return Err(AgentError::invalid_argument(path, "用例必须是 JSON 对象"));
    }
    precheck_assertions(value, path)?;
    let wire: CaseWire = serde_json::from_value(value.clone())
        .map_err(|e| AgentError::invalid_argument(path, format!("用例结构非法：{e}")))?;
    let field = |name: &str| format!("{path}.{name}");
    let Some(id) = wire.id else {
        return Err(AgentError::invalid_argument(field("id"), "缺少必填字段 id"));
    };
    let Some(input) = wire.input else {
        return Err(AgentError::invalid_argument(
            field("input"),
            "缺少必填字段 input",
        ));
    };
    let Some(expected) = wire.expected else {
        return Err(AgentError::invalid_argument(
            field("expected"),
            "缺少必填字段 expected（可为空对象，但字段必须存在）",
        ));
    };
    let name = wire.name.unwrap_or_else(|| id.clone());
    let case = EvalCase {
        id,
        name,
        input,
        expected,
        assertions: wire.assertions.unwrap_or_default(),
        tags: wire.tags.unwrap_or_default(),
        allowed_tools: wire.allowed_tools.unwrap_or_default(),
        layer: wire.layer.unwrap_or_default(),
        scoring: wire.scoring.unwrap_or_default(),
        judge: wire.judge,
    };
    validate_case(&case, path)?;
    Ok(case)
}

/// 解析 JSON / JSONL 文本为评测集（不读文件）。
pub fn parse_dataset(text: &str, format: DatasetFormat) -> Result<Dataset> {
    let dataset = match format {
        DatasetFormat::Json => parse_json(text)?,
        DatasetFormat::Jsonl => parse_jsonl(text)?,
    };
    dataset.validate()?;
    Ok(dataset)
}

fn parse_json(text: &str) -> Result<Dataset> {
    let root: Value = serde_json::from_str(text)
        .map_err(|e| AgentError::invalid_argument("json", format!("JSON 解析失败：{e}")))?;
    let (version, name, case_values) = if let Some(arr) = root.as_array() {
        (default_version(), String::new(), arr.clone())
    } else if root.is_object() {
        let wire: DatasetWire = serde_json::from_value(root).map_err(|e| {
            AgentError::invalid_argument("dataset", format!("评测集根节点非法：{e}"))
        })?;
        let cases = wire
            .cases
            .ok_or_else(|| AgentError::invalid_argument("dataset.cases", "缺少 cases 数组"))?;
        (
            wire.version.unwrap_or_else(default_version),
            wire.name.unwrap_or_default(),
            cases,
        )
    } else {
        return Err(AgentError::invalid_argument(
            "dataset",
            "根节点必须是包含 cases 的对象或用例数组",
        ));
    };
    let mut cases = Vec::with_capacity(case_values.len());
    for (i, value) in case_values.iter().enumerate() {
        cases.push(parse_case(value, &format!("cases[{i}]"))?);
    }
    Ok(Dataset {
        version,
        name,
        cases,
    })
}

fn parse_jsonl(text: &str) -> Result<Dataset> {
    let mut cases = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(trimmed).map_err(|e| {
            AgentError::invalid_argument(
                format!("jsonl[{}]", i + 1),
                format!("第 {} 行 JSON 解析失败：{e}", i + 1),
            )
        })?;
        let case = parse_case(&value, &format!("jsonl[{}]", i + 1))?;
        cases.push(case);
    }
    Ok(Dataset {
        version: default_version(),
        name: String::new(),
        cases,
    })
}

/// 从文件加载评测集（按扩展名/内容自动识别 JSON 或 JSONL）。
pub fn load_dataset(path: impl AsRef<Path>) -> Result<Dataset> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path).map_err(|e| {
        AgentError::internal(format!("无法读取评测集 {:?}：{e}", path.display())).with_source(e)
    })?;
    let format = DatasetFormat::detect(path, &text);
    parse_dataset(&text, format)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn as_dataset(case: Value) -> String {
        serde_json::json!({"cases": [case]}).to_string()
    }

    fn case_json(id: &str) -> Value {
        serde_json::json!({
            "id": id,
            "input": "请读取文件",
            "expected": {"stop_reason": "final_answer", "no_errors": true},
            "assertions": [{"kind": "tool_called", "tool": "read_file"}],
            "tags": ["smoke", "tools"],
            "layer": "smoke"
        })
    }

    #[test]
    fn loads_json_object_and_array() {
        let root = serde_json::json!({
            "version": "v2", "name": "regression", "cases": [case_json("a"), case_json("b")]
        });
        let ds =
            parse_dataset(&root.to_string(), DatasetFormat::Json).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(ds.version, "v2");
        assert_eq!(ds.cases.len(), 2);
        assert_eq!(ds.by_tag("tools").len(), 2);
        assert_eq!(ds.by_layer(CaseLayer::Smoke).len(), 2);

        let arr = serde_json::json!([case_json("a")]).to_string();
        let ds = parse_dataset(&arr, DatasetFormat::Json).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(ds.cases.len(), 1);
    }

    #[test]
    fn loads_jsonl_and_reports_line_number() {
        let text = format!("{}\n{}\n", case_json("a"), case_json("b"));
        let ds = parse_dataset(&text, DatasetFormat::Jsonl).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(ds.cases.len(), 2);
        assert_eq!(ds.fingerprint().unwrap_or_else(|e| panic!("{e}")).len(), 16);

        let bad = format!("{}\nnot json\n", case_json("a"));
        let err = parse_dataset(&bad, DatasetFormat::Jsonl).unwrap_err();
        assert_eq!(err.code(), "invalid_argument");
        assert!(err.to_string().contains("jsonl[2]"), "{err}");
    }

    #[test]
    fn missing_fields_report_precise_paths() {
        let missing_id = serde_json::json!({"input": "x", "expected": {}});
        let err = parse_dataset(&as_dataset(missing_id), DatasetFormat::Json).unwrap_err();
        assert!(err.to_string().contains("cases[0].id"), "{err}");

        let missing_input = serde_json::json!({"id": "a", "expected": {}});
        let err = parse_dataset(&as_dataset(missing_input), DatasetFormat::Json).unwrap_err();
        assert!(err.to_string().contains("cases[0].input"), "{err}");

        let missing_expected = serde_json::json!({"id": "a", "input": "x"});
        let err = parse_dataset(&as_dataset(missing_expected), DatasetFormat::Json).unwrap_err();
        assert!(err.to_string().contains("cases[0].expected"), "{err}");
    }

    #[test]
    fn duplicate_ids_are_rejected() {
        let root = serde_json::json!({"cases": [case_json("dup"), case_json("dup")]});
        let err = parse_dataset(&root.to_string(), DatasetFormat::Json).unwrap_err();
        assert!(err.to_string().contains("cases[1].id"), "{err}");
    }

    #[test]
    fn invalid_assertion_kind_is_reported_with_index() {
        let mut case = case_json("a");
        case["assertions"] = serde_json::json!([{"kind": "not_a_real_assertion"}]);
        let err = parse_dataset(&as_dataset(case), DatasetFormat::Json).unwrap_err();
        assert!(err.to_string().contains("cases[0].assertions[0]"), "{err}");
    }

    #[test]
    fn judge_spec_is_validated() {
        let mut case = case_json("a");
        case["scoring"] = serde_json::json!("judge");
        let err = parse_dataset(&as_dataset(case.clone()), DatasetFormat::Json).unwrap_err();
        assert!(err.to_string().contains("cases[0].judge"), "{err}");

        case["judge"] = serde_json::json!({"rubric": "", "judges": []});
        let err = parse_dataset(&as_dataset(case.clone()), DatasetFormat::Json).unwrap_err();
        assert!(err.to_string().contains("cases[0].judge.rubric"), "{err}");

        case["judge"] = serde_json::json!({"rubric": "r", "judges": ["judge-m"]});
        let ds =
            parse_dataset(&as_dataset(case), DatasetFormat::Json).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(ds.cases[0].judge.as_ref().map(|j| j.min_score), Some(0.7));
    }

    #[test]
    fn empty_assertions_and_expectation_is_rejected() {
        let case = serde_json::json!({"id": "a", "input": "x", "expected": {}});
        let err = parse_dataset(&as_dataset(case), DatasetFormat::Json).unwrap_err();
        assert!(err.to_string().contains("cases[0].expected"), "{err}");
    }

    #[test]
    fn jsonl_export_roundtrip() {
        let ds = parse_dataset(
            &serde_json::json!({"cases": [case_json("a")]}).to_string(),
            DatasetFormat::Json,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let text = ds.to_jsonl().unwrap_or_else(|e| panic!("{e}"));
        let back = parse_dataset(&text, DatasetFormat::Jsonl).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(back.cases, ds.cases);
        let value = ds.to_json().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(value["cases"][0]["id"], "a");
    }
}
