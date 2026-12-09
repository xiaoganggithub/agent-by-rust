//! 模型能力矩阵与参数动态管理（LLM-02、REQ-05）。
//!
//! **能力矩阵驱动**：所有 provider 差异必须经 [`ModelCapabilities`] 判断，
//! 业务代码里禁止出现 `if model == "deepseek-..."`。
//!
//! DeepSeek 关键事实（2026-12-09 官方文档核对，实现前需复核）：
//! - 思考模式**默认开启**，`reasoning_effort` 默认 `high`。
//! - 思考模式下 `temperature` / `presence_penalty` / `frequency_penalty` **传了不报错但不生效**。
//!   → 必须过滤 + 留痕，否则「以为在调参实际无效」，评测结论也会错。
//! - `top_p` 语义按模型分：flash 仅思考模式生效且范围 0.95–1.0；pro 思考模式忽略，启用工具时固定 0.95。
//! - 携带 tools 时必须完整回传历史 `reasoning_content`，否则 400。
//! - Chat Completions **不支持延迟加载工具**（Skill 按需加载需自建）。
//! - 上下文硬盘缓存按前缀匹配（从第 0 token 起、64 token 粒度），命中价约为未命中的 1/50。

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// 思考强度。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    Low,
    High,
    Max,
}

/// 思考模式配置。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThinkingConfig {
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<ReasoningEffort>,
}

impl ThinkingConfig {
    pub fn on(effort: ReasoningEffort) -> Self {
        Self {
            enabled: true,
            effort: Some(effort),
        }
    }

    pub fn off() -> Self {
        Self {
            enabled: false,
            effort: None,
        }
    }
}

impl Default for ThinkingConfig {
    /// 保守默认：关闭思考。理由：思考默认开启会显著抬高成本与延迟，
    /// 必须由参数档位显式打开（REQ-05）。
    fn default() -> Self {
        Self::off()
    }
}

/// 单个采样参数的取值范围约束。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Range {
    pub min: f64,
    pub max: f64,
}

impl Range {
    pub fn contains(&self, v: f64) -> bool {
        v >= self.min && v <= self.max
    }
}

/// 模型能力矩阵。所有 provider 差异都从这里判断。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelCapabilities {
    /// provider 内模型名。
    pub model: String,
    /// 上下文窗口（token）。
    pub context_window: usize,
    /// 最大输出 token。
    pub max_output_tokens: usize,
    /// 账号级并发上限（超限 429）。
    #[serde(default)]
    pub max_concurrency: u32,

    // ── 工具 ──
    pub supports_tools: bool,
    #[serde(default)]
    pub supports_parallel_tool_calls: bool,
    /// strict 模式（schema 严格约束）。DeepSeek 为 Beta，需 /beta base_url。
    #[serde(default)]
    pub supports_strict_tools: bool,
    /// 是否支持延迟加载工具（defer_loading / tool_search）。
    /// **Chat Completions 不支持** → Skill 按需加载必须自建（SKILL-03）。
    #[serde(default)]
    pub supports_deferred_tool_loading: bool,
    /// 携带 tools 时是否必须完整回传历史 `reasoning_content`（否则 400）。
    #[serde(default)]
    pub requires_reasoning_roundtrip_with_tools: bool,

    // ── 思考 ──
    pub supports_thinking: bool,
    /// provider 的思考默认是否开启（DeepSeek 为 true）。
    #[serde(default)]
    pub thinking_enabled_by_default: bool,
    #[serde(default)]
    pub supports_reasoning_effort: bool,
    /// 思考开启时**静默失效**的参数名列表（传了不报错但不生效）。
    #[serde(default)]
    pub params_ignored_when_thinking: Vec<String>,
    /// 思考开启时 `top_p` 的有效范围（None 表示思考时忽略 top_p）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p_range_when_thinking: Option<Range>,

    // ── 采样参数（思考关闭时的可用性）──
    #[serde(default)]
    pub supports_temperature: bool,
    #[serde(default)]
    pub supports_top_p: bool,
    #[serde(default)]
    pub supports_presence_penalty: bool,
    #[serde(default)]
    pub supports_frequency_penalty: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_range: Option<Range>,

    // ── 多模态与结构化 ──
    #[serde(default)]
    pub supports_vision: bool,
    /// 是否支持文档引用（file_id）。
    #[serde(default)]
    pub supports_documents: bool,
    /// 单请求最多文档数（DeepSeek 为 20）。
    #[serde(default)]
    pub max_documents_per_request: u32,
    /// JSON 输出模式（**不保证合法**，必须校验 + 重试 + 降级）。
    #[serde(default)]
    pub supports_json_mode: bool,

    // ── 缓存 ──
    /// 是否支持前缀缓存（DeepSeek 自动生效、按前缀匹配）。
    #[serde(default)]
    pub supports_prefix_cache: bool,
    /// 缓存前缀匹配的最小粒度（token）。DeepSeek 为 64。
    #[serde(default)]
    pub cache_block_tokens: usize,
}

impl ModelCapabilities {
    /// 判断某参数在给定思考配置下是否生效。
    pub fn param_effective(&self, param: &str, thinking: ThinkingConfig) -> bool {
        if thinking.enabled {
            if self.params_ignored_when_thinking.iter().any(|p| p == param) {
                return false;
            }
            match param {
                "top_p" => return self.top_p_range_when_thinking.is_some(),
                _ => {}
            }
        }
        match param {
            "temperature" => self.supports_temperature,
            "top_p" => self.supports_top_p,
            "presence_penalty" => self.supports_presence_penalty,
            "frequency_penalty" => self.supports_frequency_penalty,
            _ => true,
        }
    }

    /// 参数取值是否在允许范围内（超出应被裁剪或拒绝）。
    pub fn param_in_range(&self, param: &str, value: f64, thinking: ThinkingConfig) -> bool {
        match param {
            "temperature" => self
                .temperature_range
                .map(|r| r.contains(value))
                .unwrap_or(true),
            "top_p" if thinking.enabled => self
                .top_p_range_when_thinking
                .map(|r| r.contains(value))
                .unwrap_or(true),
            _ => true,
        }
    }

    /// 该模型是否可用于工具调用场景。
    pub fn usable_for_tools(&self) -> bool {
        self.supports_tools
    }
}

/// 参数取值。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ParamValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

impl ParamValue {
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(i) => Some(*i as f64),
            Self::Float(f) => Some(*f),
            _ => None,
        }
    }
}

/// 请求参数集合。键为 provider 参数名（如 `temperature`、`top_p`、`max_tokens`）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ParamSet {
    #[serde(flatten)]
    pub values: BTreeMap<String, ParamValue>,
}

impl ParamSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set(mut self, key: impl Into<String>, value: impl Into<ParamValue>) -> Self {
        self.values.insert(key.into(), value.into());
        self
    }

    pub fn get(&self, key: &str) -> Option<&ParamValue> {
        self.values.get(key)
    }

    pub fn remove(&mut self, key: &str) -> Option<ParamValue> {
        self.values.remove(key)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &ParamValue)> {
        self.values.iter()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

impl From<bool> for ParamValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}
impl From<i64> for ParamValue {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}
impl From<f64> for ParamValue {
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}
impl From<&str> for ParamValue {
    fn from(v: &str) -> Self {
        Self::Str(v.to_string())
    }
}
impl From<String> for ParamValue {
    fn from(v: String) -> Self {
        Self::Str(v)
    }
}

/// 参数被剔除/改写的原因。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamDropReason {
    /// 模型不支持该参数。
    Unsupported,
    /// 思考模式下静默失效（传了也不生效）。
    IgnoredWhenThinking,
    /// 超出允许范围。
    OutOfRange,
    /// 与工具调用冲突（如固定值）。
    ConflictsWithTools,
    /// 显式配置禁用。
    DisabledByProfile,
}

/// 单个参数的决策留痕。必须随 `LlmRequestStarted` 事件落盘，
/// 否则评测无法解释「为什么这次调参没效果」。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamDecision {
    pub param: String,
    /// 请求方原始期望值。
    pub requested: Option<ParamValue>,
    /// 实际发送值；`None` 表示被剔除。
    pub applied: Option<ParamValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drop_reason: Option<ParamDropReason>,
}

impl ParamDecision {
    pub fn applied(param: impl Into<String>, value: impl Into<ParamValue>) -> Self {
        let v = value.into();
        Self {
            param: param.into(),
            requested: Some(v.clone()),
            applied: Some(v),
            drop_reason: None,
        }
    }

    pub fn dropped(
        param: impl Into<String>,
        requested: Option<ParamValue>,
        reason: ParamDropReason,
    ) -> Self {
        Self {
            param: param.into(),
            requested,
            applied: None,
            drop_reason: Some(reason),
        }
    }
}

/// 参数过滤结果。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FilteredParams {
    /// 实际要发送的参数。
    pub params: ParamSet,
    /// 每个被处理参数的决策留痕（含生效的）。
    pub decisions: Vec<ParamDecision>,
    /// 最终思考配置（可能被能力矩阵改写）。
    pub thinking: ThinkingConfig,
}

impl FilteredParams {
    /// 被剔除的参数名。
    pub fn dropped_params(&self) -> Vec<&str> {
        self.decisions
            .iter()
            .filter(|d| d.applied.is_none())
            .map(|d| d.param.as_str())
            .collect()
    }
}

/// 按能力矩阵过滤参数并留痕（REQ-05 核心）。
///
/// 规则：
/// 1. 模型不支持 → 剔除（`Unsupported`）。
/// 2. 思考开启且该参数静默失效 → 剔除（`IgnoredWhenThinking`）。
/// 3. 超出范围 → 剔除（`OutOfRange`），不做静默裁剪（裁剪会让评测结论失真）。
/// 4. 思考配置：模型不支持思考却要求开启 → 强制关闭并留痕。
pub fn filter_params(
    requested: &ParamSet,
    requested_thinking: ThinkingConfig,
    caps: &ModelCapabilities,
) -> FilteredParams {
    let mut out = FilteredParams {
        params: ParamSet::new(),
        decisions: Vec::new(),
        thinking: requested_thinking,
    };

    if requested_thinking.enabled && !caps.supports_thinking {
        out.thinking = ThinkingConfig::off();
        out.decisions.push(ParamDecision {
            param: "thinking".into(),
            requested: Some(ParamValue::Bool(true)),
            applied: Some(ParamValue::Bool(false)),
            drop_reason: Some(ParamDropReason::Unsupported),
        });
    }
    if out.thinking.enabled && !caps.supports_reasoning_effort {
        out.thinking.effort = None;
    }

    for (key, value) in requested.iter() {
        if !caps.param_effective(key, out.thinking) {
            let reason = if out.thinking.enabled
                && caps.params_ignored_when_thinking.iter().any(|p| p == key)
            {
                ParamDropReason::IgnoredWhenThinking
            } else {
                ParamDropReason::Unsupported
            };
            out.decisions.push(ParamDecision::dropped(
                key.clone(),
                Some(value.clone()),
                reason,
            ));
            continue;
        }
        if let Some(v) = value.as_f64()
            && !caps.param_in_range(key, v, out.thinking)
        {
            out.decisions.push(ParamDecision::dropped(
                key.clone(),
                Some(value.clone()),
                ParamDropReason::OutOfRange,
            ));
            continue;
        }
        out.params.values.insert(key.clone(), value.clone());
        out.decisions
            .push(ParamDecision::applied(key.clone(), value.clone()));
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DeepSeek flash 的能力快照（用于测试与文档对照；生产值来自 CFG-01 集中配置）。
    pub fn deepseek_flash_caps() -> ModelCapabilities {
        ModelCapabilities {
            model: "deepseek-flash".into(),
            context_window: 1_000_000,
            max_output_tokens: 384_000,
            max_concurrency: 2500,
            supports_tools: true,
            supports_parallel_tool_calls: true,
            supports_strict_tools: true,
            supports_deferred_tool_loading: false,
            requires_reasoning_roundtrip_with_tools: true,
            supports_thinking: true,
            thinking_enabled_by_default: true,
            supports_reasoning_effort: true,
            params_ignored_when_thinking: vec![
                "temperature".into(),
                "presence_penalty".into(),
                "frequency_penalty".into(),
            ],
            top_p_range_when_thinking: Some(Range {
                min: 0.95,
                max: 1.0,
            }),
            supports_temperature: true,
            supports_top_p: true,
            supports_presence_penalty: true,
            supports_frequency_penalty: true,
            temperature_range: Some(Range { min: 0.0, max: 2.0 }),
            supports_vision: true,
            supports_documents: true,
            max_documents_per_request: 20,
            supports_json_mode: true,
            supports_prefix_cache: true,
            cache_block_tokens: 64,
        }
    }

    #[test]
    fn thinking_silently_invalid_params_are_dropped_with_reason() {
        let caps = deepseek_flash_caps();
        let req = ParamSet::new()
            .set("temperature", 0.7f64)
            .set("top_p", 0.98f64);
        let out = filter_params(&req, ThinkingConfig::on(ReasoningEffort::High), &caps);

        assert!(out.params.get("temperature").is_none());
        assert!(out.params.get("top_p").is_some());
        let t = out
            .decisions
            .iter()
            .find(|d| d.param == "temperature")
            .expect("decision");
        assert_eq!(t.drop_reason, Some(ParamDropReason::IgnoredWhenThinking));
        assert_eq!(out.dropped_params(), vec!["temperature"]);
    }

    #[test]
    fn params_survive_when_thinking_is_off() {
        let caps = deepseek_flash_caps();
        let req = ParamSet::new().set("temperature", 0.7f64);
        let out = filter_params(&req, ThinkingConfig::off(), &caps);
        assert!(out.params.get("temperature").is_some());
        assert!(out.dropped_params().is_empty());
    }

    #[test]
    fn out_of_range_top_p_is_dropped_not_clamped() {
        let caps = deepseek_flash_caps();
        let req = ParamSet::new().set("top_p", 0.5f64);
        let out = filter_params(&req, ThinkingConfig::on(ReasoningEffort::Low), &caps);
        assert!(out.params.get("top_p").is_none());
        let d = out.decisions.iter().find(|d| d.param == "top_p").unwrap();
        assert_eq!(d.drop_reason, Some(ParamDropReason::OutOfRange));
    }

    #[test]
    fn thinking_forced_off_when_model_lacks_support() {
        let mut caps = deepseek_flash_caps();
        caps.supports_thinking = false;
        let out = filter_params(
            &ParamSet::new(),
            ThinkingConfig::on(ReasoningEffort::Max),
            &caps,
        );
        assert!(!out.thinking.enabled);
        assert!(
            out.decisions
                .iter()
                .any(|d| d.param == "thinking" && d.applied == Some(ParamValue::Bool(false)))
        );
    }

    #[test]
    fn every_decision_records_requested_and_applied() {
        let caps = deepseek_flash_caps();
        let req = ParamSet::new()
            .set("temperature", 0.3f64)
            .set("max_tokens", 2048i64);
        let out = filter_params(&req, ThinkingConfig::on(ReasoningEffort::High), &caps);
        assert_eq!(out.decisions.len(), 2);
        for d in &out.decisions {
            assert!(d.requested.is_some());
            assert!(d.applied.is_some() || d.drop_reason.is_some());
        }
    }

    #[test]
    fn default_thinking_is_off() {
        assert!(!ThinkingConfig::default().enabled);
    }
}
