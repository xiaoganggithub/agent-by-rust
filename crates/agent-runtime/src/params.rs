//! 参数档位与动态决策（REQ-05 / REQ-06）。
//!
//! 解析链（由低到高）：全局默认 → 模型默认 → 场景/用途 profile → 任务级覆盖 → 单次请求覆盖。
//! 解析结果再经 [`agent_core::capabilities::filter_params`] 按能力矩阵过滤，
//! 每个参数的来源与最终值都随 `LlmRequestStarted` 事件落盘，
//! 使任意一次请求都能回答「为什么用了这组参数」。

use std::collections::BTreeMap;

use agent_core::capabilities::{
    FilteredParams, ModelCapabilities, ParamSet, ReasoningEffort, ThinkingConfig, filter_params,
};
use agent_core::traits::llm::ToolChoice;
use serde::{Deserialize, Serialize};

/// 参数档位（REQ-05 关键结构）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ParamProfile {
    /// 模型覆盖（`None` 表示不覆盖）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// 采样与预算参数。
    #[serde(default)]
    pub params: ParamSet,
    /// 思考开关与强度（必须显式管理：provider 默认开启且 effort=high）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<ThinkingConfig>,
    /// 工具选择策略。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
}

impl ParamProfile {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    pub fn with_param(
        mut self,
        key: impl Into<String>,
        value: impl Into<agent_core::capabilities::ParamValue>,
    ) -> Self {
        self.params = self.params.set(key, value);
        self
    }

    pub fn with_thinking(mut self, thinking: ThinkingConfig) -> Self {
        self.thinking = Some(thinking);
        self
    }

    pub fn with_tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = Some(choice);
        self
    }
}

/// 解析链层级。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamLayer {
    Global,
    Model,
    Purpose,
    Task,
    Request,
}

/// 解析结果（含每个参数的来源层）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedParams {
    pub model: String,
    pub params: ParamSet,
    pub thinking: ThinkingConfig,
    pub tool_choice: ToolChoice,
    /// 参数名 → 生效层。键包含 `model` / `thinking` / `tool_choice` 与各采样参数名。
    pub sources: BTreeMap<String, ParamLayer>,
}

/// 档位表：全局 + 按模型 + 按用途。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ParamProfiles {
    global: ParamProfile,
    by_model: BTreeMap<String, ParamProfile>,
    by_purpose: BTreeMap<String, ParamProfile>,
}

impl ParamProfiles {
    pub fn new(global: ParamProfile) -> Self {
        Self {
            global,
            by_model: BTreeMap::new(),
            by_purpose: BTreeMap::new(),
        }
    }

    pub fn with_model(mut self, model: impl Into<String>, profile: ParamProfile) -> Self {
        self.by_model.insert(model.into(), profile);
        self
    }

    pub fn with_purpose(mut self, purpose: impl Into<String>, profile: ParamProfile) -> Self {
        self.by_purpose.insert(purpose.into(), profile);
        self
    }

    pub fn global(&self) -> &ParamProfile {
        &self.global
    }

    /// 推荐档位（REQ-06 初值，需评测校准）。
    ///
    /// 思考开关与 effort **必须显式设置**：provider 默认开启且 effort=high，会显著抬高成本。
    pub fn recommended(model: impl Into<String>) -> Self {
        let model = model.into();
        Self::new(
            ParamProfile::new()
                .with_model(model.clone())
                .with_thinking(ThinkingConfig::off())
                .with_param("max_tokens", 8_192i64),
        )
        .with_purpose(
            "agent_step",
            ParamProfile::new()
                .with_thinking(ThinkingConfig::on(ReasoningEffort::Low))
                .with_tool_choice(ToolChoice::Auto),
        )
        .with_purpose(
            "intent_classify",
            ParamProfile::new()
                .with_thinking(ThinkingConfig::off())
                .with_param("temperature", 0.0f64),
        )
        .with_purpose(
            "summarize",
            ParamProfile::new()
                .with_thinking(ThinkingConfig::off())
                .with_param("temperature", 0.3f64),
        )
        .with_purpose(
            "planning",
            ParamProfile::new().with_thinking(ThinkingConfig::on(ReasoningEffort::High)),
        )
    }

    /// 按解析链求值。
    pub fn resolve(
        &self,
        model: &str,
        purpose: &str,
        task: Option<&ParamProfile>,
        request: Option<&ParamProfile>,
    ) -> ResolvedParams {
        let mut out = ResolvedParams {
            model: model.to_string(),
            params: ParamSet::new(),
            thinking: ThinkingConfig::default(),
            tool_choice: ToolChoice::Auto,
            sources: BTreeMap::new(),
        };
        out.sources.insert("model".into(), ParamLayer::Global);

        let mut apply = |profile: &ParamProfile, layer: ParamLayer| {
            if let Some(m) = &profile.model {
                out.model = m.clone();
                out.sources.insert("model".into(), layer);
            }
            if let Some(t) = profile.thinking {
                out.thinking = t;
                out.sources.insert("thinking".into(), layer);
            }
            if let Some(c) = &profile.tool_choice {
                out.tool_choice = c.clone();
                out.sources.insert("tool_choice".into(), layer);
            }
            for (k, v) in profile.params.iter() {
                out.params.values.insert(k.clone(), v.clone());
                out.sources.insert(k.clone(), layer);
            }
        };

        apply(&self.global, ParamLayer::Global);
        if let Some(p) = self.by_model.get(model) {
            apply(p, ParamLayer::Model);
        }
        if let Some(p) = self.by_purpose.get(purpose) {
            apply(p, ParamLayer::Purpose);
        }
        if let Some(p) = task {
            apply(p, ParamLayer::Task);
        }
        if let Some(p) = request {
            apply(p, ParamLayer::Request);
        }
        out
    }

    /// 解析并按能力矩阵过滤。
    pub fn resolve_and_filter(
        &self,
        model: &str,
        purpose: &str,
        caps: &ModelCapabilities,
        task: Option<&ParamProfile>,
        request: Option<&ParamProfile>,
    ) -> (ResolvedParams, FilteredParams) {
        let resolved = self.resolve(model, purpose, task, request);
        let filtered = filter_params(&resolved.params, resolved.thinking, caps);
        (resolved, filtered)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::capabilities::{ParamDropReason, ParamValue, Range};

    fn caps() -> ModelCapabilities {
        ModelCapabilities {
            model: "flash".into(),
            context_window: 1_000_000,
            max_output_tokens: 384_000,
            max_concurrency: 2500,
            supports_tools: true,
            supports_parallel_tool_calls: true,
            supports_strict_tools: false,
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
    fn later_layers_override_earlier_ones_and_record_source() {
        let profiles = ParamProfiles::new(
            ParamProfile::new()
                .with_model("flash")
                .with_param("temperature", 0.1f64)
                .with_thinking(ThinkingConfig::off()),
        )
        .with_model(
            "flash",
            ParamProfile::new().with_param("temperature", 0.5f64),
        )
        .with_purpose(
            "agent_step",
            ParamProfile::new().with_param("top_p", 0.98f64),
        );

        let task = ParamProfile::new().with_param("max_tokens", 1_024i64);
        let req = ParamProfile::new().with_param("temperature", 0.9f64);

        let r = profiles.resolve("flash", "agent_step", Some(&task), Some(&req));
        assert_eq!(r.params.get("temperature"), Some(&ParamValue::Float(0.9)));
        assert_eq!(r.sources["temperature"], ParamLayer::Request);
        assert_eq!(r.sources["top_p"], ParamLayer::Purpose);
        assert_eq!(r.sources["max_tokens"], ParamLayer::Task);
        assert_eq!(r.sources["model"], ParamLayer::Global);
    }

    #[test]
    fn thinking_is_always_explicit() {
        let profiles = ParamProfiles::recommended("flash");
        let r = profiles.resolve("flash", "agent_step", None, None);
        assert!(r.thinking.enabled, "工具调用档位显式开启低强度思考");
        assert_eq!(r.thinking.effort, Some(ReasoningEffort::Low));
        let r2 = profiles.resolve("flash", "intent_classify", None, None);
        assert!(!r2.thinking.enabled);
    }

    #[test]
    fn capability_filter_drops_silently_invalid_params() {
        let profiles = ParamProfiles::new(
            ParamProfile::new()
                .with_model("flash")
                .with_thinking(ThinkingConfig::on(ReasoningEffort::High))
                .with_param("temperature", 0.7f64)
                .with_param("top_p", 0.5f64),
        );
        let (resolved, filtered) =
            profiles.resolve_and_filter("flash", "agent_step", &caps(), None, None);
        assert!(resolved.params.get("temperature").is_some());
        assert!(filtered.params.get("temperature").is_none());
        let t = filtered
            .decisions
            .iter()
            .find(|d| d.param == "temperature")
            .expect("decision");
        assert_eq!(t.drop_reason, Some(ParamDropReason::IgnoredWhenThinking));
        let tp = filtered
            .decisions
            .iter()
            .find(|d| d.param == "top_p")
            .expect("decision");
        assert_eq!(tp.drop_reason, Some(ParamDropReason::OutOfRange));
    }

    #[test]
    fn unknown_purpose_falls_back_to_global() {
        let profiles = ParamProfiles::recommended("flash");
        let r = profiles.resolve("flash", "no_such_purpose", None, None);
        assert!(!r.thinking.enabled);
        assert_eq!(r.model, "flash");
    }

    #[test]
    fn profiles_are_serializable() {
        let p = ParamProfiles::recommended("flash");
        let v = serde_json::to_value(&p).expect("ser");
        let back: ParamProfiles = serde_json::from_value(v).expect("de");
        assert_eq!(back, p);
    }
}
