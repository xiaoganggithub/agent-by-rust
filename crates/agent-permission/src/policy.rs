//! 策略与规则（PERM-02 / PERM-14）。
//!
//! 决策链：
//! 1. 风险评估（`risk_floor` 可上调工具自报风险）；
//! 2. 显式规则匹配，优先级 **deny > ask > allow**；同级按声明顺序取第一条（行为确定）；
//! 3. 未命中任何规则 → D9 默认策略（只读 Auto / 写 Ask / 不可逆 Ask）。
//!
//! **红线（PERM-14）**：
//! - 策略由设计者定义；配置中出现「允许模型/Agent 自行决定权限」的字段一律拒绝加载；
//! - `allow` 规则不得放行不可逆操作（`external_send` / `destructive`）；
//! - 即使绕过校验（[`Policy::from_rules_unchecked`]），运行时仍由引擎兜底为 Ask。
//!
//! ## TOML schema
//! ```toml
//! version = 1
//!
//! [[rule]]
//! id = "deny-etc-write"
//! effect = "deny"            # allow | ask | deny
//! reason = "禁止写入系统目录"
//! [rule.match]
//! tool = "fs_*"              # 工具名 glob（* 与 ?）
//! side_effects = ["write_local"]
//! min_risk = "low"           # 规则只在风险 >= min_risk 时命中
//! max_risk = "critical"
//! path_prefix = "/etc"       # 任一字符串参数以该前缀开头即命中
//! args = { command = "rm -rf *" }   # 参数点路径 -> glob
//!
//! [[risk_floor]]
//! id = "mcp-is-risky"
//! min_risk = "high"
//! [risk_floor.match]
//! tool = "mcp_*"
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

use agent_core::error::{AgentError, Result};
use agent_core::traits::permission::{
    DecisionSource, PermissionDecision, PermissionOutcome, default_decision,
};
use agent_core::traits::tool::{RiskLevel, SideEffect, ToolSource, ToolSpec};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::risk::{IRREVERSIBLE_MIN_RISK, RiskAssessment};

/// 当前策略 schema 版本。
pub const POLICY_SCHEMA_VERSION: u32 = 1;

/// 规则效果。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuleEffect {
    Allow,
    Ask,
    Deny,
}

impl RuleEffect {
    /// 优先级：deny(3) > ask(2) > allow(1)。
    pub fn priority(self) -> u8 {
        match self {
            Self::Deny => 3,
            Self::Ask => 2,
            Self::Allow => 1,
        }
    }

    pub fn to_decision(self) -> PermissionDecision {
        match self {
            Self::Allow => PermissionDecision::Auto,
            Self::Ask => PermissionDecision::Ask,
            Self::Deny => PermissionDecision::Deny,
        }
    }
}

/// 规则匹配条件（全部为 AND；未声明的条件视为不限制）。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuleMatch {
    /// 工具名 glob。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    /// 副作用白名单（空 = 不限制）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub side_effects: Vec<SideEffect>,
    /// 仅当生效风险 >= 该值时命中。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_risk: Option<RiskLevel>,
    /// 仅当生效风险 <= 该值时命中。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_risk: Option<RiskLevel>,
    /// 任一字符串参数（任意深度）以该路径前缀开头即命中。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path_prefix: Option<String>,
    /// 参数点路径（支持 `*` 与数字下标）→ glob。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub args: BTreeMap<String, String>,
}

impl RuleMatch {
    pub fn matches(&self, tool: &ToolSpec, arguments: &Value, risk: RiskLevel) -> bool {
        if let Some(pattern) = &self.tool
            && !glob_match(pattern, &tool.name)
        {
            return false;
        }
        if !self.side_effects.is_empty() && !self.side_effects.contains(&tool.side_effect) {
            return false;
        }
        if let Some(min) = self.min_risk
            && risk < min
        {
            return false;
        }
        if let Some(max) = self.max_risk
            && risk > max
        {
            return false;
        }
        if let Some(prefix) = &self.path_prefix {
            let mut strings = Vec::new();
            collect_strings(arguments, &mut strings);
            if !strings.iter().any(|s| path_prefix_matches(prefix, s)) {
                return false;
            }
        }
        for (path, pattern) in &self.args {
            let values = lookup_values(arguments, path);
            if values.is_empty() {
                return false;
            }
            if !values
                .iter()
                .any(|v| glob_match(pattern, &value_to_match_text(v)))
            {
                return false;
            }
        }
        true
    }
}

/// 显式规则。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    pub id: String,
    pub effect: RuleEffect,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(rename = "match")]
    pub matcher: RuleMatch,
}

impl Rule {
    pub fn new(id: impl Into<String>, effect: RuleEffect, matcher: RuleMatch) -> Self {
        Self {
            id: id.into(),
            effect,
            reason: None,
            matcher,
        }
    }

    pub fn with_reason(mut self, reason: impl Into<String>) -> Self {
        self.reason = Some(reason.into());
        self
    }

    pub fn to_outcome(&self) -> PermissionOutcome {
        let reason = self
            .reason
            .clone()
            .unwrap_or_else(|| format!("命中规则 `{}`（{:?}）", self.id, self.effect));
        PermissionOutcome {
            decision: self.effect.to_decision(),
            source: DecisionSource::Rule,
            reason,
            rule_id: Some(self.id.clone()),
        }
    }
}

/// 风险下限：把工具自报风险上调到 `min_risk`（PERM-03：自报低风险不可信）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RiskFloor {
    pub id: String,
    pub min_risk: RiskLevel,
    #[serde(rename = "match")]
    pub matcher: RuleMatch,
}

impl RiskFloor {
    pub fn new(id: impl Into<String>, min_risk: RiskLevel, matcher: RuleMatch) -> Self {
        Self {
            id: id.into(),
            min_risk,
            matcher,
        }
    }
}

fn default_version() -> u32 {
    POLICY_SCHEMA_VERSION
}

/// 权限策略（设计者定义，Agent 只读）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, rename = "rule")]
    pub rules: Vec<Rule>,
    #[serde(default, rename = "risk_floor")]
    pub risk_floors: Vec<RiskFloor>,
}

impl Default for Policy {
    fn default() -> Self {
        Self::empty()
    }
}

impl Policy {
    /// 空策略：全部落到 D9 默认策略。
    pub fn empty() -> Self {
        Self {
            version: POLICY_SCHEMA_VERSION,
            description: None,
            rules: Vec::new(),
            risk_floors: Vec::new(),
        }
    }

    /// **跳过校验**构造策略。仅用于测试/迁移：非法规则（例如放行不可逆操作）
    /// 仍会在运行时被引擎兜底为 Ask。
    pub fn from_rules_unchecked(rules: Vec<Rule>, risk_floors: Vec<RiskFloor>) -> Self {
        Self {
            version: POLICY_SCHEMA_VERSION,
            description: None,
            rules,
            risk_floors,
        }
    }

    /// 从 TOML 文本加载并校验（PERM-14）。校验失败返回 `AgentError::Config`，
    /// 消息中包含每个违规的字段路径与原因。
    pub fn from_toml_str(input: &str) -> Result<Self> {
        parse_policy_toml(input).map_err(PolicyRejection::into_agent_error)
    }

    /// 从文件加载并校验。
    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| {
            AgentError::config(format!("读取策略文件 `{}` 失败：{e}", path.display()))
                .with_code("policy.io")
        })?;
        Self::from_toml_str(&text)
    }

    /// 校验策略（PERM-14 红线）。返回全部违规项，便于测试与运维一次性修完。
    pub fn validate(&self) -> std::result::Result<(), Vec<PolicyViolation>> {
        let mut out = Vec::new();

        if self.version != POLICY_SCHEMA_VERSION {
            out.push(PolicyViolation::new(
                "version",
                format!(
                    "不支持的策略版本 {}（当前支持 {}）",
                    self.version, POLICY_SCHEMA_VERSION
                ),
            ));
        }

        let mut ids = BTreeSet::new();
        for (i, rule) in self.rules.iter().enumerate() {
            let base = format!("rule[{i}]");
            if rule.id.trim().is_empty() {
                out.push(PolicyViolation::new(
                    format!("{base}.id"),
                    "规则 ID 不能为空",
                ));
            } else if !ids.insert(rule.id.clone()) {
                out.push(PolicyViolation::new(
                    format!("{base}.id"),
                    format!("规则 ID `{}` 重复", rule.id),
                ));
            }

            if rule.effect == RuleEffect::Allow {
                if rule.matcher.side_effects.is_empty() {
                    out.push(PolicyViolation::new(
                        format!("{base}.match.side_effects"),
                        "allow 规则必须显式声明 side_effects，且不得包含不可逆副作用（PERM-14）",
                    ));
                } else if let Some(se) = rule
                    .matcher
                    .side_effects
                    .iter()
                    .find(|s| s.is_irreversible())
                {
                    out.push(PolicyViolation::new(
                        format!("{base}.match.side_effects"),
                        format!(
                            "不可逆副作用 `{se:?}` 永不 Auto：allow 规则不得放行（D9 / PERM-14）"
                        ),
                    ));
                }
                if rule.matcher.min_risk.is_some_and(|r| r >= RiskLevel::High) {
                    out.push(PolicyViolation::new(
                        format!("{base}.match.min_risk"),
                        "高风险（high/critical）强制 Ask，allow 规则不得覆盖（PERM-03）",
                    ));
                }
            }
        }

        let mut floor_ids = BTreeSet::new();
        for (i, floor) in self.risk_floors.iter().enumerate() {
            let base = format!("risk_floor[{i}]");
            if floor.id.trim().is_empty() {
                out.push(PolicyViolation::new(
                    format!("{base}.id"),
                    "risk_floor ID 不能为空",
                ));
            } else if !floor_ids.insert(floor.id.clone()) {
                out.push(PolicyViolation::new(
                    format!("{base}.id"),
                    format!("risk_floor ID `{}` 重复", floor.id),
                ));
            }
        }

        if out.is_empty() { Ok(()) } else { Err(out) }
    }

    /// 风险评估：工具自报风险 + `risk_floor` 上调；不可逆至少 `High`。
    pub fn assess_risk(&self, tool: &ToolSpec, arguments: &Value) -> RiskAssessment {
        let mut effective = tool.risk;
        let mut escalated_by = Vec::new();
        for floor in &self.risk_floors {
            if floor.matcher.matches(tool, arguments, tool.risk) && floor.min_risk > effective {
                effective = floor.min_risk;
                escalated_by.push(floor.id.clone());
            }
        }
        let irreversible = tool.is_irreversible();
        if irreversible && effective < IRREVERSIBLE_MIN_RISK {
            effective = IRREVERSIBLE_MIN_RISK;
        }
        RiskAssessment {
            declared: tool.risk,
            effective,
            escalated_by,
            irreversible,
        }
    }

    /// 全部命中的规则（按声明顺序）。
    pub fn matching_rules<'a>(
        &'a self,
        tool: &ToolSpec,
        arguments: &Value,
        risk: RiskLevel,
    ) -> Vec<&'a Rule> {
        self.rules
            .iter()
            .filter(|r| r.matcher.matches(tool, arguments, risk))
            .collect()
    }

    /// 优先级最高的命中规则：deny > ask > allow；同级取声明顺序第一条（确定性）。
    pub fn best_rule<'a>(
        &'a self,
        tool: &ToolSpec,
        arguments: &Value,
        risk: RiskLevel,
    ) -> Option<&'a Rule> {
        let mut best: Option<&Rule> = None;
        for rule in self.matching_rules(tool, arguments, risk) {
            let better = match best {
                None => true,
                Some(current) => rule.effect.priority() > current.effect.priority(),
            };
            if better {
                best = Some(rule);
            }
        }
        best
    }
}

/// D9 默认策略 + 来源可信度修正：MCP / 连接器工具即使只读也默认 Ask（TOOL-01 / CONN-02）。
pub fn default_policy_decision(tool: &ToolSpec) -> PermissionOutcome {
    let untrusted = matches!(
        tool.source,
        ToolSource::Mcp { .. } | ToolSource::Connector { .. }
    );
    if untrusted && !tool.is_irreversible() && tool.is_read_only() {
        return PermissionOutcome::ask(format!(
            "`{}` 来自不可信来源（{:?}），只读也需确认",
            tool.name, tool.source
        ))
        .with_rule("default.untrusted_source_ask");
    }
    default_decision(tool)
}

/// 策略违规项（字段路径 + 原因）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicyViolation {
    pub path: String,
    pub reason: String,
}

impl PolicyViolation {
    pub fn new(path: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            reason: reason.into(),
        }
    }
}

impl fmt::Display for PolicyViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.path, self.reason)
    }
}

/// 策略被拒绝（解析失败或违反红线）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyRejection {
    pub violations: Vec<PolicyViolation>,
}

impl PolicyRejection {
    pub fn single(path: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            violations: vec![PolicyViolation::new(path, reason)],
        }
    }

    pub fn into_agent_error(self) -> AgentError {
        let detail = self
            .violations
            .iter()
            .map(|v| format!("- {v}"))
            .collect::<Vec<_>>()
            .join("\n");
        AgentError::config(format!("权限策略被拒绝加载：\n{detail}"))
            .with_code("policy.rejected")
            .with_hint("策略由设计者定义：删除违规字段，或把不可逆操作改为 ask/deny")
    }
}

impl fmt::Display for PolicyRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for v in &self.violations {
            writeln!(f, "{v}")?;
        }
        Ok(())
    }
}

/// 解析并校验策略 TOML（返回全部违规项，便于测试精确断言）。
pub fn parse_policy_toml(input: &str) -> std::result::Result<Policy, PolicyRejection> {
    let raw: toml::Value = toml::from_str(input)
        .map_err(|e| PolicyRejection::single("toml", format!("TOML 解析失败：{e}")))?;

    let mut violations = Vec::new();
    scan_forbidden_keys(&raw, "", &mut violations);
    if !violations.is_empty() {
        return Err(PolicyRejection { violations });
    }

    let policy: Policy = toml::from_str(input)
        .map_err(|e| PolicyRejection::single("toml", format!("策略结构非法：{e}")))?;

    policy
        .validate()
        .map_err(|violations| PolicyRejection { violations })?;
    Ok(policy)
}

fn scan_forbidden_keys(value: &toml::Value, path: &str, out: &mut Vec<PolicyViolation>) {
    if let Some(table) = value.as_table() {
        for (key, child) in table {
            let child_path = if path.is_empty() {
                key.clone()
            } else {
                format!("{path}.{key}")
            };
            if let Some(reason) = forbidden_key_reason(key) {
                out.push(PolicyViolation::new(child_path.clone(), reason));
            }
            scan_forbidden_keys(child, &child_path, out);
        }
    } else if let Some(array) = value.as_array() {
        for (i, child) in array.iter().enumerate() {
            scan_forbidden_keys(child, &format!("{path}[{i}]"), out);
        }
    }
}

/// PERM-14：任何「让模型 / Agent 自行决定或修改权限」的字段都拒绝。
fn forbidden_key_reason(key: &str) -> Option<String> {
    let normalized: String = key
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    const ACTORS: [&str; 4] = ["model", "agent", "llm", "prompt"];
    const ACTIONS: [&str; 9] = [
        "decide",
        "decision",
        "approve",
        "override",
        "modify",
        "bypass",
        "autonomous",
        "autonomy",
        "self",
    ];
    if ACTORS.iter().any(|a| normalized.contains(a))
        && ACTIONS.iter().any(|a| normalized.contains(a))
    {
        return Some(
            "策略不得允许模型/Agent 自行决定或修改权限（PERM-14 红线：策略由设计者定义）"
                .to_string(),
        );
    }
    if normalized.contains("irreversible")
        && (normalized.contains("auto") || normalized.contains("allow"))
    {
        return Some("不可逆操作永不 Auto（D9 / PERM-14）".to_string());
    }
    None
}

// ── 匹配工具 ────────────────────────────────────────────────────────────────

/// 极简 glob：`*` 匹配任意长度，`?` 匹配单字符，区分大小写。
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star: Option<usize> = None;
    let mut mark = 0usize;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            mark = ti;
            pi += 1;
        } else if let Some(s) = star {
            pi = s + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn path_prefix_matches(prefix: &str, text: &str) -> bool {
    let p = prefix.trim_end_matches('/');
    if p.is_empty() {
        return text.starts_with('/');
    }
    text == p || text.starts_with(&format!("{p}/"))
}

fn collect_strings<'a>(value: &'a Value, out: &mut Vec<&'a str>) {
    match value {
        Value::String(s) => out.push(s.as_str()),
        Value::Array(items) => {
            for item in items {
                collect_strings(item, out);
            }
        }
        Value::Object(map) => {
            for item in map.values() {
                collect_strings(item, out);
            }
        }
        _ => {}
    }
}

fn lookup_values<'a>(value: &'a Value, path: &str) -> Vec<&'a Value> {
    let mut current = vec![value];
    for segment in path.split('.') {
        let mut next = Vec::new();
        for item in current {
            match item {
                Value::Object(map) => {
                    if segment == "*" {
                        next.extend(map.values());
                    } else if let Some(found) = map.get(segment) {
                        next.push(found);
                    }
                }
                Value::Array(items) => {
                    if segment == "*" {
                        next.extend(items.iter());
                    } else if let Ok(index) = segment.parse::<usize>()
                        && let Some(found) = items.get(index)
                    {
                        next.push(found);
                    }
                }
                _ => {}
            }
        }
        current = next;
    }
    current
}

fn value_to_match_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::traits::tool::{external_send_spec, read_only_spec, write_spec};

    fn matcher(tool: &str) -> RuleMatch {
        RuleMatch {
            tool: Some(tool.to_string()),
            ..RuleMatch::default()
        }
    }

    #[test]
    fn glob_basics() {
        assert!(glob_match("fs_*", "fs_read"));
        assert!(glob_match("*", "anything"));
        assert!(glob_match("fs_?ead", "fs_read"));
        assert!(!glob_match("fs_*", "shell_exec"));
        assert!(glob_match("rm -rf *", "rm -rf /"));
        assert!(!glob_match("rm -rf *", "ls -la"));
        assert!(glob_match("a*b*c", "axxbyyc"));
        assert!(!glob_match("a*b*c", "axxbyy"));
    }

    #[test]
    fn path_prefix_respects_boundaries() {
        assert!(path_prefix_matches("/etc", "/etc/passwd"));
        assert!(path_prefix_matches("/etc", "/etc"));
        assert!(path_prefix_matches("/etc/", "/etc/passwd"));
        assert!(!path_prefix_matches("/etc", "/etcfoo/passwd"));
        assert!(path_prefix_matches("/", "/anything"));
    }

    #[test]
    fn rule_matches_by_tool_side_effect_and_args() {
        let rule = Rule::new("r", RuleEffect::Deny, matcher("shell_*")).with_reason("no shell");
        let tool = write_spec("shell_exec", "");
        assert!(rule.matcher.matches(&tool, &Value::Null, RiskLevel::Medium));
        assert!(!rule.matcher.matches(
            &write_spec("fs_write", ""),
            &Value::Null,
            RiskLevel::Medium
        ));

        let mut m = RuleMatch::default();
        m.args.insert("command".into(), "rm -rf *".into());
        let r = Rule::new("r2", RuleEffect::Deny, m);
        assert!(r.matcher.matches(
            &tool,
            &serde_json::json!({"command": "rm -rf /tmp"}),
            RiskLevel::High
        ));
        assert!(!r.matcher.matches(
            &tool,
            &serde_json::json!({"command": "ls"}),
            RiskLevel::High
        ));
    }

    #[test]
    fn args_lookup_supports_wildcards_and_indexes() {
        let args = serde_json::json!({"items": [{"path": "/etc/a"}, {"path": "/tmp/b"}]});
        let values = lookup_values(&args, "items.*.path");
        assert_eq!(values.len(), 2);
        assert_eq!(lookup_values(&args, "items.0.path").len(), 1);
        assert!(lookup_values(&args, "missing.key").is_empty());
    }

    #[test]
    fn priority_is_deny_then_ask_then_allow() {
        let allow = Rule::new("a", RuleEffect::Allow, {
            let mut m = matcher("fs_*");
            m.side_effects = vec![SideEffect::ReadLocal];
            m
        });
        let ask = Rule::new("k", RuleEffect::Ask, matcher("fs_*"));
        let deny = Rule::new("d", RuleEffect::Deny, matcher("fs_*"));
        let policy = Policy::from_rules_unchecked(vec![allow, ask, deny], vec![]);
        let tool = read_only_spec("fs_read", "");
        let best = policy
            .best_rule(&tool, &Value::Null, RiskLevel::Low)
            .expect("hit");
        assert_eq!(best.id, "d");

        let policy2 = Policy::from_rules_unchecked(
            vec![
                Rule::new("k", RuleEffect::Ask, matcher("fs_*")),
                Rule::new("a", RuleEffect::Allow, {
                    let mut m = matcher("fs_*");
                    m.side_effects = vec![SideEffect::ReadLocal];
                    m
                }),
            ],
            vec![],
        );
        assert_eq!(
            policy2
                .best_rule(&tool, &Value::Null, RiskLevel::Low)
                .expect("hit")
                .id,
            "k"
        );
    }

    #[test]
    fn same_priority_keeps_declaration_order() {
        let policy = Policy::from_rules_unchecked(
            vec![
                Rule::new("first", RuleEffect::Deny, matcher("fs_*")),
                Rule::new("second", RuleEffect::Deny, matcher("fs_*")),
            ],
            vec![],
        );
        let tool = read_only_spec("fs_read", "");
        assert_eq!(
            policy
                .best_rule(&tool, &Value::Null, RiskLevel::Low)
                .expect("hit")
                .id,
            "first"
        );
    }

    #[test]
    fn risk_floor_escalates_declared_risk() {
        let policy = Policy::from_rules_unchecked(
            vec![],
            vec![RiskFloor::new(
                "mcp-high",
                RiskLevel::High,
                matcher("mcp_*"),
            )],
        );
        let mut tool = read_only_spec("mcp_search", "");
        tool.risk = RiskLevel::Safe;
        let a = policy.assess_risk(&tool, &Value::Null);
        assert_eq!(a.effective, RiskLevel::High);
        assert_eq!(a.escalated_by, vec!["mcp-high".to_string()]);
        assert!(a.forces_ask());
    }

    #[test]
    fn irreversible_is_at_least_high_risk() {
        let policy = Policy::empty();
        let mut tool = external_send_spec("send", "");
        tool.risk = RiskLevel::Low;
        let a = policy.assess_risk(&tool, &Value::Null);
        assert_eq!(a.effective, IRREVERSIBLE_MIN_RISK);
        assert!(a.irreversible);
    }

    #[test]
    fn default_policy_asks_for_untrusted_read_only_tools() {
        let mut tool = read_only_spec("mcp_read", "");
        tool.source = ToolSource::Mcp {
            server: "srv".into(),
        };
        let out = default_policy_decision(&tool);
        assert_eq!(out.decision, PermissionDecision::Ask);
        assert_eq!(out.rule_id.as_deref(), Some("default.untrusted_source_ask"));

        let builtin = read_only_spec("fs_read", "");
        assert_eq!(
            default_policy_decision(&builtin).decision,
            PermissionDecision::Auto
        );
    }

    #[test]
    fn validation_rejects_allow_for_irreversible() {
        let bad = Rule::new("x", RuleEffect::Allow, {
            let mut m = matcher("*");
            m.side_effects = vec![SideEffect::ExternalSend];
            m
        });
        let policy = Policy::from_rules_unchecked(vec![bad], vec![]);
        let violations = policy.validate().expect_err("must reject");
        assert_eq!(violations[0].path, "rule[0].match.side_effects");
        assert!(violations[0].reason.contains("永不 Auto"));
    }

    #[test]
    fn validation_rejects_allow_without_side_effects() {
        let policy = Policy::from_rules_unchecked(
            vec![Rule::new("x", RuleEffect::Allow, matcher("*"))],
            vec![],
        );
        let violations = policy.validate().expect_err("must reject");
        assert!(violations[0].reason.contains("必须显式声明 side_effects"));
    }

    #[test]
    fn validation_rejects_duplicate_ids_and_bad_version() {
        let policy = Policy {
            version: 99,
            description: None,
            rules: vec![
                Rule::new("dup", RuleEffect::Deny, matcher("a")),
                Rule::new("dup", RuleEffect::Deny, matcher("b")),
            ],
            risk_floors: vec![],
        };
        let violations = policy.validate().expect_err("must reject");
        assert!(violations.iter().any(|v| v.path == "version"));
        assert!(violations.iter().any(|v| v.path == "rule[1].id"));
    }

    #[test]
    fn toml_roundtrip_and_forbidden_keys() {
        let ok = r#"
version = 1

[[rule]]
id = "deny-etc"
effect = "deny"
reason = "no"
[rule.match]
tool = "fs_*"
side_effects = ["write_local"]
path_prefix = "/etc"
"#;
        let policy = Policy::from_toml_str(ok).expect("valid policy");
        assert_eq!(policy.rules.len(), 1);
        assert_eq!(
            policy.rules[0].matcher.side_effects,
            vec![SideEffect::WriteLocal]
        );

        let bad = r#"
version = 1
allow_agent_self_decision = true
"#;
        let rejection = parse_policy_toml(bad).expect_err("must reject");
        assert_eq!(rejection.violations[0].path, "allow_agent_self_decision");
        assert!(rejection.violations[0].reason.contains("PERM-14"));

        let err = Policy::from_toml_str(bad).expect_err("must reject");
        assert_eq!(err.code(), "config");
        assert!(err.user_message().contains("allow_agent_self_decision"));
    }

    #[test]
    fn unknown_field_is_rejected() {
        let bad = r#"
version = 1
[[rule]]
id = "r"
effect = "deny"
[rule.match]
tool = "fs_*"
unexpected = 1
"#;
        let rejection = parse_policy_toml(bad).expect_err("unknown field must be rejected");
        assert!(rejection.violations[0].reason.contains("unexpected"));
    }

    #[test]
    fn nested_forbidden_key_path_is_precise() {
        let bad = r#"
version = 1
[[rule]]
id = "r"
effect = "ask"
[rule.match]
tool = "fs_*"
"#;
        // 合法策略：确认没有误报
        assert!(parse_policy_toml(bad).is_ok());

        let bad2 = r#"
version = 1
[[rule]]
id = "r"
effect = "ask"
model_decides = true
[rule.match]
tool = "fs_*"
"#;
        let rejection = parse_policy_toml(bad2).expect_err("must reject");
        assert_eq!(rejection.violations[0].path, "rule[0].model_decides");
    }
}
