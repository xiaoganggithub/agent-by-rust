//! 配置 schema 描述（CFG-01 未知字段 / 类型校验 + CFG-06 文档生成的唯一来源）。
//!
//! serde 的 `deny_unknown_fields` 只报「unknown field `x`」，不带字段路径；
//! 本模块用一份与 [`crate::schema`] 一一对应的声明式描述，在**每一层**上做
//! 路径级未知字段与类型检查，并给出合法字段清单。
//!
//! 漂移防护：`spec_matches_default_config` 测试会把 [`crate::schema::Config::default`]
//! 的序列化结果与本描述逐路径比对，字段增删不同步即测试失败。

use crate::error::{ConfigIssue, codes, short};

/// 期望的 TOML 值类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Bool,
    Int,
    /// 接受 integer（自动提升为 float）。
    Float,
    Str,
    Array,
    Table,
    Any,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Int => "integer",
            Self::Float => "float",
            Self::Str => "string",
            Self::Array => "array",
            Self::Table => "table",
            Self::Any => "any",
        }
    }
}

/// schema 节点。
#[derive(Debug, Clone, Copy)]
pub enum Node {
    /// 标量叶子。
    Leaf(Kind),
    /// 固定字段的表。
    Table(&'static [Field]),
    /// 表数组（`[[x]]`）。
    ArrayOfTables(&'static [Field]),
    /// 标量数组。
    Array(Kind),
    /// 任意键的表，值为标量。
    Map(Kind),
    /// 内部标签枚举（`#[serde(tag = "...")]`）。
    Tagged {
        tag: &'static str,
        variants: &'static [(&'static str, &'static [Field])],
    },
}

/// 一个字段。
#[derive(Debug, Clone, Copy)]
pub struct Field {
    pub name: &'static str,
    pub node: Node,
}

impl Field {
    pub const fn new(name: &'static str, node: Node) -> Self {
        Self { name, node }
    }
}

// ── 声明式 schema（与 schema.rs 严格对应）─────────────────────────────────

const THINKING: &[Field] = &[
    Field::new("enabled", Node::Leaf(Kind::Bool)),
    Field::new("effort", Node::Leaf(Kind::Str)),
];

const LLM: &[Field] = &[
    Field::new("provider", Node::Leaf(Kind::Str)),
    Field::new("model", Node::Leaf(Kind::Str)),
    Field::new("base_url", Node::Leaf(Kind::Str)),
    Field::new("strict_tools", Node::Leaf(Kind::Bool)),
    Field::new("thinking", Node::Table(THINKING)),
    Field::new("temperature", Node::Leaf(Kind::Float)),
    Field::new("top_p", Node::Leaf(Kind::Float)),
    Field::new("presence_penalty", Node::Leaf(Kind::Float)),
    Field::new("frequency_penalty", Node::Leaf(Kind::Float)),
    Field::new("max_output_tokens", Node::Leaf(Kind::Int)),
    Field::new("stream", Node::Leaf(Kind::Bool)),
    Field::new("user_id", Node::Leaf(Kind::Str)),
];

const REQUEST: &[Field] = &[
    Field::new("timeout_ms", Node::Leaf(Kind::Int)),
    Field::new("connect_timeout_ms", Node::Leaf(Kind::Int)),
    Field::new("stream_idle_timeout_ms", Node::Leaf(Kind::Int)),
    Field::new("max_retries", Node::Leaf(Kind::Int)),
    Field::new("retry_initial_backoff_ms", Node::Leaf(Kind::Int)),
    Field::new("retry_max_backoff_ms", Node::Leaf(Kind::Int)),
];

const BUDGET: &[Field] = &[
    Field::new("max_cost_cny", Node::Leaf(Kind::Float)),
    Field::new("max_tokens", Node::Leaf(Kind::Int)),
    Field::new("max_steps", Node::Leaf(Kind::Int)),
    Field::new("max_duration_ms", Node::Leaf(Kind::Int)),
];

const LIMITS: &[Field] = &[
    Field::new("max_concurrency", Node::Leaf(Kind::Int)),
    Field::new("qps", Node::Leaf(Kind::Int)),
    Field::new("budget", Node::Table(BUDGET)),
];

const CONTEXT: &[Field] = &[
    Field::new("max_input_tokens", Node::Leaf(Kind::Int)),
    Field::new("reserve_output_tokens", Node::Leaf(Kind::Int)),
    Field::new("compaction_trigger_ratio", Node::Leaf(Kind::Float)),
    Field::new("keep_recent_turns", Node::Leaf(Kind::Int)),
    Field::new("stable_prefix", Node::Leaf(Kind::Bool)),
];

const TOOLS: &[Field] = &[
    Field::new("enabled", Node::Leaf(Kind::Bool)),
    Field::new("parallel_tool_calls", Node::Leaf(Kind::Bool)),
    Field::new("deferred_loading", Node::Leaf(Kind::Bool)),
    Field::new("max_tool_result_bytes", Node::Leaf(Kind::Int)),
    Field::new("tool_timeout_ms", Node::Leaf(Kind::Int)),
    Field::new("max_iterations", Node::Leaf(Kind::Int)),
];

const PERMISSION_RULE: &[Field] = &[
    Field::new("tool", Node::Leaf(Kind::Str)),
    Field::new("side_effect", Node::Leaf(Kind::Str)),
    Field::new("decision", Node::Leaf(Kind::Str)),
];

const PERMISSIONS: &[Field] = &[
    Field::new("mode", Node::Leaf(Kind::Str)),
    Field::new("ask_timeout_ms", Node::Leaf(Kind::Int)),
    Field::new("allow_session_grant", Node::Leaf(Kind::Bool)),
    Field::new("rules", Node::ArrayOfTables(PERMISSION_RULE)),
];

const TELEMETRY: &[Field] = &[
    Field::new("enabled", Node::Leaf(Kind::Bool)),
    Field::new("log_level", Node::Leaf(Kind::Str)),
    Field::new("persist_events", Node::Leaf(Kind::Bool)),
    Field::new("redaction", Node::Leaf(Kind::Str)),
    Field::new("jsonl_path", Node::Leaf(Kind::Str)),
    Field::new("max_payload_bytes", Node::Leaf(Kind::Int)),
];

const SECRET_ENV: &[Field] = &[Field::new("var", Node::Leaf(Kind::Str))];
const SECRET_KEYRING: &[Field] = &[
    Field::new("service", Node::Leaf(Kind::Str)),
    Field::new("account", Node::Leaf(Kind::Str)),
];
const SECRET_COMMAND: &[Field] = &[Field::new("argv", Node::Array(Kind::Str))];

const SECRETS: &[Field] = &[
    Field::new(
        "api_key",
        Node::Tagged {
            tag: "kind",
            variants: &[
                ("env", SECRET_ENV),
                ("keyring", SECRET_KEYRING),
                ("command", SECRET_COMMAND),
            ],
        },
    ),
    Field::new("allow_plaintext", Node::Leaf(Kind::Bool)),
];

const TOKEN_PRICE: &[Field] = &[
    Field::new("input_miss", Node::Leaf(Kind::Int)),
    Field::new("input_hit", Node::Leaf(Kind::Int)),
    Field::new("output", Node::Leaf(Kind::Int)),
];

const PRICE_OVERRIDE: &[Field] = &[
    Field::new("model", Node::Leaf(Kind::Str)),
    Field::new("peak", Node::Table(TOKEN_PRICE)),
    Field::new("off_peak", Node::Table(TOKEN_PRICE)),
    Field::new("effective_from", Node::Leaf(Kind::Str)),
];

const PRICING: &[Field] = &[
    Field::new("use_placeholder_prices", Node::Leaf(Kind::Bool)),
    Field::new("overrides", Node::ArrayOfTables(PRICE_OVERRIDE)),
    Field::new("surcharges", Node::Map(Kind::Int)),
];

/// 根 schema。
pub const ROOT: &[Field] = &[
    Field::new("schema_version", Node::Leaf(Kind::Int)),
    Field::new("llm", Node::Table(LLM)),
    Field::new("request", Node::Table(REQUEST)),
    Field::new("limits", Node::Table(LIMITS)),
    Field::new("context", Node::Table(CONTEXT)),
    Field::new("tools", Node::Table(TOOLS)),
    Field::new("permissions", Node::Table(PERMISSIONS)),
    Field::new("telemetry", Node::Table(TELEMETRY)),
    Field::new("secrets", Node::Table(SECRETS)),
    Field::new("pricing", Node::Table(PRICING)),
];

/// 按点分路径查找节点（数组下标写作 `name[0]`）。
pub fn find(path: &str) -> Option<Node> {
    let mut fields: &'static [Field] = ROOT;
    let segments: Vec<&str> = path.split('.').collect();
    let mut node: Option<Node> = None;
    for (pos, segment) in segments.iter().enumerate() {
        let (name, index) = match segment.split_once('[') {
            Some((n, rest)) => (n, rest.trim_end_matches(']').parse::<usize>().ok()),
            None => (*segment, None),
        };
        let field = fields.iter().find(|f| f.name == name)?;
        node = Some(field.node);
        let is_last = pos + 1 == segments.len();
        match field.node {
            Node::Table(inner) => {
                if index.is_some() {
                    return None;
                }
                fields = inner;
            }
            Node::ArrayOfTables(inner) => {
                if index.is_none() {
                    return None;
                }
                fields = inner;
            }
            // 叶子节点合法路径终点：返回其类型而不是直接 None。
            Node::Tagged { .. } | Node::Leaf(_) | Node::Array(_) | Node::Map(_) => {
                if is_last {
                    return node;
                }
                return None;
            }
        }
    }
    node
}

/// 列出 schema 中的全部叶子路径（用于文档生成与漂移测试）。
pub fn leaf_paths() -> Vec<String> {
    let mut out = Vec::new();
    for field in ROOT {
        collect_paths(field.name, field.node, &mut out);
    }
    out.sort();
    out
}

fn collect_paths(prefix: &str, node: Node, out: &mut Vec<String>) {
    match node {
        Node::Leaf(_) | Node::Array(_) | Node::Map(_) => out.push(prefix.to_string()),
        Node::Table(fields) => {
            for f in fields {
                collect_paths(&format!("{prefix}.{}", f.name), f.node, out);
            }
        }
        Node::ArrayOfTables(fields) => {
            for f in fields {
                collect_paths(&format!("{prefix}[].{}", f.name), f.node, out);
            }
        }
        Node::Tagged { variants, .. } => {
            for (variant, fields) in variants {
                for f in *fields {
                    collect_paths(&format!("{prefix}[{variant}].{}", f.name), f.node, out);
                }
            }
        }
    }
}

/// 对一层 TOML 表做未知字段与类型检查。
pub fn check_table(table: &toml::Table, prefix: &str, issues: &mut Vec<ConfigIssue>) {
    check_fields(table, ROOT, prefix, issues);
}

fn join(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

fn known_names(fields: &[Field]) -> String {
    let mut names: Vec<&str> = fields.iter().map(|f| f.name).collect();
    names.sort_unstable();
    names.join(", ")
}

fn check_fields(
    table: &toml::Table,
    fields: &'static [Field],
    prefix: &str,
    issues: &mut Vec<ConfigIssue>,
) {
    for (key, value) in table.iter() {
        let path = join(prefix, key);
        let Some(field) = fields.iter().find(|f| f.name == key) else {
            issues.push(ConfigIssue::error(
                codes::UNKNOWN_FIELD,
                path,
                short(format!("{value:?}")),
                format!("合法字段：{}", known_names(fields)),
                format!("未知字段 `{key}`（拼写错误或该字段已废弃）"),
            ));
            continue;
        };
        check_value(&path, value, field.node, issues);
    }
}

fn type_issue(path: &str, value: &toml::Value, expected: &str) -> ConfigIssue {
    ConfigIssue::error(
        codes::TYPE_MISMATCH,
        path,
        format!("{} = {}", value_type(value), short(format!("{value:?}"))),
        expected.to_string(),
        format!("字段类型不符：期望 {expected}"),
    )
}

fn value_type(value: &toml::Value) -> &'static str {
    match value {
        toml::Value::String(_) => "string",
        toml::Value::Integer(_) => "integer",
        toml::Value::Float(_) => "float",
        toml::Value::Boolean(_) => "boolean",
        toml::Value::Datetime(_) => "datetime",
        toml::Value::Array(_) => "array",
        toml::Value::Table(_) => "table",
    }
}

fn kind_ok(kind: Kind, value: &toml::Value) -> bool {
    match (kind, value) {
        (Kind::Any, _) => true,
        (Kind::Bool, toml::Value::Boolean(_)) => true,
        (Kind::Int, toml::Value::Integer(_)) => true,
        (Kind::Float, toml::Value::Float(_) | toml::Value::Integer(_)) => true,
        (Kind::Str, toml::Value::String(_)) => true,
        (Kind::Array, toml::Value::Array(_)) => true,
        (Kind::Table, toml::Value::Table(_)) => true,
        _ => false,
    }
}

fn check_value(path: &str, value: &toml::Value, node: Node, issues: &mut Vec<ConfigIssue>) {
    match node {
        Node::Leaf(kind) => {
            if !kind_ok(kind, value) {
                issues.push(type_issue(path, value, kind.name()));
            }
        }
        Node::Array(kind) => match value {
            toml::Value::Array(items) => {
                for (i, item) in items.iter().enumerate() {
                    if !kind_ok(kind, item) {
                        issues.push(type_issue(&format!("{path}[{i}]"), item, kind.name()));
                    }
                }
            }
            other => issues.push(type_issue(path, other, "array")),
        },
        Node::Map(kind) => match value {
            toml::Value::Table(inner) => {
                for (k, v) in inner.iter() {
                    if !kind_ok(kind, v) {
                        issues.push(type_issue(&join(path, k), v, kind.name()));
                    }
                }
            }
            other => issues.push(type_issue(path, other, "table")),
        },
        Node::Table(fields) => match value {
            toml::Value::Table(inner) => check_fields(inner, fields, path, issues),
            other => issues.push(type_issue(path, other, "table")),
        },
        Node::ArrayOfTables(fields) => match value {
            toml::Value::Array(items) => {
                for (i, item) in items.iter().enumerate() {
                    match item {
                        toml::Value::Table(inner) => {
                            check_fields(inner, fields, &format!("{path}[{i}]"), issues)
                        }
                        other => issues.push(type_issue(&format!("{path}[{i}]"), other, "table")),
                    }
                }
            }
            other => issues.push(type_issue(path, other, "array of tables")),
        },
        Node::Tagged { tag, variants } => match value {
            toml::Value::Table(inner) => {
                let Some(tag_value) = inner.get(tag) else {
                    issues.push(ConfigIssue::error(
                        codes::TYPE_MISMATCH,
                        path,
                        short(format!("{value:?}")),
                        format!("必须包含 `{tag}` 字段，取值：{}", variant_names(variants)),
                        format!("缺少内部标签字段 `{tag}`"),
                    ));
                    return;
                };
                let toml::Value::String(tag_str) = tag_value else {
                    issues.push(type_issue(&join(path, tag), tag_value, "string"));
                    return;
                };
                let Some((_, fields)) = variants.iter().find(|(name, _)| name == tag_str) else {
                    issues.push(ConfigIssue::error(
                        codes::TYPE_MISMATCH,
                        join(path, tag),
                        short(tag_str.clone()),
                        format!("合法取值：{}", variant_names(variants)),
                        format!("未知取值 `{tag_str}`"),
                    ));
                    return;
                };
                let mut scoped: Vec<ConfigIssue> = Vec::new();
                for (key, v) in inner.iter() {
                    if key == tag {
                        continue;
                    }
                    let sub = join(path, key);
                    match fields.iter().find(|f| f.name == key) {
                        Some(field) => check_value(&sub, v, field.node, &mut scoped),
                        None => scoped.push(ConfigIssue::error(
                            codes::UNKNOWN_FIELD,
                            sub,
                            short(format!("{v:?}")),
                            format!("合法字段：{}", known_names(fields)),
                            format!("变体 `{tag_str}` 不接受字段 `{key}`"),
                        )),
                    }
                }
                issues.append(&mut scoped);
            }
            other => issues.push(type_issue(path, other, "table")),
        },
    }
}

fn variant_names(variants: &[(&str, &'static [Field])]) -> String {
    let mut names: Vec<&str> = variants.iter().map(|(n, _)| *n).collect();
    names.sort_unstable();
    names.join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_navigates_tables_and_arrays() {
        assert!(matches!(
            find("llm.temperature"),
            Some(Node::Leaf(Kind::Float))
        ));
        assert!(matches!(
            find("permissions.rules[0].decision"),
            Some(Node::Leaf(Kind::Str))
        ));
        assert!(find("llm.nope").is_none());
        assert!(find("permissions.rules.decision").is_none());
    }

    #[test]
    fn leaf_paths_are_unique_and_sorted() {
        let paths = leaf_paths();
        let mut dedup = paths.clone();
        dedup.dedup();
        assert_eq!(paths, dedup);
        assert!(paths.contains(&"llm.thinking.effort".to_string()));
        assert!(paths.contains(&"pricing.overrides[].peak.input_hit".to_string()));
        assert!(paths.contains(&"secrets.api_key[command].argv".to_string()));
    }

    #[test]
    fn spec_matches_specimen_config() {
        // 漂移防护：把数组字段填满的标本配置序列化后，叶子路径集合必须与 schema 描述完全一致。
        // 注意：Node::Map 的键是动态的（如 `pricing.surcharges.<任意计费项>`），
        // schema 只描述到 `pricing.surcharges`，因此比对时要折叠动态键。
        let mut cfg = crate::schema::Config::default();
        cfg.permissions.rules = vec![crate::schema::PermissionRule {
            tool: "fs_write".to_string(),
            side_effect: agent_core::traits::tool::SideEffect::WriteLocal,
            decision: crate::schema::PermissionMode::Ask,
        }];
        cfg.pricing.overrides = vec![crate::schema::PriceOverride {
            model: "deepseek-flash".to_string(),
            peak: crate::schema::TokenPriceSpec {
                input_miss: 1,
                input_hit: 1,
                output: 1,
            },
            off_peak: crate::schema::TokenPriceSpec {
                input_miss: 1,
                input_hit: 1,
                output: 1,
            },
            effective_from: "2026-01-01".to_string(),
        }];
        cfg.pricing
            .surcharges
            .insert("search".to_string(), 5_000_000);

        let json = serde_json::to_value(&cfg).expect("serialize specimen config");
        let mut actual = Vec::new();
        collect_json_paths("", &json, &mut actual);
        // Node::Map 的动态子键折叠到父路径，才能与 schema 的 leaf path 对齐。
        actual = actual
            .into_iter()
            .map(|p| {
                if let Some(parent) = p.strip_prefix("pricing.surcharges.") {
                    if !parent.contains('.') {
                        return "pricing.surcharges".to_string();
                    }
                }
                p
            })
            .collect();
        actual.retain(|p| !p.starts_with("secrets.api_key"));
        actual.sort();
        actual.dedup();

        let mut expected = leaf_paths();
        expected.retain(|p| !p.starts_with("secrets.api_key"));
        assert_eq!(actual, expected, "schema.rs 与 spec.rs 出现漂移");
    }

    #[test]
    fn every_secret_ref_variant_is_covered() {
        let cases = [
            "kind = \"env\"\nvar = \"DEEPSEEK_API_KEY\"",
            "kind = \"keyring\"\nservice = \"agent-by-rust\"\naccount = \"deepseek\"",
            "kind = \"command\"\nargv = [\"op\", \"read\", \"op://x\"]",
        ];
        for case in cases {
            let text = format!("[secrets.api_key]\n{case}\n");
            let table: toml::Table = toml::from_str(&text).expect("parse");
            let mut issues = Vec::new();
            check_table(&table, "", &mut issues);
            assert!(
                issues.is_empty(),
                "变体未被 spec 覆盖：{case} -> {issues:?}"
            );
        }
    }

    fn collect_json_paths(prefix: &str, v: &serde_json::Value, out: &mut Vec<String>) {
        match v {
            serde_json::Value::Object(map) => {
                if map.is_empty() {
                    out.push(prefix.to_string());
                    return;
                }
                for (k, val) in map {
                    let p = if prefix.is_empty() {
                        k.clone()
                    } else {
                        format!("{prefix}.{k}")
                    };
                    collect_json_paths(&p, val, out);
                }
            }
            serde_json::Value::Array(items) => {
                let all_objects =
                    !items.is_empty() && items.iter().all(|i| i.is_object() || i.is_array());
                if all_objects {
                    for item in items {
                        collect_json_paths(&format!("{prefix}[]"), item, out);
                    }
                } else {
                    out.push(prefix.to_string());
                }
            }
            _ => out.push(prefix.to_string()),
        }
    }
}
