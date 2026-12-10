//! TOOL-02 参数校验：基于 JSON Schema（Draft 2020-12 子集）的执行前拦截。
//!
//! 设计目标：**错误信息面向模型**，而不是面向人类堆栈。每条问题都带
//! 字段路径 + 期望 + 实际 + `hint`，以便回灌模型自愈。
//!
//! 支持的关键字：`type`（含数组形式）、`required`、`properties`、`additionalProperties`、
//! `items`、`enum`、`const`、`minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum`、
//! `minLength`/`maxLength`/`pattern`、`minItems`/`maxItems`/`uniqueItems`、
//! `allOf`/`anyOf`/`oneOf`、`$ref`（`#/...` 本地指针）、`default`（默认值填充）。
//!
//! 错误统一用 [`AgentError::Tool`]（`code = tool.invalid_argument`）返回：
//! `InvalidArgument` 变体没有 `ErrorDetail`，无法携带 `hint`，而 `hint` 是模型自愈的关键。

use agent_core::error::{AgentError, Result};
use agent_core::traits::tool::ToolSpec;
use serde::Serialize;
use serde_json::{Map, Value};

/// 单次校验最多回显的问题条数（避免错误信息本身撑爆上下文）。
pub const MAX_REPORTED_ISSUES: usize = 8;
/// 递归深度上限（防 `$ref` 环）。
const MAX_DEPTH: usize = 32;

/// 一条可操作的校验问题。
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ValidationIssue {
    /// 字段路径，如 `arguments.path`、`arguments.argv[0]`。
    pub path: String,
    /// 期望（类型/枚举/范围）。
    pub expected: String,
    /// 实际（类型 + 短预览）。
    pub actual: String,
    /// 面向模型的可操作建议。
    pub hint: String,
    /// 完整消息（`path` + expected + actual）。
    pub message: String,
}

impl ValidationIssue {
    fn new(
        path: impl Into<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
        hint: impl Into<String>,
    ) -> Self {
        let path = path.into();
        let expected = expected.into();
        let actual = actual.into();
        let hint = hint.into();
        let message = format!("`{path}` 期望 {expected}，实际 {actual}");
        Self {
            path,
            expected,
            actual,
            hint,
            message,
        }
    }
}

/// JSON 值类型名（与 `agent-core` 的判定保持一致）。
pub fn json_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// 值的短预览（截断，避免把大参数塞进错误信息）。
fn preview(v: &Value) -> String {
    let raw = match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    let mut out = String::new();
    for (i, ch) in raw.chars().enumerate() {
        if i >= 40 {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    format!("{}（{out}）", json_type_name(v))
}

fn type_matches(expected: &str, v: &Value) -> bool {
    match expected {
        "string" => v.is_string(),
        "number" => v.is_number(),
        // 严格 integer：3.0 这类浮点不算，避免模型靠运气蒙对
        "integer" => v.as_i64().is_some() || v.as_u64().is_some(),
        "boolean" => v.is_boolean(),
        "array" => v.is_array(),
        "object" => v.is_object(),
        "null" => v.is_null(),
        _ => true,
    }
}

/// 解析本地 `$ref`（`#/...` JSON Pointer）。
fn resolve_ref<'a>(root: &'a Value, schema: &Value) -> Option<&'a Value> {
    let pointer = schema.get("$ref")?.as_str()?;
    let pointer = pointer.strip_prefix('#')?;
    if pointer.is_empty() {
        return Some(root);
    }
    root.pointer(pointer)
}

fn effective_schema<'a>(root: &'a Value, schema: &'a Value) -> &'a Value {
    match resolve_ref(root, schema) {
        Some(target) => target,
        None => schema,
    }
}

/// 收集全部校验问题（不短路，便于一次性把问题回灌模型）。
pub fn collect_issues(schema: &Value, instance: &Value) -> Vec<ValidationIssue> {
    let mut out = Vec::new();
    validate_node(schema, schema, instance, "arguments", 0, &mut out);
    out
}

/// 校验并返回首条问题对应的错误。
pub fn validate_schema(schema: &Value, instance: &Value) -> Result<()> {
    let issues = collect_issues(schema, instance);
    if issues.is_empty() {
        return Ok(());
    }
    Err(issues_to_error("schema", schema, &issues))
}

/// 校验工具入参；通过时返回**已填充默认值**的参数。
pub fn validate_spec(spec: &ToolSpec, args: &Value) -> Result<Value> {
    let with_defaults = apply_defaults(&spec.parameters, args);
    let issues = collect_issues(&spec.parameters, &with_defaults);
    if issues.is_empty() {
        return Ok(with_defaults);
    }
    Err(issues_to_error(&spec.name, &spec.parameters, &issues))
}

/// 按 schema 的 `default` 填充缺失字段（递归对象与数组元素）。
pub fn apply_defaults(schema: &Value, instance: &Value) -> Value {
    apply_node(schema, schema, instance, 0)
}

fn apply_node(root: &Value, schema: &Value, instance: &Value, depth: usize) -> Value {
    if depth >= MAX_DEPTH {
        return instance.clone();
    }
    let schema = effective_schema(root, schema);
    match (schema, instance) {
        (Value::Object(s), Value::Object(obj)) => {
            let mut out = Map::new();
            for (k, v) in obj {
                let next = match s.get("properties").and_then(Value::as_object) {
                    Some(props) => match props.get(k) {
                        Some(sub) => apply_node(root, sub, v, depth + 1),
                        None => v.clone(),
                    },
                    None => v.clone(),
                };
                out.insert(k.clone(), next);
            }
            if let Some(props) = s.get("properties").and_then(Value::as_object) {
                for (k, sub) in props {
                    if out.contains_key(k) {
                        continue;
                    }
                    let sub = effective_schema(root, sub);
                    if let Some(default) = sub.get("default") {
                        // 默认值本身也可能缺子字段，递归补齐
                        out.insert(k.clone(), apply_node(root, sub, default, depth + 1));
                    }
                }
            }
            Value::Object(out)
        }
        (Value::Object(s), Value::Array(items)) => match s.get("items") {
            Some(item_schema) => Value::Array(
                items
                    .iter()
                    .map(|v| apply_node(root, item_schema, v, depth + 1))
                    .collect(),
            ),
            None => instance.clone(),
        },
        _ => instance.clone(),
    }
}

fn validate_node(
    root: &Value,
    schema: &Value,
    instance: &Value,
    path: &str,
    depth: usize,
    out: &mut Vec<ValidationIssue>,
) {
    if depth >= MAX_DEPTH {
        return;
    }
    let schema = match schema {
        Value::Bool(true) => return,
        Value::Bool(false) => {
            out.push(ValidationIssue::new(
                path,
                "不允许出现该字段",
                preview(instance),
                "从参数中删除该字段",
            ));
            return;
        }
        Value::Object(_) => effective_schema(root, schema),
        _ => return,
    };
    let Some(s) = schema.as_object() else {
        return;
    };

    // ── type ────────────────────────────────────────────────────────────
    if let Some(t) = s.get("type") {
        let (ok, expected) = match t {
            Value::String(name) => (type_matches(name, instance), name.clone()),
            Value::Array(names) => {
                let names: Vec<&str> = names.iter().filter_map(Value::as_str).collect();
                (
                    names.iter().any(|n| type_matches(n, instance)),
                    names.join(" | "),
                )
            }
            _ => (true, String::new()),
        };
        if !ok && !expected.is_empty() {
            out.push(ValidationIssue::new(
                path,
                format!("类型 {expected}"),
                preview(instance),
                format!("把 `{path}` 改成 {expected} 类型后重试"),
            ));
            // 类型不符时继续校验其余关键字只会产生噪音
            return;
        }
    }

    // ── enum / const ────────────────────────────────────────────────────
    if let Some(Value::Array(values)) = s.get("enum")
        && !values.iter().any(|v| v == instance)
    {
        let allowed: Vec<String> = values
            .iter()
            .take(MAX_REPORTED_ISSUES)
            .map(preview)
            .collect();
        out.push(ValidationIssue::new(
            path,
            format!("枚举值之一 [{}]", allowed.join(", ")),
            preview(instance),
            format!("把 `{path}` 改为允许值之一：{}", allowed.join(" / ")),
        ));
    }
    if let Some(c) = s.get("const")
        && c != instance
    {
        out.push(ValidationIssue::new(
            path,
            format!("固定值 {}", preview(c)),
            preview(instance),
            format!("把 `{path}` 设为 {}", preview(c)),
        ));
    }

    // ── 组合关键字 ──────────────────────────────────────────────────────
    if let Some(Value::Array(subs)) = s.get("allOf") {
        for sub in subs {
            validate_node(root, sub, instance, path, depth + 1, out);
        }
    }
    if let Some(Value::Array(subs)) = s.get("anyOf") {
        let mut branch_issues = Vec::new();
        let mut passed = false;
        for sub in subs {
            let mut local = Vec::new();
            validate_node(root, sub, instance, path, depth + 1, &mut local);
            if local.is_empty() {
                passed = true;
                break;
            }
            branch_issues.extend(local);
        }
        if !passed {
            let detail = branch_issues
                .first()
                .map(|i| i.message.clone())
                .unwrap_or_default();
            out.push(ValidationIssue::new(
                path,
                "满足 anyOf 中至少一个分支",
                preview(instance),
                format!("调整 `{path}` 使其满足任一分支；首个分支要求：{detail}"),
            ));
        }
    }
    if let Some(Value::Array(subs)) = s.get("oneOf") {
        let mut matched = 0usize;
        for sub in subs {
            let mut local = Vec::new();
            validate_node(root, sub, instance, path, depth + 1, &mut local);
            if local.is_empty() {
                matched += 1;
            }
        }
        if matched != 1 {
            out.push(ValidationIssue::new(
                path,
                "恰好满足 oneOf 中的一个分支",
                format!("{}（命中 {matched} 个分支）", preview(instance)),
                format!("调整 `{path}`，使其只满足一个分支"),
            ));
        }
    }

    match instance {
        Value::Object(obj) => validate_object(root, s, obj, path, depth, out),
        Value::Array(items) => validate_array(root, s, items, path, depth, out),
        Value::String(text) => validate_string(s, text, path, out),
        Value::Number(num) => validate_number(s, num, path, out),
        _ => {}
    }
}

fn validate_object(
    root: &Value,
    s: &Map<String, Value>,
    obj: &Map<String, Value>,
    path: &str,
    depth: usize,
    out: &mut Vec<ValidationIssue>,
) {
    if let Some(Value::Array(required)) = s.get("required") {
        let known: Vec<String> = s
            .get("properties")
            .and_then(Value::as_object)
            .map(|p| p.keys().cloned().collect())
            .unwrap_or_default();
        for field in required.iter().filter_map(Value::as_str) {
            if !obj.contains_key(field) {
                out.push(ValidationIssue::new(
                    format!("{path}.{field}"),
                    "必填字段",
                    "缺失",
                    format!(
                        "补充必填字段 `{field}`；可用字段：{}",
                        if known.is_empty() {
                            "（schema 未声明）".to_string()
                        } else {
                            known.join(", ")
                        }
                    ),
                ));
            }
        }
    }

    let props = s.get("properties").and_then(Value::as_object);
    for (key, val) in obj {
        let child = format!("{path}.{key}");
        match props.and_then(|p| p.get(key)) {
            Some(sub) => validate_node(root, sub, val, &child, depth + 1, out),
            None => match s.get("additionalProperties") {
                Some(Value::Bool(false)) => {
                    let known: Vec<String> = props
                        .map(|p| p.keys().cloned().collect())
                        .unwrap_or_default();
                    out.push(ValidationIssue::new(
                        child,
                        "不出现（schema 不接受额外字段）",
                        preview(val),
                        format!(
                            "删除 `{key}`；只允许字段：{}",
                            if known.is_empty() {
                                "（无）".to_string()
                            } else {
                                known.join(", ")
                            }
                        ),
                    ));
                }
                Some(sub @ Value::Object(_)) => {
                    validate_node(root, sub, val, &child, depth + 1, out);
                }
                _ => {}
            },
        }
    }
}

fn validate_array(
    root: &Value,
    s: &Map<String, Value>,
    items: &[Value],
    path: &str,
    depth: usize,
    out: &mut Vec<ValidationIssue>,
) {
    if let Some(min) = s.get("minItems").and_then(Value::as_u64)
        && (items.len() as u64) < min
    {
        out.push(ValidationIssue::new(
            path,
            format!("至少 {min} 个元素"),
            format!("{} 个", items.len()),
            format!("向 `{path}` 补充元素至 {min} 个"),
        ));
    }
    if let Some(max) = s.get("maxItems").and_then(Value::as_u64)
        && (items.len() as u64) > max
    {
        out.push(ValidationIssue::new(
            path,
            format!("至多 {max} 个元素"),
            format!("{} 个", items.len()),
            format!("把 `{path}` 截断到 {max} 个元素"),
        ));
    }
    if s.get("uniqueItems").and_then(Value::as_bool) == Some(true) && items.len() <= 1000 {
        let mut seen: Vec<&Value> = Vec::new();
        for item in items {
            if seen.contains(&item) {
                out.push(ValidationIssue::new(
                    path,
                    "元素互不重复",
                    preview(item),
                    format!("去掉 `{path}` 中重复的元素"),
                ));
                break;
            }
            seen.push(item);
        }
    }
    if let Some(item_schema) = s.get("items") {
        for (i, item) in items.iter().enumerate() {
            validate_node(
                root,
                item_schema,
                item,
                &format!("{path}[{i}]"),
                depth + 1,
                out,
            );
        }
    }
}

fn validate_string(s: &Map<String, Value>, text: &str, path: &str, out: &mut Vec<ValidationIssue>) {
    let len = text.chars().count() as u64;
    if let Some(min) = s.get("minLength").and_then(Value::as_u64)
        && len < min
    {
        out.push(ValidationIssue::new(
            path,
            format!("长度 ≥ {min}"),
            format!("长度 {len}"),
            format!("把 `{path}` 补足到至少 {min} 个字符"),
        ));
    }
    if let Some(max) = s.get("maxLength").and_then(Value::as_u64)
        && len > max
    {
        out.push(ValidationIssue::new(
            path,
            format!("长度 ≤ {max}"),
            format!("长度 {len}"),
            format!("把 `{path}` 截断到 {max} 个字符以内"),
        ));
    }
    if let Some(pattern) = s.get("pattern").and_then(Value::as_str) {
        match regex::Regex::new(pattern) {
            Ok(re) => {
                if !re.is_match(text) {
                    out.push(ValidationIssue::new(
                        path,
                        format!("匹配正则 `{pattern}`"),
                        preview(&Value::String(text.to_string())),
                        format!("按正则 `{pattern}` 重新生成 `{path}`"),
                    ));
                }
            }
            Err(err) => {
                // schema 自身写错不是模型的错：记录后放行，避免把工具 bug 回灌给模型
                tracing::warn!(pattern = %pattern, error = %err, "schema 中的 pattern 不是合法正则，已跳过");
            }
        }
    }
}

fn validate_number(
    s: &Map<String, Value>,
    num: &serde_json::Number,
    path: &str,
    out: &mut Vec<ValidationIssue>,
) {
    let Some(v) = num.as_f64() else {
        return;
    };
    if let Some(min) = s.get("minimum").and_then(Value::as_f64)
        && v < min
    {
        out.push(ValidationIssue::new(
            path,
            format!("≥ {min}"),
            v.to_string(),
            format!("把 `{path}` 调大到不小于 {min}"),
        ));
    }
    if let Some(max) = s.get("maximum").and_then(Value::as_f64)
        && v > max
    {
        out.push(ValidationIssue::new(
            path,
            format!("≤ {max}"),
            v.to_string(),
            format!("把 `{path}` 调小到不大于 {max}"),
        ));
    }
    if let Some(min) = s.get("exclusiveMinimum").and_then(Value::as_f64)
        && v <= min
    {
        out.push(ValidationIssue::new(
            path,
            format!("> {min}"),
            v.to_string(),
            format!("把 `{path}` 调大到严格大于 {min}"),
        ));
    }
    if let Some(max) = s.get("exclusiveMaximum").and_then(Value::as_f64)
        && v >= max
    {
        out.push(ValidationIssue::new(
            path,
            format!("< {max}"),
            v.to_string(),
            format!("把 `{path}` 调小到严格小于 {max}"),
        ));
    }
}

/// 把问题列表转成带 `hint` 的结构化错误（回灌模型自愈）。
fn issues_to_error(tool: &str, schema: &Value, issues: &[ValidationIssue]) -> AgentError {
    let shown = issues.len().min(MAX_REPORTED_ISSUES);
    let mut message = format!("参数校验失败（{} 处）:", issues.len());
    for issue in issues.iter().take(shown) {
        message.push_str(&format!("\n- {}", issue.message));
    }
    if issues.len() > shown {
        message.push_str(&format!("\n- … 另有 {} 处未列出", issues.len() - shown));
    }

    let mut hint = issues
        .first()
        .map(|i| i.hint.clone())
        .unwrap_or_else(|| "按 schema 重新生成参数".to_string());
    if let Some(props) = schema.get("properties").and_then(Value::as_object) {
        hint.push_str(&format!(
            "；可用字段：{}",
            props.keys().cloned().collect::<Vec<_>>().join(", ")
        ));
    }
    if let Some(req) = schema.get("required").and_then(Value::as_array) {
        let names: Vec<&str> = req.iter().filter_map(Value::as_str).collect();
        if !names.is_empty() {
            hint.push_str(&format!("；必填字段：{}", names.join(", ")));
        }
    }

    AgentError::tool(tool, message)
        .with_code("tool.invalid_argument")
        .with_hint(hint)
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::traits::tool::read_only_spec;

    fn spec_with(schema: Value) -> ToolSpec {
        let mut spec = read_only_spec("demo", "demo tool");
        spec.parameters = schema;
        spec
    }

    fn nested_schema() -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1},
                "mode": {"type": "string", "enum": ["read", "write"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                "ratio": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
                "flags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 3,
                    "uniqueItems": true
                },
                "opts": {
                    "type": "object",
                    "properties": {
                        "depth": {"type": "integer", "minimum": 0},
                        "tag": {"type": "string", "pattern": "^[a-z]+$"}
                    },
                    "required": ["depth"],
                    "additionalProperties": false
                }
            },
            "required": ["path", "mode"],
            "additionalProperties": false
        })
    }

    #[test]
    fn missing_required_field_reports_path_and_hint() {
        let spec = spec_with(nested_schema());
        let err = validate_spec(&spec, &serde_json::json!({"mode": "read"})).expect_err("缺 path");
        assert_eq!(err.sub_code(), "tool.invalid_argument");
        let msg = err.model_message();
        assert!(msg.contains("arguments.path"), "应含字段路径：{msg}");
        assert!(msg.contains("必填字段"), "{msg}");
        assert!(msg.contains("hint:"), "必须带 hint：{msg}");
        assert!(err.user_message().contains("path"));
    }

    #[test]
    fn wrong_type_is_rejected_with_expected_and_actual() {
        let spec = spec_with(nested_schema());
        let err = validate_spec(&spec, &serde_json::json!({"path": 42, "mode": "read"}))
            .expect_err("类型错");
        let msg = err.model_message();
        assert!(msg.contains("arguments.path"), "{msg}");
        assert!(msg.contains("string"), "{msg}");
        assert!(msg.contains("integer"), "应说明实际类型：{msg}");
    }

    #[test]
    fn enum_out_of_range_lists_allowed_values() {
        let spec = spec_with(nested_schema());
        let err = validate_spec(&spec, &serde_json::json!({"path": "a", "mode": "delete"}))
            .expect_err("enum 越界");
        let msg = err.model_message();
        assert!(msg.contains("arguments.mode"), "{msg}");
        assert!(msg.contains("read") && msg.contains("write"), "{msg}");
        assert!(msg.contains("delete"), "{msg}");
    }

    #[test]
    fn numeric_bounds_are_enforced() {
        let spec = spec_with(nested_schema());
        let err = validate_spec(
            &spec,
            &serde_json::json!({"path": "a", "mode": "read", "limit": 0}),
        )
        .expect_err("低于 minimum");
        assert!(err.model_message().contains("arguments.limit"));

        let err = validate_spec(
            &spec,
            &serde_json::json!({"path": "a", "mode": "read", "limit": 1000}),
        )
        .expect_err("高于 maximum");
        assert!(err.model_message().contains("≤ 100"));

        let err = validate_spec(
            &spec,
            &serde_json::json!({"path": "a", "mode": "read", "ratio": 1.0}),
        )
        .expect_err("exclusiveMaximum");
        assert!(err.model_message().contains("< 1"));
    }

    #[test]
    fn nested_object_and_array_items_are_validated() {
        let spec = spec_with(nested_schema());
        let err = validate_spec(
            &spec,
            &serde_json::json!({
                "path": "a", "mode": "read",
                "flags": ["x", 1],
                "opts": {"tag": "BAD"}
            }),
        )
        .expect_err("嵌套错误");
        let msg = err.model_message();
        assert!(msg.contains("arguments.flags[1]"), "{msg}");
        assert!(msg.contains("arguments.opts.depth"), "缺少嵌套必填：{msg}");
        assert!(msg.contains("arguments.opts.tag"), "pattern 违规：{msg}");
    }

    #[test]
    fn additional_properties_false_rejects_unknown_field() {
        let spec = spec_with(nested_schema());
        let err = validate_spec(
            &spec,
            &serde_json::json!({"path": "a", "mode": "read", "nope": 1}),
        )
        .expect_err("额外字段");
        let msg = err.model_message();
        assert!(msg.contains("arguments.nope"), "{msg}");
        assert!(msg.contains("删除"), "hint 应可操作：{msg}");
    }

    #[test]
    fn array_bounds_and_uniqueness() {
        let spec = spec_with(nested_schema());
        let err = validate_spec(
            &spec,
            &serde_json::json!({"path": "a", "mode": "read", "flags": []}),
        )
        .expect_err("minItems");
        assert!(err.model_message().contains("至少 1 个元素"));

        let err = validate_spec(
            &spec,
            &serde_json::json!({"path": "a", "mode": "read", "flags": ["a", "a"]}),
        )
        .expect_err("uniqueItems");
        assert!(err.model_message().contains("互不重复"));
    }

    #[test]
    fn defaults_are_applied_before_validation() {
        let spec = spec_with(serde_json::json!({
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "default": 10},
                "nested": {
                    "type": "object",
                    "properties": {"flag": {"type": "boolean", "default": true}},
                    "default": {}
                }
            },
            "required": ["limit"]
        }));
        let out = validate_spec(&spec, &serde_json::json!({})).expect("默认值补齐后应通过");
        assert_eq!(out["limit"], 10);
        assert_eq!(out["nested"]["flag"], true);
    }

    #[test]
    fn non_object_arguments_are_rejected() {
        let spec = spec_with(serde_json::json!({"type": "object", "properties": {}}));
        let err = validate_spec(&spec, &serde_json::json!([1, 2])).expect_err("必须是对象");
        assert!(err.model_message().contains("arguments"));
    }

    #[test]
    fn local_ref_is_resolved() {
        let spec = spec_with(serde_json::json!({
            "type": "object",
            "properties": {"node": {"$ref": "#/$defs/node"}},
            "required": ["node"],
            "$defs": {
                "node": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}},
                    "required": ["id"]
                }
            }
        }));
        assert!(validate_spec(&spec, &serde_json::json!({"node": {"id": 1}})).is_ok());
        let err = validate_spec(&spec, &serde_json::json!({"node": {}})).expect_err("ref 内必填");
        assert!(err.model_message().contains("arguments.node.id"));
    }

    #[test]
    fn all_issues_are_collected_not_just_the_first() {
        let spec = spec_with(nested_schema());
        let issues = collect_issues(
            &spec.parameters,
            &serde_json::json!({"mode": "bad", "limit": -1}),
        );
        assert!(issues.len() >= 3, "应收集多处问题，实际 {issues:?}");
        let paths: Vec<&str> = issues.iter().map(|i| i.path.as_str()).collect();
        assert!(paths.contains(&"arguments.path"));
        assert!(paths.contains(&"arguments.mode"));
        assert!(paths.contains(&"arguments.limit"));
    }

    #[test]
    fn any_of_and_one_of_are_supported() {
        let spec = spec_with(serde_json::json!({
            "type": "object",
            "properties": {
                "v": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                "w": {"oneOf": [{"type": "integer", "maximum": 5}, {"type": "integer", "minimum": 10}]}
            }
        }));
        assert!(validate_spec(&spec, &serde_json::json!({"v": "s"})).is_ok());
        assert!(validate_spec(&spec, &serde_json::json!({"v": 3})).is_ok());
        assert!(validate_spec(&spec, &serde_json::json!({"v": true})).is_err());
        assert!(validate_spec(&spec, &serde_json::json!({"w": 3})).is_ok());
        assert!(validate_spec(&spec, &serde_json::json!({"w": 7})).is_err());
    }

    #[test]
    fn contract_level_validator_agrees_on_basics() {
        // agent-core 的轻量校验与本模块在「必填 + 顶层类型」上结论一致
        let spec = spec_with(nested_schema());
        let args = serde_json::json!({"path": "a", "mode": "read"});
        assert!(spec.validate_arguments(&args).is_ok());
        assert!(validate_spec(&spec, &args).is_ok());
        let bad = serde_json::json!({"mode": "read"});
        assert!(spec.validate_arguments(&bad).is_err());
        assert!(validate_spec(&spec, &bad).is_err());
    }
}
