//! strict 模式 schema 规范化器（LLM-08）。
//!
//! DeepSeek strict 为 **Beta**：需 `/beta` base_url、**所有** function 同时 `strict:true`、
//! schema 约束严格（`additionalProperties:false`、所有属性 required、关键字白名单）。
//!
//! 本模块提供：
//! 1. [`normalize_for_strict`]：把任意 JSON Schema 规范化为 strict 可接受形态，
//!    剔除不支持关键字并**逐条留痕**（[`SchemaNote`]），不合规时返回 [`SchemaError`]；
//! 2. [`prepare_tools`]：全局开关 + 能力 + base_url + schema 合规四重判定，
//!    任一不满足即**自动降级为非 strict**（降级原因可观测，禁止静默）。
//!
//! 注册期即可调用（不必等运行期 400）。

use serde_json::{Map, Value};

use agent_core::traits::tool::ToolSpec;

use crate::wire::{WireTool, WireToolFunction};

/// strict 支持的类型集。
pub const SUPPORTED_TYPES: [&str; 6] =
    ["object", "string", "number", "integer", "boolean", "array"];

/// strict 允许保留的关键字白名单（其余一律剔除并留痕）。
pub const ALLOWED_KEYWORDS: [&str; 10] = [
    "type",
    "description",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "anyOf",
    "$ref",
    "$defs",
];

/// 规范化动作。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchemaAction {
    /// 补齐了缺失的约束（如 `additionalProperties:false`）。
    Added,
    /// 剔除了不支持的关键字。
    Removed,
    /// 改写了已有值（如 `required` 补全、`additionalProperties` 由 schema 改为 false）。
    Rewritten,
}

/// 单条留痕。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaNote {
    pub path: String,
    pub action: SchemaAction,
    pub detail: String,
}

/// 规范化失败（无法通过改写满足 strict）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaError {
    pub path: String,
    pub reason: String,
}

impl std::fmt::Display for SchemaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.path, self.reason)
    }
}

impl std::error::Error for SchemaError {}

/// 规范化结果。
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedSchema {
    pub schema: Value,
    pub notes: Vec<SchemaNote>,
}

/// strict 降级原因。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StrictDowngrade {
    /// 调用方未请求 strict。
    NotRequested,
    /// 模型能力矩阵声明不支持 strict。
    CapabilityMissing,
    /// base_url 不是 `/beta`。
    BetaEndpointMissing,
    /// 没有工具可发送。
    NoTools,
    /// 某个工具的 schema 无法规范化。
    SchemaNotNormalizable { tool: String, reason: String },
}

impl StrictDowngrade {
    pub fn reason(&self) -> String {
        match self {
            Self::NotRequested => "未请求 strict".into(),
            Self::CapabilityMissing => "模型能力矩阵声明不支持 strict 工具".into(),
            Self::BetaEndpointMissing => {
                "strict 为 Beta：base_url 必须包含 /beta（当前不是）".into()
            }
            Self::NoTools => "本次请求没有工具".into(),
            Self::SchemaNotNormalizable { tool, reason } => {
                format!("工具 `{tool}` 的 schema 无法规范化为 strict：{reason}")
            }
        }
    }
}

/// 工具准备结果。
#[derive(Debug, Clone, PartialEq)]
pub struct ToolPlan {
    pub tools: Vec<WireTool>,
    pub strict_applied: bool,
    pub downgrade: Option<StrictDowngrade>,
    pub notes: Vec<SchemaNote>,
}

/// 把 schema 规范化为 strict 形态。
///
/// 规则：
/// - 根与每个 object 节点：`type:"object"` + `additionalProperties:false` + `required` = 全部属性名；
/// - 剔除白名单外的关键字（`minLength`/`maxLength`/`minItems`/`maxItems`/`pattern`/`format`/...）；
/// - 支持 `object/string/number/integer/boolean/array`、`enum`、`anyOf`、`$ref`（`#/$defs/...`）、`$defs`；
/// - 无法改写的情况（未知 type、联合 type、`$ref` 指向外部、数组缺 `items`）返回 [`SchemaError`]。
pub fn normalize_for_strict(schema: &Value) -> Result<NormalizedSchema, SchemaError> {
    let mut notes = Vec::new();
    let normalized = normalize_node(schema, "$", &mut notes)?;
    Ok(NormalizedSchema {
        schema: normalized,
        notes,
    })
}

fn err(path: &str, reason: impl Into<String>) -> SchemaError {
    SchemaError {
        path: path.to_string(),
        reason: reason.into(),
    }
}

fn normalize_node(
    node: &Value,
    path: &str,
    notes: &mut Vec<SchemaNote>,
) -> Result<Value, SchemaError> {
    let obj = node
        .as_object()
        .ok_or_else(|| err(path, "schema 节点必须是 JSON 对象"))?;

    // 1. $ref：只允许本地 $defs 引用
    if let Some(r) = obj.get("$ref") {
        let r = r.as_str().ok_or_else(|| err(path, "$ref 必须是字符串"))?;
        if !r.starts_with("#/$defs/") {
            return Err(err(
                path,
                format!("strict 只支持本地 $defs 引用，实际：{r}"),
            ));
        }
        let mut out = Map::new();
        out.insert("$ref".into(), Value::String(r.to_string()));
        if let Some(d) = obj.get("description") {
            out.insert("description".into(), d.clone());
        }
        if obj
            .keys()
            .any(|k| !matches!(k.as_str(), "$ref" | "description"))
        {
            notes.push(SchemaNote {
                path: path.to_string(),
                action: SchemaAction::Removed,
                detail: "$ref 节点上的其他关键字被剔除".into(),
            });
        }
        return Ok(Value::Object(out));
    }

    // 2. anyOf：分支递归，其余关键字剔除
    if let Some(any_of) = obj.get("anyOf") {
        let branches = any_of
            .as_array()
            .ok_or_else(|| err(path, "anyOf 必须是数组"))?;
        if branches.is_empty() {
            return Err(err(path, "anyOf 不能为空数组"));
        }
        let mut out_branches = Vec::with_capacity(branches.len());
        for (i, b) in branches.iter().enumerate() {
            out_branches.push(normalize_node(b, &format!("{path}.anyOf[{i}]"), notes)?);
        }
        let mut out = Map::new();
        out.insert("anyOf".into(), Value::Array(out_branches));
        if let Some(d) = obj.get("description") {
            out.insert("description".into(), d.clone());
        }
        for k in obj.keys() {
            if !matches!(k.as_str(), "anyOf" | "description") {
                notes.push(SchemaNote {
                    path: path.to_string(),
                    action: SchemaAction::Removed,
                    detail: format!("anyOf 节点上的关键字 `{k}` 被剔除"),
                });
            }
        }
        return Ok(Value::Object(out));
    }

    // 3. $defs：递归（不参与 type 判定）
    let mut defs_out: Option<Map<String, Value>> = None;
    if let Some(defs) = obj.get("$defs") {
        let defs = defs
            .as_object()
            .ok_or_else(|| err(path, "$defs 必须是对象"))?;
        let mut m = Map::new();
        for (name, sub) in defs {
            m.insert(
                name.clone(),
                normalize_node(sub, &format!("{path}.$defs.{name}"), notes)?,
            );
        }
        defs_out = Some(m);
    }

    // 4. type 判定
    let ty = match obj.get("type") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(_)) => {
            return Err(err(
                path,
                "strict 不支持联合 type（如 [\"string\",\"null\"]）",
            ));
        }
        Some(_) => return Err(err(path, "type 必须是字符串")),
        None => {
            if obj.contains_key("properties")
                || obj.contains_key("required")
                || obj.contains_key("additionalProperties")
            {
                notes.push(SchemaNote {
                    path: path.to_string(),
                    action: SchemaAction::Added,
                    detail: "缺少 type，按 object 处理并补 type:\"object\"".into(),
                });
                "object".to_string()
            } else if obj.contains_key("enum") {
                return Err(err(path, "enum 节点必须声明 type"));
            } else {
                return Err(err(path, "缺少 type / enum / anyOf / $ref"));
            }
        }
    };
    if !SUPPORTED_TYPES.contains(&ty.as_str()) {
        return Err(err(
            path,
            format!(
                "strict 不支持类型 `{ty}`（支持：{}）",
                SUPPORTED_TYPES.join("/")
            ),
        ));
    }

    let mut out = Map::new();
    out.insert("type".into(), Value::String(ty.clone()));
    if let Some(d) = obj.get("description") {
        out.insert("description".into(), d.clone());
    }
    if let Some(e) = obj.get("enum") {
        let arr = e.as_array().ok_or_else(|| err(path, "enum 必须是数组"))?;
        if arr.is_empty() {
            return Err(err(path, "enum 不能为空数组"));
        }
        out.insert("enum".into(), Value::Array(arr.clone()));
    }
    if let Some(d) = defs_out {
        out.insert("$defs".into(), Value::Object(d));
    }

    match ty.as_str() {
        "object" => {
            let props = match obj.get("properties") {
                Some(Value::Object(m)) => m.clone(),
                Some(_) => return Err(err(path, "properties 必须是对象")),
                None => {
                    notes.push(SchemaNote {
                        path: path.to_string(),
                        action: SchemaAction::Added,
                        detail: "缺少 properties，补空对象".into(),
                    });
                    Map::new()
                }
            };
            let mut props_out = Map::new();
            for (name, sub) in &props {
                props_out.insert(
                    name.clone(),
                    normalize_node(sub, &format!("{path}.properties.{name}"), notes)?,
                );
            }
            // additionalProperties 必须是 false
            match obj.get("additionalProperties") {
                Some(Value::Bool(false)) => {}
                Some(Value::Bool(true)) => notes.push(SchemaNote {
                    path: path.to_string(),
                    action: SchemaAction::Rewritten,
                    detail: "additionalProperties:true 改写为 false".into(),
                }),
                Some(_) => notes.push(SchemaNote {
                    path: path.to_string(),
                    action: SchemaAction::Rewritten,
                    detail: "additionalProperties 为 schema 时改写为 false".into(),
                }),
                None => notes.push(SchemaNote {
                    path: path.to_string(),
                    action: SchemaAction::Added,
                    detail: "补 additionalProperties:false".into(),
                }),
            }
            out.insert("additionalProperties".into(), Value::Bool(false));

            // required 必须覆盖全部属性
            // 按字段名排序，保证同一 schema 的规范化结果稳定（快照测试与缓存前缀友好）。
            let mut all_keys: Vec<String> = props_out.keys().cloned().collect();
            all_keys.sort();
            let existing: Vec<String> = obj
                .get("required")
                .and_then(|r| r.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let dropped: Vec<&String> = existing
                .iter()
                .filter(|k| !props_out.contains_key(k.as_str()))
                .collect();
            if !dropped.is_empty() {
                notes.push(SchemaNote {
                    path: path.to_string(),
                    action: SchemaAction::Rewritten,
                    detail: format!(
                        "required 中不存在于 properties 的字段被剔除：{}",
                        dropped
                            .iter()
                            .map(|s| s.as_str())
                            .collect::<Vec<_>>()
                            .join(",")
                    ),
                });
            }
            if existing.len() != all_keys.len() || !dropped.is_empty() {
                notes.push(SchemaNote {
                    path: path.to_string(),
                    action: SchemaAction::Rewritten,
                    detail: "required 改写为全部属性名".into(),
                });
            }
            if !all_keys.is_empty() {
                out.insert(
                    "required".into(),
                    Value::Array(all_keys.into_iter().map(Value::String).collect()),
                );
            }
            out.insert("properties".into(), Value::Object(props_out));
        }
        "array" => {
            let items = obj
                .get("items")
                .ok_or_else(|| err(path, "array 必须声明 items"))?;
            let items_out = normalize_node(items, &format!("{path}.items"), notes)?;
            out.insert("items".into(), items_out);
        }
        _ => {}
    }

    // 5. 剔除白名单外关键字
    for k in obj.keys() {
        if !ALLOWED_KEYWORDS.contains(&k.as_str()) {
            notes.push(SchemaNote {
                path: path.to_string(),
                action: SchemaAction::Removed,
                detail: format!("剔除不支持的关键字 `{k}`"),
            });
        }
    }

    Ok(Value::Object(out))
}

/// 准备工具定义：判定 strict 是否可生效，否则自动降级。
pub fn prepare_tools(
    specs: &[ToolSpec],
    strict_requested: bool,
    supports_strict: bool,
    beta_endpoint: bool,
) -> ToolPlan {
    if specs.is_empty() {
        return ToolPlan {
            tools: Vec::new(),
            strict_applied: false,
            downgrade: Some(StrictDowngrade::NoTools),
            notes: Vec::new(),
        };
    }

    let gate = if !strict_requested {
        Some(StrictDowngrade::NotRequested)
    } else if !supports_strict {
        Some(StrictDowngrade::CapabilityMissing)
    } else if !beta_endpoint {
        Some(StrictDowngrade::BetaEndpointMissing)
    } else {
        None
    };

    if let Some(reason) = gate {
        let tools = specs.iter().map(|s| to_wire_tool(s, None)).collect();
        return ToolPlan {
            tools,
            strict_applied: false,
            downgrade: Some(reason),
            notes: Vec::new(),
        };
    }

    // strict：所有 function 必须同时开启，任一不合规 → 整体降级
    let mut notes = Vec::new();
    let mut normalized = Vec::with_capacity(specs.len());
    for spec in specs {
        match normalize_for_strict(&spec.parameters) {
            Ok(n) => {
                notes.extend(n.notes);
                normalized.push(n.schema);
            }
            Err(e) => {
                let tools = specs.iter().map(|s| to_wire_tool(s, None)).collect();
                return ToolPlan {
                    tools,
                    strict_applied: false,
                    downgrade: Some(StrictDowngrade::SchemaNotNormalizable {
                        tool: spec.name.clone(),
                        reason: e.to_string(),
                    }),
                    notes,
                };
            }
        }
    }

    let tools = specs
        .iter()
        .zip(normalized)
        .map(|(spec, schema)| to_wire_tool(spec, Some((schema, true))))
        .collect();

    ToolPlan {
        tools,
        strict_applied: true,
        downgrade: None,
        notes,
    }
}

fn to_wire_tool(spec: &ToolSpec, strict: Option<(Value, bool)>) -> WireTool {
    let (parameters, strict_flag) = match strict {
        Some((schema, flag)) => (schema, Some(flag)),
        None => (spec.parameters.clone(), None),
    };
    WireTool {
        kind: "function".into(),
        function: WireToolFunction {
            name: spec.name.clone(),
            description: spec.description.clone(),
            parameters,
            strict: strict_flag,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::traits::tool::{RiskLevel, SideEffect, ToolSource};
    use serde_json::json;
    use std::time::Duration;

    fn spec(name: &str, parameters: Value) -> ToolSpec {
        ToolSpec {
            name: name.into(),
            description: "d".into(),
            parameters,
            side_effect: SideEffect::ReadLocal,
            risk: RiskLevel::Low,
            idempotent: true,
            default_timeout: Duration::from_secs(5),
            source: ToolSource::Builtin,
            version: "1".into(),
        }
    }

    #[test]
    fn object_gets_additional_properties_false_and_full_required() {
        let out = normalize_for_strict(&json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1},
                "limit": {"type": "integer"}
            },
            "required": ["path"]
        }))
        .unwrap();
        assert_eq!(out.schema["additionalProperties"], json!(false));
        assert_eq!(out.schema["required"], json!(["limit", "path"]));
        assert!(out.schema["properties"]["path"].get("minLength").is_none());
        assert!(out.notes.iter().any(|n| n.detail.contains("minLength")));
        assert!(
            out.notes
                .iter()
                .any(|n| n.action == SchemaAction::Added
                    && n.detail.contains("additionalProperties"))
        );
    }

    #[test]
    fn nested_objects_and_arrays_are_normalized() {
        let out = normalize_for_strict(&json!({
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "maxItems": 5,
                    "items": {
                        "type": "object",
                        "properties": {"k": {"type": "string"}}
                    }
                }
            }
        }))
        .unwrap();
        let item = &out.schema["properties"]["items"]["items"];
        assert_eq!(item["additionalProperties"], json!(false));
        assert_eq!(item["required"], json!(["k"]));
        assert!(out.schema["properties"]["items"].get("maxItems").is_none());
    }

    #[test]
    fn missing_type_with_properties_is_treated_as_object() {
        let out = normalize_for_strict(&json!({"properties": {"a": {"type": "string"}}})).unwrap();
        assert_eq!(out.schema["type"], json!("object"));
        assert!(
            out.notes
                .iter()
                .any(|n| n.action == SchemaAction::Added && n.detail.contains("type"))
        );
    }

    #[test]
    fn unsupported_constructs_are_rejected() {
        for bad in [
            json!({"type": "null"}),
            json!({"type": ["string", "null"]}),
            json!({"type": "array"}),
            json!({"type": "string", "$ref": "https://example.com/x"}),
            json!({"enum": ["a", "b"]}),
            json!({"type": "object", "properties": "nope"}),
            json!("not-an-object"),
        ] {
            assert!(normalize_for_strict(&bad).is_err(), "应当拒绝：{bad}");
        }
    }

    #[test]
    fn enum_anyof_and_defs_are_supported() {
        let out = normalize_for_strict(&json!({
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["a", "b"]},
                "either": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                "refd": {"$ref": "#/$defs/Node"}
            },
            "$defs": {
                "Node": {"type": "object", "properties": {"v": {"type": "string"}}}
            }
        }))
        .unwrap();
        assert_eq!(out.schema["properties"]["mode"]["enum"], json!(["a", "b"]));
        assert_eq!(
            out.schema["properties"]["either"]["anyOf"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            out.schema["properties"]["refd"]["$ref"],
            json!("#/$defs/Node")
        );
        assert_eq!(
            out.schema["$defs"]["Node"]["additionalProperties"],
            json!(false)
        );
    }

    #[test]
    fn required_entries_not_in_properties_are_dropped() {
        let out = normalize_for_strict(&json!({
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a", "ghost"]
        }))
        .unwrap();
        assert_eq!(out.schema["required"], json!(["a"]));
        assert!(out.notes.iter().any(|n| n.detail.contains("ghost")));
    }

    #[test]
    fn strict_is_applied_when_all_gates_pass() {
        let plan = prepare_tools(
            &[spec(
                "read_file",
                json!({"type":"object","properties":{"path":{"type":"string"}}}),
            )],
            true,
            true,
            true,
        );
        assert!(plan.strict_applied);
        assert!(plan.downgrade.is_none());
        assert_eq!(plan.tools[0].function.strict, Some(true));
        assert_eq!(
            plan.tools[0].function.parameters["additionalProperties"],
            json!(false)
        );
    }

    #[test]
    fn downgrade_paths_are_explicit() {
        let tools = vec![spec("t", json!({"type":"object","properties":{}}))];

        let p = prepare_tools(&tools, false, true, true);
        assert!(!p.strict_applied);
        assert_eq!(p.downgrade, Some(StrictDowngrade::NotRequested));
        assert_eq!(p.tools[0].function.strict, None);

        let p = prepare_tools(&tools, true, false, true);
        assert_eq!(p.downgrade, Some(StrictDowngrade::CapabilityMissing));

        let p = prepare_tools(&tools, true, true, false);
        assert_eq!(p.downgrade, Some(StrictDowngrade::BetaEndpointMissing));

        let p = prepare_tools(&[], true, true, true);
        assert_eq!(p.downgrade, Some(StrictDowngrade::NoTools));

        let bad = vec![spec("bad", json!({"type":"null"}))];
        let p = prepare_tools(&bad, true, true, true);
        assert!(!p.strict_applied);
        assert!(matches!(
            p.downgrade,
            Some(StrictDowngrade::SchemaNotNormalizable { .. })
        ));
        // 降级后必须保持原始 schema，不做半吊子改写
        assert_eq!(p.tools[0].function.parameters, json!({"type":"null"}));
        assert_eq!(p.tools[0].function.strict, None);
    }

    #[test]
    fn all_functions_must_be_strict_together() {
        let tools = vec![
            spec("ok", json!({"type":"object","properties":{}})),
            spec("bad", json!({"type":"array"})),
        ];
        let p = prepare_tools(&tools, true, true, true);
        assert!(!p.strict_applied, "任一工具不合规必须整体降级");
        assert!(p.tools.iter().all(|t| t.function.strict.is_none()));
    }
}
