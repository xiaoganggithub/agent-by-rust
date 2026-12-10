//! 配置分层、合并与溯源（CFG-01）。
//!
//! 四层优先级（低 → 高）：**内置默认 < 配置文件 < 环境变量 < 运行时覆盖**。
//!
//! 合并语义（必须可预测）：
//! - 表：递归合并（未出现的键保留低层值）。
//! - 标量 / 数组：高优先级**整体替换**（不做数组拼接，避免「以为追加实际替换」）。
//! - 每一层在合并前都过一遍 [`crate::spec`] 的未知字段与类型检查。
//! - 合并过程记录**溯源**（每个叶子路径最终由哪一层决定），用于排查「这个值到底哪来的」。

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{ConfigIssue, codes, short};
use crate::schema::Config;

/// 配置层。枚举顺序即优先级顺序。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layer {
    /// 内置默认（`Config::default()`）。
    Default,
    /// 配置文件（TOML）。
    File,
    /// 环境变量。
    Env,
    /// 运行时覆盖（CLI 参数 / 热更新 patch）。
    Override,
}

impl Layer {
    /// 数值越大优先级越高。
    pub fn priority(self) -> u8 {
        match self {
            Self::Default => 0,
            Self::File => 1,
            Self::Env => 2,
            Self::Override => 3,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::File => "file",
            Self::Env => "env",
            Self::Override => "override",
        }
    }
}

/// 一层配置的来源信息（用于错误定位）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceInfo {
    pub layer: Layer,
    /// 人类可读标签（文件路径 / `env` / `override`）。
    pub label: String,
    /// 原始文本（文件层），用于行号定位。
    pub text: Option<String>,
    /// 无文本来源（env / override）的路径 → 标签映射。
    pub path_labels: BTreeMap<String, String>,
}

impl SourceInfo {
    pub fn new(layer: Layer, label: impl Into<String>) -> Self {
        Self {
            layer,
            label: label.into(),
            text: None,
            path_labels: BTreeMap::new(),
        }
    }

    pub fn with_text(mut self, text: impl Into<String>) -> Self {
        self.text = Some(text.into());
        self
    }

    pub fn with_path_label(mut self, path: impl Into<String>, label: impl Into<String>) -> Self {
        self.path_labels.insert(path.into(), label.into());
        self
    }

    /// 定位某个字段路径的来源（`label:line` 或显式标签）。
    pub fn locate(&self, path: &str) -> Option<String> {
        if let Some(label) = self.path_labels.get(path) {
            return Some(label.clone());
        }
        let text = self.text.as_deref()?;
        let line = locate_line(text, path)?;
        Some(format!("{}:{}", self.label, line))
    }

    /// 给一批问题附加来源定位。
    pub fn attach(&self, issues: &mut [ConfigIssue]) {
        for issue in issues.iter_mut() {
            if issue.location.is_none()
                && let Some(loc) = self.locate(&issue.path)
            {
                issue.location = Some(loc);
            }
        }
    }
}

/// 在 TOML 文本中定位点分路径所在行（1-based）。找不到返回 `None`。
///
/// 只做行级扫描（不解析语义）：跟踪 `[table]` / `[[array]]` 头与 `key =` 行，
/// 足以把错误信息落到「配置文件第几行」。
pub fn locate_line(text: &str, path: &str) -> Option<usize> {
    let mut stack: Vec<String> = Vec::new();
    let mut header_lines: BTreeMap<String, usize> = BTreeMap::new();
    let mut key_lines: BTreeMap<String, usize> = BTreeMap::new();
    let mut fallback: Option<usize> = None;
    let leaf = path.rsplit('.').next().unwrap_or(path);
    let leaf = leaf.split('[').next().unwrap_or(leaf);

    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("[[") {
            let name = rest.trim_end_matches(']').trim();
            stack = name.split('.').map(|s| s.trim().to_string()).collect();
            header_lines.entry(stack.join(".")).or_insert(idx + 1);
            continue;
        }
        if let Some(rest) = line.strip_prefix('[') {
            let name = rest.trim_end_matches(']').trim();
            stack = name.split('.').map(|s| s.trim().to_string()).collect();
            header_lines.entry(stack.join(".")).or_insert(idx + 1);
            continue;
        }
        let Some(eq) = line.find('=') else { continue };
        let key = line[..eq].trim().trim_matches('"').trim_matches('\'');
        if key.is_empty() {
            continue;
        }
        let full = if stack.is_empty() {
            key.to_string()
        } else {
            format!("{}.{}", stack.join("."), key)
        };
        key_lines.entry(full).or_insert(idx + 1);
        if key == leaf && fallback.is_none() {
            fallback = Some(idx + 1);
        }
    }

    if let Some(line) = key_lines.get(path) {
        return Some(*line);
    }
    // 数组下标路径（rules[0].tool）退化为「去掉下标」再查一次。
    let stripped = strip_indices(path);
    if let Some(line) = key_lines.get(&stripped) {
        return Some(*line);
    }
    if let Some(line) = header_lines.get(&stripped) {
        return Some(*line);
    }
    fallback
}

fn strip_indices(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    let mut depth = 0usize;
    for ch in path.chars() {
        match ch {
            '[' => depth += 1,
            ']' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    out
}

/// 内置默认层：由 `Config::default()` 序列化而来（`None` 字段不落表）。
pub fn defaults_table() -> toml::Table {
    let json = serde_json::to_value(Config::default()).unwrap_or(serde_json::Value::Null);
    match json_to_toml(&json) {
        Some(toml::Value::Table(t)) => t,
        _ => toml::Table::new(),
    }
}

/// JSON → TOML 值；`null`（`Option::None`）返回 `None`（TOML 无 null）。
pub fn json_to_toml(v: &serde_json::Value) -> Option<toml::Value> {
    match v {
        serde_json::Value::Null => None,
        serde_json::Value::Bool(b) => Some(toml::Value::Boolean(*b)),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(toml::Value::Integer(i))
            } else {
                n.as_f64().map(toml::Value::Float)
            }
        }
        serde_json::Value::String(s) => Some(toml::Value::String(s.clone())),
        serde_json::Value::Array(items) => Some(toml::Value::Array(
            items.iter().filter_map(json_to_toml).collect(),
        )),
        serde_json::Value::Object(map) => {
            let mut table = toml::Table::new();
            for (k, val) in map {
                if let Some(converted) = json_to_toml(val) {
                    table.insert(k.clone(), converted);
                }
            }
            Some(toml::Value::Table(table))
        }
    }
}

/// TOML → JSON（用于导出「生效配置」）。
pub fn toml_to_json(v: &toml::Value) -> serde_json::Value {
    match v {
        toml::Value::String(s) => serde_json::Value::String(s.clone()),
        toml::Value::Integer(i) => serde_json::Value::Number((*i).into()),
        toml::Value::Float(f) => serde_json::Number::from_f64(*f)
            .map(serde_json::Value::Number)
            .unwrap_or(serde_json::Value::Null),
        toml::Value::Boolean(b) => serde_json::Value::Bool(*b),
        toml::Value::Datetime(d) => serde_json::Value::String(d.to_string()),
        toml::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(toml_to_json).collect())
        }
        toml::Value::Table(t) => {
            let mut map = serde_json::Map::new();
            for (k, val) in t.iter() {
                map.insert(k.clone(), toml_to_json(val));
            }
            serde_json::Value::Object(map)
        }
    }
}

/// 把 overlay 合并进 base，并更新溯源表。
///
/// `provenance` 的键为叶子路径（数组不带下标），值为最终生效层。
pub fn merge_table(
    base: &mut toml::Table,
    overlay: &toml::Table,
    layer: Layer,
    provenance: &mut BTreeMap<String, Layer>,
) {
    for (key, value) in overlay.iter() {
        match (base.get_mut(key), value) {
            (Some(toml::Value::Table(base_inner)), toml::Value::Table(overlay_inner)) => {
                merge_table(base_inner, overlay_inner, layer, provenance);
            }
            _ => {
                base.insert(key.clone(), value.clone());
            }
        }
    }
    // 记录本层实际决定的叶子路径。
    let mut leaves = Vec::new();
    collect_leaf_paths("", overlay, &mut leaves);
    for path in leaves {
        provenance.insert(path, layer);
    }
}

/// 收集表中的叶子路径（数组记为不带下标的路径）。
pub fn collect_leaf_paths(prefix: &str, table: &toml::Table, out: &mut Vec<String>) {
    for (key, value) in table.iter() {
        let path = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}.{key}")
        };
        match value {
            toml::Value::Table(inner) => collect_leaf_paths(&path, inner, out),
            _ => out.push(path),
        }
    }
}

/// 按点分路径写入值（中间表自动创建；非表中间节点会被覆盖为表）。
pub fn insert_path(table: &mut toml::Table, segments: &[String], value: toml::Value) {
    let Some((head, rest)) = segments.split_first() else {
        return;
    };
    if rest.is_empty() {
        table.insert(head.clone(), value);
        return;
    }
    let entry = table
        .entry(head.clone())
        .or_insert_with(|| toml::Value::Table(toml::Table::new()));
    if !matches!(entry, toml::Value::Table(_)) {
        *entry = toml::Value::Table(toml::Table::new());
    }
    if let toml::Value::Table(inner) = entry {
        insert_path(inner, rest, value);
    }
}

/// 解析 TOML 文本为表；失败时转成带行号的 [`ConfigIssue`]。
pub fn parse_table(text: &str, label: &str) -> Result<toml::Table, ConfigIssue> {
    toml::from_str::<toml::Table>(text).map_err(|e| {
        ConfigIssue::error(
            codes::PARSE,
            "<document>",
            short(text),
            "合法 TOML 文档",
            format!("TOML 解析失败：{e}"),
        )
        .at(label.to_string())
    })
}
