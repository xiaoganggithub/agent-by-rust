//! 配置加载与四层合并（CFG-01）。
//!
//! 优先级（低 → 高）：**内置默认 < 配置文件 < 环境变量 < 运行时覆盖**。
//!
//! 加载流程：
//! 1. 内置默认层 = `Config::default()` 序列化结果。
//! 2. 逐层解析 + [`crate::spec`] 未知字段/类型检查（**未知字段必须启动失败并指出字段路径**）。
//! 3. 逐层深度合并，记录溯源（每个叶子路径由哪一层决定）。
//! 4. 反序列化为强类型 `Config`，再走 [`crate::validate`]（fail-fast）。
//! 5. 产出 [`EffectiveConfig`]：可导出「生效配置」用于排查。

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use agent_core::error::Result;

use crate::error::{ConfigIssue, codes, issues_to_error};
use crate::layer::{
    Layer, SourceInfo, collect_leaf_paths, defaults_table, json_to_toml, merge_table, parse_table,
    toml_to_json,
};
use crate::providers::{self, ResolvedModel};
use crate::schema::Config;
use crate::spec;
use crate::validate::collect_issues;

/// 环境变量层默认前缀。`AGENT_CONFIG__LLM__TEMPERATURE=0.7` → `llm.temperature`。
pub const DEFAULT_ENV_PREFIX: &str = "AGENT_CONFIG__";

/// 运行时覆盖（最高优先级层）。用于 CLI 参数与热更新 patch。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Overrides {
    table: toml::Table,
}

impl Overrides {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_table(table: toml::Table) -> Self {
        Self { table }
    }

    /// 从 JSON 构造（`null` 字段会被忽略）。
    pub fn from_json(value: &serde_json::Value) -> Self {
        match json_to_toml(value) {
            Some(toml::Value::Table(t)) => Self { table: t },
            _ => Self::default(),
        }
    }

    /// 设置点分路径的值（中间表自动创建）。
    pub fn set(mut self, path: &str, value: impl Into<toml::Value>) -> Self {
        let segments: Vec<String> = path
            .split('.')
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect();
        if segments.is_empty() {
            return self;
        }
        crate::layer::insert_path(&mut self.table, &segments, value.into());
        self
    }

    pub fn table(&self) -> &toml::Table {
        &self.table
    }

    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    /// 本 patch 触及的叶子路径。
    pub fn paths(&self) -> Vec<String> {
        let mut out = Vec::new();
        collect_leaf_paths("", &self.table, &mut out);
        out.sort();
        out
    }
}

/// 加载选项。
#[derive(Debug, Clone)]
pub struct LoadOptions {
    /// 配置文件路径（存在才读；显式指定但不存在会报错）。
    pub file: Option<PathBuf>,
    /// 直接给配置文件内容（测试 / stdin）。
    pub file_text: Option<String>,
    /// 环境变量表；`None` 表示不读环境变量层。
    pub env: Option<BTreeMap<String, String>>,
    pub env_prefix: String,
    pub overrides: Overrides,
    /// 是否执行校验（诊断时可关闭）。
    pub validate: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            file: None,
            file_text: None,
            env: None,
            env_prefix: DEFAULT_ENV_PREFIX.to_string(),
            overrides: Overrides::new(),
            validate: true,
        }
    }
}

impl LoadOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn file(mut self, path: impl Into<PathBuf>) -> Self {
        self.file = Some(path.into());
        self
    }

    pub fn file_text(mut self, text: impl Into<String>) -> Self {
        self.file_text = Some(text.into());
        self
    }

    /// 注入环境变量表（测试用，避免读进程环境）。
    pub fn env_map(mut self, vars: BTreeMap<String, String>) -> Self {
        self.env = Some(vars);
        self
    }

    /// 读当前进程环境变量。
    pub fn process_env(mut self) -> Self {
        self.env = Some(std::env::vars().collect());
        self
    }

    pub fn env_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.env_prefix = prefix.into();
        self
    }

    pub fn overrides(mut self, overrides: Overrides) -> Self {
        self.overrides = overrides;
        self
    }

    pub fn skip_validation(mut self) -> Self {
        self.validate = false;
        self
    }
}

/// 生效配置：强类型配置 + 合并后的原始表 + 溯源 + 来源 + 警告。
#[derive(Debug, Clone)]
pub struct EffectiveConfig {
    config: Config,
    table: toml::Table,
    provenance: BTreeMap<String, Layer>,
    sources: Vec<SourceInfo>,
    warnings: Vec<ConfigIssue>,
    version: u64,
}

impl EffectiveConfig {
    /// 强类型配置。
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// 合并后的原始表（含各层结果）。
    pub fn table(&self) -> &toml::Table {
        &self.table
    }

    /// 某个叶子路径最终由哪一层决定。
    pub fn layer_of(&self, path: &str) -> Option<Layer> {
        self.provenance.get(path).copied()
    }

    /// 全部溯源（路径 → 层）。
    pub fn provenance(&self) -> &BTreeMap<String, Layer> {
        &self.provenance
    }

    /// 各层来源信息。
    pub fn sources(&self) -> &[SourceInfo] {
        &self.sources
    }

    /// 校验期产生的警告（不影响启动）。
    pub fn warnings(&self) -> &[ConfigIssue] {
        &self.warnings
    }

    /// 配置版本（热更新每次 +1）。
    pub fn version(&self) -> u64 {
        self.version
    }

    /// 导出「生效配置」为 JSON（排查用）。
    pub fn effective_json(&self) -> serde_json::Value {
        toml_to_json(&toml::Value::Table(self.table.clone()))
    }

    /// 导出「生效配置」为 TOML 文本（排查用）。
    pub fn effective_toml(&self) -> Result<String> {
        toml::to_string_pretty(&self.table).map_err(|e| {
            agent_core::AgentError::config(format!("导出生效配置失败：{e}"))
                .with_code("config.export_failed")
        })
    }

    /// 逐路径说明「值来自哪一层」。
    pub fn explain(&self) -> String {
        let mut lines = Vec::new();
        for (path, layer) in &self.provenance {
            let value = lookup(&self.table, path)
                .map(|v| format!("{v:?}"))
                .unwrap_or_else(|| "<absent>".to_string());
            lines.push(format!("{path} = {value}  <- {}", layer.label()));
        }
        lines.sort();
        lines.join("\n")
    }

    /// 解析后的模型（含别名映射结果）。
    pub fn resolved_model(&self) -> Option<ResolvedModel<'static>> {
        providers::resolve_model(&self.config.llm.provider, &self.config.llm.model)
    }

    /// 生效 base_url（未覆盖时用 provider 事实；strict 用 /beta）。
    pub fn effective_base_url(&self) -> Option<String> {
        if let Some(url) = &self.config.llm.base_url {
            return Some(url.clone());
        }
        let p = providers::provider(&self.config.llm.provider)?;
        Some(if self.config.llm.strict_tools {
            p.beta_base_url.clone()
        } else {
            p.base_url.clone()
        })
    }

    /// 生效价目表（内置占位 + 覆盖）。
    pub fn price_table(&self) -> agent_core::pricing::PriceTable {
        crate::pricing::price_table_for_config(&self.config)
    }

    /// 在当前配置上叠加一层运行时覆盖并重新校验（CFG-04 热更新用）。
    pub fn with_overrides(&self, patch: &Overrides, version: u64) -> Result<EffectiveConfig> {
        let mut issues = Vec::new();
        spec::check_table(patch.table(), "", &mut issues);
        let mut source = SourceInfo::new(Layer::Override, "override");
        for path in patch.paths() {
            source = source.with_path_label(path.clone(), format!("override:{path}"));
        }
        source.attach(&mut issues);
        if let Some(err) = issues_to_error(&issues) {
            return Err(err);
        }

        let mut table = self.table.clone();
        let mut provenance = self.provenance.clone();
        merge_table(&mut table, patch.table(), Layer::Override, &mut provenance);

        let mut sources = self.sources.clone();
        sources.push(source);
        assemble(table, provenance, sources, true, version)
    }
}

fn lookup<'a>(table: &'a toml::Table, path: &str) -> Option<&'a toml::Value> {
    let mut cursor = table;
    let segments: Vec<&str> = path.split('.').collect();
    for (i, seg) in segments.iter().enumerate() {
        let value = cursor.get(*seg)?;
        if i + 1 == segments.len() {
            return Some(value);
        }
        cursor = match value {
            toml::Value::Table(t) => t,
            _ => return None,
        };
    }
    None
}

/// 默认配置文件路径（`~/.config/agent-by-rust/config.toml`）。
pub fn default_config_path() -> Option<PathBuf> {
    dirs::config_dir().map(|d| d.join("agent-by-rust").join("config.toml"))
}

/// 加载配置（四层合并 + 校验）。
pub fn load(opts: LoadOptions) -> Result<EffectiveConfig> {
    let mut issues: Vec<ConfigIssue> = Vec::new();
    let mut sources: Vec<SourceInfo> = Vec::new();
    let mut provenance: BTreeMap<String, Layer> = BTreeMap::new();

    // 1. 内置默认层
    let mut table = defaults_table();
    let mut leaves = Vec::new();
    collect_leaf_paths("", &table, &mut leaves);
    for path in leaves {
        provenance.insert(path, Layer::Default);
    }

    // 2. 配置文件层
    let file_layer = read_file_layer(&opts, &mut issues)?;
    if let Some((label, text, parsed)) = file_layer {
        let mut source = SourceInfo::new(Layer::File, label).with_text(text);
        let mut layer_issues = Vec::new();
        spec::check_table(&parsed, "", &mut layer_issues);
        source.attach(&mut layer_issues);
        issues.extend(layer_issues);
        merge_table(&mut table, &parsed, Layer::File, &mut provenance);
        sources.push(source);
    }

    // 3. 环境变量层
    if let Some(vars) = &opts.env {
        let mut labels = BTreeMap::new();
        let env_table = env_table(vars, &opts.env_prefix, &mut labels);
        if !env_table.is_empty() {
            let mut source = SourceInfo::new(Layer::Env, "env");
            for (path, var) in labels {
                source = source.with_path_label(path, format!("env:{var}"));
            }
            let mut layer_issues = Vec::new();
            spec::check_table(&env_table, "", &mut layer_issues);
            source.attach(&mut layer_issues);
            issues.extend(layer_issues);
            merge_table(&mut table, &env_table, Layer::Env, &mut provenance);
            sources.push(source);
        }
    }

    // 4. 运行时覆盖层
    if !opts.overrides.is_empty() {
        let mut source = SourceInfo::new(Layer::Override, "override");
        for path in opts.overrides.paths() {
            source = source.with_path_label(path.clone(), format!("override:{path}"));
        }
        let mut layer_issues = Vec::new();
        spec::check_table(opts.overrides.table(), "", &mut layer_issues);
        source.attach(&mut layer_issues);
        issues.extend(layer_issues);
        merge_table(
            &mut table,
            opts.overrides.table(),
            Layer::Override,
            &mut provenance,
        );
        sources.push(source);
    }

    if let Some(err) = issues_to_error(&issues) {
        return Err(err);
    }

    assemble(table, provenance, sources, opts.validate, 0)
}

/// 便捷入口：仅配置文件内容。
pub fn load_from_str(text: &str) -> Result<EffectiveConfig> {
    load(LoadOptions::new().file_text(text))
}

fn read_file_layer(
    opts: &LoadOptions,
    issues: &mut Vec<ConfigIssue>,
) -> Result<Option<(String, String, toml::Table)>> {
    if let Some(text) = &opts.file_text {
        let label = opts
            .file
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "<inline>".to_string());
        let parsed = match parse_table(text, &label) {
            Ok(t) => t,
            Err(issue) => {
                issues.push(issue);
                return Ok(None);
            }
        };
        return Ok(Some((label, text.clone(), parsed)));
    }
    let Some(path) = &opts.file else {
        return Ok(None);
    };
    match std::fs::read_to_string(path) {
        Ok(text) => {
            let label = path.display().to_string();
            match parse_table(&text, &label) {
                Ok(parsed) => Ok(Some((label, text, parsed))),
                Err(issue) => {
                    issues.push(issue);
                    Ok(None)
                }
            }
        }
        Err(e) => {
            issues.push(
                ConfigIssue::error(
                    codes::IO,
                    "<file>",
                    path.display().to_string(),
                    "可读的 TOML 文件",
                    format!("读取配置文件失败：{e}"),
                )
                .at(path.display().to_string()),
            );
            Ok(None)
        }
    }
}

/// 环境变量 → 配置表。`AGENT_CONFIG__LLM__MODEL=x` → `llm.model = "x"`。
pub fn env_table(
    vars: &BTreeMap<String, String>,
    prefix: &str,
    labels: &mut BTreeMap<String, String>,
) -> toml::Table {
    let mut table = toml::Table::new();
    for (key, raw) in vars {
        let Some(rest) = key.strip_prefix(prefix) else {
            continue;
        };
        if rest.is_empty() {
            continue;
        }
        let segments: Vec<String> = rest.split("__").map(|s| s.to_ascii_lowercase()).collect();
        if segments.iter().any(|s| s.is_empty()) {
            continue;
        }
        let path = segments.join(".");
        let value = parse_env_value(raw);
        crate::layer::insert_path(&mut table, &segments, value);
        labels.insert(path, key.clone());
    }
    table
}

/// 环境变量值解析：能按 TOML 标量解析就解析，否则当字符串。
///
/// 必须包成 `value = <raw>` 再解析：`toml::from_str("0.7")`/`toml::from_str("7")`
/// 会把裸标量当成 TOML 日期时间（小时/分钟），导致 float/int 被误判成字符串。
fn parse_env_value(raw: &str) -> toml::Value {
    let wrapped = format!("value = {raw}");
    let Ok(table) = toml::from_str::<toml::Table>(&wrapped) else {
        return toml::Value::String(raw.to_string());
    };
    match table.get("value") {
        // 日期时间在配置里按字符串处理（价目生效日期等字段就是 String）。
        Some(toml::Value::Datetime(d)) => toml::Value::String(d.to_string()),
        Some(v) => v.clone(),
        None => toml::Value::String(raw.to_string()),
    }
}

fn assemble(
    table: toml::Table,
    provenance: BTreeMap<String, Layer>,
    sources: Vec<SourceInfo>,
    validate: bool,
    version: u64,
) -> Result<EffectiveConfig> {
    let config: Config = toml::Value::Table(table.clone()).try_into().map_err(|e| {
        ConfigIssue::error(
            codes::DESERIALIZE,
            "<merged>",
            crate::error::short(format!("{e}")),
            "与 Config 结构一致",
            format!("合并结果无法反序列化为强类型配置：{e}"),
        )
        .to_agent_error()
    })?;

    let mut warnings = Vec::new();
    if validate {
        let issues = collect_issues(&config);
        // 校验问题尽量定位到来源层（取最后一层提供该路径的来源）。
        let mut located = issues.clone();
        for source in sources.iter().rev() {
            source.attach(&mut located);
        }
        if let Some(err) = issues_to_error(&located) {
            return Err(err);
        }
        warnings = located
            .into_iter()
            .filter(|i| !i.is_error())
            .collect::<Vec<_>>();
    }

    Ok(EffectiveConfig {
        config,
        table,
        provenance,
        sources,
        warnings,
        version,
    })
}

/// 读取存在的默认配置文件（不存在则返回 `None`）。
pub fn load_default_file() -> Result<Option<EffectiveConfig>> {
    let Some(path) = default_config_path() else {
        return Ok(None);
    };
    if !Path::new(&path).exists() {
        return Ok(None);
    }
    load(LoadOptions::new().file(path)).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_value_parsing_falls_back_to_string() {
        assert!(matches!(parse_env_value("0.7"), toml::Value::Float(_)));
        assert!(matches!(parse_env_value("42"), toml::Value::Integer(_)));
        assert!(matches!(
            parse_env_value("true"),
            toml::Value::Boolean(true)
        ));
        assert!(matches!(parse_env_value("hello"), toml::Value::String(_)));
        assert!(matches!(
            parse_env_value("2026-01-01"),
            toml::Value::String(_)
        ));
    }

    #[test]
    fn env_table_maps_double_underscore_to_nesting() {
        let vars = BTreeMap::from([
            (
                "AGENT_CONFIG__LLM__MODEL".to_string(),
                "deepseek-v4-pro".to_string(),
            ),
            (
                "AGENT_CONFIG__LIMITS__BUDGET__MAX_STEPS".to_string(),
                "7".to_string(),
            ),
            ("OTHER".to_string(), "x".to_string()),
        ]);
        let mut labels = BTreeMap::new();
        let table = env_table(&vars, DEFAULT_ENV_PREFIX, &mut labels);
        assert_eq!(table["llm"]["model"].as_str(), Some("deepseek-v4-pro"));
        assert_eq!(table["limits"]["budget"]["max_steps"].as_integer(), Some(7));
        assert!(!table.contains_key("other"));
        assert!(labels.contains_key("llm.model"));
    }

    #[test]
    fn overrides_set_creates_nested_tables() {
        let o = Overrides::new()
            .set("llm.model", "deepseek-v4-pro")
            .set("limits.budget.max_steps", 3i64);
        assert_eq!(o.table()["llm"]["model"].as_str(), Some("deepseek-v4-pro"));
        assert_eq!(
            o.table()["limits"]["budget"]["max_steps"].as_integer(),
            Some(3)
        );
        assert_eq!(
            o.paths(),
            vec![
                "limits.budget.max_steps".to_string(),
                "llm.model".to_string()
            ]
        );
    }
}
