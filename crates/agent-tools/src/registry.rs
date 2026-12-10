//! TOOL-01 工具注册表。
//!
//! 要点：
//! - 并发读（`RwLock`），注册/注销持写锁；读路径不阻塞彼此。
//! - **名称冲突必须报错**，禁止静默覆盖（否则权限审计会指向错误的工具）。
//! - `specs()` 按**注册顺序**返回（缓存前缀稳定，TOOL-01「工具定义顺序固定」）。
//! - `subset()` 忽略未知名，但通过 [`InMemoryToolRegistry::subset_report`] 让忽略可观测。
//! - 每个条目带来源（[`ToolSource`]）与版本，供权限默认级别与审计使用。

use std::collections::HashMap;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use agent_core::error::{AgentError, Result};
use agent_core::traits::tool::{Tool, ToolRegistry, ToolSource, ToolSpec};
use serde_json::Value;

/// 工具名最大长度。
pub const MAX_TOOL_NAME_LEN: usize = 64;
/// 工具描述最大长度（描述质量校验：过长的描述浪费上下文预算）。
pub const MAX_DESCRIPTION_LEN: usize = 4096;

#[derive(Default)]
struct Inner {
    /// 注册顺序（稳定导出）。
    order: Vec<String>,
    tools: HashMap<String, Arc<dyn Tool>>,
}

/// 内存工具注册表。
#[derive(Default)]
pub struct InMemoryToolRegistry {
    inner: RwLock<Inner>,
}

impl std::fmt::Debug for InMemoryToolRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InMemoryToolRegistry")
            .field("tools", &self.names())
            .finish()
    }
}

/// `subset` 的可观测结果：拿到了什么、忽略了什么。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SubsetReport {
    /// 命中的工具规格（按请求顺序去重）。
    pub specs: Vec<ToolSpec>,
    /// 被忽略的未知名（调用方应记录/告警）。
    pub unknown: Vec<String>,
}

impl InMemoryToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// 注册全部内置工具（read_file / list_dir / search_text / write_file / run_command）。
    pub fn with_builtins() -> Self {
        let reg = Self::new();
        for tool in crate::builtin::builtin_tools() {
            // 内置工具的规格在构造期已自洽，注册失败属于框架 bug。
            if let Err(err) = reg.register(tool) {
                tracing::error!(error = %err, "内置工具注册失败");
            }
        }
        reg
    }

    fn read(&self) -> RwLockReadGuard<'_, Inner> {
        // 锁中毒说明有线程在持锁时 panic；注册表本身状态仍自洽，降级为继续使用。
        self.inner.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> RwLockWriteGuard<'_, Inner> {
        self.inner.write().unwrap_or_else(|e| e.into_inner())
    }

    /// 已注册工具数量。
    pub fn len(&self) -> usize {
        self.read().tools.len()
    }

    pub fn is_empty(&self) -> bool {
        self.read().tools.is_empty()
    }

    /// 已注册工具名（注册顺序）。
    pub fn names(&self) -> Vec<String> {
        self.read().order.clone()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.read().tools.contains_key(name)
    }

    /// 单个工具规格。
    pub fn spec(&self, name: &str) -> Option<ToolSpec> {
        self.read().tools.get(name).map(|t| t.spec().clone())
    }

    /// 工具来源（权限默认级别：MCP/连接器工具默认 Ask）。
    pub fn source_of(&self, name: &str) -> Option<ToolSource> {
        self.read().tools.get(name).map(|t| t.spec().source.clone())
    }

    /// 工具版本（指标下钻与审计）。
    pub fn version_of(&self, name: &str) -> Option<String> {
        self.read()
            .tools
            .get(name)
            .map(|t| t.spec().version.clone())
    }

    /// 工具裁剪的可观测版本：未知名进入 `unknown` 并打 `warn` 日志。
    pub fn subset_report(&self, names: &[String]) -> SubsetReport {
        let inner = self.read();
        let mut specs = Vec::new();
        let mut unknown = Vec::new();
        let mut seen: Vec<&str> = Vec::new();
        for name in names {
            if seen.contains(&name.as_str()) {
                continue;
            }
            seen.push(name.as_str());
            match inner.tools.get(name) {
                Some(tool) => specs.push(tool.spec().clone()),
                None => {
                    tracing::warn!(tool = %name, "工具裁剪忽略未注册的工具名");
                    unknown.push(name.clone());
                }
            }
        }
        SubsetReport { specs, unknown }
    }

    /// 导出工具清单（JSON），与 `specs()` 严格一致（TOOL-01 验收）。
    pub fn export_json(&self) -> Result<Value> {
        serde_json::to_value(self.specs()).map_err(|e| {
            AgentError::internal("工具清单序列化失败")
                .with_code("tool.export_failed")
                .with_source(e)
        })
    }

    /// 清空注册表（测试与热更新用）。
    pub fn clear(&self) {
        let mut inner = self.write();
        inner.order.clear();
        inner.tools.clear();
    }

    /// 注册期校验（名称、描述、schema 形状）。
    fn validate_for_registration(spec: &ToolSpec) -> Result<()> {
        validate_tool_name(&spec.name)?;
        if spec.description.trim().is_empty() {
            return Err(AgentError::config(format!(
                "工具 `{}` 的描述为空；描述是模型选择工具的唯一依据",
                spec.name
            ))
            .with_code("tool.empty_description")
            .with_hint("补充「做什么 + 何时用 + 关键参数」"));
        }
        if spec.description.chars().count() > MAX_DESCRIPTION_LEN {
            return Err(AgentError::config(format!(
                "工具 `{}` 的描述超过 {} 字符",
                spec.name, MAX_DESCRIPTION_LEN
            ))
            .with_code("tool.description_too_long"));
        }
        let obj = spec.parameters.as_object().ok_or_else(|| {
            AgentError::config(format!(
                "工具 `{}` 的 parameters 必须是 JSON Schema 对象",
                spec.name
            ))
            .with_code("tool.invalid_schema")
        })?;
        match obj.get("type").and_then(Value::as_str) {
            Some("object") => {}
            Some(other) => {
                return Err(AgentError::config(format!(
                    "工具 `{}` 的 parameters.type 必须是 `object`，实际 `{other}`",
                    spec.name
                ))
                .with_code("tool.invalid_schema"));
            }
            None => {
                return Err(AgentError::config(format!(
                    "工具 `{}` 的 parameters 缺少 `type: object`",
                    spec.name
                ))
                .with_code("tool.invalid_schema"));
            }
        }
        if let Some(props) = obj.get("properties")
            && !props.is_object()
        {
            return Err(AgentError::config(format!(
                "工具 `{}` 的 parameters.properties 必须是对象",
                spec.name
            ))
            .with_code("tool.invalid_schema"));
        }
        if let Some(req) = obj.get("required")
            && !req.is_array()
        {
            return Err(AgentError::config(format!(
                "工具 `{}` 的 parameters.required 必须是数组",
                spec.name
            ))
            .with_code("tool.invalid_schema"));
        }
        Ok(())
    }
}

/// 工具名合法性：非空、≤64、仅 `[A-Za-z0-9_.-]`，首字符为字母或下划线。
pub fn validate_tool_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(AgentError::config("工具名不能为空").with_code("tool.invalid_name"));
    }
    if name.chars().count() > MAX_TOOL_NAME_LEN {
        return Err(
            AgentError::config(format!("工具名 `{name}` 超过 {MAX_TOOL_NAME_LEN} 字符"))
                .with_code("tool.invalid_name"),
        );
    }
    let mut chars = name.chars();
    let first = chars.next().unwrap_or(' ');
    if !(first.is_ascii_alphabetic() || first == '_') {
        return Err(
            AgentError::config(format!("工具名 `{name}` 必须以字母或下划线开头"))
                .with_code("tool.invalid_name"),
        );
    }
    if let Some(bad) = name
        .chars()
        .find(|c| !(c.is_ascii_alphanumeric() || *c == '_' || *c == '.' || *c == '-'))
    {
        return Err(AgentError::config(format!(
            "工具名 `{name}` 含非法字符 `{bad}`（仅允许 A-Za-z0-9_.-）"
        ))
        .with_code("tool.invalid_name"));
    }
    Ok(())
}

impl ToolRegistry for InMemoryToolRegistry {
    fn register(&self, tool: Arc<dyn Tool>) -> Result<()> {
        let spec = tool.spec().clone();
        Self::validate_for_registration(&spec)?;
        let mut inner = self.write();
        if let Some(existing) = inner.tools.get(&spec.name) {
            let ex = existing.spec();
            return Err(AgentError::config(format!(
                "工具名 `{}` 已注册（来源 {:?}，版本 {}），禁止静默覆盖",
                spec.name, ex.source, ex.version
            ))
            .with_code("tool.duplicate_name")
            .with_hint("先调用 unregister，或给新工具换一个名字"));
        }
        inner.order.push(spec.name.clone());
        inner.tools.insert(spec.name, tool);
        Ok(())
    }

    fn unregister(&self, name: &str) -> Result<()> {
        let mut inner = self.write();
        if inner.tools.remove(name).is_none() {
            return Err(
                AgentError::tool(name, format!("工具 `{name}` 未注册")).with_code("tool.not_found")
            );
        }
        inner.order.retain(|n| n != name);
        Ok(())
    }

    fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.read().tools.get(name).cloned()
    }

    fn specs(&self) -> Vec<ToolSpec> {
        let inner = self.read();
        inner
            .order
            .iter()
            .filter_map(|n| inner.tools.get(n).map(|t| t.spec().clone()))
            .collect()
    }

    fn subset(&self, names: &[String]) -> Vec<ToolSpec> {
        self.subset_report(names).specs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::traits::tool::{RiskLevel, SideEffect, read_only_spec, write_spec};
    use async_trait::async_trait;

    #[derive(Debug)]
    struct Stub {
        spec: ToolSpec,
    }

    impl Stub {
        fn new(name: &str) -> Self {
            let mut spec = read_only_spec(name, "stub tool for tests");
            spec.parameters = serde_json::json!({
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "required": ["x"],
                "additionalProperties": false
            });
            Self { spec }
        }
    }

    #[async_trait]
    impl Tool for Stub {
        fn spec(&self) -> &ToolSpec {
            &self.spec
        }
        async fn call(
            &self,
            _args: Value,
            _ctx: agent_core::traits::tool::ToolContext,
        ) -> Result<agent_core::traits::tool::ToolOutput> {
            Ok(agent_core::traits::tool::ToolOutput::ok("stub"))
        }
    }

    fn arc_stub(name: &str) -> Arc<dyn Tool> {
        Arc::new(Stub::new(name))
    }

    #[test]
    fn register_and_get_roundtrip() {
        let reg = InMemoryToolRegistry::new();
        reg.register(arc_stub("alpha")).expect("register");
        assert_eq!(reg.len(), 1);
        assert!(reg.contains("alpha"));
        assert!(reg.get("alpha").is_some());
        assert!(reg.get("missing").is_none());
        assert_eq!(reg.version_of("alpha").as_deref(), Some("0.1.0"));
        assert_eq!(reg.source_of("alpha"), Some(ToolSource::Builtin));
    }

    #[test]
    fn duplicate_name_is_rejected_and_original_kept() {
        let reg = InMemoryToolRegistry::new();
        reg.register(arc_stub("alpha")).expect("first register");

        let mut dup = Stub::new("alpha");
        dup.spec.description = "second".into();
        dup.spec.source = ToolSource::Mcp {
            server: "srv".into(),
        };
        let err = reg
            .register(Arc::new(dup))
            .expect_err("duplicate must fail");
        assert_eq!(err.sub_code(), "tool.duplicate_name");
        assert!(err.user_message().contains("alpha"));

        // 原工具未被覆盖
        let kept = reg.spec("alpha").expect("original kept");
        assert_eq!(kept.source, ToolSource::Builtin);
        assert_eq!(reg.len(), 1);
    }

    #[test]
    fn invalid_name_and_schema_rejected_at_registration() {
        let reg = InMemoryToolRegistry::new();
        for bad in ["", "1abc", "has space", "bad/name"] {
            let mut stub = Stub::new("ok");
            stub.spec.name = bad.to_string();
            let err = reg.register(Arc::new(stub)).expect_err("bad name");
            assert_eq!(err.sub_code(), "tool.invalid_name", "name={bad:?}");
        }

        let mut no_type = Stub::new("b");
        no_type.spec.parameters = serde_json::json!({"properties": {}});
        assert_eq!(
            reg.register(Arc::new(no_type))
                .expect_err("schema without type")
                .sub_code(),
            "tool.invalid_schema"
        );

        let mut empty_desc = Stub::new("c");
        empty_desc.spec.description = "   ".into();
        assert_eq!(
            reg.register(Arc::new(empty_desc))
                .expect_err("empty description")
                .sub_code(),
            "tool.empty_description"
        );
    }

    #[test]
    fn unregister_removes_and_reports_not_found() {
        let reg = InMemoryToolRegistry::new();
        reg.register(arc_stub("alpha")).expect("register");
        reg.unregister("alpha").expect("unregister");
        assert!(reg.is_empty());
        let err = reg.unregister("alpha").expect_err("second unregister");
        assert_eq!(err.sub_code(), "tool.not_found");
    }

    #[test]
    fn specs_preserve_registration_order_with_source_and_version() {
        let reg = InMemoryToolRegistry::new();
        reg.register(arc_stub("zeta")).expect("z");
        reg.register(arc_stub("alpha")).expect("a");
        let names: Vec<String> = reg.specs().into_iter().map(|s| s.name).collect();
        assert_eq!(names, vec!["zeta".to_string(), "alpha".to_string()]);

        let exported = reg.export_json().expect("export");
        let arr = exported.as_array().expect("array");
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["name"], "zeta");
        assert_eq!(arr[0]["source"]["kind"], "builtin");
        assert_eq!(arr[0]["version"], "0.1.0");
    }

    #[test]
    fn subset_ignores_unknown_but_reports_it() {
        let reg = InMemoryToolRegistry::new();
        reg.register(arc_stub("alpha")).expect("a");
        reg.register(arc_stub("beta")).expect("b");

        let report =
            reg.subset_report(&["beta".to_string(), "nope".to_string(), "beta".to_string()]);
        assert_eq!(report.specs.len(), 1, "去重且只保留命中项");
        assert_eq!(report.specs[0].name, "beta");
        assert_eq!(report.unknown, vec!["nope".to_string()]);

        // trait 方法：未知名被忽略（不报错），但可通过 subset_report 观测
        let specs = reg.subset(&["alpha".to_string(), "nope".to_string()]);
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].name, "alpha");
    }

    #[test]
    fn spec_helpers_keep_declared_side_effects() {
        let ro = read_only_spec("r", "d");
        assert!(ro.is_read_only());
        assert!(ro.idempotent);
        let w = write_spec("w", "d");
        assert!(!w.is_read_only());
        assert!(!w.idempotent);
        assert_eq!(w.side_effect, SideEffect::WriteLocal);
        assert_eq!(w.risk, RiskLevel::Medium);
    }

    #[test]
    fn concurrent_reads_and_registration_are_safe() {
        let reg = Arc::new(InMemoryToolRegistry::new());
        let mut handles = Vec::new();
        for i in 0..8 {
            let r = reg.clone();
            handles.push(std::thread::spawn(move || {
                r.register(arc_stub(&format!("tool_{i}")))
                    .expect("register in thread");
            }));
        }
        for h in handles {
            h.join().expect("thread join");
        }
        let readers: Vec<_> = (0..8)
            .map(|_| {
                let r = reg.clone();
                std::thread::spawn(move || {
                    for _ in 0..50 {
                        let _ = r.specs();
                        let _ = r.get("tool_0");
                    }
                })
            })
            .collect();
        for h in readers {
            h.join().expect("reader join");
        }
        assert_eq!(reg.len(), 8);
        assert_eq!(reg.specs().len(), 8);
    }

    #[test]
    fn builtins_register_without_conflict() {
        let reg = InMemoryToolRegistry::with_builtins();
        let names = reg.names();
        for expected in [
            "read_file",
            "list_dir",
            "search_text",
            "write_file",
            "run_command",
        ] {
            assert!(names.contains(&expected.to_string()), "缺少 {expected}");
        }
    }
}
