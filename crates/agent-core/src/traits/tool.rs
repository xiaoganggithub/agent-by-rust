//! 工具契约与注册表（TOOL-01/02/03）。
//!
//! 边界：工具**不做权限判定**（走 PERM），只负责参数校验后的执行与结果治理。
//!
//! 分级隔离（D5）：工具通过 [`SideEffect`] 与 [`RiskLevel`] 自报副作用与风险，
//! 由运行时决定隔离级别（进程内 / 子进程 / 沙箱）与默认权限级别（D9：只读 Auto，写操作 Ask）。

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cancel::CancelToken;
use crate::error::{AgentError, Result};
use crate::event::{EventContext, EventSink};
use crate::ids::{StepId, TaskId, TraceId, TurnId};

/// 工具副作用类别。权限策略与隔离级别都从这里推导。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SideEffect {
    /// 无副作用（纯计算）。
    None,
    /// 只读本地（读文件、列目录、搜索）。
    ReadLocal,
    /// 写本地（写文件、删文件、改配置）。
    WriteLocal,
    /// 执行代码/命令。
    Execute,
    /// 访问网络（只读抓取、搜索）。
    Network,
    /// 向外部发送消息/通知（**不可逆**，永不 Auto）。
    ExternalSend,
    /// 破坏性操作（删除、覆盖不可恢复）。
    Destructive,
}

impl SideEffect {
    /// 是否只读（只读工具在 D9 下默认 Auto）。
    pub fn is_read_only(&self) -> bool {
        matches!(self, Self::None | Self::ReadLocal | Self::Network)
    }

    /// 是否不可逆（不可逆操作永不自动放行）。
    pub fn is_irreversible(&self) -> bool {
        matches!(self, Self::ExternalSend | Self::Destructive)
    }
}

/// 风险等级。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RiskLevel {
    Safe,
    Low,
    Medium,
    High,
    Critical,
}

/// 工具来源（用于可信度校验与审计，XC-10）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ToolSource {
    /// 框架内置。
    Builtin,
    /// 来自 Skill。
    Skill { skill_id: String },
    /// 来自 MCP 服务。
    Mcp { server: String },
    /// 来自连接器。
    Connector { name: String },
}

/// 工具规格：发给模型的定义 + 运行时策略元数据。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema（Draft 2020-12）。strict 模式下约束严格，必须规范化（LLM-08）。
    pub parameters: Value,
    pub side_effect: SideEffect,
    pub risk: RiskLevel,
    /// 是否幂等（幂等工具可安全重试）。
    #[serde(default)]
    pub idempotent: bool,
    /// 默认超时。运行时可用配置覆盖。
    #[serde(default = "default_timeout")]
    pub default_timeout: Duration,
    pub source: ToolSource,
    /// 工具版本。
    #[serde(default)]
    pub version: String,
}

fn default_timeout() -> Duration {
    Duration::from_secs(30)
}

impl ToolSpec {
    /// 只读工具（在 D9 下默认 Auto）。
    pub fn is_read_only(&self) -> bool {
        self.side_effect.is_read_only()
    }

    /// 不可逆操作（永不 Auto）。
    pub fn is_irreversible(&self) -> bool {
        self.side_effect.is_irreversible()
    }

    /// 校验模型给出的参数是否符合 schema 的顶层约束（必填字段 + 类型）。
    ///
    /// 说明：这是轻量校验（不引入完整 JSON Schema 引擎）；完整校验由 TOOL-02 的
    /// 校验器实现，本方法保证契约层面的一致性。
    pub fn validate_arguments(&self, args: &Value) -> Result<()> {
        let obj = args.as_object().ok_or_else(|| {
            AgentError::invalid_argument(format!("{}.arguments", self.name), "参数必须是 JSON 对象")
        })?;

        if let Some(required) = self.parameters.get("required").and_then(|r| r.as_array()) {
            for field in required.iter().filter_map(|f| f.as_str()) {
                if !obj.contains_key(field) {
                    return Err(AgentError::invalid_argument(
                        format!("{}.{field}", self.name),
                        format!(
                            "缺少必填字段 `{field}`；可用字段：{}",
                            self.parameters
                                .get("properties")
                                .and_then(|p| p.as_object())
                                .map(|p| p.keys().cloned().collect::<Vec<_>>().join(", "))
                                .unwrap_or_default()
                        ),
                    )
                    .with_hint(format!("请按 schema 重新生成 `{field}` 字段")));
                }
            }
        }

        if let Some(props) = self
            .parameters
            .get("properties")
            .and_then(|p| p.as_object())
        {
            for (key, val) in obj {
                if let Some(schema) = props.get(key)
                    && let Some(expected) = schema.get("type").and_then(|t| t.as_str())
                {
                    let ok = match expected {
                        "string" => val.is_string(),
                        "number" => val.is_number(),
                        "integer" => val.is_i64() || val.is_u64(),
                        "boolean" => val.is_boolean(),
                        "array" => val.is_array(),
                        "object" => val.is_object(),
                        "null" => val.is_null(),
                        _ => true,
                    };
                    if !ok {
                        return Err(AgentError::invalid_argument(
                            format!("{}.{key}", self.name),
                            format!("期望类型 {expected}，实际 {}", json_type_name(val)),
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

fn json_type_name(v: &Value) -> &'static str {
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

/// 工具执行上下文。
#[derive(Clone)]
pub struct ToolContext {
    /// 取消令牌。工具必须监听它（长时工具尤其）。
    pub cancel: CancelToken,
    /// 事件发布端（工具应发 `ToolCallStarted/Finished` 等）。
    pub events: Arc<dyn EventSink>,
    /// 全链路 ID。
    pub ids: EventContext,
    /// 工作区根目录。路径类工具必须在此边界内（D5 路径白名单）。
    pub workspace_root: PathBuf,
    /// 额外允许的路径（默认只有 workspace_root）。
    pub allowed_paths: Vec<PathBuf>,
    /// 是否允许网络访问。
    pub allow_network: bool,
    /// 整体截止时间（Unix ms）。工具可据此自行收紧超时。
    pub deadline_ms: Option<i64>,
}

impl std::fmt::Debug for ToolContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolContext")
            .field("ids", &self.ids)
            .field("workspace_root", &self.workspace_root)
            .field("allowed_paths", &self.allowed_paths)
            .field("allow_network", &self.allow_network)
            .field("deadline_ms", &self.deadline_ms)
            .field("cancelled", &self.cancel.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl ToolContext {
    /// 校验路径是否在允许边界内（防越权，XC-01）。
    pub fn check_path(&self, path: &std::path::Path) -> Result<PathBuf> {
        let abs = if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.workspace_root.join(path)
        };
        // 规范化（解析 .. 与符号链接）；不存在时退回父目录规范化
        let normalized = normalize_path(&abs);
        let mut allowed = vec![normalize_path(&self.workspace_root)];
        allowed.extend(self.allowed_paths.iter().map(|p| normalize_path(p)));

        if allowed.iter().any(|root| normalized.starts_with(root)) {
            Ok(normalized)
        } else {
            Err(AgentError::permission_denied(
                "path",
                format!(
                    "路径 `{}` 超出允许边界（{}）",
                    normalized.display(),
                    allowed
                        .iter()
                        .map(|p| p.display().to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ))
        }
    }
}

fn normalize_path(p: &std::path::Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    // 符号链接解析（存在时才做，避免对未创建文件报错）
    std::fs::canonicalize(&out).unwrap_or(out)
}

/// 工具产物引用（大结果引用化，避免塞满上下文）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Artifact {
    pub kind: String,
    /// 引用（文件路径、file_id、URL）。
    pub reference: String,
    #[serde(default)]
    pub bytes: u64,
}

/// 工具输出。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolOutput {
    /// 回灌给模型的内容（已截断/引用化）。
    pub content: String,
    /// 是否为错误结果。错误结果仍需回灌模型以便自愈。
    pub is_error: bool,
    /// 是否被截断。
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifacts: Vec<Artifact>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
}

impl ToolOutput {
    pub fn ok(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: false,
            truncated: false,
            artifacts: Vec::new(),
            metadata: BTreeMap::new(),
        }
    }

    pub fn error(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
            truncated: false,
            artifacts: Vec::new(),
            metadata: BTreeMap::new(),
        }
    }

    pub fn truncated(mut self, truncated: bool) -> Self {
        self.truncated = truncated;
        self
    }

    pub fn with_artifact(mut self, artifact: Artifact) -> Self {
        self.artifacts.push(artifact);
        self
    }
}

/// 工具实现。
#[async_trait::async_trait]
pub trait Tool: Send + Sync {
    /// 工具规格（名称、schema、副作用、风险、超时）。
    fn spec(&self) -> &ToolSpec;

    /// 执行。实现必须：
    /// 1. 监听 `ctx.cancel`；
    /// 2. 自行做结果截断（大输出引用化）；
    /// 3. 失败时返回结构化错误（带 `hint`），以便模型自愈。
    async fn call(&self, args: Value, ctx: ToolContext) -> Result<ToolOutput>;
}

/// 工具注册表。实现需支持并发读与注册（内部用 `RwLock`/`ArcSwap`）。
pub trait ToolRegistry: Send + Sync {
    /// 注册工具。名称冲突时返回错误（禁止静默覆盖）。
    fn register(&self, tool: Arc<dyn Tool>) -> Result<()>;

    /// 注销工具。
    fn unregister(&self, name: &str) -> Result<()>;

    fn get(&self, name: &str) -> Option<Arc<dyn Tool>>;

    /// 全部工具规格。
    fn specs(&self) -> Vec<ToolSpec>;

    /// 按名称取子集（工具裁剪，SKILL-04）。未知名忽略但必须可观测。
    fn subset(&self, names: &[String]) -> Vec<ToolSpec>;
}

/// 便捷构造：只读工具规格。
pub fn read_only_spec(name: impl Into<String>, description: impl Into<String>) -> ToolSpec {
    ToolSpec {
        name: name.into(),
        description: description.into(),
        parameters: serde_json::json!({"type": "object", "properties": {}}),
        side_effect: SideEffect::ReadLocal,
        risk: RiskLevel::Low,
        idempotent: true,
        default_timeout: default_timeout(),
        source: ToolSource::Builtin,
        version: "0.1.0".into(),
    }
}

/// 便捷构造：写操作工具规格（默认 Ask）。
pub fn write_spec(name: impl Into<String>, description: impl Into<String>) -> ToolSpec {
    ToolSpec {
        name: name.into(),
        description: description.into(),
        parameters: serde_json::json!({"type": "object", "properties": {}}),
        side_effect: SideEffect::WriteLocal,
        risk: RiskLevel::Medium,
        idempotent: false,
        default_timeout: default_timeout(),
        source: ToolSource::Builtin,
        version: "0.1.0".into(),
    }
}

/// 便捷构造：执行类工具规格（子进程隔离 + Ask）。
pub fn execute_spec(name: impl Into<String>, description: impl Into<String>) -> ToolSpec {
    ToolSpec {
        name: name.into(),
        description: description.into(),
        parameters: serde_json::json!({"type": "object", "properties": {}}),
        side_effect: SideEffect::Execute,
        risk: RiskLevel::High,
        idempotent: false,
        default_timeout: Duration::from_secs(120),
        source: ToolSource::Builtin,
        version: "0.1.0".into(),
    }
}

/// 便捷构造：外发类工具规格（不可逆，永不 Auto）。
pub fn external_send_spec(name: impl Into<String>, description: impl Into<String>) -> ToolSpec {
    ToolSpec {
        name: name.into(),
        description: description.into(),
        parameters: serde_json::json!({"type": "object", "properties": {}}),
        side_effect: SideEffect::ExternalSend,
        risk: RiskLevel::Critical,
        idempotent: false,
        default_timeout: default_timeout(),
        source: ToolSource::Builtin,
        version: "0.1.0".into(),
    }
}

/// 工具调用请求（模型发起）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolInvocation {
    pub call_id: String,
    pub name: String,
    pub arguments: Value,
    pub trace_id: Option<TraceId>,
    pub turn_id: Option<TurnId>,
    pub task_id: Option<TaskId>,
    pub step_id: Option<StepId>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn ctx(root: &str) -> ToolContext {
        ToolContext {
            cancel: CancelToken::new(),
            events: Arc::new(crate::event::NoopSink),
            ids: EventContext::default(),
            workspace_root: PathBuf::from(root),
            allowed_paths: vec![],
            allow_network: false,
            deadline_ms: None,
        }
    }

    #[test]
    fn required_field_missing_gives_actionable_error() {
        let mut spec = read_only_spec("read_file", "read a file");
        spec.parameters = serde_json::json!({
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"]
        });
        let err = spec
            .validate_arguments(&serde_json::json!({}))
            .expect_err("missing path");
        assert_eq!(err.code(), "invalid_argument");
        assert!(err.user_message().contains("path"));
    }

    #[test]
    fn wrong_type_is_rejected() {
        let mut spec = read_only_spec("read_file", "read a file");
        spec.parameters = serde_json::json!({
            "type": "object",
            "properties": {"path": {"type": "string"}}
        });
        let err = spec
            .validate_arguments(&serde_json::json!({"path": 42}))
            .expect_err("wrong type");
        assert!(err.user_message().contains("string"));
    }

    #[test]
    fn non_object_arguments_rejected() {
        let spec = read_only_spec("noop", "noop");
        assert!(spec.validate_arguments(&serde_json::json!([1, 2])).is_err());
    }

    #[test]
    fn side_effect_classification() {
        assert!(SideEffect::ReadLocal.is_read_only());
        assert!(!SideEffect::WriteLocal.is_read_only());
        assert!(SideEffect::ExternalSend.is_irreversible());
        assert!(SideEffect::Destructive.is_irreversible());
        assert!(!SideEffect::WriteLocal.is_irreversible());
    }

    #[test]
    fn spec_helpers_match_d9_policy() {
        assert!(read_only_spec("a", "a").is_read_only());
        assert!(!write_spec("b", "b").is_read_only());
        assert!(external_send_spec("c", "c").is_irreversible());
        assert_eq!(execute_spec("d", "d").risk, RiskLevel::High);
    }

    #[test]
    fn path_boundary_blocks_traversal() {
        let c = ctx("/tmp/ws");
        assert!(c.check_path(std::path::Path::new("sub/file.txt")).is_ok());
        let err = c
            .check_path(std::path::Path::new("../../etc/passwd"))
            .expect_err("traversal must be blocked");
        assert!(err.is_permission_denied());
        let err = c
            .check_path(std::path::Path::new("/etc/passwd"))
            .expect_err("absolute outside must be blocked");
        assert!(err.is_permission_denied());
    }
}
