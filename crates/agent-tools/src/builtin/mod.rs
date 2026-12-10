//! TOOL-06 本地基础工具集。
//!
//! 每个工具如实自报 [`SideEffect`] 与 [`RiskLevel`]（D5 隔离级别与 D9 权限默认级别
//! 都由此推导），并在返回前自行做结果截断与引用化（TOOL-05）。

pub mod list_dir;
pub mod read_file;
pub mod run_command;
pub mod search_text;
pub mod write_file;

use std::sync::Arc;

use agent_core::error::{AgentError, Result};
use agent_core::traits::tool::Tool;
use serde_json::Value;

pub use list_dir::ListDirTool;
pub use read_file::ReadFileTool;
pub use run_command::RunCommandTool;
pub use search_text::SearchTextTool;
pub use write_file::WriteFileTool;

/// 内置工具自限的输出字符预算（执行器还有一层兜底治理）。
pub const BUILTIN_MAX_OUTPUT_CHARS: usize = 16_000;

/// 全部内置工具。
pub fn builtin_tools() -> Vec<Arc<dyn Tool>> {
    vec![
        Arc::new(ReadFileTool::new()),
        Arc::new(ListDirTool::new()),
        Arc::new(SearchTextTool::new()),
        Arc::new(WriteFileTool::new()),
        Arc::new(RunCommandTool::new()),
    ]
}

/// 取必填字符串参数（校验层已保证类型，这里做防御性检查）。
pub(crate) fn req_str<'a>(args: &'a Value, key: &str, tool: &str) -> Result<&'a str> {
    args.get(key).and_then(Value::as_str).ok_or_else(|| {
        AgentError::tool(tool, format!("缺少字符串参数 `{key}`"))
            .with_code("tool.invalid_argument")
            .with_hint(format!("按 schema 补充 `{key}`"))
    })
}

pub(crate) fn opt_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str)
}

pub(crate) fn opt_u64(args: &Value, key: &str) -> Option<u64> {
    args.get(key).and_then(Value::as_u64)
}

pub(crate) fn opt_bool(args: &Value, key: &str) -> Option<bool> {
    args.get(key).and_then(Value::as_bool)
}

/// 把绝对路径转成相对工作区的展示路径（失败则退回绝对路径；工作区根本身显示为 `.`）。
pub(crate) fn display_path(root: &std::path::Path, path: &std::path::Path) -> String {
    match path.strip_prefix(root) {
        Ok(p) if p.as_os_str().is_empty() => ".".to_string(),
        Ok(p) => p.display().to_string(),
        Err(_) => path.display().to_string(),
    }
}
