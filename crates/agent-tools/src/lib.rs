//! # agent-tools
//!
//! 工具管理：注册表（TOOL-01）、参数校验（TOOL-02）、超时/取消/重试（TOOL-03/04）、
//! 结果治理（TOOL-05）、基础工具（TOOL-06）、分级隔离（TOOL-08）。
//!
//! 契约来源：`agent_core::traits::tool`。
//!
//! 边界：**不做权限判定**（走 PERM）；副作用与风险由 `ToolSpec` 自报，
//! 隔离级别由运行时按 [`agent_core::SideEffect`] 推导（D5 分级隔离）。
//!
//! ## 模块
//! - [`registry`]：并发读注册表，名称冲突报错，`specs()` / `subset()` / `subset_report()`
//! - [`validate`]：JSON Schema 校验 + 默认值填充，错误带字段路径与 `hint`
//! - [`executor`]：统一执行器（校验 → 超时/取消 → 执行 → 治理 → 事件），幂等才重试
//! - [`governance`]：截断、引用化（artifact）、不可信标记、错误回灌
//! - [`isolation`]：路径边界加固、env 白名单、进程组清理
//! - [`events`]：`ToolCallStarted` / `ToolCallFinished` / `ToolRestarted` 埋点
//! - [`builtin`]：`read_file` / `list_dir` / `search_text` / `write_file` / `run_command`
//!
//! ## 待实现（M2）
//! - [ ] TOOL-04 工具进程级重启与熔断（事件种类 `ToolRestarted` 已就绪）
//! - [ ] TOOL-08 L2 沙箱（容器/受限沙箱）

pub mod builtin;
pub mod events;
pub mod executor;
pub mod governance;
pub mod isolation;
pub mod registry;
pub mod validate;

pub use agent_core;

pub use builtin::{
    ListDirTool, ReadFileTool, RunCommandTool, SearchTextTool, WriteFileTool, builtin_tools,
};
pub use events::{
    RecordingSink, ToolCallFinishedPayload, ToolCallStartedPayload, ToolRestartedPayload,
};
pub use executor::{ToolCallReport, ToolExecutor, ToolPolicy};
pub use governance::{
    OutputGovernance, error_output, estimate_tokens, limit_output, truncate_middle,
};
pub use isolation::{EnvPolicy, ProcessGroupGuard, resolve_path};
pub use registry::{InMemoryToolRegistry, SubsetReport, validate_tool_name};
pub use validate::{
    ValidationIssue, apply_defaults, collect_issues, validate_schema, validate_spec,
};
