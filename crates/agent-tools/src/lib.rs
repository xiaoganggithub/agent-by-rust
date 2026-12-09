//! # agent-tools
//!
//! 工具管理：注册表（TOOL-01）、参数校验（TOOL-02）、超时/重试/重启（TOOL-03/04）、
//! 结果治理（TOOL-05）、基础工具（TOOL-06）、分级隔离（TOOL-08）。
//!
//! 契约来源：`agent_core::traits::tool`。
//!
//! 边界：**不做权限判定**（走 PERM）；副作用与风险由 `ToolSpec` 自报，
//! 隔离级别由运行时按 [`agent_core::SideEffect`] 推导（D5 分级隔离）。
//!
//! ## 待实现
//! - [ ] TOOL-01 工具注册表（并发读、名称冲突报错、工具子集裁剪）
//! - [ ] TOOL-02 参数校验（JSON Schema 校验 + 可操作错误提示）
//! - [ ] TOOL-03 超时与取消（必须监听 `CancelToken`）
//! - [ ] TOOL-05 结果治理（截断、引用化、大输出 artifact）
//! - [ ] TOOL-06 基础工具：read_file / list_dir / write_file / search / run_command
//! - [ ] TOOL-08 分级隔离：路径边界 + env 隔离 + 超时；命令类走子进程
//! - [ ] TOOL-04 工具重启（长时工具，M2）

pub use agent_core;
