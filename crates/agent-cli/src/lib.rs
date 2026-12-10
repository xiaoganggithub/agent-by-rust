//! # agent-cli
//!
//! 命令行装配层（Wave 2）：只做「加载配置 → 注入实现 → 调 runtime → 映射退出码」。
//! 业务逻辑留在各模块 crate；本 crate 不实现 LLM / 工具 / 权限 / 上下文逻辑。
//!
//! 库入口见 [`app::run_command`]；二进制入口在 `src/main.rs`。

// `AgentError` 体积较大（契约层既定形状）；CLI 的 Result 都会触发该 lint。
#![allow(clippy::result_large_err)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

pub mod app;
pub mod cli;

pub use app::{
    Assembled, CliEnv, CliFailure, CommandResult, assemble, exit_code_for_error,
    exit_code_for_outcome, load_config, run_command,
};
pub use cli::{Cli, Command, ConfigArgs, ConfigCommand, RunArgs};
