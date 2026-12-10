//! `agent` 命令行参数定义（clap derive）。
//!
//! 安全约束：**没有** `--api-key` 参数。密钥只从配置里的 `SecretRef` + 环境变量 /
//! keyring / 外部命令解析，因此永远不会出现在 argv、shell 历史或进程列表里。

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

/// `agent` 顶层命令。
#[derive(Debug, Clone, Parser)]
#[command(
    name = "agent",
    about = "Rust Agent 命令行入口（CLI + 库形态，ADR-0001 D1）",
    version,
    propagate_version = true
)]
pub struct Cli {
    /// 配置文件路径（默认读取 `~/.config/agent-by-rust/config.toml`，不存在则用内置默认）
    #[arg(long, global = true, value_name = "PATH")]
    pub config: Option<PathBuf>,

    /// 日志级别（也可通过 RUST_LOG 调整；默认 info）
    #[arg(long, global = true, value_name = "LEVEL")]
    pub log_level: Option<String>,

    #[command(subcommand)]
    pub command: Command,
}

/// 顶层子命令。
#[derive(Debug, Clone, Subcommand)]
pub enum Command {
    /// 执行单轮任务（可多步工具调用）
    Run(RunArgs),
    /// 配置检查与信息展示（不需要 API Key）
    Config(ConfigArgs),
}

impl Command {
    /// 若为 `run` 子命令，返回其参数。
    pub fn as_run(&self) -> Option<&RunArgs> {
        match self {
            Self::Run(args) => Some(args),
            Self::Config(_) => None,
        }
    }
}

/// `run` 参数。
#[derive(Debug, Clone, Args, Default)]
pub struct RunArgs {
    /// 覆盖模型名（provider 事实表会解析别名）
    #[arg(long, short = 'm', value_name = "MODEL")]
    pub model: Option<String>,

    /// 任务提示词；省略时从 stdin 读取到 EOF
    #[arg(long, short = 'p', value_name = "TEXT")]
    pub prompt: Option<String>,

    /// 覆盖最大步数（防死循环）
    #[arg(long, value_name = "N")]
    pub max_steps: Option<u32>,

    /// 覆盖成本上限（单位：元）
    #[arg(long, value_name = "CNY")]
    pub budget: Option<f64>,
}

/// `config` 子命令组。
#[derive(Debug, Clone, Args)]
pub struct ConfigArgs {
    #[command(subcommand)]
    pub command: ConfigCommand,
}

/// 配置检查 / 信息子命令。
#[derive(Debug, Clone, Subcommand)]
pub enum ConfigCommand {
    /// 加载并校验配置，输出问题与来源
    Check,
    /// 输出脱敏后的生效配置摘要
    Info,
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn parse_run_with_all_overrides() {
        let cli = Cli::try_parse_from([
            "agent",
            "--config",
            "/tmp/agent.toml",
            "run",
            "--prompt",
            "读文件并总结",
            "--model",
            "deepseek-v4-flash",
            "--max-steps",
            "7",
            "--budget",
            "1.5",
        ])
        .expect("parse run");
        assert_eq!(cli.config, Some(PathBuf::from("/tmp/agent.toml")));
        let Command::Run(args) = cli.command else {
            panic!("expected run");
        };
        assert_eq!(args.prompt.as_deref(), Some("读文件并总结"));
        assert_eq!(args.model.as_deref(), Some("deepseek-v4-flash"));
        assert_eq!(args.max_steps, Some(7));
        assert_eq!(args.budget, Some(1.5));
    }

    #[test]
    fn parse_run_prompt_from_stdin() {
        let cli = Cli::try_parse_from(["agent", "run"]).expect("parse stdin run");
        let Command::Run(args) = cli.command else {
            panic!("expected run");
        };
        assert!(args.prompt.is_none());
        assert!(args.model.is_none());
    }

    #[test]
    fn parse_config_subcommands() {
        let check = Cli::try_parse_from(["agent", "config", "check"]).expect("check");
        let Command::Config(args) = check.command else {
            panic!("expected config");
        };
        assert!(matches!(args.command, ConfigCommand::Check));

        let info = Cli::try_parse_from(["agent", "config", "info"]).expect("info");
        let Command::Config(args) = info.command else {
            panic!("expected config");
        };
        assert!(matches!(args.command, ConfigCommand::Info));
    }

    #[test]
    fn api_key_is_not_a_cli_argument() {
        assert!(Cli::try_parse_from(["agent", "run", "--api-key", "sk-secret"]).is_err());
    }

    #[test]
    fn global_options_are_accepted_after_subcommand() {
        let cli = Cli::try_parse_from(["agent", "run", "--log-level", "debug"]).expect("global");
        assert_eq!(cli.log_level.as_deref(), Some("debug"));
    }
}
