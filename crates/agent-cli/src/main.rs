//! `agent` 二进制入口：日志初始化、Ctrl-C 取消、退出码映射。
//!
//! 真正的装配逻辑在 [`agent_cli::app`]，此处只负责进程级关注点。

use std::io::{IsTerminal, Write};
use std::process::ExitCode;

use agent_cli::{Cli, CliEnv, CommandResult, run_command};
use agent_core::CancelToken;
use clap::Parser;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Err(code) = init_tracing(cli.log_level.as_deref()) {
        let _ = writeln!(std::io::stderr(), "日志初始化失败：{code}");
        return ExitCode::from(code);
    }

    let cancel = CancelToken::new();
    let signal_cancel = cancel.clone();
    let signal_task = tokio::spawn(async move {
        match tokio::signal::ctrl_c().await {
            Ok(()) => {
                tracing::warn!("收到 Ctrl-C，取消当前任务");
                signal_cancel.cancel();
            }
            Err(err) => tracing::warn!(error = %err, "监听 Ctrl-C 失败"),
        }
    });

    let stdin_prompt = if cli.command.as_run().is_some_and(|run| run.prompt.is_none())
        && !std::io::stdin().is_terminal()
    {
        let mut text = String::new();
        let mut stdin = tokio::io::stdin();
        match tokio::io::AsyncReadExt::read_to_string(&mut stdin, &mut text).await {
            Ok(_) => Some(text),
            Err(err) => {
                let _ = writeln!(std::io::stderr(), "读取 stdin 失败：{err}");
                signal_task.abort();
                return ExitCode::from(1);
            }
        }
    } else {
        None
    };

    let result = run_command(cli, &CliEnv::from_process(), stdin_prompt, cancel.clone()).await;
    signal_task.abort();

    match result {
        Ok(CommandResult::Text(text)) => {
            let _ = writeln!(std::io::stdout(), "{text}");
            ExitCode::SUCCESS
        }
        Ok(CommandResult::Turn(outcome)) => {
            if let Some(answer) = &outcome.final_answer {
                let _ = writeln!(std::io::stdout(), "{answer}");
            }
            tracing::info!(
                stop_reason = ?outcome.stop_reason,
                steps = outcome.steps.len(),
                tokens = outcome.cost.total_tokens,
                cost_micro_cny = outcome.cost.total_micro_cny,
                duration_ms = outcome.duration_ms,
                "turn finished"
            );
            ExitCode::from(agent_cli::exit_code_for_outcome(&outcome))
        }
        Err(err) => {
            let _ = writeln!(std::io::stderr(), "{}", err.user_message());
            ExitCode::from(err.exit_code())
        }
    }
}

/// 日志：默认 info；`RUST_LOG` 优先，其次 `--log-level`。
fn init_tracing(cli_level: Option<&str>) -> Result<(), u8> {
    let builder = tracing_subscriber::fmt()
        .with_target(false)
        .with_writer(std::io::stderr);
    match EnvFilter::try_from_default_env() {
        Ok(filter) => {
            let _ = builder.with_env_filter(filter).try_init();
            Ok(())
        }
        Err(_) => {
            let level = cli_level.unwrap_or("info");
            let filter = EnvFilter::try_new(level).map_err(|_| 2)?;
            let _ = builder.with_env_filter(filter).try_init();
            Ok(())
        }
    }
}
