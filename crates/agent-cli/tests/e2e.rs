//! agent-cli 端到端测试：mock LLM + 临时目录配置，验证完整装配链路。

#![allow(clippy::expect_used)]

use std::collections::BTreeMap;
use std::time::Duration;

use agent_cli::{Cli, CliEnv, CommandResult, assemble, run_command};
use agent_core::AgentError;
use agent_core::event::{AgentEvent, EventKind, EventSink};
use agent_core::task::StopReason;
use agent_testkit::mock::{MockLlmServer, MockReply, chat_completion_body};
use clap::Parser;
use serde_json::json;

fn cli_with_config(path: &str, prompt: &str) -> Cli {
    Cli::try_parse_from(["agent", "run", "--config", path, "--prompt", prompt])
        .expect("CLI 参数必须可解析")
}

#[tokio::test]
async fn one_llm_response_without_tools_produces_final_answer() {
    const API_KEY: &str = "sk-test-1234567890";

    let server = MockLlmServer::start().await;
    server
        .script_chat(vec![MockReply::ok_json(chat_completion_body(
            "最终答案：42",
            None,
        ))])
        .await;

    let dir = tempfile::tempdir().expect("tempdir");
    let config_path = dir.path().join("config.toml");
    let events_path = dir.path().join("events.jsonl");
    let config = format!(
        r#"
schema_version = 1

[llm]
provider = "deepseek"
model = "deepseek-flash"
base_url = "{}"
stream = false

[limits.budget]
max_cost_cny = 10.0

[telemetry]
jsonl_path = "{}"
"#,
        server.uri(),
        events_path.display()
    );
    std::fs::write(&config_path, config).expect("write config");

    let env = CliEnv {
        vars: BTreeMap::from([("DEEPSEEK_API_KEY".to_string(), API_KEY.to_string())]),
    };
    let cli = cli_with_config(config_path.to_str().expect("utf8 path"), "请回答 6*7");

    let result = run_command(cli, &env, None, agent_core::CancelToken::new())
        .await
        .expect("turn must succeed");
    let CommandResult::Turn(outcome) = result else {
        panic!("run 必须返回 turn 结果");
    };

    assert_eq!(outcome.stop_reason, StopReason::FinalAnswer);
    assert_eq!(outcome.final_answer.as_deref(), Some("最终答案：42"));
    assert_eq!(outcome.cost.calls, 1);
    assert_eq!(outcome.steps.len(), 1);
    assert!(outcome.error().is_none());

    let requests = server.received_requests().await;
    assert_eq!(requests.len(), 1, "mock 应只收到一次 Chat Completions 调用");
    assert!(requests[0].url.ends_with("/chat/completions"));
    let auth = requests[0]
        .headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("authorization"))
        .map(|(_, value)| value.as_str())
        .unwrap_or("");
    assert_eq!(auth, format!("Bearer {API_KEY}"));

    let raw = std::fs::read_to_string(&config_path).expect("read config");
    assert!(!raw.contains(API_KEY), "配置文件不应包含明文密钥");

    let mut events = String::new();
    for _ in 0..20 {
        if let Ok(text) = std::fs::read_to_string(&events_path)
            && !text.trim().is_empty()
        {
            events = text;
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(!events.trim().is_empty(), "事件应落盘以便回放");
    assert!(!events.contains(API_KEY), "落盘事件不得包含明文密钥");
}

#[tokio::test]
async fn assembled_event_bus_redacts_known_api_key() {
    const API_KEY: &str = "sk-redact-me-123456";
    let env = CliEnv {
        vars: BTreeMap::from([("DEEPSEEK_API_KEY".to_string(), API_KEY.to_string())]),
    };
    let cli = clap::Parser::try_parse_from(["agent", "run", "--prompt", "hi"]).expect("parse cli");
    let assembled = assemble(&cli, &env).expect("assemble");
    assert_eq!(assembled.model, "deepseek-flash");
    assert!(assembled.tools.contains("read_file"));
    assert!(assembled.tools.contains("write_file"));
    assert!(assembled.tools.contains("run_command"));

    let mut receiver = assembled.bus.subscribe();
    assembled.bus.emit(
        AgentEvent::builder(EventKind::Other("secret_probe".to_string()))
            .payload(json!({"api_key": API_KEY, "message": format!("key={API_KEY}")}))
            .build(1),
    );
    let event = receiver.recv().await.expect("event delivered");
    let rendered = event.payload.to_string();
    assert!(!rendered.contains(API_KEY), "总线出口必须脱敏：{rendered}");
}

#[tokio::test]
async fn invalid_base_url_is_configuration_error_not_panic() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config_path = dir.path().join("bad.toml");
    std::fs::write(&config_path, "[llm]\nbase_url = \"ftp://not-http\"\n")
        .expect("write bad config");

    let env = CliEnv {
        vars: BTreeMap::new(),
    };
    let cli = cli_with_config(config_path.to_str().expect("utf8 path"), "hi");
    let err = run_command(cli, &env, None, agent_core::CancelToken::new())
        .await
        .expect_err("invalid config must fail");
    assert!(matches!(err, agent_cli::CliFailure::Config(_)));
    assert_eq!(err.exit_code(), 2);
    let message = err.user_message();
    assert!(message.contains("base_url"), "{message}");
}

#[test]
fn budget_mapping_uses_micro_cny() {
    let err = AgentError::BudgetExceeded {
        used: 2.0,
        limit: 1.0,
        unit: "CNY".to_string(),
    };
    assert_eq!(agent_cli::exit_code_for_error(&err), 4);
}
