//! CTX-05：摘要压缩接口边界（不依赖 agent-llm）。

mod common;

use std::sync::Arc;

use agent_context::agent_core::cancel::CancelToken;
use agent_context::agent_core::error::{AgentError, Result};
use agent_context::agent_core::message::{Message, Role};
use agent_context::agent_core::traits::context::ContextCompactor;
use agent_context::{CompactionPolicy, ContextSummarizer, RuleCompactor, SummaryCompactor};
use async_trait::async_trait;
use common::*;

struct FixedSummarizer {
    text: String,
    fail: bool,
}

#[async_trait]
impl ContextSummarizer for FixedSummarizer {
    async fn summarize(&self, messages: Vec<Message>, _cancel: CancelToken) -> Result<String> {
        if self.fail {
            return Err(AgentError::llm("模拟摘要失败"));
        }
        Ok(format!("{}（覆盖 {} 条消息）", self.text, messages.len()))
    }
}

fn history() -> Vec<Message> {
    let mut messages = Vec::new();
    for i in 1..=4 {
        messages.extend(tool_turn(i, 6_000));
    }
    messages.push(Message::user("当前问题"));
    messages
}

#[tokio::test]
async fn summary_compactor_appends_summary_and_keeps_pairs() {
    let summarizer = Arc::new(FixedSummarizer {
        text: "要点：读取了 4 个文件".to_owned(),
        fail: false,
    });
    let compactor = SummaryCompactor::new(
        summarizer,
        CompactionPolicy {
            protected_recent_tool_results: 1,
            max_tool_result_tokens: 0,
            protect_current_user_input: true,
            protect_current_turn_tail: true,
        },
    );
    let messages = history();
    let b = budget(12_000, 1_000, 3_000);

    let (out, dropped) = compactor
        .compact(messages.clone(), b, cancel())
        .await
        .expect("compact");

    assert!(out.len() < messages.len());
    assert!(
        out.iter()
            .any(|m| m.role == Role::System && m.text_content().contains("历史摘要")),
        "摘要必须以追加消息形式出现"
    );
    assert!(!dropped.is_empty());
    assert_pairs_complete(&out);
    assert!(agent_context::reasoning_intact(&messages, &out));
}

#[tokio::test]
async fn summary_failure_falls_back_to_rule_compaction() {
    let summarizer = Arc::new(FixedSummarizer {
        text: String::new(),
        fail: true,
    });
    let compactor = SummaryCompactor::new(summarizer, policy());
    let messages = history();
    let b = budget(12_000, 1_000, 3_000);

    let (out, dropped) = compactor
        .compact(messages.clone(), b, cancel())
        .await
        .expect("摘要失败必须降级而不是报错");
    assert!(out.len() < messages.len());
    assert!(!dropped.is_empty());
    assert!(
        !out.iter().any(|m| m.text_content().contains("历史摘要")),
        "摘要失败时不得留下空摘要"
    );
    assert_pairs_complete(&out);
}

#[tokio::test]
async fn summary_compactor_is_noop_within_budget() {
    let summarizer = Arc::new(FixedSummarizer {
        text: "x".to_owned(),
        fail: false,
    });
    let compactor = SummaryCompactor::new(summarizer, policy());
    let messages = vec![Message::user("短"), Message::assistant("答")];
    let (out, dropped) = compactor
        .compact(messages.clone(), budget(100_000, 1_000, 90_000), cancel())
        .await
        .expect("compact");
    assert_eq!(out, messages);
    assert!(dropped.is_empty());
}

#[tokio::test]
async fn rule_compactor_is_used_when_nothing_is_droppable() {
    let compactor = RuleCompactor::new(policy());
    let mut messages = vec![Message::system("系统")];
    messages.push(Message::user(text(30_000)));
    let b = budget(10_000, 1_000, 1_000);
    let outcome = compactor.outcome(&messages, b, None).expect("compact");
    // 最后一条用户消息受保护 → 只能保留原样，由上层报 ContextOverflow
    assert_eq!(outcome.messages.len(), 2);
    assert!(outcome.dropped.is_empty());
}
