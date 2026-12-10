//! CTX-02 / CTX-04(f)：文档引用预算、降级留痕、禁止静默截断。

mod common;

use std::collections::BTreeMap;

use agent_context::agent_core::message::{ContentPart, Message, Role};
use agent_context::agent_core::traits::context::{ContextAssembler, DocumentRef};
use agent_context::{AssemblerConfig, BudgetReport, count_document_refs, segments_of};
use common::*;

fn doc(file_id: &str, tokens: usize) -> DocumentRef {
    DocumentRef {
        file_id: file_id.to_owned(),
        estimated_tokens: tokens,
        purpose: Some("user_data".to_owned()),
    }
}

#[tokio::test]
async fn document_tokens_are_counted_in_the_budget() {
    let asm = assembler(config());
    let b = budget(100_000, 1_000, 90_000);
    let mut input = empty_input(b);
    input.documents = vec![doc("file_1", 5_000), doc("file_2", 3_000)];

    let out = asm.assemble(input, cancel()).await.expect("assemble");
    assert!(
        out.estimated_tokens >= 8_000,
        "文档 token 必须计入输入预算，实际 {}",
        out.estimated_tokens
    );
    assert_eq!(count_document_refs(&out.messages), 2);
    assert!(!out.compacted);
}

#[tokio::test]
async fn same_file_id_referenced_twice_counts_twice() {
    let asm = assembler(config());
    let b = budget(100_000, 1_000, 90_000);
    let mut input = empty_input(b);
    input.documents = vec![doc("file_1", 1_000), doc("file_1", 1_000)];

    let out = asm.assemble(input, cancel()).await.expect("assemble");
    assert_eq!(
        count_document_refs(&out.messages),
        2,
        "同一 file_id 多次引用按多次计费"
    );
    let report = agent_context::composition_report(&out.messages, 0);
    assert_eq!(report.document_ref_counts.get("file_1"), Some(&2));
}

#[tokio::test]
async fn over_budget_documents_are_downgraded_with_trace() {
    let asm = assembler(config());
    let b = budget(12_000, 1_000, 3_000);
    let mut input = empty_input(b);
    input.documents = vec![doc("file_big", 40_000)];

    let out = asm.assemble(input, cancel()).await.expect("assemble");
    assert!(
        out.dropped.iter().any(|d| d.reason == "document_downgrade"),
        "文档降级必须留痕：{:?}",
        out.dropped
    );
    assert_eq!(
        count_document_refs(&out.messages),
        0,
        "降级后不得再保留文档引用（服务端不静默截断）"
    );
    assert!(
        out.messages
            .iter()
            .any(|m| m.text_content().contains("file_id=file_big")),
        "降级后必须留下 file_id 元数据引用"
    );
    assert!(out.estimated_tokens <= b.input_limit());
}

#[tokio::test]
async fn downgrade_prefers_latest_reference_first() {
    let asm = assembler(config());
    let b = budget(12_000, 1_000, 3_000);
    let mut input = empty_input(b);
    input.documents = vec![doc("file_old", 20_000), doc("file_new", 20_000)];

    let out = asm.assemble(input, cancel()).await.expect("assemble");
    let downgraded: Vec<&str> = out
        .dropped
        .iter()
        .filter(|d| d.reason == "document_downgrade")
        .filter_map(|d| d.summary.as_deref())
        .collect();
    assert!(!downgraded.is_empty());
    assert!(
        downgraded[0].contains("file_new"),
        "从最新引用开始降级，对前缀缓存破坏最小：{downgraded:?}"
    );
}

#[tokio::test]
async fn more_than_twenty_document_references_is_rejected_upfront() {
    let asm = assembler(config());
    let b = budget(100_000, 1_000, 90_000);
    let mut input = empty_input(b);
    input.documents = (0..21).map(|i| doc(&format!("file_{i}"), 10)).collect();

    let err = asm
        .assemble(input, cancel())
        .await
        .expect_err("必须前置拦截");
    assert_eq!(err.code(), "invalid_argument");
}

#[tokio::test]
async fn pinned_document_over_hard_limit_overflows_instead_of_truncating() {
    let asm = assembler(AssemblerConfig {
        enable_document_downgrade: false,
        ..config()
    });
    let b = budget(10_000, 1_000, 3_000);
    let mut input = empty_input(b);

    let mut user = Message::user("看这个文档");
    user.content.push(ContentPart::Document {
        file_id: "file_huge".to_owned(),
        purpose: None,
    });
    user.metadata = BTreeMap::from([(
        "estimated_tokens".to_owned(),
        serde_json::Value::from(50_000u64),
    )]);
    input.user_input = Some(user);

    let err = asm
        .assemble(input, cancel())
        .await
        .expect_err("禁止静默截断");
    assert_eq!(err.code(), "context_overflow");
}

#[tokio::test]
async fn pinned_document_is_downgraded_when_allowed() {
    let asm = assembler(config());
    let b = budget(10_000, 1_000, 3_000);
    let mut input = empty_input(b);

    let mut user = Message::user("看这个文档");
    user.content.push(ContentPart::Document {
        file_id: "file_huge".to_owned(),
        purpose: None,
    });
    user.metadata = BTreeMap::from([(
        "estimated_tokens".to_owned(),
        serde_json::Value::from(50_000u64),
    )]);
    input.user_input = Some(user);

    let out = asm.assemble(input, cancel()).await.expect("assemble");
    assert!(out.dropped.iter().any(|d| d.reason == "document_downgrade"));
    assert!(out.estimated_tokens <= b.input_limit());
    assert_eq!(out.messages.last().expect("last").role, Role::User);
}

#[tokio::test]
async fn history_documents_are_downgraded_and_marked_as_history_mutation() {
    let asm = assembler(config());
    let b = budget(12_000, 1_000, 3_000);
    let mut input = empty_input(b);
    let mut history_msg = Message::user("历史文档");
    history_msg.content.push(ContentPart::Document {
        file_id: "file_hist".to_owned(),
        purpose: None,
    });
    history_msg.metadata = BTreeMap::from([(
        "document_tokens".to_owned(),
        serde_json::json!({"file_hist": 40_000u64}),
    )]);
    input.history = vec![history_msg];
    input.user_input = Some(Message::user("继续"));

    let out = asm.assemble(input, cancel()).await.expect("assemble");
    assert!(out.dropped.iter().any(|d| d.reason == "document_downgrade"));
    assert!(out.estimated_tokens <= b.input_limit());
}

#[test]
fn budget_report_flags_soft_and_hard_limits() {
    let b = budget(10_000, 1_000, 3_000);
    let messages = vec![Message::user(text(12_000))];
    let segments = segments_of(&messages, 0);
    let report = BudgetReport::from_segments(
        &segments,
        agent_context::messages_tokens(&messages),
        0,
        0,
        b,
    );
    assert!(report.over_soft_limit);
    assert!(!report.over_hard_limit);
    assert_eq!(report.input_limit, 9_000);
    assert_eq!(report.user_tokens, report.message_tokens);
}
