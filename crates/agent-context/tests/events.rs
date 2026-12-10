//! CTX-07：事件与可观测性。

mod common;

use agent_context::agent_core::event::EventKind;
use agent_context::agent_core::message::Message;
use agent_context::agent_core::traits::context::ContextAssembler;
use agent_context::{ContextAssembledPayload, ContextCompactedPayload};
use common::*;

#[tokio::test]
async fn assembled_event_carries_fingerprint_and_dropped_summary() {
    let sink = RecordingSink::new();
    let asm = assembler(config()).with_sink(sink.clone());
    let b = budget(100_000, 1_000, 90_000);
    let mut input = empty_input(b);
    input.tools = vec![tool_spec("read_file")];
    input.history = vec![Message::user("你好"), Message::assistant("嗨")];
    input.user_input = Some(Message::user("继续"));

    let out = asm.assemble(input, cancel()).await.expect("assemble");
    let events = sink.snapshot();
    let assembled = events
        .iter()
        .find(|e| e.kind == EventKind::ContextAssembled)
        .expect("必须发布 ContextAssembled");
    let payload: ContextAssembledPayload =
        serde_json::from_value(assembled.payload.clone()).expect("payload");

    assert_eq!(payload.prefix_fingerprint, out.prefix_fingerprint);
    assert_eq!(payload.estimated_tokens, out.estimated_tokens);
    assert_eq!(payload.message_count, out.messages.len());
    assert_eq!(payload.tool_count, 1);
    assert!(!payload.compacted);
    assert!(!payload.history_mutated);
    assert!(payload.dropped.is_empty());
}

#[tokio::test]
async fn compacted_event_reports_before_after_tokens() {
    let sink = RecordingSink::new();
    let asm = assembler(config()).with_sink(sink.clone());
    let b = budget(12_000, 1_000, 3_000);
    let mut input = empty_input(b);
    for i in 1..=4 {
        input.history.extend(tool_turn(i, 6_000));
    }
    input.user_input = Some(Message::user("继续"));

    let out = asm.assemble(input, cancel()).await.expect("assemble");
    assert!(out.compacted);

    let events = sink.snapshot();
    let compacted = events
        .iter()
        .find(|e| e.kind == EventKind::ContextCompacted)
        .expect("必须发布 ContextCompacted");
    let payload: ContextCompactedPayload =
        serde_json::from_value(compacted.payload.clone()).expect("payload");
    assert!(payload.tokens_before > payload.tokens_after);
    assert!(!payload.dropped.is_empty());
    assert!(payload.units_dropped > 0);
    assert!(!payload.rolled_back);

    let assembled = events
        .iter()
        .find(|e| e.kind == EventKind::ContextAssembled)
        .expect("assembled");
    let assembled_payload: ContextAssembledPayload =
        serde_json::from_value(assembled.payload.clone()).expect("payload");
    assert!(assembled_payload.compacted);
    assert!(assembled_payload.history_mutated, "压缩改写历史必须可观测");
    assert!(assembled_payload.dropped_tokens > 0);
}

#[tokio::test]
async fn document_downgrade_is_visible_in_assembled_event() {
    let sink = RecordingSink::new();
    let asm = assembler(config()).with_sink(sink.clone());
    let b = budget(12_000, 1_000, 3_000);
    let mut input = empty_input(b);
    input.documents = vec![agent_context::agent_core::traits::context::DocumentRef {
        file_id: "file_big".to_owned(),
        estimated_tokens: 40_000,
        purpose: None,
    }];

    asm.assemble(input, cancel()).await.expect("assemble");
    let events = sink.snapshot();
    let assembled = events
        .iter()
        .find(|e| e.kind == EventKind::ContextAssembled)
        .expect("assembled");
    let payload: ContextAssembledPayload =
        serde_json::from_value(assembled.payload.clone()).expect("payload");
    assert!(payload.document_refs >= 1);
    assert!(
        payload
            .dropped
            .iter()
            .any(|d| d.reason == "document_downgrade")
    );
}

#[tokio::test]
async fn no_events_when_assembly_fails() {
    let sink = RecordingSink::new();
    let asm = assembler(config()).with_sink(sink.clone());
    let b = budget(10_000, 1_000, 3_000);
    let mut input = empty_input(b);
    input.user_input = Some(Message::user(text(90_000)));

    let err = asm.assemble(input, cancel()).await.expect_err("必须报错");
    assert_eq!(err.code(), "context_overflow");
    assert!(sink.snapshot().is_empty(), "失败的组装不得发布成功事件");
}
