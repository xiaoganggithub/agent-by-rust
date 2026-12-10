#![allow(clippy::expect_used, clippy::unwrap_used)]
//! 审批交互（PERM-04）：选项映射、超时、不可逆不给会话授权、取消。

mod support;

use std::sync::Arc;
use std::time::Duration;

use agent_core::cancel::CancelToken;
use agent_core::traits::permission::{
    ApprovalChannel, ApprovalOutcome, ApprovalRequest, DecisionSource, PermissionDecision,
};
use agent_core::traits::tool::{RiskLevel, SideEffect, external_send_spec, write_spec};
use agent_permission::{DefaultPermissionEngine, Policy, StdioApprovalChannel};
use serde_json::json;
use support::{KeyRedactor, ScriptedChannel, build_request};

fn engine() -> DefaultPermissionEngine {
    DefaultPermissionEngine::builder(Policy::empty(), Arc::new(KeyRedactor))
        .build()
        .expect("build")
}

fn approval_request(allow_session_grant: bool) -> ApprovalRequest {
    ApprovalRequest {
        approval_id: "ap-1".into(),
        tool_name: "send_message".into(),
        side_effect: SideEffect::ExternalSend,
        risk: RiskLevel::Critical,
        arguments_preview: "{\"to\":\"a@b.com\",\"body\":\"hi\"}".into(),
        reason: "通知对方".into(),
        impact: Some("发送后无法撤回".into()),
        allow_session_grant,
    }
}

async fn ask_with(input: &str, allow_session_grant: bool) -> (ApprovalOutcome, String) {
    let (mut tx, rx) = tokio::io::duplex(4096);
    let (out_tx, out_rx) = tokio::io::duplex(8192);
    tokio::io::AsyncWriteExt::write_all(&mut tx, input.as_bytes())
        .await
        .expect("write input");
    drop(tx);

    let channel = StdioApprovalChannel::with_io(rx, out_tx);
    let outcome = channel
        .ask(approval_request(allow_session_grant), CancelToken::new())
        .await
        .expect("ask");

    drop(channel);
    let mut rendered = String::new();
    let mut reader = tokio::io::BufReader::new(out_rx);
    tokio::io::AsyncReadExt::read_to_string(&mut reader, &mut rendered)
        .await
        .expect("read output");
    (outcome, rendered)
}

#[tokio::test]
async fn stdio_channel_maps_all_options() {
    let (outcome, rendered) = ask_with("y\n", false).await;
    assert_eq!(outcome, ApprovalOutcome::Approved);
    assert!(rendered.contains("参数原文"));
    assert!(rendered.contains("\"to\":\"a@b.com\""));
    assert!(rendered.contains("发送后无法撤回"));

    assert_eq!(ask_with("n\n", false).await.0, ApprovalOutcome::Denied);
    assert_eq!(
        ask_with("a\n", false).await.0,
        ApprovalOutcome::DeniedAndAbort
    );
    assert_eq!(
        ask_with("f\n换一种方式\n", false).await.0,
        ApprovalOutcome::DeniedWithFeedback("换一种方式".into())
    );
}

#[tokio::test]
async fn stdio_channel_offers_session_only_when_allowed() {
    let (outcome, rendered) = ask_with("s\n", true).await;
    assert_eq!(outcome, ApprovalOutcome::ApprovedForSession);
    assert!(rendered.contains("[s] 本会话始终允许"));

    // 不可逆操作：既不展示选项，输入 s 也不被接受（重试后按拒绝处理）
    let (outcome, rendered) = ask_with("s\nn\n", false).await;
    assert!(!rendered.contains("[s] 本会话始终允许"));
    assert_eq!(outcome, ApprovalOutcome::Denied);
}

#[tokio::test]
async fn stdio_channel_denies_on_eof_and_on_invalid_input() {
    // 输入流直接结束
    assert_eq!(ask_with("", false).await.0, ApprovalOutcome::Denied);
    // 一直输入无效内容
    assert_eq!(
        ask_with("x\ny?\n???\n", false).await.0,
        ApprovalOutcome::Denied
    );
}

#[tokio::test]
async fn stdio_channel_times_out() {
    let (tx, rx) = tokio::io::duplex(64);
    let (out_tx, _out_rx) = tokio::io::duplex(1024);
    let channel =
        StdioApprovalChannel::with_io(rx, out_tx).with_timeout(Some(Duration::from_millis(50)));
    let outcome = channel
        .ask(approval_request(false), CancelToken::new())
        .await
        .expect("ask");
    assert_eq!(outcome, ApprovalOutcome::Timeout);
    drop(tx);
}

#[tokio::test]
async fn stdio_channel_respects_cancel() {
    let (_tx, rx) = tokio::io::duplex(64);
    let (out_tx, _out_rx) = tokio::io::duplex(1024);
    let channel = StdioApprovalChannel::with_io(rx, out_tx);
    let cancel = CancelToken::new();
    let child = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(20)).await;
        child.cancel();
    });
    let err = channel
        .ask(approval_request(false), cancel)
        .await
        .expect_err("cancelled");
    assert!(err.is_cancelled());
}

#[tokio::test]
async fn engine_approval_timeout_is_denied() {
    let engine = DefaultPermissionEngine::builder(Policy::empty(), Arc::new(KeyRedactor))
        .approval_timeout(Some(Duration::from_millis(50)))
        .build()
        .expect("build");
    let channel = ScriptedChannel::never();
    let req = build_request(
        write_spec("fs_write", ""),
        json!({"path": "/tmp/a"}),
        Some("s1"),
    );

    let auth = engine
        .authorize(&req, channel.as_ref(), CancelToken::new())
        .await
        .expect("authorize");
    assert_eq!(auth.approval, Some(ApprovalOutcome::Timeout));
    assert_eq!(auth.outcome.decision, PermissionDecision::Deny);
    assert_eq!(auth.outcome.source, DecisionSource::Timeout);
    assert!(!auth.is_allowed());
}

#[tokio::test]
async fn engine_maps_deny_abort_and_feedback() {
    let engine = engine();
    let req = build_request(write_spec("fs_write", ""), json!({}), Some("s1"));

    let abort = ScriptedChannel::new(ApprovalOutcome::DeniedAndAbort);
    let auth = engine
        .authorize(&req, abort.as_ref(), CancelToken::new())
        .await
        .expect("authorize");
    assert!(auth.should_abort());
    assert_eq!(auth.outcome.decision, PermissionDecision::Deny);

    let feedback = ScriptedChannel::new(ApprovalOutcome::DeniedWithFeedback("先备份".into()));
    let auth = engine
        .authorize(&req, feedback.as_ref(), CancelToken::new())
        .await
        .expect("authorize");
    assert_eq!(auth.feedback(), Some("先备份"));
    assert!(auth.outcome.reason.contains("先备份"));
}

#[tokio::test]
async fn approved_once_does_not_create_session_grant() {
    let engine = engine();
    let channel = ScriptedChannel::new(ApprovalOutcome::Approved);
    let req = build_request(write_spec("fs_write", ""), json!({}), Some("s1"));

    let auth = engine
        .authorize(&req, channel.as_ref(), CancelToken::new())
        .await
        .expect("authorize");
    assert!(auth.is_allowed());
    assert!(engine.grants().is_empty(), "仅本次允许不得建立会话授权");
}

#[tokio::test]
async fn record_approval_grants_session_for_reversible_only() {
    use agent_core::traits::permission::PermissionEngine;

    let engine = engine();
    let reversible = build_request(write_spec("fs_write", ""), json!({}), Some("s1"));
    engine
        .record_approval(&reversible, &ApprovalOutcome::ApprovedForSession)
        .await
        .expect("record");
    assert_eq!(engine.grants().len(), 1);

    let irreversible = build_request(
        external_send_spec("send_message", ""),
        json!({}),
        Some("s1"),
    );
    engine
        .record_approval(&irreversible, &ApprovalOutcome::ApprovedForSession)
        .await
        .expect("record");
    assert_eq!(engine.grants().len(), 1, "不可逆操作不得建立会话授权");
}
