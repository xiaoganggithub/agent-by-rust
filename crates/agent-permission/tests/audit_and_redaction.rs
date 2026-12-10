#![allow(clippy::expect_used, clippy::unwrap_used)]
//! 审计（append-only / 脱敏 / 事件）与参数预览脱敏。

mod support;

use std::sync::Arc;

use agent_core::cancel::CancelToken;
use agent_core::event::EventKind;
use agent_core::ids::FixedClock;
use agent_core::traits::permission::{
    ApprovalOutcome, DecisionSource, PermissionDecision, PermissionEngine,
};
use agent_core::traits::tool::{external_send_spec, write_spec};
use agent_permission::{
    AuditFilter, AuditKind, DefaultPermissionEngine, JsonlAuditLog, MemoryAuditLog, Policy,
    render_preview,
};
use serde_json::json;
use support::{CollectingSink, KeyRedactor, SECRET, ScriptedChannel, build_request};

fn engine_with(
    audit: Arc<dyn agent_permission::AuditSink>,
    events: Arc<CollectingSink>,
) -> DefaultPermissionEngine {
    DefaultPermissionEngine::builder(Policy::empty(), Arc::new(KeyRedactor))
        .audit(audit)
        .events(events)
        .clock(Arc::new(FixedClock::new(1_700_000_000_000)))
        .build()
        .expect("build")
}

#[test]
fn preview_redacts_secrets_and_keeps_other_arguments() {
    let args = json!({
        "to": "user@example.com",
        "api_key": SECRET,
        "body": format!("请用 {SECRET} 登录"),
        "nested": {"authorization": "Bearer abc", "count": 3}
    });
    let preview = render_preview(&args, &KeyRedactor, 4096);
    assert!(!preview.text.contains(SECRET), "预览不得包含密钥");
    assert!(!preview.text.contains("Bearer abc"), "预览不得包含凭据");
    assert!(
        preview.text.contains("user@example.com"),
        "非敏感参数必须保留"
    );
    assert!(preview.text.contains("[REDACTED]"));
    assert!(!preview.truncated);
}

#[tokio::test]
async fn audit_records_decision_without_secrets() {
    let audit = Arc::new(MemoryAuditLog::new());
    let events = CollectingSink::new();
    let engine = engine_with(audit.clone(), events.clone());

    let req = build_request(
        write_spec("fs_write", ""),
        json!({"path": "/tmp/a", "api_key": SECRET}),
        Some("s1"),
    );
    engine
        .decide(&req, CancelToken::new())
        .await
        .expect("decide");

    let records = audit.snapshot();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].kind, AuditKind::PermissionDecided);
    assert_eq!(records[0].decision, Some(PermissionDecision::Ask));
    assert_eq!(records[0].source, Some(DecisionSource::DefaultPolicy));
    assert_eq!(records[0].tool.as_deref(), Some("fs_write"));
    assert_eq!(records[0].session_id.as_deref(), Some("s1"));
    let serialized = serde_json::to_string(&records).expect("ser");
    assert!(!serialized.contains(SECRET), "审计不得包含密钥");
    assert!(serialized.contains("[REDACTED]"));

    // 事件：每次判定都有 PermissionDecided
    assert_eq!(events.count(&EventKind::PermissionDecided), 1);
    let payloads = events.payloads();
    assert!(
        !serde_json::to_string(&payloads)
            .expect("ser")
            .contains(SECRET)
    );
}

#[tokio::test]
async fn asked_and_decided_events_and_audit_on_approval() {
    let audit = Arc::new(MemoryAuditLog::new());
    let events = CollectingSink::new();
    let engine = engine_with(audit.clone(), events.clone());
    let channel = ScriptedChannel::new(ApprovalOutcome::Denied);

    let req = build_request(
        external_send_spec("send_message", ""),
        json!({"to": "a@b.com", "body": "hi", "token": SECRET}),
        Some("s1"),
    );
    let auth = engine
        .authorize(&req, channel.as_ref(), CancelToken::new())
        .await
        .expect("authorize");

    assert_eq!(auth.outcome.decision, PermissionDecision::Deny);
    assert_eq!(auth.outcome.source, DecisionSource::UserDenied);
    assert!(!auth.is_allowed());

    assert_eq!(events.count(&EventKind::PermissionAsked), 1);
    assert_eq!(events.count(&EventKind::PermissionDecided), 1);

    let kinds: Vec<AuditKind> = audit.snapshot().iter().map(|r| r.kind).collect();
    assert_eq!(
        kinds,
        vec![AuditKind::PermissionAsked, AuditKind::PermissionDecided]
    );

    // 审批请求展示参数原文（脱敏后）且不含密钥
    let seen = channel.requests();
    assert_eq!(seen.len(), 1);
    assert!(seen[0].arguments_preview.contains("a@b.com"));
    assert!(!seen[0].arguments_preview.contains(SECRET));
    assert!(
        seen[0]
            .impact
            .as_deref()
            .unwrap_or_default()
            .contains("无法撤回")
    );
    assert!(!seen[0].allow_session_grant);
}

#[tokio::test]
async fn jsonl_audit_is_append_only_across_sessions() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("nested").join("audit.jsonl");

    for round in 0..2 {
        let sink = Arc::new(JsonlAuditLog::open(&path).expect("open"));
        let events = CollectingSink::new();
        let engine = engine_with(sink.clone(), events);
        let req = build_request(
            write_spec("fs_write", ""),
            json!({"path": "/tmp/a", "api_key": SECRET}),
            Some("s1"),
        );
        engine
            .decide(&req, CancelToken::new())
            .await
            .expect("decide");
        assert_eq!(
            sink.read_all().expect("read").len(),
            round + 1,
            "不得覆盖旧记录"
        );
    }

    let raw = std::fs::read_to_string(&path).expect("raw");
    assert_eq!(raw.lines().count(), 2);
    assert!(!raw.contains(SECRET));

    let sink = JsonlAuditLog::open(&path).expect("reopen");
    let filtered = sink
        .query(&AuditFilter {
            tool: Some("fs_write".into()),
            ..AuditFilter::default()
        })
        .expect("query");
    assert_eq!(filtered.len(), 2);
    assert_eq!(filtered[0].seq, 1);
    assert_eq!(filtered[1].seq, 2);
}

#[tokio::test]
async fn policy_change_is_audited_and_versioned() {
    let audit = Arc::new(MemoryAuditLog::new());
    let events = CollectingSink::new();
    let engine = engine_with(audit.clone(), events);

    let policy = Policy::from_toml_str(
        r#"
version = 1

[[rule]]
id = "deny-shell"
effect = "deny"
[rule.match]
tool = "shell_exec"
"#,
    )
    .expect("valid");
    let revision = engine.replace_policy(policy).expect("replace");
    assert_eq!(revision, 2);

    let changed: Vec<_> = audit
        .snapshot()
        .into_iter()
        .filter(|r| r.kind == AuditKind::PolicyChanged)
        .collect();
    assert_eq!(changed.len(), 1);
    assert_eq!(changed[0].policy_revision, Some(2));

    // 非法策略变更被拒绝且版本不变
    let illegal = Policy::from_rules_unchecked(
        vec![agent_permission::Rule::new(
            "bad",
            agent_permission::RuleEffect::Allow,
            agent_permission::RuleMatch {
                side_effects: vec![agent_core::traits::tool::SideEffect::ExternalSend],
                ..agent_permission::RuleMatch::default()
            },
        )],
        vec![],
    );
    assert!(engine.replace_policy(illegal).is_err());
    assert_eq!(engine.policy_revision(), 2);
}

#[tokio::test]
async fn audit_failure_is_not_silent() {
    #[derive(Debug)]
    struct FailingSink;
    impl agent_permission::AuditSink for FailingSink {
        fn append(&self, _record: &agent_permission::AuditRecord) -> agent_core::Result<()> {
            Err(agent_core::AgentError::internal("disk full"))
        }
    }

    let engine = engine_with(Arc::new(FailingSink), CollectingSink::new());
    let err = engine
        .decide(
            &build_request(write_spec("fs_write", ""), json!({}), Some("s1")),
            CancelToken::new(),
        )
        .await
        .expect_err("审计失败必须上报，不能静默放行");
    assert_eq!(err.code(), "internal");
}
