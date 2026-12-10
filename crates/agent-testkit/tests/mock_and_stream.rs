//! 端到端基座测试：mock 服务、错误注入、SSE 分片与 keep-alive、半包断连、超时、
//! 以及「录制 → 回放指定 turn」的完整链路。全程无外网（只连 127.0.0.1）。

use std::sync::Mutex;
use std::time::Duration;

use agent_core::event::{AgentEvent, EventKind, EventSink, EventSubscriber};
use agent_core::ids::TurnId;
use agent_testkit::mock::{CHAT_COMPLETIONS_PATH, MockError, MockLlmServer, MockReply};
use agent_testkit::probe::{HttpProbe, ProbeRequest, SseFrame};
use agent_testkit::raw::{FaultBehaviour, RawServer};
use agent_testkit::record::{EventRecorder, EventReplayer, ReplayOptions, replay_turn_file};
use agent_testkit::sse::SseScript;
use agent_testkit::{EventBus, bus::BusConfig};
use serde_json::json;

fn post(path: &str) -> ProbeRequest {
    ProbeRequest::post_json(
        path,
        &json!({
            "model": "deepseek-flash",
            "messages": [{ "role": "user", "content": "hi" }],
            "stream": false
        }),
    )
}

#[tokio::test]
async fn scripted_sequence_is_returned_in_order_then_exhausts() {
    let server = MockLlmServer::start().await;
    server
        .script_chat(vec![
            MockReply::ok_json(json!({"choices": [{"message": {"content": "first"}}]})),
            MockReply::error(MockError::RateLimited {
                retry_after_s: Some(3),
            }),
        ])
        .await;
    let probe = HttpProbe::new(&server.uri()).expect("probe");

    let first = probe
        .request(post(CHAT_COMPLETIONS_PATH))
        .await
        .expect("first");
    assert_eq!(first.status, 200);
    assert_eq!(
        first.json().expect("json")["choices"][0]["message"]["content"],
        "first"
    );

    let second = probe
        .request(post(CHAT_COMPLETIONS_PATH))
        .await
        .expect("second");
    assert_eq!(second.status, 429);
    assert_eq!(second.header("retry-after"), Some("3"));

    let third = probe
        .request(post(CHAT_COMPLETIONS_PATH))
        .await
        .expect("third");
    assert_eq!(third.status, 500);
    assert_eq!(
        third.json().expect("json")["error"]["code"],
        "mock_script_exhausted"
    );

    // 请求被记录，可用于契约断言。
    let requests = server.received_requests().await;
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[0].json().expect("json")["model"], "deepseek-flash");
}

#[tokio::test]
async fn every_error_code_can_be_injected() {
    let cases = vec![
        (
            MockError::InsufficientBalance,
            402u16,
            "insufficient_balance",
        ),
        (
            MockError::SafetyRejected {
                reason: "prompt injection".into(),
            },
            403,
            "safety_rejected",
        ),
        (MockError::NotFound, 404, "not_found"),
        (MockError::ServerError, 500, "internal_server_error"),
        (MockError::GatewayTimeout, 504, "gateway_timeout"),
        (
            MockError::BadRequest {
                message: "reasoning_content is required when tools are present".into(),
            },
            400,
            "invalid_request_error",
        ),
    ];

    for (err, status, code) in cases {
        let server = MockLlmServer::start().await;
        server.mount_error(CHAT_COMPLETIONS_PATH, err).await;
        let probe = HttpProbe::new(&server.uri()).expect("probe");
        let resp = probe
            .request(post(CHAT_COMPLETIONS_PATH))
            .await
            .expect("resp");
        assert_eq!(resp.status, status);
        assert_eq!(resp.json().expect("json")["error"]["code"], code);
    }
}

#[tokio::test]
async fn delayed_reply_triggers_client_timeout() {
    let server = MockLlmServer::start().await;
    server
        .script_chat(vec![MockReply::delayed(
            1_000,
            MockReply::ok_json(json!({"ok": true})),
        )])
        .await;
    let probe = HttpProbe::new(&server.uri()).expect("probe");
    let err = probe
        .request(post(CHAT_COMPLETIONS_PATH).timeout(Duration::from_millis(120)))
        .await
        .expect_err("must time out");
    assert_eq!(err.code(), "timeout");
}

#[tokio::test]
async fn sse_stream_delivers_chunks_keep_alive_and_done() {
    let script = SseScript::new()
        .keep_alive()
        .delay_ms(20)
        .reasoning("think")
        .content("hello")
        .tool_call(0, Some("call_1"), Some("read_file"), "{\"path\":")
        .tool_call(0, None, None, "\"a.txt\"}")
        .finish(Some("tool_calls"))
        .done();
    let server = RawServer::start(FaultBehaviour::sse(script))
        .await
        .expect("server");
    let probe = HttpProbe::new(&server.uri()).expect("probe");

    let capture = probe
        .sse(ProbeRequest::get("/chat/completions").timeout(Duration::from_secs(5)))
        .await
        .expect("sse");

    assert!(!capture.truncated, "完整流不应被判为半包");
    assert!(capture.has_done());
    assert_eq!(capture.comment_count(), 1, "应收到 : keep-alive 注释");
    assert!(capture.first_frame_ms.is_some());
    let joined = capture.data_lines().join("\n");
    assert!(joined.contains("reasoning_content"));
    assert!(joined.contains("\"content\":\"hello\""));
    assert!(joined.contains("tool_calls"));
    assert!(joined.contains("read_file"));
    assert_eq!(server.request_count(), 1);
}

#[tokio::test]
async fn aborted_sse_stream_is_reported_as_truncated() {
    let script = SseScript::new()
        .content("partial")
        .content("more")
        .content("never")
        .done();
    let server = RawServer::start(FaultBehaviour::sse_aborted(script, 1))
        .await
        .expect("server");
    let probe = HttpProbe::new(&server.uri()).expect("probe");

    let capture = probe
        .sse(ProbeRequest::get("/chat/completions").timeout(Duration::from_secs(5)))
        .await
        .expect("sse");
    assert!(capture.truncated, "写到一半断连应判定为半包");
    assert!(!capture.has_done());
    assert_eq!(capture.data_lines().len(), 1);
}

#[tokio::test]
async fn half_close_body_is_detected() {
    let server = RawServer::start(FaultBehaviour::HalfClose {
        status: 200,
        content_length: 100,
        body_prefix: b"{\"choices\":[".to_vec(),
    })
    .await
    .expect("server");
    let probe = HttpProbe::new(&server.uri()).expect("probe");

    let resp = probe
        .request(ProbeRequest::get("/chat/completions").timeout(Duration::from_secs(5)))
        .await
        .expect("resp");
    assert!(resp.truncated, "声明 100 字节只写部分 → 半包");
    assert!(resp.body_string().starts_with("{\"choices\":["));
}

#[tokio::test]
async fn abort_after_headers_is_detected() {
    let server = RawServer::start(FaultBehaviour::AbortAfterHeaders)
        .await
        .expect("server");
    let probe = HttpProbe::new(&server.uri()).expect("probe");
    let resp = probe
        .request(ProbeRequest::get("/chat/completions").timeout(Duration::from_secs(5)))
        .await
        .expect("resp");
    assert_eq!(resp.status, 200);
    assert!(resp.body.is_empty());
}

#[tokio::test]
async fn hang_triggers_timeout_and_server_stays_alive() {
    let server = RawServer::start(FaultBehaviour::Hang)
        .await
        .expect("server");
    let probe = HttpProbe::new(&server.uri()).expect("probe");
    let err = probe
        .request(ProbeRequest::get("/chat/completions").timeout(Duration::from_millis(150)))
        .await
        .expect_err("must time out");
    assert_eq!(err.code(), "timeout");
    assert_eq!(server.request_count(), 1);
}

#[tokio::test]
async fn slow_body_is_delivered_completely() {
    let body = json!({"choices": [{"message": {"content": "slow"}}]}).to_string();
    let server = RawServer::start(FaultBehaviour::SlowBody {
        status: 200,
        body: body.clone().into_bytes(),
        chunk_size: 8,
        chunk_delay_ms: 5,
    })
    .await
    .expect("server");
    let probe = HttpProbe::new(&server.uri()).expect("probe");
    let resp = probe
        .request(ProbeRequest::get("/chat/completions").timeout(Duration::from_secs(5)))
        .await
        .expect("resp");
    assert!(!resp.truncated);
    assert_eq!(resp.body_string(), body);
}

#[tokio::test]
async fn sse_frames_are_parsed_as_comment_data_and_done() {
    let script = SseScript::new().comment("note").content("x").done();
    let server = RawServer::start(FaultBehaviour::sse(script))
        .await
        .expect("server");
    let probe = HttpProbe::new(&server.uri()).expect("probe");
    let capture = probe
        .sse(ProbeRequest::get("/x").timeout(Duration::from_secs(5)))
        .await
        .expect("sse");
    assert!(capture.frames.contains(&SseFrame::Comment("note".into())));
    assert!(capture.frames.contains(&SseFrame::Done));
}

/// 一条命令回放指定 turn：录制 → 落盘 → 按 turn 回放。
#[tokio::test]
async fn record_then_replay_a_single_turn() {
    let turn_a = TurnId::new();
    let turn_b = TurnId::new();

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("events.jsonl");
    let recorder = std::sync::Arc::new(EventRecorder::to_file(&path).expect("recorder"));
    let bus = EventBus::with_config(BusConfig::new().capacity(64));
    let forwarder = bus
        .spawn_forwarder(std::sync::Arc::clone(&recorder) as std::sync::Arc<dyn EventSubscriber>);

    for (turn, ts) in [(turn_a, 1), (turn_b, 2)] {
        bus.emit(
            AgentEvent::builder(EventKind::TurnStarted)
                .turn(turn)
                .payload(json!({"user_input": "hi"}))
                .build(ts),
        );
        bus.emit(
            AgentEvent::builder(EventKind::LlmDelta)
                .turn(turn)
                .payload(json!({"content": "x"}))
                .build(ts + 1),
        );
        bus.emit(
            AgentEvent::builder(EventKind::TurnFinished)
                .turn(turn)
                .payload(json!({"stop_reason": "final_answer"}))
                .build(ts + 2),
        );
    }
    // 等转发器把事件写完。
    tokio::time::sleep(Duration::from_millis(200)).await;
    forwarder.abort();
    recorder.flush().expect("flush");

    struct Collect(Mutex<Vec<AgentEvent>>);
    impl EventSink for Collect {
        fn emit(&self, event: AgentEvent) {
            self.0.lock().unwrap_or_else(|e| e.into_inner()).push(event);
        }
    }

    // LlmDelta 默认不落盘 → 每 turn 2 条，共 4 条。
    let all = EventReplayer::new().from_file(&path).expect("replay all");
    assert_eq!(all.events.len(), 4);
    assert_eq!(all.warnings.len(), 0);

    let sink = Collect(Mutex::new(Vec::new()));
    let n = replay_turn_file(&path, Some(turn_a), &sink).expect("replay turn");
    assert_eq!(n, 2);
    let events = sink.0.lock().unwrap_or_else(|e| e.into_inner()).clone();
    assert!(events.iter().all(|e| e.ctx.turn_id == Some(turn_a)));
    assert_eq!(events[0].kind, EventKind::TurnStarted);
    assert_eq!(events[1].kind, EventKind::TurnFinished);

    // 未知种类与坏行在回放时只产生 warning，不中断。
    let mut text = std::fs::read_to_string(&path).expect("read");
    text.push_str("{\"schema_version\":1,\"event_id\":\"01ARZ3NDEKTSV4RRFFQ69G5FAV\",\"ts_ms\":9,\"kind\":\"future_kind\",\"payload\":{}}\n");
    text.push_str("{ this is not json }\n");
    let replayed = EventReplayer::new()
        .from_str(&text)
        .expect("lenient replay");
    assert_eq!(replayed.events.len(), 5);
    assert_eq!(replayed.warnings.len(), 1);
    assert_eq!(
        replayed.events.last().map(|e| e.kind.clone()),
        Some(EventKind::Other("future_kind".into()))
    );

    // 严格模式遇到坏行必须报错。
    let strict = EventReplayer::with_options(ReplayOptions::default().strict()).from_str(&text);
    assert!(strict.is_err());
}
