//! M1 出口标准验收测试。
//!
//! 对应 `docs/development-task-list.md` §3.1 的 M1 三条出口标准：
//! 1. 需要 **2 次工具调用** 的任务端到端通过；
//! 2. 危险操作（写工具）**必被询问**，拒绝后不可执行；
//! 3. 一次 turn 的事件可完整录制 → 重放，且可观测（含 reasoning_content 与缓存指纹）。

use std::sync::Arc;

use agent_core::event::{EventKind, EventSink};
use agent_core::message::{Message, ToolCall};
use agent_core::task::StopReason;
use agent_core::traits::permission::ApprovalOutcome;
use agent_runtime::testing::{InMemoryToolRegistry, LlmReply, ToolBehavior};
use agent_runtime::testing::{
    PassThroughAssembler, PolicyPermissionEngine, RecordingSink, ScriptedApprovalChannel,
    ScriptedLlm, StaticTool, deepseek_flash_caps, fnv1a_hex,
};
use agent_runtime::{AgentRuntime, TurnRequest};
use agent_testkit::record::{EventRecorder, EventReplayer, RecordOptions, ReplayOptions};
use serde_json::json;

fn tool_call(id: &str, name: &str) -> ToolCall {
    agent_runtime::testing::call(id, name, json!({"path": "README.md"}))
}

/// 出口标准 ①：2 次工具调用的任务跑通，且 history 中 reasoning_content 与工具配对完整。
#[tokio::test]
async fn m1_two_tool_calls_task_completes_with_pairing_intact() {
    let llm = Arc::new(ScriptedLlm::new(
        deepseek_flash_caps(),
        vec![
            // 第 1 步：读 README
            LlmReply::tool_calls(
                vec![tool_call("call_1", "read_file")],
                Some("first: inspect the readme".into()),
            ),
            // 第 2 步：搜索文档
            LlmReply::tool_calls(
                vec![tool_call("call_2", "search_text")],
                Some("second: search for details".into()),
            ),
            // 第 3 步：最终答案
            LlmReply::answer("README 与搜索结果都已读到：这是一个 Rust Agent 框架。"),
        ],
    ));
    let read = Arc::new(StaticTool::read_only("read_file", "# agent-by-rust"));
    let search = Arc::new(StaticTool::read_only("search_text", "found 3 matches"));
    let tools = Arc::new(InMemoryToolRegistry::with_tools(vec![
        read.clone() as Arc<_>,
        search.clone() as Arc<_>,
    ]));
    let sink = Arc::new(RecordingSink::new());

    let runtime = AgentRuntime::builder(
        llm.clone(),
        tools,
        Arc::new(PolicyPermissionEngine::new()),
        Arc::new(PassThroughAssembler::new()),
        sink.clone() as Arc<dyn EventSink>,
    )
    .build()
    .expect("runtime");

    let outcome = runtime
        .run_turn(
            TurnRequest::new("读 README 并搜索相关说明，然后总结").with_model("deepseek-flash"),
        )
        .await
        .expect("turn runs");

    // ① 收敛为最终答案，且两次工具都被真正执行
    assert_eq!(outcome.stop_reason, StopReason::FinalAnswer);
    assert!(outcome.is_success());
    assert!(outcome.final_answer.unwrap().contains("Rust Agent"));
    assert_eq!(llm.call_count(), 3, "两次工具调用 + 一次最终回答");
    assert_eq!(read.call_count(), 1);
    assert_eq!(search.call_count(), 1);

    // ② 工具调用与结果严格配对；reasoning_content 完整回传给下一轮
    let calls = outcome
        .history
        .iter()
        .filter(|m| !m.tool_calls.is_empty())
        .count();
    let results = outcome
        .history
        .iter()
        .filter(|m| m.tool_call_id.is_some())
        .count();
    assert_eq!(calls, 2);
    assert_eq!(results, 2);
    assert_eq!(
        agent_runtime::testing::missing_reasoning(&outcome.history),
        0
    );
    let reasoning = agent_runtime::testing::reasoning_contents(&outcome.history);
    assert_eq!(
        reasoning,
        vec!["first: inspect the readme", "second: search for details"]
    );

    // ③ 下一轮请求体里带上了历史 reasoning_content（LLM-04 最高风险项）
    let requests = llm.requests();
    let second_request = requests.get(1).expect("second request");
    assert!(
        second_request
            .messages
            .iter()
            .any(|m| m.reasoning_content.as_deref() == Some("first: inspect the readme"))
    );
}

/// 出口标准 ②：写工具必须询问；用户拒绝后工具绝不执行。
#[tokio::test]
async fn m1_dangerous_tool_requires_approval_and_denial_blocks_execution() {
    let llm = Arc::new(ScriptedLlm::new(
        deepseek_flash_caps(),
        vec![
            LlmReply::tool_calls(
                vec![ToolCall::new(
                    "call_w1",
                    "write_file",
                    json!({"path": "x.txt"}).to_string(),
                )],
                Some("need to write".into()),
            ),
            LlmReply::answer("好的，已取消写操作。"),
        ],
    ));
    let write = Arc::new(StaticTool::write("write_file", "written"));
    let approval = Arc::new(ScriptedApprovalChannel::new(vec![ApprovalOutcome::Denied]));
    let sink = Arc::new(RecordingSink::new());

    let runtime = AgentRuntime::builder(
        llm,
        Arc::new(InMemoryToolRegistry::with_tools(vec![
            write.clone() as Arc<_>
        ])),
        Arc::new(PolicyPermissionEngine::new()),
        Arc::new(PassThroughAssembler::new()),
        sink.clone() as Arc<dyn EventSink>,
    )
    .approval(approval.clone())
    .build()
    .expect("runtime");

    let outcome = runtime
        .run_turn(TurnRequest::new("把结果写到 x.txt").with_model("deepseek-flash"))
        .await
        .expect("turn runs");

    // 用户被询问，且工具没有执行
    assert_eq!(approval.requests().len(), 1);
    assert_eq!(approval.requests()[0].tool_name, "write_file");
    assert_eq!(write.call_count(), 0, "拒绝后写工具不得执行");
    assert!(outcome.is_success(), "拒绝后回灌模型继续，最终正常收敛");

    // 事件里有询问与决策记录
    assert!(!sink.of_kind(&EventKind::PermissionAsked).is_empty());
    assert!(!sink.of_kind(&EventKind::PermissionDecided).is_empty());
}

/// 出口标准 ② 补充：不可逆操作永不提供「本会话始终允许」。
#[tokio::test]
async fn m1_irreversible_tool_never_offers_session_grant() {
    let llm = Arc::new(ScriptedLlm::new(
        deepseek_flash_caps(),
        vec![LlmReply::tool_calls(
            vec![ToolCall::new(
                "call_s1",
                "send_message",
                json!({"to": "someone"}).to_string(),
            )],
            None,
        )],
    ));
    let approval = Arc::new(ScriptedApprovalChannel::new(vec![ApprovalOutcome::Denied]));
    let send = Arc::new(StaticTool::new(
        agent_core::traits::tool::external_send_spec("send_message", "send a message"),
        ToolBehavior::Output(agent_core::traits::tool::ToolOutput::ok("sent")),
    ));
    let sink = Arc::new(RecordingSink::new());

    let runtime = AgentRuntime::builder(
        llm,
        Arc::new(InMemoryToolRegistry::with_tools(vec![
            send.clone() as Arc<_>
        ])),
        Arc::new(PolicyPermissionEngine::new()),
        Arc::new(PassThroughAssembler::new()),
        sink.clone() as Arc<dyn EventSink>,
    )
    .approval(approval.clone())
    .build()
    .expect("runtime");

    let _ = runtime
        .run_turn(TurnRequest::new("发条消息").with_model("deepseek-flash"))
        .await
        .expect("turn runs");

    assert_eq!(approval.requests().len(), 1);
    assert!(
        !approval.requests()[0].allow_session_grant,
        "不可逆操作不得提供本会话始终允许"
    );
    assert_eq!(send.call_count(), 0);
}

/// 出口标准 ③：事件完整录制 → 重放，且 turn 内事件序列可观测。
#[tokio::test]
async fn m1_events_are_recorded_and_replayed_losslessly() {
    let llm = Arc::new(ScriptedLlm::new(
        deepseek_flash_caps(),
        vec![
            LlmReply::tool_calls(
                vec![tool_call("call_r1", "read_file")],
                Some("replay reasoning".into()),
            ),
            LlmReply::answer("done"),
        ],
    ));
    let read = Arc::new(StaticTool::read_only("read_file", "content"));
    let (recorder, buf) = EventRecorder::in_memory_with(RecordOptions::new());
    let recorder = Arc::new(recorder);

    let runtime = AgentRuntime::builder(
        llm,
        Arc::new(InMemoryToolRegistry::with_tools(vec![
            read.clone() as Arc<_>
        ])),
        Arc::new(PolicyPermissionEngine::new()),
        Arc::new(PassThroughAssembler::new()),
        recorder.clone() as Arc<dyn EventSink>,
    )
    .build()
    .expect("runtime");

    let outcome = runtime
        .run_turn(TurnRequest::new("读文件并总结").with_model("deepseek-flash"))
        .await
        .expect("turn runs");
    recorder.flush().expect("flush");

    let turn_id = outcome.turn.id;
    let jsonl = String::from_utf8(buf.lock().expect("lock").clone()).expect("utf8");
    let replayed = EventReplayer::with_options(ReplayOptions::default().turn(turn_id))
        .from_str(&jsonl)
        .expect("replayer");

    // 关键事件都已落盘并可重放
    for kind in [
        EventKind::TurnStarted,
        EventKind::ContextAssembled,
        EventKind::LlmRequestStarted,
        EventKind::LlmRequestFinished,
        EventKind::ToolCallStarted,
        EventKind::ToolCallFinished,
        EventKind::TurnFinished,
    ] {
        assert!(
            replayed.events.iter().any(|e| e.kind == kind),
            "缺少事件：{kind:?}"
        );
    }
    assert!(!replayed.is_empty(), "重放应得到该 turn 的事件");
    assert!(
        replayed.warnings.is_empty(),
        "重放不应有告警：{:?}",
        replayed.warnings
    );
    assert!(
        replayed
            .events
            .iter()
            .all(|e| e.ctx.turn_id == Some(turn_id))
    );
    // 事件编号单调可排序（同批事件按 ID 排序与时间序一致）
    let ids: Vec<String> = replayed
        .events
        .iter()
        .map(|e| e.event_id.to_string())
        .collect();
    let mut sorted = ids.clone();
    sorted.sort();
    assert_eq!(ids, sorted, "事件 ID 应单调可排序");
}

/// 辅助：验证确定性指纹不含分隔符歧义（缓存前缀稳定性基础）。
#[test]
fn m1_prefix_fingerprint_is_stable_and_disambiguated() {
    let a = fnv1a_hex(b"ab|c");
    let b = fnv1a_hex(b"a|bc");
    assert_ne!(a, b, "不同字段切分不得产生相同指纹");
    assert_eq!(a.len(), 16);
}

/// 辅助：验证录制器的 payload 上限（合规：超长原文不落盘）。
#[tokio::test]
async fn m1_recorder_truncates_oversized_payload() {
    let (recorder, buf) = EventRecorder::in_memory_with(
        RecordOptions::new()
            .keep_non_persistable()
            .max_payload_bytes(64),
    );
    let event = agent_core::event::AgentEvent::builder(EventKind::Error)
        .payload(json!({"message": "x".repeat(1_000)}))
        .build(1);
    recorder.emit(event);
    recorder.flush().expect("flush");
    let text = String::from_utf8(buf.lock().expect("lock").clone()).expect("utf8");
    assert!(text.contains("__truncated__"), "超限 payload 应留截断标记");
    assert!(!text.contains(&"x".repeat(1_000)), "超限原文不得落盘");
}

/// 辅助：确认 Message 类型在本文件中被实际使用（防止 import 漂移）。
#[allow(dead_code)]
fn _message_type_hint(_: &Message) {}
