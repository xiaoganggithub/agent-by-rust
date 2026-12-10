//! CTX-04 / CTX-06：规则压缩、配对不变量、关键信息保护、预算边界。

mod common;

use agent_context::agent_core::message::{Message, Role, ToolCall};
use agent_context::agent_core::traits::context::{ContextAssembler, ContextCompactor};
use agent_context::{
    CompactionPolicy, RuleCompactor, count_orphan_tool_results, group_units, reasoning_intact,
    validate_pairing,
};
use common::*;

fn history_with_turns(turns: usize, result_chars: usize) -> Vec<Message> {
    let mut history = Vec::new();
    for i in 1..=turns {
        history.extend(tool_turn(i, result_chars));
    }
    history
}

#[tokio::test]
async fn compaction_keeps_pairs_and_reasoning_content() {
    let asm = assembler(config());
    let b = budget(12_000, 1_000, 3_000);
    let mut input = empty_input(b);
    input.history = history_with_turns(4, 6_000);
    input.user_input = Some(Message::user("继续"));

    let out = asm.assemble(input, cancel()).await.expect("assemble");
    assert!(out.compacted, "超软上限必须触发压缩");
    assert!(!out.dropped.is_empty(), "压缩必须留痕");
    assert_pairs_complete(&out.messages);
    assert_eq!(count_orphan_tool_results(&out.messages), 0);
    assert!(out.estimated_tokens <= b.input_limit());
}

#[tokio::test]
async fn compaction_never_strips_reasoning_from_tool_call_messages() {
    let compactor = RuleCompactor::new(policy());
    let messages = history_with_turns(4, 6_000);
    let b = budget(12_000, 1_000, 3_000);

    let outcome = compactor.outcome(&messages, b, None).expect("compact");
    assert!(outcome.tokens_after < outcome.tokens_before);
    assert!(!outcome.rolled_back);
    assert!(reasoning_intact(&messages, &outcome.messages));
    for m in &outcome.messages {
        if !m.tool_calls.is_empty() {
            assert!(
                m.reasoning_content.is_some(),
                "带 tool_calls 的助手消息必须保留 reasoning_content"
            );
        }
    }
    validate_pairing(&outcome.messages).expect("配对必须完整");
}

#[tokio::test]
async fn system_prompt_and_current_input_are_never_reclaimed() {
    let asm = assembler(config());
    let b = budget(12_000, 1_000, 1_000);
    let mut input = empty_input(b);
    input.system_prompt = "SYSTEM_MARKER".to_owned();
    input.history = history_with_turns(5, 6_000);
    input.user_input = Some(Message::user("CURRENT_INPUT_MARKER"));

    let out = asm.assemble(input, cancel()).await.expect("assemble");
    assert!(
        out.messages
            .first()
            .expect("system")
            .text_content()
            .contains("SYSTEM_MARKER"),
        "system prompt 永不回收"
    );
    assert_eq!(
        out.messages.last().expect("last").text_content(),
        "CURRENT_INPUT_MARKER",
        "本轮用户输入永不回收"
    );
}

#[tokio::test]
async fn recent_tool_results_are_protected() {
    let compactor = RuleCompactor::new(CompactionPolicy {
        protected_recent_tool_results: 2,
        max_tool_result_tokens: 0,
        protect_current_user_input: true,
        protect_current_turn_tail: false,
    });
    let mut messages = history_with_turns(5, 3_000);
    messages.push(Message::user("当前问题"));
    let b = budget(20_000, 1_000, 1_500);

    let outcome = compactor.outcome(&messages, b, None).expect("compact");
    let kept_results: Vec<&str> = outcome
        .messages
        .iter()
        .filter(|m| m.role == Role::Tool)
        .filter_map(|m| m.tool_call_id.as_deref())
        .collect();
    assert!(kept_results.contains(&"call_5"), "最近工具结果必须保留");
    assert!(kept_results.contains(&"call_4"), "最近工具结果必须保留");
    assert!(!kept_results.contains(&"call_1"), "最老历史应被回收");
    assert_pairs_complete(&outcome.messages);
}

#[tokio::test]
async fn soft_limit_triggers_compaction_and_hard_limit_returns_overflow() {
    let asm = assembler(config());

    // 软上限：触发压缩但仍可组装
    let soft = budget(12_000, 1_000, 3_000);
    let mut input = empty_input(soft);
    input.history = history_with_turns(4, 6_000);
    input.user_input = Some(Message::user("继续"));
    let out = asm.assemble(input, cancel()).await.expect("assemble");
    assert!(out.compacted);
    assert!(out.estimated_tokens <= soft.input_limit());

    // 硬上限：受保护内容本身就超限 → 前置拦截，禁止静默截断
    let hard = budget(10_000, 1_000, 3_000);
    let mut input = empty_input(hard);
    input.user_input = Some(Message::user(text(90_000)));
    let err = asm.assemble(input, cancel()).await.expect_err("必须报错");
    assert_eq!(err.code(), "context_overflow");
}

#[tokio::test]
async fn single_oversized_history_message_is_reclaimed_not_truncated() {
    let asm = assembler(config());
    let b = budget(20_000, 1_000, 2_000);
    let mut input = empty_input(b);
    input.history = vec![Message::user(text(60_000))];
    input.user_input = Some(Message::user("继续"));

    let out = asm.assemble(input, cancel()).await.expect("assemble");
    assert!(out.compacted);
    assert!(out.estimated_tokens <= b.input_limit());
    assert!(
        !out.messages
            .iter()
            .any(|m| m.text_content().contains("…[truncated]")),
        "非工具结果消息不得被静默截断"
    );
}

#[tokio::test]
async fn history_of_only_tool_calls_compacts_without_orphans() {
    let compactor = RuleCompactor::new(CompactionPolicy {
        protected_recent_tool_results: 1,
        max_tool_result_tokens: 0,
        protect_current_user_input: true,
        protect_current_turn_tail: true,
    });
    let mut messages = Vec::new();
    for i in 1..=6 {
        let id = format!("call_{i}");
        messages.push(Message::assistant_tool_calls(
            vec![ToolCall::new(id.clone(), "read_file", "{}")],
            Some(format!("推理 {i}")),
        ));
        messages.push(Message::tool_result(id, text(3_000)));
    }
    let b = budget(20_000, 1_000, 2_000);

    let outcome = compactor.outcome(&messages, b, None).expect("compact");
    assert!(outcome.units_dropped > 0);
    assert_pairs_complete(&outcome.messages);
    assert!(reasoning_intact(&messages, &outcome.messages));
    assert!(outcome.messages.len() < messages.len());
}

#[tokio::test]
async fn oversized_tool_result_is_truncated_with_trace() {
    let compactor = RuleCompactor::new(CompactionPolicy {
        protected_recent_tool_results: 0,
        max_tool_result_tokens: 200,
        protect_current_user_input: true,
        protect_current_turn_tail: false,
    });
    let mut messages = history_with_turns(2, 6_000);
    messages.push(Message::user("当前"));
    let b = budget(20_000, 1_000, 1_000);

    let outcome = compactor.outcome(&messages, b, None).expect("compact");
    assert!(
        outcome
            .dropped
            .iter()
            .any(|d| d.summary.as_deref().unwrap_or("").contains("truncated")),
        "工具结果截断必须留痕"
    );
    assert!(outcome.tokens_after < outcome.tokens_before);
    assert_pairs_complete(&outcome.messages);
    for m in &outcome.messages {
        if m.role == Role::Tool {
            assert!(m.tool_call_id.is_some(), "截断不得丢失 tool_call_id");
        }
    }
}

#[test]
fn units_group_assistant_calls_with_their_results() {
    let messages = history_with_turns(2, 10);
    let units = group_units(&messages, &[false; 6]);
    assert_eq!(units.len(), 4, "每轮 = 用户单元 + (助手+工具结果) 单元");
    let paired: Vec<&agent_context::MessageUnit> =
        units.iter().filter(|u| u.has_tool_calls).collect();
    assert_eq!(paired.len(), 2);
    for unit in paired {
        assert_eq!(unit.indices.len(), 2);
        assert_eq!(unit.tool_results, 1);
    }
}

#[tokio::test]
async fn compactor_trait_surface_works() {
    let compactor = RuleCompactor::new(policy());
    let messages = history_with_turns(3, 6_000);
    let b = budget(12_000, 1_000, 2_000);
    let (out, dropped) = compactor
        .compact(messages.clone(), b, cancel())
        .await
        .expect("compact");
    assert!(out.len() < messages.len());
    assert!(!dropped.is_empty());
    assert_pairs_complete(&out);
}

#[tokio::test]
async fn cancelled_token_stops_compaction() {
    let compactor = RuleCompactor::new(policy());
    let messages = history_with_turns(3, 6_000);
    let token = cancel();
    token.cancel();
    let err = compactor
        .compact(messages, budget(12_000, 1_000, 2_000), token)
        .await
        .expect_err("取消后必须返回错误");
    assert_eq!(err.code(), "cancelled");
}
