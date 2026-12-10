//! CTX-01 / CTX-03：前缀稳定性、组装顺序、指纹、构成报告。

mod common;

use agent_context::agent_core::message::{Message, Role};
use agent_context::agent_core::traits::context::{ContextAssembler, Snippet};
use agent_context::{
    AssemblerConfig, SegmentKind, Trust, composition_report, prefix_fingerprint, segments_of,
};
use common::*;

fn base(
    budget_cfg: agent_context::agent_core::traits::context::ContextBudget,
) -> agent_context::agent_core::traits::context::ContextInput {
    let mut input = empty_input(budget_cfg);
    input.tools = vec![tool_spec("read_file"), tool_spec("write_file")];
    input
}

#[tokio::test]
async fn prefix_fingerprint_is_stable_when_history_only_appends() {
    let asm = assembler(config());
    let b = budget(100_000, 1_000, 80_000);

    let mut input = base(b);
    input.history = vec![Message::user("第一轮"), Message::assistant("回答 1")];
    let first = asm
        .assemble(input.clone(), cancel())
        .await
        .expect("assemble");

    input.history.push(Message::user("第二轮"));
    input.history.push(Message::assistant("回答 2"));
    let second = asm
        .assemble(input.clone(), cancel())
        .await
        .expect("assemble");

    assert_eq!(
        first.prefix_fingerprint, second.prefix_fingerprint,
        "只追加历史不得改变稳定前缀指纹"
    );
    // 只追加：第二轮消息序列必须以第一轮为前缀
    assert!(
        second.messages.len() > first.messages.len(),
        "追加历史后消息数应增加"
    );
    assert_eq!(
        &second.messages[..first.messages.len()],
        &first.messages[..],
        "历史必须 append-only，不得回改或重排"
    );
}

#[tokio::test]
async fn prefix_fingerprint_changes_on_system_prompt_change() {
    let asm = assembler(config());
    let b = budget(100_000, 1_000, 80_000);
    let mut input = base(b);
    let before = asm
        .assemble(input.clone(), cancel())
        .await
        .expect("assemble");
    input.system_prompt = "你是另一个助手".to_owned();
    let after = asm.assemble(input, cancel()).await.expect("assemble");
    assert_ne!(before.prefix_fingerprint, after.prefix_fingerprint);
}

#[tokio::test]
async fn prefix_fingerprint_changes_on_tool_definition_change() {
    let asm = assembler(config());
    let b = budget(100_000, 1_000, 80_000);
    let mut input = base(b);
    let before = asm
        .assemble(input.clone(), cancel())
        .await
        .expect("assemble");

    input.tools.push(tool_spec("delete_file"));
    let after = asm
        .assemble(input.clone(), cancel())
        .await
        .expect("assemble");
    assert_ne!(before.prefix_fingerprint, after.prefix_fingerprint);

    // 工具定义顺序变化同样破坏前缀缓存
    input.tools.swap(0, 1);
    let reordered = asm.assemble(input, cancel()).await.expect("assemble");
    assert_ne!(after.prefix_fingerprint, reordered.prefix_fingerprint);
}

#[tokio::test]
async fn prefix_fingerprint_changes_on_skill_instruction_change() {
    let asm = assembler(config());
    let b = budget(100_000, 1_000, 80_000);
    let mut input = base(b);
    input.skill_instructions = vec!["技能 A".to_owned()];
    let before = asm
        .assemble(input.clone(), cancel())
        .await
        .expect("assemble");
    input.skill_instructions.push("技能 B".to_owned());
    let after = asm.assemble(input, cancel()).await.expect("assemble");
    assert_ne!(before.prefix_fingerprint, after.prefix_fingerprint);
}

#[test]
fn fingerprint_is_sha256_hex_and_field_separated() {
    let fp = prefix_fingerprint("ab", &["c".to_owned()], &[]);
    assert_eq!(fp.len(), 64);
    assert!(fp.chars().all(|c| c.is_ascii_hexdigit()));
    // 长度前缀避免拼接歧义
    let other = prefix_fingerprint("a", &["bc".to_owned()], &[]);
    assert_ne!(fp, other);
}

#[tokio::test]
async fn assembly_order_is_prefix_history_snippets_documents_user() {
    let asm = assembler(AssemblerConfig::default());
    let b = budget(100_000, 1_000, 80_000);
    let mut input = base(b);
    input.history = vec![Message::user("历史问题"), Message::assistant("历史回答")];
    input.memory_snippets = vec![Snippet {
        content: "记忆内容".to_owned(),
        source: "mem_1".to_owned(),
        score: 0.9,
        citation: None,
    }];
    input.knowledge_snippets = vec![Snippet {
        content: "知识内容".to_owned(),
        source: "know_1".to_owned(),
        score: 0.8,
        citation: Some("doc#1".to_owned()),
    }];
    input.documents = vec![agent_context::agent_core::traits::context::DocumentRef {
        file_id: "file_1".to_owned(),
        estimated_tokens: 100,
        purpose: Some("user_data".to_owned()),
    }];
    input.user_input = Some(Message::user("本轮输入"));

    let out = asm.assemble(input, cancel()).await.expect("assemble");
    let kinds: Vec<SegmentKind> = segments_of(&out.messages, 0)
        .into_iter()
        .map(|s| s.kind)
        .collect();
    assert_eq!(
        kinds,
        vec![
            SegmentKind::System,
            SegmentKind::History,
            SegmentKind::History,
            SegmentKind::Memory,
            SegmentKind::Knowledge,
            SegmentKind::Document,
            SegmentKind::User,
        ]
    );
    assert_eq!(out.messages[0].role, Role::System);
    assert_eq!(
        out.messages.last().expect("last").text_content(),
        "本轮输入",
        "本轮用户输入必须排在最后"
    );
}

#[tokio::test]
async fn composition_report_exposes_kind_ratios_and_trust() {
    let asm = assembler(AssemblerConfig::default());
    let b = budget(100_000, 1_000, 80_000);
    let mut input = base(b);
    input.memory_snippets = vec![Snippet {
        content: text(300),
        source: "mem_1".to_owned(),
        score: 0.9,
        citation: None,
    }];
    let out = asm.assemble(input, cancel()).await.expect("assemble");

    let report = composition_report(&out.messages, 1_700_000_000_000);
    assert!(report.total_tokens > 0);
    assert!(report.by_kind.contains_key(&SegmentKind::System));
    assert!(report.untrusted_tokens > 0, "检索片段必须标记为不可信");
    assert!(report.kind_ratio(SegmentKind::System) > 0.0);
    let memory = report
        .segments
        .iter()
        .find(|s| s.kind == SegmentKind::Memory)
        .expect("memory segment");
    assert_eq!(memory.trust, Trust::Untrusted);
    assert!(!memory.pinned, "检索片段是可回收的弹性内容");
    let system = report
        .segments
        .iter()
        .find(|s| s.kind == SegmentKind::System)
        .expect("system segment");
    assert!(system.pinned, "稳定前缀必须 pinned");
    assert_eq!(system.trust, Trust::Trusted);
}

#[tokio::test]
async fn empty_history_assembles_without_compaction() {
    let asm = assembler(config());
    let b = budget(10_000, 1_000, 8_000);
    let mut input = empty_input(b);
    input.user_input = Some(Message::user("你好"));
    let out = asm.assemble(input, cancel()).await.expect("assemble");
    assert_eq!(out.messages.len(), 2);
    assert!(!out.compacted);
    assert!(out.dropped.is_empty());
    assert!(out.estimated_tokens > 0);
    assert!(!out.prefix_fingerprint.is_empty());
}

#[tokio::test]
async fn identical_inputs_produce_identical_assemblies() {
    let asm = assembler(config());
    let b = budget(10_000, 1_000, 8_000);
    let mut input = empty_input(b);
    input.history = tool_turn(1, 300);
    input.user_input = Some(Message::user("继续"));
    let first = asm
        .assemble(input.clone(), cancel())
        .await
        .expect("assemble");
    let second = asm.assemble(input, cancel()).await.expect("assemble");
    assert_eq!(first, second, "组装必须是确定性的（否则缓存命中率不可控）");
}

#[tokio::test]
async fn assembler_does_not_write_back_into_caller_history() {
    let asm = assembler(config());
    let b = budget(10_000, 1_000, 1_000);
    let mut input = empty_input(b);
    input.history = tool_turn(1, 3_000);
    input.history.extend(tool_turn(2, 3_000));
    input.user_input = Some(Message::user("继续"));
    let snapshot = input.clone();

    let out = asm
        .assemble(input.clone(), cancel())
        .await
        .expect("assemble");
    assert!(out.compacted, "超软上限必须触发压缩");
    assert_eq!(input, snapshot, "压缩不得回写调用方历史");
}
