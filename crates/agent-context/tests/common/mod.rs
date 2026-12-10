//! 测试公共工具。
#![allow(dead_code)]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use agent_context::agent_core::cancel::CancelToken;
use agent_context::agent_core::event::{AgentEvent, EventSink};
use agent_context::agent_core::message::{Message, Role, ToolCall};
use agent_context::agent_core::traits::context::{ContextBudget, ContextInput};
use agent_context::agent_core::traits::tool::{RiskLevel, SideEffect, ToolSource, ToolSpec};
use agent_context::{AssemblerConfig, CompactionPolicy, DefaultContextAssembler};

pub fn cancel() -> CancelToken {
    CancelToken::new()
}

pub fn budget(window: usize, reserved: usize, soft: usize) -> ContextBudget {
    ContextBudget {
        context_window: window,
        reserved_output_tokens: reserved,
        soft_limit_tokens: soft,
    }
}

/// 约 `chars` 个字符的文本（token ≈ chars/3）。
pub fn text(chars: usize) -> String {
    "x".repeat(chars)
}

pub fn tool_spec(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_owned(),
        description: format!("{name} 的描述"),
        parameters: serde_json::json!({"type": "object", "properties": {}}),
        side_effect: SideEffect::ReadLocal,
        risk: RiskLevel::Low,
        idempotent: true,
        default_timeout: Duration::from_secs(30),
        source: ToolSource::Builtin,
        version: "1.0.0".to_owned(),
    }
}

pub fn empty_input(budget: ContextBudget) -> ContextInput {
    ContextInput {
        system_prompt: "你是测试助手".to_owned(),
        skill_instructions: Vec::new(),
        history: Vec::new(),
        user_input: None,
        tools: Vec::new(),
        memory_snippets: Vec::new(),
        knowledge_snippets: Vec::new(),
        documents: Vec::new(),
        budget,
    }
}

/// 一轮「用户提问 → 助手工具调用 → 工具结果」。
pub fn tool_turn(index: usize, result_chars: usize) -> Vec<Message> {
    let call_id = format!("call_{index}");
    vec![
        Message::user(format!("问题 {index}")),
        Message::assistant_tool_calls(
            vec![ToolCall::new(
                call_id.clone(),
                "read_file",
                format!("{{\"path\":\"f{index}.txt\"}}"),
            )],
            Some(format!("推理 {index}：先读文件")),
        ),
        Message::tool_result(call_id, text(result_chars)),
    ]
}

pub fn policy() -> CompactionPolicy {
    CompactionPolicy {
        protected_recent_tool_results: 1,
        max_tool_result_tokens: 0,
        protect_current_user_input: true,
        protect_current_turn_tail: true,
    }
}

pub fn config() -> AssemblerConfig {
    AssemblerConfig {
        policy: policy(),
        ..AssemblerConfig::default()
    }
}

pub fn assembler(config: AssemblerConfig) -> DefaultContextAssembler {
    DefaultContextAssembler::with_rule_compactor(config)
}

/// 断言配对完整：无孤立 tool_result、无孤立 tool_calls、带 tool_calls 的助手消息保留 reasoning。
pub fn assert_pairs_complete(messages: &[Message]) {
    let mut calls: Vec<&str> = Vec::new();
    let mut results: Vec<&str> = Vec::new();
    for m in messages {
        if m.role == Role::Assistant {
            for c in &m.tool_calls {
                calls.push(c.id.as_str());
                assert!(
                    m.reasoning_content.is_some(),
                    "带 tool_calls 的助手消息丢失了 reasoning_content（provider 会 400）"
                );
            }
        }
        if m.role == Role::Tool {
            if let Some(id) = m.tool_call_id.as_deref() {
                results.push(id);
            }
        }
    }
    for id in &results {
        assert!(calls.contains(id), "孤立 tool_result：{id}");
    }
    for id in &calls {
        assert!(results.contains(id), "孤立 tool_calls：{id}");
    }
}

/// 记录事件的 sink。
#[derive(Debug, Default)]
pub struct RecordingSink {
    pub events: Mutex<Vec<AgentEvent>>,
}

impl RecordingSink {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn snapshot(&self) -> Vec<AgentEvent> {
        self.events.lock().expect("lock").clone()
    }
}

impl EventSink for RecordingSink {
    fn emit(&self, event: AgentEvent) {
        self.events.lock().expect("lock").push(event);
    }
}
