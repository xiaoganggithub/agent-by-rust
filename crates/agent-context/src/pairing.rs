//! 配对不变量（CTX-04 / LLM-04）。
//!
//! 三条硬约束中的两条落在这里：
//! - 带 `tool_calls` 的助手消息与其 `tool_result` 必须**成对**出现（否则 provider 报错）；
//! - 带 `tool_calls` 的助手消息必须完整保留 `reasoning_content`（否则 provider 400）。
//!
//! 压缩只能以「单元」为单位回收：一个助手消息 + 它名下的全部工具结果是一个原子单元。

use std::collections::{BTreeMap, BTreeSet};

use agent_core::error::{AgentError, Result};
use agent_core::message::{Message, Role};

use crate::budget::message_tokens;

/// 原子回收单元。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MessageUnit {
    /// 单元包含的消息下标（保持原始顺序）。
    pub indices: Vec<usize>,
    /// 单元 token 合计。
    pub tokens: usize,
    /// 单元内是否存在受保护消息（受保护则整单元不可回收）。
    pub pinned: bool,
    /// 是否含 `tool_calls`。
    pub has_tool_calls: bool,
    /// 单元内工具结果条数。
    pub tool_results: usize,
    /// 单元内角色序列（用于留痕描述）。
    pub roles: Vec<Role>,
}

impl MessageUnit {
    /// 可读描述（写入 `DroppedItem::summary`）。
    pub fn describe(&self) -> String {
        if self.has_tool_calls {
            format!(
                "dropped unit: assistant(tool_calls) + {} tool_result(s)",
                self.tool_results
            )
        } else {
            let roles = self
                .roles
                .iter()
                .map(|r| format!("{r:?}"))
                .collect::<Vec<_>>()
                .join("+");
            format!("dropped unit: {roles}")
        }
    }
}

/// 把消息序列切分为原子单元。
///
/// 规则：助手消息若带 `tool_calls`，则所有 `tool_call_id` 命中其调用 ID 的工具结果
/// 都归入同一单元（无论中间隔了多少消息）；其余消息各自成单元。
pub fn group_units(messages: &[Message], pinned: &[bool]) -> Vec<MessageUnit> {
    let mut units: Vec<MessageUnit> = Vec::new();
    let mut owner: BTreeMap<String, usize> = BTreeMap::new();

    for (index, message) in messages.iter().enumerate() {
        let is_pinned = pinned.get(index).copied().unwrap_or(false);
        let tokens = message_tokens(message);

        if message.role == Role::Tool {
            if let Some(id) = message.tool_call_id.as_ref() {
                if let Some(&unit_index) = owner.get(id) {
                    let unit = &mut units[unit_index];
                    unit.indices.push(index);
                    unit.tokens = unit.tokens.saturating_add(tokens);
                    unit.pinned |= is_pinned;
                    unit.tool_results += 1;
                    unit.roles.push(message.role);
                    continue;
                }
            }
        }

        let unit_index = units.len();
        let mut unit = MessageUnit {
            indices: vec![index],
            tokens,
            pinned: is_pinned,
            has_tool_calls: !message.tool_calls.is_empty(),
            tool_results: usize::from(message.role == Role::Tool),
            roles: vec![message.role],
        };
        if unit.has_tool_calls {
            for call in &message.tool_calls {
                owner.entry(call.id.clone()).or_insert(unit_index);
            }
        }
        unit.indices.sort_unstable();
        units.push(unit);
    }

    units
}

/// 校验配对完整性：不得存在孤立 `tool_result`（其 `tool_call_id` 没有更早的助手调用）。
#[allow(clippy::result_large_err)]
pub fn validate_pairing(messages: &[Message]) -> Result<()> {
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for (index, message) in messages.iter().enumerate() {
        match message.role {
            Role::Assistant => {
                for call in &message.tool_calls {
                    seen.insert(call.id.as_str());
                }
            }
            Role::Tool => {
                let id = message.tool_call_id.as_deref().ok_or_else(|| {
                    AgentError::internal(format!("消息 #{index} 是工具结果但缺少 tool_call_id"))
                })?;
                if !seen.contains(id) {
                    return Err(AgentError::internal(format!(
                        "孤立 tool_result：tool_call_id={id}（消息 #{index}），配对被破坏"
                    )));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// 校验 `reasoning_content` 未被裁剪：压缩后每条带 `tool_calls` 的助手消息，
/// 其 `reasoning_content` 必须与压缩前一致。
pub fn reasoning_intact(before: &[Message], after: &[Message]) -> bool {
    let mut expected: BTreeMap<&str, Option<&str>> = BTreeMap::new();
    for message in before {
        for call in &message.tool_calls {
            expected.insert(call.id.as_str(), message.reasoning_content.as_deref());
        }
    }
    for message in after {
        if message.tool_calls.is_empty() {
            continue;
        }
        for call in &message.tool_calls {
            if let Some(original) = expected.get(call.id.as_str()) {
                if *original != message.reasoning_content.as_deref() {
                    return false;
                }
            }
        }
    }
    true
}

/// 统计孤立工具结果数量（供测试与观测使用）。
pub fn count_orphan_tool_results(messages: &[Message]) -> usize {
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut orphans = 0usize;
    for message in messages {
        if message.role == Role::Assistant {
            for call in &message.tool_calls {
                seen.insert(call.id.as_str());
            }
        } else if message.role == Role::Tool {
            match message.tool_call_id.as_deref() {
                Some(id) if seen.contains(id) => {}
                _ => orphans += 1,
            }
        }
    }
    orphans
}
