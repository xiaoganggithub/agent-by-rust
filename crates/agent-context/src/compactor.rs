//! CTX-04 / CTX-06：规则压缩（不调用 LLM）与关键信息保护。
//!
//! 策略顺序（从便宜到昂贵）：
//! 1. 截断超长工具结果（未受保护，最老优先）——CTX-04(a)，**留痕不静默**；
//! 2. 按原子单元从最老开始回收（历史滑窗）——CTX-04(b)；
//! 3. 仍超预算时，截断受保护的超长工具结果（最后手段）。
//!
//! 硬约束：
//! - 只返回新序列，**不回写历史**（否则前缀缓存全失效）。
//! - 单元原子性保证 `tool_calls ↔ tool_result` 配对不被破坏。
//! - 永不裁剪 `reasoning_content`（否则 provider 400）。
//! - 受保护内容（system / skill / pinned / 本轮用户输入 / 最近 N 条工具结果）永不回收。
//! - 压缩后校验不变量，违反则**回滚**（CTX-07：丢失即回滚）。

use agent_core::cancel::CancelToken;
use agent_core::error::{AgentError, Result};
use agent_core::message::{ContentPart, Message, Role};
use agent_core::traits::context::{ContextBudget, ContextCompactor, DroppedItem};
use serde::{Deserialize, Serialize};

use crate::budget::{ESTIMATED_TOKENS_KEY, message_tokens, messages_tokens};
use crate::pairing::{group_units, reasoning_intact, validate_pairing};
use crate::segment::PINNED_KEY;

/// 压缩策略配置。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionPolicy {
    /// 最近 N 条工具结果受保护（不可回收）。
    pub protected_recent_tool_results: usize,
    /// 单条工具结果 token 上限；超出则截断并留痕。`0` 表示不截断。
    pub max_tool_result_tokens: usize,
    /// 本轮用户输入（最后一条用户消息）永不回收。
    pub protect_current_user_input: bool,
    /// 本轮尾部（最后一条用户消息之后的所有消息）受保护。
    ///
    /// 默认开启：工具循环进行中时，在飞工具结果不可回收，否则 agent 会丢失刚拿到的观测。
    pub protect_current_turn_tail: bool,
}

impl Default for CompactionPolicy {
    fn default() -> Self {
        Self {
            protected_recent_tool_results: 4,
            max_tool_result_tokens: 8_000,
            protect_current_user_input: true,
            protect_current_turn_tail: true,
        }
    }
}

/// 压缩结果明细（比 trait 返回值更丰富，供事件与测试使用）。
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionOutcome {
    pub messages: Vec<Message>,
    pub dropped: Vec<DroppedItem>,
    pub tokens_before: usize,
    pub tokens_after: usize,
    pub units_dropped: usize,
    /// 不变量校验失败而回滚（此时 `messages` 为原序列）。
    pub rolled_back: bool,
}

impl CompactionOutcome {
    /// 回收的 token 数。
    pub fn tokens_saved(&self) -> usize {
        self.tokens_before.saturating_sub(self.tokens_after)
    }
}

/// 规则压缩器。
#[derive(Debug, Clone, Default)]
pub struct RuleCompactor {
    policy: CompactionPolicy,
}

impl RuleCompactor {
    pub fn new(policy: CompactionPolicy) -> Self {
        Self { policy }
    }

    pub fn policy(&self) -> &CompactionPolicy {
        &self.policy
    }

    /// 计算受保护掩码（CTX-06/07 关键信息保护）。
    pub fn protected_mask(&self, messages: &[Message]) -> Vec<bool> {
        let len = messages.len();
        let mut mask = vec![false; len];

        // 1. system 消息与显式 pinned
        for (i, m) in messages.iter().enumerate() {
            if m.role == Role::System {
                mask[i] = true;
            }
            if m.metadata
                .get(PINNED_KEY)
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
            {
                mask[i] = true;
            }
        }

        // 2. 本轮用户输入 / 本轮尾部
        let last_user = messages.iter().rposition(|m| m.role == Role::User);
        if let Some(idx) = last_user {
            if self.policy.protect_current_turn_tail {
                for flag in mask.iter_mut().take(len).skip(idx) {
                    *flag = true;
                }
            } else if self.policy.protect_current_user_input {
                mask[idx] = true;
            }
        }

        // 3. 最近 N 条工具结果
        let mut remaining = self.policy.protected_recent_tool_results;
        for i in (0..len).rev() {
            if remaining == 0 {
                break;
            }
            if messages[i].role == Role::Tool {
                mask[i] = true;
                remaining -= 1;
            }
        }

        mask
    }

    /// 执行压缩并返回明细。
    #[allow(clippy::result_large_err)]
    pub fn outcome(
        &self,
        messages: &[Message],
        budget: ContextBudget,
        cancel: Option<&CancelToken>,
    ) -> Result<CompactionOutcome> {
        if let Some(token) = cancel {
            if token.is_cancelled() {
                return Err(AgentError::cancelled("上下文压缩被取消"));
            }
        }

        let tokens_before = messages_tokens(messages);
        if !budget.over_soft_limit(tokens_before) {
            return Ok(CompactionOutcome {
                messages: messages.to_vec(),
                dropped: Vec::new(),
                tokens_before,
                tokens_after: tokens_before,
                units_dropped: 0,
                rolled_back: false,
            });
        }

        let target = budget.soft_limit_tokens;
        let pinned = self.protected_mask(messages);
        let mut work: Vec<Message> = messages.to_vec();
        let mut keep = vec![true; work.len()];
        let mut truncated = vec![false; work.len()];
        let mut dropped: Vec<DroppedItem> = Vec::new();
        let mut current = tokens_before;

        // 阶段 1：截断未受保护的超长工具结果（最老优先）
        if self.policy.max_tool_result_tokens > 0 {
            for i in 0..work.len() {
                if current <= target {
                    break;
                }
                if pinned[i] || truncated[i] || work[i].role != Role::Tool {
                    continue;
                }
                if let Some(freed) =
                    truncate_tool_result(&mut work[i], self.policy.max_tool_result_tokens)
                {
                    truncated[i] = true;
                    current = current.saturating_sub(freed);
                    dropped.push(DroppedItem {
                        reason: "budget".into(),
                        tokens: freed,
                        summary: Some(format!(
                            "tool_result truncated to {} tokens",
                            self.policy.max_tool_result_tokens
                        )),
                    });
                }
            }
        }

        // 阶段 2：按原子单元从最老开始回收
        let units = group_units(&work, &pinned);
        let mut units_dropped = 0usize;
        for unit in &units {
            if current <= target {
                break;
            }
            if unit.pinned {
                continue;
            }
            for index in &unit.indices {
                keep[*index] = false;
            }
            current = current.saturating_sub(unit.tokens);
            units_dropped += 1;
            dropped.push(DroppedItem {
                reason: "budget".into(),
                tokens: unit.tokens,
                summary: Some(unit.describe()),
            });
        }

        // 阶段 3：仍超预算时截断受保护的超长工具结果（最后手段，仍留痕）
        if self.policy.max_tool_result_tokens > 0 && current > target {
            for i in 0..work.len() {
                if current <= target {
                    break;
                }
                if !keep[i] || truncated[i] || work[i].role != Role::Tool {
                    continue;
                }
                if let Some(freed) =
                    truncate_tool_result(&mut work[i], self.policy.max_tool_result_tokens)
                {
                    truncated[i] = true;
                    current = current.saturating_sub(freed);
                    dropped.push(DroppedItem {
                        reason: "budget".into(),
                        tokens: freed,
                        summary: Some(format!(
                            "protected tool_result truncated to {} tokens",
                            self.policy.max_tool_result_tokens
                        )),
                    });
                }
            }
        }

        let result: Vec<Message> = work
            .iter()
            .enumerate()
            .filter(|(i, _)| keep[*i])
            .map(|(_, m)| m.clone())
            .collect();
        let tokens_after = messages_tokens(&result);

        // 不变量校验：违反则回滚（CTX-07）
        let invariant_ok = validate_pairing(&result).is_ok()
            && reasoning_intact(messages, &result)
            && pinned.iter().zip(keep.iter()).all(|(p, k)| !*p || *k);
        if !invariant_ok {
            tracing::error!(
                tokens_before,
                "上下文压缩破坏了配对/reasoning/pinned 不变量，已回滚"
            );
            return Ok(CompactionOutcome {
                messages: messages.to_vec(),
                dropped: Vec::new(),
                tokens_before,
                tokens_after: tokens_before,
                units_dropped: 0,
                rolled_back: true,
            });
        }

        tracing::debug!(tokens_before, tokens_after, units_dropped, "上下文压缩完成");

        Ok(CompactionOutcome {
            messages: result,
            dropped,
            tokens_before,
            tokens_after,
            units_dropped,
            rolled_back: false,
        })
    }
}

#[async_trait::async_trait]
#[allow(clippy::result_large_err)]
impl ContextCompactor for RuleCompactor {
    async fn compact(
        &self,
        messages: Vec<Message>,
        budget: ContextBudget,
        cancel: CancelToken,
    ) -> Result<(Vec<Message>, Vec<DroppedItem>)> {
        let outcome = self.outcome(&messages, budget, Some(&cancel))?;
        Ok((outcome.messages, outcome.dropped))
    }
}

/// 截断工具结果文本，返回释放的 token 数。仅作用于 `Role::Tool` 的文本分片，
/// 不触碰 `tool_call_id` / `reasoning_content` / `tool_calls`。
pub fn truncate_tool_result(message: &mut Message, max_tokens: usize) -> Option<usize> {
    if message.role != Role::Tool || max_tokens == 0 {
        return None;
    }
    let before = message_tokens(message);
    if before <= max_tokens {
        return None;
    }
    let mut budget_chars = max_tokens.saturating_mul(3);
    for part in message.content.iter_mut() {
        if let ContentPart::Text { text } = part {
            let char_count = text.chars().count();
            if char_count <= budget_chars {
                budget_chars -= char_count;
                continue;
            }
            let kept: String = text.chars().take(budget_chars).collect();
            *text = format!("{kept}\n…[truncated]");
            budget_chars = 0;
        }
    }
    // 截断后 MM 回填的精确值失效
    message.metadata.remove(ESTIMATED_TOKENS_KEY);
    let after = message_tokens(message);
    Some(before.saturating_sub(after))
}
