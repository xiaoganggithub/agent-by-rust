//! CTX-05：LLM 摘要压缩的**接口与 trait 边界**。
//!
//! 本 crate **不依赖** `agent-llm`：摘要能力通过 [`ContextSummarizer`] 注入，
//! 由上层（runtime）用 LLM 适配器实现。失败必须降级为规则压缩（CTX-05：摘要失败降级为截断）。
//!
//! 硬约束：
//! - 摘要产物以「追加摘要 + 停止引用旧段」实现，且**不回写历史**；
//! - 只对完整原子单元做摘要，不破坏 `tool_calls ↔ tool_result` 配对；
//! - 摘要必须原样保留标识符（路径、ID、命令、file_id）——由实现方保证。

use std::sync::Arc;

use agent_core::cancel::CancelToken;
use agent_core::error::Result;
use agent_core::message::Message;
use agent_core::traits::context::{ContextBudget, ContextCompactor, DroppedItem};
use async_trait::async_trait;

use crate::budget::messages_tokens;
use crate::compactor::{CompactionPolicy, RuleCompactor};
use crate::pairing::{group_units, reasoning_intact, validate_pairing};
use crate::segment::{SEGMENT_KIND_KEY, SOURCE_REF_KEY, TRUST_KEY};

/// 摘要器契约（由 agent-llm / runtime 实现，本 crate 只定义边界）。
#[async_trait]
pub trait ContextSummarizer: Send + Sync {
    /// 把一段旧历史压成结构化摘要（要点 / 决策 / 未决问题 / 引用 / 标识符）。
    async fn summarize(&self, messages: Vec<Message>, cancel: CancelToken) -> Result<String>;
}

/// 摘要压缩器：先摘要最旧的未受保护单元，不足时回落到规则压缩。
pub struct SummaryCompactor {
    summarizer: Arc<dyn ContextSummarizer>,
    fallback: RuleCompactor,
    /// 单次摘要最多覆盖的单元数（避免一次摘要过大）。
    max_units_per_summary: usize,
}

impl std::fmt::Debug for SummaryCompactor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SummaryCompactor")
            .field("fallback", &self.fallback)
            .field("max_units_per_summary", &self.max_units_per_summary)
            .finish()
    }
}

impl SummaryCompactor {
    pub fn new(summarizer: Arc<dyn ContextSummarizer>, policy: CompactionPolicy) -> Self {
        Self {
            summarizer,
            fallback: RuleCompactor::new(policy),
            max_units_per_summary: 32,
        }
    }

    pub fn with_max_units_per_summary(mut self, units: usize) -> Self {
        self.max_units_per_summary = units.max(1);
        self
    }
}

#[async_trait]
#[allow(clippy::result_large_err)]
impl ContextCompactor for SummaryCompactor {
    async fn compact(
        &self,
        messages: Vec<Message>,
        budget: ContextBudget,
        cancel: CancelToken,
    ) -> Result<(Vec<Message>, Vec<DroppedItem>)> {
        let tokens_before = messages_tokens(&messages);
        if !budget.over_soft_limit(tokens_before) {
            return Ok((messages, Vec::new()));
        }

        let pinned = self.fallback.protected_mask(&messages);
        let units = group_units(&messages, &pinned);
        let target = budget.soft_limit_tokens;

        // 选出最旧的、未受保护的单元，直到覆盖的 token 足以回到软上限以内
        let mut selected: Vec<usize> = Vec::new();
        let mut covered = 0usize;
        for unit in units.iter() {
            if covered >= tokens_before.saturating_sub(target) {
                break;
            }
            if unit.pinned {
                continue;
            }
            if selected.len() >= self.max_units_per_summary {
                break;
            }
            selected.extend(unit.indices.iter().copied());
            covered = covered.saturating_add(unit.tokens);
        }

        if selected.is_empty() {
            return self.fallback.compact(messages, budget, cancel).await;
        }

        let to_summarize: Vec<Message> = selected.iter().map(|i| messages[*i].clone()).collect();
        let summary = match self
            .summarizer
            .summarize(to_summarize, cancel.clone())
            .await
        {
            Ok(summary) if !summary.trim().is_empty() => summary,
            Ok(_) => {
                tracing::warn!("摘要为空，降级为规则压缩");
                return self.fallback.compact(messages, budget, cancel).await;
            }
            Err(err) => {
                tracing::warn!(error = %err, "摘要失败，降级为规则压缩");
                return self.fallback.compact(messages, budget, cancel).await;
            }
        };

        let insert_at = selected.iter().copied().min().unwrap_or(0);
        let mut summary_message = Message::system(format!("[历史摘要]\n{summary}"));
        summary_message
            .metadata
            .insert(SEGMENT_KIND_KEY.into(), "history".into());
        summary_message
            .metadata
            .insert(TRUST_KEY.into(), "untrusted".into());
        summary_message
            .metadata
            .insert(SOURCE_REF_KEY.into(), "context_summary".into());

        let mut result: Vec<Message> = Vec::with_capacity(messages.len());
        let mut dropped: Vec<DroppedItem> = Vec::new();
        let mut summary_inserted = false;
        for (index, message) in messages.iter().enumerate() {
            if selected.contains(&index) {
                if !summary_inserted && index >= insert_at {
                    result.push(summary_message.clone());
                    summary_inserted = true;
                }
                dropped.push(DroppedItem {
                    reason: "budget".into(),
                    tokens: crate::budget::message_tokens(message),
                    summary: Some("summarized".into()),
                });
                continue;
            }
            result.push(message.clone());
        }
        if !summary_inserted {
            result.insert(insert_at.min(result.len()), summary_message);
        }

        // 不变量校验：破坏则回落到规则压缩（不回滚到「摘要 + 破坏配对」的状态）
        if validate_pairing(&result).is_err() || !reasoning_intact(&messages, &result) {
            tracing::error!("摘要压缩破坏不变量，降级为规则压缩");
            return self.fallback.compact(messages, budget, cancel).await;
        }
        Ok((result, dropped))
    }
}
