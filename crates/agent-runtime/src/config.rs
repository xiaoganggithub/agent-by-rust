//! 运行时配置：循环收敛参数、重试策略、工具与审批策略。
//!
//! 所有阈值都可注入，保证测试可确定复现（禁止在库内硬编码业务常量）。

use std::time::Duration;

use agent_core::ids::RandomSource;
use agent_core::traits::context::ContextBudget;
use serde::{Deserialize, Serialize};

/// 重试策略（REQ-03）。只重试 `AgentError::retryable()` 为真的错误。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetryPolicy {
    /// 最大尝试次数（含首次）。1 表示不重试。
    pub max_attempts: u32,
    /// 退避基数（毫秒）。
    pub base_delay_ms: u64,
    /// 退避上限（毫秒）。
    pub max_delay_ms: u64,
    /// 是否加抖动（由注入的 `RandomSource` 提供，保证可复现）。
    pub jitter: bool,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            base_delay_ms: 100,
            max_delay_ms: 5_000,
            jitter: true,
        }
    }
}

impl RetryPolicy {
    /// 不重试。
    pub fn none() -> Self {
        Self {
            max_attempts: 1,
            ..Self::default()
        }
    }

    /// 第 `attempt` 次失败后的等待时长（`attempt` 从 1 起）。
    pub fn delay_for(&self, attempt: u32, random: &dyn RandomSource) -> Duration {
        if self.base_delay_ms == 0 {
            return Duration::ZERO;
        }
        let shift = attempt.saturating_sub(1).min(20);
        let exp = self
            .base_delay_ms
            .saturating_mul(1u64 << shift)
            .min(self.max_delay_ms);
        let ms = if self.jitter {
            // equal jitter：保留一半确定性退避，另一半随机，避免惊群。
            let half = exp / 2;
            half + (random.next_f64() * half as f64) as u64
        } else {
            exp
        };
        Duration::from_millis(ms)
    }
}

/// 循环与收敛配置（LOOP-03 / LOOP-05）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopConfig {
    /// 最大 ReAct 步数（一次 LLM 调用 = 一步）。超限以 `StopReason::MaxSteps` 收敛。
    pub max_steps: u32,
    /// 同名同参工具调用连续次数上限。超限以 `StopReason::ToolLoopDetected` 收敛。
    pub max_identical_tool_calls: u32,
    /// 工具连续失败上限。超限以 `StopReason::UnrecoverableError` 收敛。
    pub max_consecutive_tool_failures: u32,
    /// 空响应（无文本且无 tool_calls）连续次数上限。
    pub max_empty_responses: u32,
    /// 审批超时连续次数上限。超限以 `StopReason::NeedsHuman` 收敛。
    pub max_approval_timeouts: u32,
    /// 同一响应内多个 tool_calls 是否并行执行（LOOP-04）。结果仍按原序回灌。
    pub parallel_tool_calls: bool,
    /// 上下文预算（由 CTX 使用；这里只是把预算传下去）。
    pub context_budget: ContextBudget,
    /// 工具超时覆盖（`None` 表示用 `ToolSpec::default_timeout`）。
    pub tool_timeout: Option<Duration>,
    /// 工具结果回灌前的字符硬上限（防御性截断，工具自身应先做引用化）。
    pub max_tool_result_chars: usize,
    /// 审批/事件里展示的参数摘要字符上限。
    pub approval_preview_max_chars: usize,
    /// 空响应时是否追加一条追问（只追加，不回改历史）。
    pub empty_response_nudge: bool,
    /// 是否使用流式请求（LOOP-05）。
    pub stream: bool,
    /// 流式时是否转发 `LlmDelta` 事件（默认不落盘，仅供实时 UI）。
    pub emit_deltas: bool,
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self {
            max_steps: 12,
            max_identical_tool_calls: 3,
            max_consecutive_tool_failures: 3,
            max_empty_responses: 2,
            max_approval_timeouts: 2,
            parallel_tool_calls: false,
            context_budget: ContextBudget {
                context_window: 1_000_000,
                reserved_output_tokens: 8_000,
                soft_limit_tokens: 200_000,
            },
            tool_timeout: None,
            max_tool_result_chars: 20_000,
            approval_preview_max_chars: 2_000,
            empty_response_nudge: true,
            stream: false,
            emit_deltas: true,
        }
    }
}

/// 请求管线配置（REQ-01 / REQ-04）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestConfig {
    /// 单次请求整体超时（连接/首字节超时由适配器负责）。
    pub overall_timeout: Duration,
    /// 重试策略。
    pub retry: RetryPolicy,
    /// 携带 tools 且模型要求回传 `reasoning_content` 时，是否强制校验历史完整性。
    pub enforce_reasoning_roundtrip: bool,
    /// 价目表缺失时是否直接失败（`false` 时记 0 成本并发出告警事件）。
    pub require_pricing: bool,
}

impl Default for RequestConfig {
    fn default() -> Self {
        Self {
            overall_timeout: Duration::from_secs(600),
            retry: RetryPolicy::default(),
            enforce_reasoning_roundtrip: true,
            require_pricing: false,
        }
    }
}

/// 工具执行与审批策略。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolPolicy {
    /// 工作区根目录（路径边界，D5）。
    pub workspace_root: std::path::PathBuf,
    /// 额外允许路径。
    pub allowed_paths: Vec<std::path::PathBuf>,
    /// 是否允许工具访问网络。
    pub allow_network: bool,
    /// 审批时是否向用户提供「本会话始终允许」选项（PERM-04）。
    ///
    /// 即使为 `true`，**不可逆操作永不提供该选项**（D9 / PERM-14 红线）。
    /// 由配置的 `permissions.allow_session_grant` 驱动，禁止运行时硬编码。
    pub allow_session_grant: bool,
}

impl Default for ToolPolicy {
    fn default() -> Self {
        Self {
            workspace_root: std::path::PathBuf::from("."),
            allowed_paths: Vec::new(),
            allow_network: false,
            allow_session_grant: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::ids::SeededRandom;

    #[test]
    fn retry_delay_is_exponential_and_capped() {
        let p = RetryPolicy {
            jitter: false,
            ..RetryPolicy::default()
        };
        let r = SeededRandom::new(1);
        assert_eq!(p.delay_for(1, &r), Duration::from_millis(100));
        assert_eq!(p.delay_for(2, &r), Duration::from_millis(200));
        assert_eq!(p.delay_for(3, &r), Duration::from_millis(400));
        assert_eq!(p.delay_for(30, &r), Duration::from_millis(5_000));
    }

    #[test]
    fn jitter_is_deterministic_for_same_seed_and_bounded() {
        let p = RetryPolicy::default();
        let a = p.delay_for(3, &SeededRandom::new(42));
        let b = p.delay_for(3, &SeededRandom::new(42));
        assert_eq!(a, b);
        assert!(a <= Duration::from_millis(400));
    }

    #[test]
    fn zero_base_delay_means_no_wait() {
        let p = RetryPolicy {
            base_delay_ms: 0,
            ..RetryPolicy::default()
        };
        assert_eq!(p.delay_for(1, &SeededRandom::new(1)), Duration::ZERO);
    }

    #[test]
    fn no_retry_policy_has_single_attempt() {
        assert_eq!(RetryPolicy::none().max_attempts, 1);
    }

    #[test]
    fn config_roundtrips_through_json() {
        let c = LoopConfig::default();
        let v = serde_json::to_value(&c).expect("ser");
        let back: LoopConfig = serde_json::from_value(v).expect("de");
        assert_eq!(back, c);
    }
}
