//! 配置校验与 fail-fast（CFG-02）。
//!
//! 规则分三类：**区间**、**互斥**、**跨字段一致性**。每条错误都带
//! 字段路径 + 实际值 + 期望（[`ConfigIssue`]），并在加载期由 [`crate::layer::SourceInfo`]
//! 附加配置文件行号。
//!
//! 校验器可**单独调用**（[`collect_issues`] / [`validate`]），供热更新（CFG-04）复用：
//! 热更新 patch 先合并成候选配置，再走同一套校验，非法即拒绝并保留旧值。

use agent_core::error::Result;

use crate::error::{ConfigIssue, codes, issues_to_error};
use crate::pricing::validate_pricing;
use crate::providers::{self, ModelFacts};
use crate::schema::{
    CONFIG_SCHEMA_VERSION, Config, PermissionMode, RedactionMode, SecretRef, ThinkingSettings,
};

/// 允许的日志级别。
const LOG_LEVELS: &[&str] = &["error", "warn", "info", "debug", "trace"];

/// 工具结果字节上限（8 MiB，与文档文字合计上限同量级）。
const MAX_TOOL_RESULT_BYTES: u64 = 8 * 1024 * 1024;

/// 单次超时上限（10 分钟，与 provider 断连阈值对齐）。
const MAX_TIMEOUT_MS: u64 = 600_000;

/// provider 侧「10 分钟未开始推理则断连」。
const SERVER_IDLE_DISCONNECT_MS: u64 = 600_000;

/// 单 turn 最大工具循环步数上限。
const MAX_ITERATIONS_LIMIT: u32 = 200;

/// `user_id` 最大长度。
const MAX_USER_ID_LEN: usize = 64;

/// 收集全部问题（含 warning）。**不抛错**，供热更新与诊断复用。
pub fn collect_issues(cfg: &Config) -> Vec<ConfigIssue> {
    let mut issues = Vec::new();

    if cfg.schema_version != CONFIG_SCHEMA_VERSION {
        issues.push(ConfigIssue::error(
            codes::OUT_OF_RANGE,
            "schema_version",
            cfg.schema_version.to_string(),
            CONFIG_SCHEMA_VERSION.to_string(),
            "配置 schema 版本不匹配（需要迁移，见 XC-05）",
        ));
    }

    let facts = providers::resolve_model(&cfg.llm.provider, &cfg.llm.model);
    match providers::provider(&cfg.llm.provider) {
        None => issues.push(ConfigIssue::error(
            codes::UNKNOWN_PROVIDER,
            "llm.provider",
            cfg.llm.provider.clone(),
            format!("合法 provider：{}", providers::provider_names().join(", ")),
            "未知 provider",
        )),
        Some(p) => {
            if facts.is_none() {
                issues.push(ConfigIssue::error(
                    codes::UNKNOWN_MODEL,
                    "llm.model",
                    cfg.llm.model.clone(),
                    format!("合法模型名/别名：{}", p.known_names().join(", ")),
                    "未知模型或别名",
                ));
            }
        }
    }

    // Option<&ModelFacts> 是 Copy：只做一次映射，避免重复消费 `facts`。
    let model_facts = facts.map(|r| r.facts);
    check_llm(cfg, model_facts, &mut issues);
    check_request(cfg, &mut issues);
    check_limits(cfg, model_facts, &mut issues);
    check_context(cfg, model_facts, &mut issues);
    check_tools(cfg, model_facts, &mut issues);
    check_permissions(cfg, &mut issues);
    check_telemetry(cfg, &mut issues);
    check_secrets(cfg, &mut issues);
    issues.extend(validate_pricing(&cfg.pricing, Some(&cfg.llm.provider)));

    issues
}

/// 校验并在有 error 时返回 [`agent_core::AgentError::Config`]。
pub fn validate(cfg: &Config) -> Result<()> {
    match issues_to_error(&collect_issues(cfg)) {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

// ── helpers ───────────────────────────────────────────────────────────────

fn range_f64(issues: &mut Vec<ConfigIssue>, path: &str, value: f64, min: f64, max: f64) -> bool {
    if value.is_nan() || value < min || value > max {
        issues.push(ConfigIssue::error(
            codes::OUT_OF_RANGE,
            path,
            format!("{value}"),
            format!("[{min}, {max}]"),
            "取值超出允许范围",
        ));
        return false;
    }
    true
}

fn range_u64(issues: &mut Vec<ConfigIssue>, path: &str, value: u64, min: u64, max: u64) -> bool {
    if value < min || value > max {
        issues.push(ConfigIssue::error(
            codes::OUT_OF_RANGE,
            path,
            value.to_string(),
            format!("[{min}, {max}]"),
            "取值超出允许范围",
        ));
        return false;
    }
    true
}

fn is_http_url(s: &str) -> bool {
    s.starts_with("https://") || s.starts_with("http://")
}

fn valid_identifier(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

// ── LLM ───────────────────────────────────────────────────────────────────

fn check_llm(cfg: &Config, facts: Option<&ModelFacts>, issues: &mut Vec<ConfigIssue>) {
    let llm = &cfg.llm;

    // base_url
    if let Some(url) = &llm.base_url {
        if !is_http_url(url) {
            issues.push(ConfigIssue::error(
                codes::OUT_OF_RANGE,
                "llm.base_url",
                url.clone(),
                "http(s):// 开头的绝对 URL",
                "base_url 必须是绝对 http(s) URL",
            ));
        } else if url.contains('@') {
            issues.push(ConfigIssue::error(
                codes::SECURITY_VIOLATION,
                "llm.base_url",
                crate::error::short(url.clone()),
                "URL 中不得包含 userinfo（user:pass@）",
                "base_url 内联凭据会被写入日志与事件",
            ));
        }
    }

    let Some(facts) = facts else { return };
    let caps = &facts.capabilities;

    // strict 模式
    if llm.strict_tools {
        if !caps.supports_strict_tools {
            issues.push(ConfigIssue::error(
                codes::UNSUPPORTED_CAPABILITY,
                "llm.strict_tools",
                "true",
                "false（该模型不支持 strict 工具 schema）",
                "模型不支持 strict 工具模式",
            ));
        }
        let effective = llm.base_url.clone().unwrap_or_else(|| {
            providers::provider(&llm.provider)
                .map(|p| p.base_url.clone())
                .unwrap_or_default()
        });
        if !effective.trim_end_matches('/').ends_with("/beta") {
            let expected = providers::provider(&llm.provider)
                .map(|p| p.beta_base_url.clone())
                .unwrap_or_else(|| "<provider>/beta".to_string());
            issues.push(ConfigIssue::error(
                codes::CROSS_FIELD,
                "llm.base_url",
                effective,
                format!("{expected}（strict 为 Beta 接口）"),
                "strict_tools = true 时 base_url 必须指向 /beta",
            ));
        }
        if !cfg.tools.enabled {
            issues.push(ConfigIssue::error(
                codes::MUTUALLY_EXCLUSIVE,
                "llm.strict_tools",
                "true",
                "tools.enabled = true",
                "strict 工具模式与 tools.enabled = false 互斥",
            ));
        }
    }

    check_thinking(&llm.thinking, caps, issues);

    // 采样参数区间
    if let Some(t) = llm.temperature {
        let range = caps
            .temperature_range
            .unwrap_or(agent_core::capabilities::Range { min: 0.0, max: 2.0 });
        range_f64(issues, "llm.temperature", t, range.min, range.max);
    }
    if let Some(p) = llm.top_p {
        range_f64(issues, "llm.top_p", p, 0.0, 1.0);
    }
    if let Some(p) = llm.presence_penalty {
        range_f64(issues, "llm.presence_penalty", p, -2.0, 2.0);
    }
    if let Some(p) = llm.frequency_penalty {
        range_f64(issues, "llm.frequency_penalty", p, -2.0, 2.0);
    }

    // 思考开启时的静默失效 / 范围收窄
    if llm.thinking.enabled {
        for (path, name, value) in [
            ("llm.temperature", "temperature", llm.temperature),
            (
                "llm.presence_penalty",
                "presence_penalty",
                llm.presence_penalty,
            ),
            (
                "llm.frequency_penalty",
                "frequency_penalty",
                llm.frequency_penalty,
            ),
        ] {
            if value.is_some() && caps.params_ignored_when_thinking.iter().any(|p| p == name) {
                issues.push(ConfigIssue::warning(
                    codes::IGNORED_PARAM,
                    path,
                    format!("{value:?}"),
                    "思考关闭时才生效，或删除该参数",
                    format!("思考模式下 `{name}` 传了不报错但不生效，将被能力矩阵剔除并留痕"),
                ));
            }
        }
        if let Some(top_p) = llm.top_p {
            match caps.top_p_range_when_thinking {
                Some(r) => {
                    if !r.contains(top_p) {
                        issues.push(ConfigIssue::error(
                            codes::OUT_OF_RANGE,
                            "llm.top_p",
                            format!("{top_p}"),
                            format!("[{}, {}]（思考模式）", r.min, r.max),
                            "思考模式下 top_p 超出该模型允许范围",
                        ));
                    }
                }
                None => issues.push(ConfigIssue::warning(
                    codes::IGNORED_PARAM,
                    "llm.top_p",
                    format!("{top_p}"),
                    "思考关闭时才生效，或删除该参数",
                    "该模型思考模式忽略 top_p（启用工具时固定 0.95）",
                )),
            }
        }
    }

    // 输出上限
    if let Some(max_out) = llm.max_output_tokens {
        if max_out == 0 {
            issues.push(ConfigIssue::error(
                codes::OUT_OF_RANGE,
                "llm.max_output_tokens",
                "0",
                format!("[1, {}]", caps.max_output_tokens),
                "最大输出 token 必须为正",
            ));
        } else if max_out as usize > caps.max_output_tokens {
            issues.push(ConfigIssue::error(
                codes::OUT_OF_RANGE,
                "llm.max_output_tokens",
                max_out.to_string(),
                format!("<= {}（{} 上限）", caps.max_output_tokens, facts.canonical),
                "超过模型最大输出上限",
            ));
        }
    }

    if let Some(user_id) = &llm.user_id
        && (user_id.chars().count() > MAX_USER_ID_LEN || !valid_identifier(user_id))
    {
        issues.push(ConfigIssue::error(
            codes::OUT_OF_RANGE,
            "llm.user_id",
            crate::error::short(user_id.clone()),
            format!("1–{MAX_USER_ID_LEN} 个字符，仅 [A-Za-z0-9_-]"),
            "user_id 非法（用于 provider 侧隔离分桶）",
        ));
    }
}

fn check_thinking(
    thinking: &ThinkingSettings,
    caps: &agent_core::capabilities::ModelCapabilities,
    issues: &mut Vec<ConfigIssue>,
) {
    if thinking.enabled && !caps.supports_thinking {
        issues.push(ConfigIssue::error(
            codes::UNSUPPORTED_CAPABILITY,
            "llm.thinking.enabled",
            "true",
            "false（该模型不支持思考模式）",
            "模型不支持思考模式",
        ));
    }
    if thinking.effort.is_some() && !caps.supports_reasoning_effort {
        issues.push(ConfigIssue::error(
            codes::UNSUPPORTED_CAPABILITY,
            "llm.thinking.effort",
            format!("{:?}", thinking.effort),
            "null（该模型不支持 reasoning_effort）",
            "模型不支持思考强度参数",
        ));
    }
    if !thinking.enabled && thinking.effort.is_some() {
        issues.push(ConfigIssue::warning(
            codes::IGNORED_PARAM,
            "llm.thinking.effort",
            format!("{:?}", thinking.effort),
            "llm.thinking.enabled = true 或删除 effort",
            "思考关闭时 effort 不会生效",
        ));
    }
}

// ── 请求 ──────────────────────────────────────────────────────────────────

fn check_request(cfg: &Config, issues: &mut Vec<ConfigIssue>) {
    let r = &cfg.request;
    range_u64(
        issues,
        "request.timeout_ms",
        r.timeout_ms,
        1,
        MAX_TIMEOUT_MS,
    );
    range_u64(
        issues,
        "request.connect_timeout_ms",
        r.connect_timeout_ms,
        1,
        MAX_TIMEOUT_MS,
    );
    if r.stream_idle_timeout_ms == 0 || r.stream_idle_timeout_ms >= SERVER_IDLE_DISCONNECT_MS {
        issues.push(ConfigIssue::error(
            codes::OUT_OF_RANGE,
            "request.stream_idle_timeout_ms",
            r.stream_idle_timeout_ms.to_string(),
            format!("[1, {})", SERVER_IDLE_DISCONNECT_MS),
            "provider 在 10 分钟未开始推理时会主动断连，空闲超时必须更短",
        ));
    }
    if r.max_retries > 10 {
        issues.push(ConfigIssue::error(
            codes::OUT_OF_RANGE,
            "request.max_retries",
            r.max_retries.to_string(),
            "[0, 10]",
            "重试次数过多会放大成本与限流压力",
        ));
    }
    range_u64(
        issues,
        "request.retry_initial_backoff_ms",
        r.retry_initial_backoff_ms,
        1,
        MAX_TIMEOUT_MS,
    );
    range_u64(
        issues,
        "request.retry_max_backoff_ms",
        r.retry_max_backoff_ms,
        1,
        MAX_TIMEOUT_MS,
    );
    if r.retry_initial_backoff_ms > r.retry_max_backoff_ms {
        issues.push(ConfigIssue::error(
            codes::CROSS_FIELD,
            "request.retry_initial_backoff_ms",
            r.retry_initial_backoff_ms.to_string(),
            format!(
                "<= request.retry_max_backoff_ms（{}）",
                r.retry_max_backoff_ms
            ),
            "初始退避不能大于最大退避",
        ));
    }
}

// ── 限流与预算 ────────────────────────────────────────────────────────────

fn check_limits(cfg: &Config, facts: Option<&ModelFacts>, issues: &mut Vec<ConfigIssue>) {
    let l = &cfg.limits;
    if let Some(c) = l.max_concurrency {
        if c == 0 {
            issues.push(ConfigIssue::error(
                codes::OUT_OF_RANGE,
                "limits.max_concurrency",
                "0",
                ">= 1",
                "并发上限必须为正",
            ));
        } else if let Some(facts) = facts
            && c > facts.capabilities.max_concurrency
        {
            issues.push(ConfigIssue::error(
                codes::OUT_OF_RANGE,
                "limits.max_concurrency",
                c.to_string(),
                format!(
                    "<= {}（{} 账号级并发上限，超限 429）",
                    facts.capabilities.max_concurrency, facts.canonical
                ),
                "本地并发上限超过账号级上限",
            ));
        }
    }
    if let Some(qps) = l.qps
        && qps == 0
    {
        issues.push(ConfigIssue::error(
            codes::OUT_OF_RANGE,
            "limits.qps",
            "0",
            ">= 1",
            "QPS 上限必须为正",
        ));
    }

    let b = &l.budget;
    if let Some(cost) = b.max_cost_cny {
        if !cost.is_finite() || cost <= 0.0 {
            issues.push(ConfigIssue::error(
                codes::OUT_OF_RANGE,
                "limits.budget.max_cost_cny",
                format!("{cost}"),
                "(0, +inf)",
                "成本预算必须为正数",
            ));
        }
    } else {
        issues.push(ConfigIssue::warning(
            codes::CROSS_FIELD,
            "limits.budget.max_cost_cny",
            "null",
            "显式成本上限（REQ-07 预算熔断）",
            "未设置成本上限，失控时无法熔断",
        ));
    }
    if let Some(tokens) = b.max_tokens {
        if tokens == 0 {
            issues.push(ConfigIssue::error(
                codes::OUT_OF_RANGE,
                "limits.budget.max_tokens",
                "0",
                ">= 1",
                "token 预算必须为正",
            ));
        } else {
            let single = cfg
                .llm
                .max_output_tokens
                .map(|v| v as u64)
                .or_else(|| facts.map(|f| f.capabilities.max_output_tokens as u64));
            if let Some(single) = single
                && tokens < single
            {
                issues.push(ConfigIssue::error(
                    codes::CROSS_FIELD,
                    "limits.budget.max_tokens",
                    tokens.to_string(),
                    format!(">= 单次最大输出（{single}）"),
                    "token 预算小于单次最大输出，任务永远无法完成",
                ));
            }
        }
    }
    if let Some(steps) = b.max_steps
        && steps == 0
    {
        issues.push(ConfigIssue::error(
            codes::OUT_OF_RANGE,
            "limits.budget.max_steps",
            "0",
            ">= 1",
            "步数预算必须为正（防死循环）",
        ));
    }
    if let Some(ms) = b.max_duration_ms
        && ms == 0
    {
        issues.push(ConfigIssue::error(
            codes::OUT_OF_RANGE,
            "limits.budget.max_duration_ms",
            "0",
            ">= 1",
            "时长预算必须为正",
        ));
    }
}

// ── 上下文 ────────────────────────────────────────────────────────────────

fn check_context(cfg: &Config, facts: Option<&ModelFacts>, issues: &mut Vec<ConfigIssue>) {
    let c = &cfg.context;
    if !c.stable_prefix {
        issues.push(ConfigIssue::error(
            codes::SECURITY_VIOLATION,
            "context.stable_prefix",
            "false",
            "true",
            "上下文必须「稳定前缀在前、只追加不回改」，否则前缀缓存全失效（未命中价约为命中 50 倍）",
        ));
    }
    range_f64(
        issues,
        "context.compaction_trigger_ratio",
        c.compaction_trigger_ratio,
        0.5,
        1.0,
    );
    range_u64(
        issues,
        "context.keep_recent_turns",
        c.keep_recent_turns as u64,
        1,
        1_000,
    );

    let Some(facts) = facts else { return };
    let caps = &facts.capabilities;
    if c.reserve_output_tokens == 0 {
        issues.push(ConfigIssue::error(
            codes::OUT_OF_RANGE,
            "context.reserve_output_tokens",
            "0",
            format!("[1, {}]", caps.max_output_tokens),
            "必须为输出预留 token",
        ));
    } else if c.reserve_output_tokens as usize > caps.max_output_tokens {
        issues.push(ConfigIssue::error(
            codes::CROSS_FIELD,
            "context.reserve_output_tokens",
            c.reserve_output_tokens.to_string(),
            format!(
                "<= llm.max_output_tokens 上限（{}）",
                caps.max_output_tokens
            ),
            "预留输出超过模型最大输出",
        ));
    }

    if let Some(max_in) = c.max_input_tokens {
        if max_in == 0 {
            issues.push(ConfigIssue::error(
                codes::OUT_OF_RANGE,
                "context.max_input_tokens",
                "0",
                ">= 1",
                "输入上限必须为正",
            ));
        } else if (max_in as usize + c.reserve_output_tokens as usize) > caps.context_window {
            issues.push(ConfigIssue::error(
                codes::CROSS_FIELD,
                "context.max_input_tokens",
                max_in.to_string(),
                format!(
                    "<= {}（context_window {} - reserve_output_tokens {}）",
                    caps.context_window
                        .saturating_sub(c.reserve_output_tokens as usize),
                    caps.context_window,
                    c.reserve_output_tokens
                ),
                "输入上限 + 预留输出超过上下文窗口（超长会 400 且不静默截断）",
            ));
        }
    }
}

// ── 工具 ──────────────────────────────────────────────────────────────────

fn check_tools(cfg: &Config, facts: Option<&ModelFacts>, issues: &mut Vec<ConfigIssue>) {
    let t = &cfg.tools;
    range_u64(
        issues,
        "tools.max_tool_result_bytes",
        t.max_tool_result_bytes,
        1,
        MAX_TOOL_RESULT_BYTES,
    );
    range_u64(
        issues,
        "tools.tool_timeout_ms",
        t.tool_timeout_ms,
        1,
        MAX_TIMEOUT_MS,
    );
    range_u64(
        issues,
        "tools.max_iterations",
        t.max_iterations as u64,
        1,
        MAX_ITERATIONS_LIMIT as u64,
    );

    let Some(facts) = facts else { return };
    let caps = &facts.capabilities;
    if t.enabled && !caps.supports_tools {
        issues.push(ConfigIssue::error(
            codes::UNSUPPORTED_CAPABILITY,
            "tools.enabled",
            "true",
            "false（该模型不支持工具调用）",
            "模型不支持工具调用",
        ));
    }
    if t.deferred_loading && !caps.supports_deferred_tool_loading {
        issues.push(ConfigIssue::error(
            codes::UNSUPPORTED_CAPABILITY,
            "tools.deferred_loading",
            "true",
            "false（Chat Completions 不支持 defer_loading / tool_search，需自建 Skill 按需加载）",
            "当前 API 表面不支持延迟加载工具",
        ));
    }
    if t.parallel_tool_calls && !caps.supports_parallel_tool_calls {
        issues.push(ConfigIssue::error(
            codes::UNSUPPORTED_CAPABILITY,
            "tools.parallel_tool_calls",
            "true",
            format!("false（{} 未确认支持并行工具调用）", facts.canonical),
            "模型不支持并行工具调用",
        ));
    }
}

// ── 权限 ──────────────────────────────────────────────────────────────────

fn check_permissions(cfg: &Config, issues: &mut Vec<ConfigIssue>) {
    let p = &cfg.permissions;
    if p.mode == PermissionMode::Auto {
        issues.push(ConfigIssue::error(
            codes::SECURITY_VIOLATION,
            "permissions.mode",
            "auto",
            "default / ask / deny",
            "全局 auto 会绕过 D9「只读 Auto + 写 Ask」与 PERM-14 红线",
        ));
    }
    range_u64(
        issues,
        "permissions.ask_timeout_ms",
        p.ask_timeout_ms,
        1,
        MAX_TIMEOUT_MS,
    );

    let mut seen: Vec<(String, String, PermissionMode)> = Vec::new();
    for (i, rule) in p.rules.iter().enumerate() {
        let base = format!("permissions.rules[{i}]");
        if rule.tool.trim().is_empty() {
            issues.push(ConfigIssue::error(
                codes::OUT_OF_RANGE,
                format!("{base}.tool"),
                rule.tool.clone(),
                "非空工具名（支持 `*` 后缀通配，如 `fs_*`）",
                "规则工具名为空",
            ));
        }
        if rule.decision == PermissionMode::Default {
            issues.push(ConfigIssue::error(
                codes::OUT_OF_RANGE,
                format!("{base}.decision"),
                "default",
                "auto / ask / deny",
                "规则必须显式给出决策",
            ));
        }
        if rule.decision == PermissionMode::Auto && rule.side_effect.is_irreversible() {
            issues.push(ConfigIssue::error(
                codes::SECURITY_VIOLATION,
                format!("{base}.decision"),
                format!("auto（side_effect = {:?}）", rule.side_effect),
                "ask / deny（不可逆操作永不 Auto）",
                "不可逆操作禁止自动放行（PERM-14、D22）",
            ));
        }
        let side = format!("{:?}", rule.side_effect);
        if let Some((_, _, prev)) = seen
            .iter()
            .find(|(tool, se, _)| tool == &rule.tool && se == &side)
        {
            issues.push(ConfigIssue::error(
                codes::MUTUALLY_EXCLUSIVE,
                format!("{base}.decision"),
                format!("{:?}", rule.decision),
                format!("与已有规则一致（{prev:?}）"),
                "同一 tool + side_effect 出现多条冲突规则",
            ));
        } else {
            seen.push((rule.tool.clone(), side, rule.decision));
        }
    }
}

// ── 可观测性 ──────────────────────────────────────────────────────────────

fn check_telemetry(cfg: &Config, issues: &mut Vec<ConfigIssue>) {
    let t = &cfg.telemetry;
    if t.redaction == RedactionMode::Off {
        issues.push(ConfigIssue::error(
            codes::SECURITY_VIOLATION,
            "telemetry.redaction",
            "off",
            "full",
            "禁止关闭脱敏：密钥不得进入日志、事件与评测数据集（XC-01）",
        ));
    }
    if !LOG_LEVELS.contains(&t.log_level.as_str()) {
        issues.push(ConfigIssue::error(
            codes::OUT_OF_RANGE,
            "telemetry.log_level",
            t.log_level.clone(),
            LOG_LEVELS.join(", "),
            "未知日志级别",
        ));
    }
    range_u64(
        issues,
        "telemetry.max_payload_bytes",
        t.max_payload_bytes,
        1,
        MAX_TOOL_RESULT_BYTES,
    );
    if let Some(path) = &t.jsonl_path
        && path.trim().is_empty()
    {
        issues.push(ConfigIssue::error(
            codes::OUT_OF_RANGE,
            "telemetry.jsonl_path",
            path.clone(),
            "非空路径",
            "事件落盘路径为空",
        ));
    }
    if !t.enabled && t.persist_events {
        issues.push(ConfigIssue::warning(
            codes::CROSS_FIELD,
            "telemetry.persist_events",
            "true",
            "telemetry.enabled = true",
            "埋点已关闭但仍要求落盘，事件会被丢弃",
        ));
    }
}

// ── 密钥 ──────────────────────────────────────────────────────────────────

fn check_secrets(cfg: &Config, issues: &mut Vec<ConfigIssue>) {
    let s = &cfg.secrets;
    if s.allow_plaintext {
        issues.push(ConfigIssue::error(
            codes::SECURITY_VIOLATION,
            "secrets.allow_plaintext",
            "true",
            "false",
            "禁止在配置中出现明文密钥（XC-01）",
        ));
    }
    match &s.api_key {
        SecretRef::Env { var } => {
            if !valid_identifier(var) || var.chars().all(|c| c.is_ascii_digit()) {
                issues.push(ConfigIssue::error(
                    codes::OUT_OF_RANGE,
                    "secrets.api_key.var",
                    crate::error::short(var.clone()),
                    "非空环境变量名，仅 [A-Za-z0-9_-]",
                    "环境变量名非法",
                ));
            }
        }
        SecretRef::Keyring { service, account } => {
            if service.trim().is_empty() {
                issues.push(ConfigIssue::error(
                    codes::OUT_OF_RANGE,
                    "secrets.api_key.service",
                    service.clone(),
                    "非空 keyring service 名",
                    "keyring service 为空",
                ));
            }
            if account.trim().is_empty() {
                issues.push(ConfigIssue::error(
                    codes::OUT_OF_RANGE,
                    "secrets.api_key.account",
                    account.clone(),
                    "非空 keyring account 名",
                    "keyring account 为空",
                ));
            }
        }
        SecretRef::Command { argv } => {
            if argv.is_empty() || argv.first().map(|s| s.trim().is_empty()).unwrap_or(true) {
                issues.push(ConfigIssue::error(
                    codes::OUT_OF_RANGE,
                    "secrets.api_key.argv",
                    format!("{argv:?}"),
                    "非空命令数组，argv[0] 为可执行文件",
                    "外部命令为空",
                ));
            }
        }
    }
}
