//! TOOL-05 结果治理：截断、引用化、不可信标记。
//!
//! 目标：工具结果**不撑爆上下文**。超大结果按字符/token 预算截断（头尾保留），
//! 完整内容落盘为 artifact 引用句柄；同时按 PERM-08 给所有工具输出打上「不可信来源」标记。

use std::path::{Path, PathBuf};

use agent_core::error::AgentError;
use agent_core::traits::tool::{Artifact, ToolOutput, ToolSpec};

/// 默认字符预算（约 5k tokens 量级，够模型决策又不挤占上下文）。
pub const DEFAULT_MAX_CHARS: usize = 20_000;
/// 头部保留比例（其余给尾部，尾部通常含错误/结论）。
const HEAD_RATIO: f64 = 0.7;

/// 结果治理策略。
#[derive(Debug, Clone)]
pub struct OutputGovernance {
    /// 回灌模型的字符预算。
    pub max_chars: usize,
    /// 可选 token 预算（按 [`estimate_tokens`] 估算）。
    pub max_tokens: Option<usize>,
    /// 落盘目录。设置后，超预算结果会完整写入该目录并生成 artifact 引用。
    pub spill_dir: Option<PathBuf>,
    /// 是否给输出打「不可信来源」标记（PERM-08）。
    pub mark_untrusted: bool,
}

impl Default for OutputGovernance {
    fn default() -> Self {
        Self {
            max_chars: DEFAULT_MAX_CHARS,
            max_tokens: None,
            spill_dir: None,
            mark_untrusted: true,
        }
    }
}

/// token 粗估：CJK 约 1 token/字，其余约 4 字符/token。
///
/// 只用于预算控制，不用于计费（计费以 provider 返回的 usage 为准）。
pub fn estimate_tokens(s: &str) -> usize {
    let mut cjk = 0usize;
    let mut other = 0usize;
    for ch in s.chars() {
        if matches!(ch as u32,
            0x2E80..=0x9FFF | 0xF900..=0xFAFF | 0xFE30..=0xFE4F | 0xFF00..=0xFFEF | 0x20000..=0x2FA1F)
        {
            cjk += 1;
        } else {
            other += 1;
        }
    }
    cjk + other.div_ceil(4)
}

/// 按字符预算做「头 + 标记 + 尾」截断（UTF-8 安全）。
///
/// 返回 `(截断后内容, 是否发生截断)`。
pub fn truncate_middle(s: &str, max_chars: usize) -> (String, bool) {
    let total = s.chars().count();
    if total <= max_chars {
        return (s.to_string(), false);
    }
    if max_chars == 0 {
        return (String::new(), true);
    }
    // 标记长度先确定，再把剩余预算分给头尾，保证总长不超预算
    let marker = format!(
        "\n… [已截断：原文 {total} 字符 / 约 {} tokens] …\n",
        estimate_tokens(s)
    );
    let marker_len = marker.chars().count();
    if max_chars <= marker_len {
        return (marker.chars().take(max_chars).collect(), true);
    }
    let usable = max_chars - marker_len;
    let head = (usable as f64 * HEAD_RATIO) as usize;
    let tail = usable.saturating_sub(head);

    let head_str: String = s.chars().take(head).collect();
    let tail_str: String = s.chars().skip(total.saturating_sub(tail)).collect();

    (format!("{head_str}{marker}{tail_str}"), true)
}

/// 工具自限：按字符预算截断，并在截断时附加引用（工具自己知道引用什么）。
pub fn limit_output(
    output: ToolOutput,
    max_chars: usize,
    artifact: Option<Artifact>,
) -> ToolOutput {
    let original_chars = output.content.chars().count();
    let (content, truncated) = truncate_middle(&output.content, max_chars);
    let mut out = output;
    out.content = content;
    if truncated {
        out.truncated = true;
        out.metadata
            .insert("original_chars".into(), serde_json::json!(original_chars));
        if let Some(a) = artifact
            && !out.artifacts.iter().any(|x| x.reference == a.reference)
        {
            out.artifacts.push(a);
        }
    }
    out
}

/// 错误 → 可回灌模型的错误输出（TOOL-05：错误结果仍需回灌模型自愈）。
pub fn error_output(err: &AgentError) -> ToolOutput {
    let mut out = ToolOutput::error(err.model_message());
    out.metadata
        .insert("error_code".into(), serde_json::json!(err.code()));
    out.metadata
        .insert("error_sub_code".into(), serde_json::json!(err.sub_code()));
    out.metadata
        .insert("retryable".into(), serde_json::json!(err.retryable()));
    if let Some(hint) = err.detail().and_then(|d| d.hint.as_deref()) {
        out.metadata.insert("hint".into(), serde_json::json!(hint));
        out.content.push_str(&format!("\nhint: {hint}"));
    }
    out.metadata
        .insert("untrusted".into(), serde_json::json!(true));
    out
}

impl OutputGovernance {
    /// 治理工具输出：打不可信标记 → 按预算截断 → 必要时落盘生成 artifact。
    ///
    /// 落盘失败不会让调用失败（结果已可用），但会打 `warn` 并在 metadata 标记。
    pub fn govern(&self, output: ToolOutput, spec: &ToolSpec) -> ToolOutput {
        let mut out = output;
        if self.mark_untrusted {
            out.metadata
                .insert("untrusted".into(), serde_json::json!(true));
            out.metadata
                .insert("source_tool".into(), serde_json::json!(spec.name));
            out.metadata
                .insert("source_kind".into(), serde_json::json!("tool_output"));
        }

        let original_chars = out.content.chars().count();
        let original_tokens = estimate_tokens(&out.content);
        let over_chars = original_chars > self.max_chars;
        let over_tokens = self
            .max_tokens
            .map(|t| original_tokens > t)
            .unwrap_or(false);

        if !over_chars && !over_tokens {
            return out;
        }

        let budget = match self.max_tokens {
            Some(t) if over_tokens => {
                // token 预算换算回字符预算：保守取 chars = tokens * 2
                self.max_chars.min(t.saturating_mul(2)).max(1)
            }
            _ => self.max_chars,
        };

        if let Some(dir) = &self.spill_dir {
            match spill_to_file(dir, &spec.name, &out.content) {
                Ok(artifact) => {
                    out.metadata
                        .insert("spill".into(), serde_json::json!(artifact.reference));
                    out.artifacts.push(artifact);
                }
                Err(err) => {
                    tracing::warn!(tool = %spec.name, error = %err, "大输出落盘失败，仅截断");
                    out.metadata
                        .insert("spill_failed".into(), serde_json::json!(true));
                }
            }
        }

        let (content, truncated) = truncate_middle(&out.content, budget);
        out.content = content;
        out.truncated = true;
        out.metadata
            .insert("original_chars".into(), serde_json::json!(original_chars));
        out.metadata
            .insert("original_tokens".into(), serde_json::json!(original_tokens));
        out.metadata
            .insert("truncated".into(), serde_json::json!(truncated));
        out
    }
}

/// 把完整内容写入落盘目录，返回引用句柄。
fn spill_to_file(dir: &Path, tool: &str, content: &str) -> std::io::Result<Artifact> {
    std::fs::create_dir_all(dir)?;
    let id = agent_core::ids::EventId::new();
    let path = dir.join(format!("{tool}-{id}.txt"));
    std::fs::write(&path, content)?;
    Ok(Artifact {
        kind: "spill".into(),
        reference: path.display().to_string(),
        bytes: content.len() as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::traits::tool::read_only_spec;

    fn spec() -> ToolSpec {
        read_only_spec("demo", "demo tool")
    }

    #[test]
    fn small_output_is_untouched_but_marked_untrusted() {
        let g = OutputGovernance::default();
        let out = g.govern(ToolOutput::ok("hello"), &spec());
        assert_eq!(out.content, "hello");
        assert!(!out.truncated);
        assert_eq!(
            out.metadata.get("untrusted"),
            Some(&serde_json::json!(true))
        );
        assert_eq!(
            out.metadata.get("source_tool"),
            Some(&serde_json::json!("demo"))
        );
    }

    #[test]
    fn oversized_output_is_truncated_with_marker() {
        let g = OutputGovernance {
            max_chars: 500,
            ..Default::default()
        };
        let big = "x".repeat(10_000);
        let out = g.govern(ToolOutput::ok(big.clone()), &spec());
        assert!(out.truncated);
        assert!(out.content.chars().count() <= 500);
        assert!(out.content.contains("已截断"));
        assert_eq!(
            out.metadata.get("original_chars"),
            Some(&serde_json::json!(10_000))
        );
    }

    #[test]
    fn truncation_is_utf8_safe() {
        let s = "中文字符".repeat(2000);
        let (out, truncated) = truncate_middle(&s, 100);
        assert!(truncated);
        assert!(out.chars().count() <= 100);
        // 不 panic 即证明切点落在字符边界上
        assert!(out.contains('中'));
    }

    #[test]
    fn spill_creates_artifact_with_full_content() {
        let dir = tempfile::tempdir().expect("tempdir");
        let g = OutputGovernance {
            max_chars: 200,
            spill_dir: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let big = "line\n".repeat(2000);
        let out = g.govern(ToolOutput::ok(big.clone()), &spec());
        assert!(out.truncated);
        assert_eq!(out.artifacts.len(), 1);
        let artifact = &out.artifacts[0];
        assert_eq!(artifact.kind, "spill");
        let spilled = std::fs::read_to_string(&artifact.reference).expect("读取落盘文件");
        assert_eq!(spilled, big, "引用句柄必须能取回完整内容");
        assert_eq!(artifact.bytes, big.len() as u64);
    }

    #[test]
    fn token_budget_triggers_truncation() {
        let g = OutputGovernance {
            max_chars: 100_000,
            max_tokens: Some(50),
            ..Default::default()
        };
        let out = g.govern(ToolOutput::ok("汉字".repeat(500)), &spec());
        assert!(out.truncated, "token 预算应触发截断");
        assert!(estimate_tokens(&out.content) <= 120, "截断后应接近预算");
    }

    #[test]
    fn error_output_keeps_hint_and_code() {
        let err = AgentError::tool("read_file", "文件不存在")
            .with_code("tool.not_found")
            .with_hint("用 list_dir 确认路径");
        let out = error_output(&err);
        assert!(out.is_error);
        assert!(out.content.contains("hint:"));
        assert!(out.content.contains("list_dir"));
        assert_eq!(
            out.metadata.get("error_sub_code"),
            Some(&serde_json::json!("tool.not_found"))
        );
        assert_eq!(
            out.metadata.get("untrusted"),
            Some(&serde_json::json!(true))
        );
    }

    #[test]
    fn limit_output_attaches_artifact_only_when_truncated() {
        let artifact = Artifact {
            kind: "file".into(),
            reference: "/tmp/a.txt".into(),
            bytes: 42,
        };
        let kept = limit_output(ToolOutput::ok("short"), 100, Some(artifact.clone()));
        assert!(!kept.truncated);
        assert!(kept.artifacts.is_empty());

        let cut = limit_output(ToolOutput::ok("y".repeat(1000)), 100, Some(artifact));
        assert!(cut.truncated);
        assert_eq!(cut.artifacts.len(), 1);
    }

    #[test]
    fn error_results_stay_errors_after_governance() {
        let g = OutputGovernance::default();
        let out = g.govern(ToolOutput::error("boom"), &spec());
        assert!(out.is_error);
        assert_eq!(out.content, "boom");
    }
}
