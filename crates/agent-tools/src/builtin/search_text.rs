//! `search_text`：在限定目录内按正则搜索文本（只读，幂等）。
//!
//! L0 进程内隔离：路径边界 + 超时 + 取消。不跟随符号链接、跳过二进制与超大文件。

use std::path::{Path, PathBuf};

use agent_core::error::{AgentError, Result};
use agent_core::traits::tool::{
    Artifact, RiskLevel, SideEffect, Tool, ToolContext, ToolOutput, ToolSource, ToolSpec,
    read_only_spec,
};
use regex::RegexBuilder;
use serde_json::Value;

use super::{BUILTIN_MAX_OUTPUT_CHARS, display_path, opt_bool, opt_str, opt_u64, req_str};
use crate::governance::limit_output;
use crate::isolation::resolve_path;

/// 默认返回条数。
pub const DEFAULT_MAX_RESULTS: u64 = 50;
/// 返回条数上限。
pub const MAX_RESULTS_LIMIT: u64 = 1000;
/// 默认单文件大小上限（超过则跳过，避免把大文件读进内存）。
pub const DEFAULT_MAX_FILE_BYTES: u64 = 1024 * 1024;
/// 单行预览最大字符数。
const MAX_LINE_CHARS: usize = 200;

/// 一条匹配。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Match {
    pub rel_path: String,
    pub line: usize,
    pub text: String,
}

/// `search_text` 工具。
#[derive(Debug)]
pub struct SearchTextTool {
    spec: ToolSpec,
    max_output_chars: usize,
}

impl Default for SearchTextTool {
    fn default() -> Self {
        Self::new()
    }
}

impl SearchTextTool {
    pub fn new() -> Self {
        let mut spec = read_only_spec(
            "search_text",
            "在工作区内的文件里按正则搜索文本，返回「文件:行号: 内容」。\
             用于定位符号、配置项或报错信息；需要精确文件名时请先用 list_dir。",
        );
        spec.parameters = serde_json::json!({
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Rust 正则表达式（不支持回溯特性，如反向引用）"
                },
                "path": {
                    "type": "string",
                    "default": ".",
                    "description": "搜索范围：目录或单个文件（相对工作区根）"
                },
                "max_results": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_RESULTS_LIMIT,
                    "default": DEFAULT_MAX_RESULTS,
                    "description": "最多返回的匹配条数"
                },
                "case_insensitive": {
                    "type": "boolean",
                    "default": false,
                    "description": "是否忽略大小写"
                },
                "max_file_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "default": DEFAULT_MAX_FILE_BYTES,
                    "description": "跳过大于该字节数的文件"
                }
            },
            "required": ["pattern"],
            "additionalProperties": false
        });
        spec.side_effect = SideEffect::ReadLocal;
        spec.risk = RiskLevel::Low;
        spec.idempotent = true;
        spec.source = ToolSource::Builtin;
        Self {
            spec,
            max_output_chars: BUILTIN_MAX_OUTPUT_CHARS,
        }
    }

    pub fn with_max_output_chars(mut self, max: usize) -> Self {
        self.max_output_chars = max;
        self
    }

    async fn execute(&self, args: &Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let pattern = req_str(args, "pattern", &self.spec.name)?;
        let root_arg = opt_str(args, "path").unwrap_or(".");
        let max_results = opt_u64(args, "max_results")
            .unwrap_or(DEFAULT_MAX_RESULTS)
            .min(MAX_RESULTS_LIMIT) as usize;
        let case_insensitive = opt_bool(args, "case_insensitive").unwrap_or(false);
        let max_file_bytes = opt_u64(args, "max_file_bytes").unwrap_or(DEFAULT_MAX_FILE_BYTES);

        let regex = RegexBuilder::new(pattern)
            .case_insensitive(case_insensitive)
            .build()
            .map_err(|e| {
                AgentError::tool(&self.spec.name, format!("正则 `{pattern}` 无法编译：{e}"))
                    .with_code("tool.invalid_regex")
                    .with_hint(
                        "检查正则语法（Rust regex 不支持反向引用/环视）；必要时改用字面量搜索",
                    )
                    .with_source(e)
            })?;

        let root = resolve_path(ctx, Path::new(root_arg))?;
        let meta = tokio::fs::metadata(&root).await.map_err(|e| {
            AgentError::tool(
                &self.spec.name,
                format!("路径 `{}` 不可访问：{e}", root.display()),
            )
            .with_code("tool.not_found")
            .with_hint("确认路径相对工作区根且存在")
            .with_source(e)
        })?;

        let mut files: Vec<PathBuf> = Vec::new();
        if meta.is_file() {
            files.push(root.clone());
        } else {
            let mut queue = vec![root.clone()];
            while let Some(dir) = queue.pop() {
                if ctx.cancel.is_cancelled() {
                    return Err(AgentError::cancelled("cancel token triggered"));
                }
                let mut reader = match tokio::fs::read_dir(&dir).await {
                    Ok(r) => r,
                    Err(err) => {
                        tracing::warn!(dir = %dir.display(), error = %err, "跳过不可读目录");
                        continue;
                    }
                };
                while let Some(entry) = reader.next_entry().await.map_err(|e| {
                    AgentError::tool(&self.spec.name, format!("遍历目录失败：{e}")).with_source(e)
                })? {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if name.starts_with('.') {
                        continue;
                    }
                    let Ok(ft) = entry.file_type().await else {
                        continue;
                    };
                    if ft.is_symlink() {
                        continue; // 不跟随符号链接
                    }
                    if ft.is_dir() {
                        queue.push(entry.path());
                    } else if ft.is_file() {
                        files.push(entry.path());
                    }
                }
            }
            files.sort();
        }

        let mut matches: Vec<Match> = Vec::new();
        let mut scanned = 0usize;
        let mut skipped = 0usize;
        let mut limit_hit = false;

        for file in files {
            if matches.len() >= max_results {
                limit_hit = true;
                break;
            }
            if ctx.cancel.is_cancelled() {
                return Err(AgentError::cancelled("cancel token triggered"));
            }
            // 逐个文件再做一次边界校验（防目录内符号链接/挂载点逃逸）
            let Ok(checked) = resolve_path(ctx, &file) else {
                skipped += 1;
                continue;
            };
            let Ok(fmeta) = tokio::fs::metadata(&checked).await else {
                skipped += 1;
                continue;
            };
            if fmeta.len() > max_file_bytes {
                skipped += 1;
                continue;
            }
            let Ok(bytes) = tokio::fs::read(&checked).await else {
                skipped += 1;
                continue;
            };
            if bytes[..bytes.len().min(4096)].contains(&0) {
                skipped += 1; // 二进制
                continue;
            }
            scanned += 1;
            let text = String::from_utf8_lossy(&bytes);
            for (idx, line) in text.lines().enumerate() {
                if matches.len() >= max_results {
                    limit_hit = true;
                    break;
                }
                if regex.is_match(line) {
                    matches.push(Match {
                        rel_path: display_path(&ctx.workspace_root, &checked),
                        line: idx + 1,
                        text: line.chars().take(MAX_LINE_CHARS).collect(),
                    });
                }
            }
        }

        let mut body = String::new();
        for m in &matches {
            body.push_str(&format!("{}:{}: {}\n", m.rel_path, m.line, m.text));
        }
        if body.is_empty() {
            body.push_str("（无匹配）\n");
        }

        let mut out = ToolOutput::ok(body);
        out.metadata
            .insert("matches".into(), serde_json::json!(matches.len()));
        out.metadata
            .insert("files_scanned".into(), serde_json::json!(scanned));
        out.metadata
            .insert("files_skipped".into(), serde_json::json!(skipped));
        out.metadata
            .insert("limit_hit".into(), serde_json::json!(limit_hit));
        if limit_hit {
            out.metadata.insert(
                "hint".into(),
                serde_json::json!("匹配条数达到上限；提高 max_results 或缩小 path 范围"),
            );
        }
        let artifact = Artifact {
            kind: "path".into(),
            reference: root.display().to_string(),
            bytes: matches.len() as u64,
        };
        Ok(limit_output(out, self.max_output_chars, Some(artifact)))
    }
}

#[async_trait::async_trait]
impl Tool for SearchTextTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(&self, args: Value, ctx: ToolContext) -> Result<ToolOutput> {
        ctx.cancel
            .run_until_cancelled(self.execute(&args, &ctx))
            .await?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::CancelToken;
    use agent_core::event::EventContext;
    use agent_core::event::NoopSink;
    use std::sync::Arc;

    fn ctx(root: &Path) -> ToolContext {
        ToolContext {
            cancel: CancelToken::new(),
            events: Arc::new(NoopSink),
            ids: EventContext::default(),
            workspace_root: root.to_path_buf(),
            allowed_paths: vec![],
            allow_network: false,
            deadline_ms: None,
        }
    }

    fn temp_root() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().canonicalize().expect("canonical");
        (dir, root)
    }

    fn seed(root: &Path) {
        std::fs::create_dir_all(root.join("src")).expect("mkdir");
        std::fs::write(root.join("src/a.rs"), "fn alpha() {}\nlet x = 1;\n").expect("write");
        std::fs::write(root.join("src/b.rs"), "fn beta() {}\n// ALPHA note\n").expect("write");
        std::fs::write(root.join("note.txt"), "alpha beta\n").expect("write");
        std::fs::write(root.join("bin.dat"), [0u8, 1, 2, 0]).expect("write");
    }

    #[tokio::test]
    async fn finds_matches_with_file_and_line() {
        let (_d, root) = temp_root();
        seed(&root);
        let out = SearchTextTool::new()
            .call(serde_json::json!({"pattern": "alpha"}), ctx(&root))
            .await
            .expect("ok");
        assert!(out.content.contains("src/a.rs:1:"));
        assert!(out.content.contains("note.txt:1:"));
        assert_eq!(out.metadata["matches"], 2);
    }

    #[tokio::test]
    async fn case_insensitive_option() {
        let (_d, root) = temp_root();
        seed(&root);
        let out = SearchTextTool::new()
            .call(
                serde_json::json!({"pattern": "alpha", "case_insensitive": true}),
                ctx(&root),
            )
            .await
            .expect("ok");
        assert_eq!(out.metadata["matches"], 3);
    }

    #[tokio::test]
    async fn path_can_be_limited_to_subdir_or_file() {
        let (_d, root) = temp_root();
        seed(&root);
        let out = SearchTextTool::new()
            .call(
                serde_json::json!({"pattern": "alpha", "path": "src"}),
                ctx(&root),
            )
            .await
            .expect("ok");
        assert_eq!(out.metadata["matches"], 1);
        assert!(out.content.contains("src/a.rs"));

        let out = SearchTextTool::new()
            .call(
                serde_json::json!({"pattern": "beta", "path": "note.txt"}),
                ctx(&root),
            )
            .await
            .expect("ok");
        assert_eq!(out.metadata["matches"], 1);
    }

    #[tokio::test]
    async fn max_results_is_enforced() {
        let (_d, root) = temp_root();
        std::fs::write(root.join("many.txt"), "hit\n".repeat(50)).expect("write");
        let out = SearchTextTool::new()
            .call(
                serde_json::json!({"pattern": "hit", "max_results": 5}),
                ctx(&root),
            )
            .await
            .expect("ok");
        assert_eq!(out.metadata["matches"], 5);
        assert_eq!(out.metadata["limit_hit"], true);
        assert!(out.metadata["hint"].as_str().is_some());
    }

    #[tokio::test]
    async fn binary_files_are_skipped() {
        let (_d, root) = temp_root();
        seed(&root);
        let out = SearchTextTool::new()
            .call(serde_json::json!({"pattern": "."}), ctx(&root))
            .await
            .expect("ok");
        assert!(out.metadata["files_skipped"].as_u64().unwrap_or(0) >= 1);
        assert!(!out.content.contains("bin.dat"));
    }

    #[tokio::test]
    async fn invalid_regex_returns_actionable_error() {
        let (_d, root) = temp_root();
        let err = SearchTextTool::new()
            .call(serde_json::json!({"pattern": "a("}), ctx(&root))
            .await
            .expect_err("非法正则");
        assert_eq!(err.sub_code(), "tool.invalid_regex");
        assert!(err.model_message().contains("hint:"));
    }

    #[tokio::test]
    async fn no_match_returns_empty_marker() {
        let (_d, root) = temp_root();
        seed(&root);
        let out = SearchTextTool::new()
            .call(serde_json::json!({"pattern": "zzz_not_here"}), ctx(&root))
            .await
            .expect("ok");
        assert!(out.content.contains("无匹配"));
        assert_eq!(out.metadata["matches"], 0);
    }

    #[tokio::test]
    async fn path_boundary_is_enforced() {
        let (_d, root) = temp_root();
        let tool = SearchTextTool::new();
        assert!(
            tool.call(
                serde_json::json!({"pattern": "x", "path": "../../etc"}),
                ctx(&root)
            )
            .await
            .expect_err("穿越")
            .is_permission_denied()
        );
        assert!(
            tool.call(
                serde_json::json!({"pattern": "x", "path": "/etc"}),
                ctx(&root)
            )
            .await
            .expect_err("越界")
            .is_permission_denied()
        );
    }

    #[tokio::test]
    async fn symlink_escape_is_denied() {
        let (_d, root) = temp_root();
        let outside = tempfile::tempdir().expect("outside");
        std::fs::write(outside.path().join("secret.txt"), "alpha").expect("write");
        std::os::unix::fs::symlink(outside.path(), root.join("link")).expect("symlink");

        let out = SearchTextTool::new()
            .call(serde_json::json!({"pattern": "alpha"}), ctx(&root))
            .await
            .expect("ok");
        assert_eq!(out.metadata["matches"], 0, "不得搜索到外部内容");
    }

    #[tokio::test]
    async fn huge_output_is_truncated_with_artifact() {
        let (_d, root) = temp_root();
        std::fs::write(root.join("many.txt"), "hit line\n".repeat(500)).expect("write");
        let out = SearchTextTool::new()
            .with_max_output_chars(300)
            .call(serde_json::json!({"pattern": "hit"}), ctx(&root))
            .await
            .expect("ok");
        assert!(out.truncated);
        assert_eq!(out.artifacts[0].kind, "path");
    }

    #[tokio::test]
    async fn cancel_before_call_returns_cancelled() {
        let (_d, root) = temp_root();
        seed(&root);
        let c = ctx(&root);
        c.cancel.cancel();
        let err = SearchTextTool::new()
            .call(serde_json::json!({"pattern": "alpha"}), c)
            .await
            .expect_err("已取消");
        assert!(err.is_cancelled());
    }

    #[test]
    fn spec_declares_read_only_and_required_pattern() {
        let spec = SearchTextTool::new().spec().clone();
        assert_eq!(spec.side_effect, SideEffect::ReadLocal);
        assert!(spec.idempotent);
        assert_eq!(spec.parameters["required"][0], "pattern");
    }
}
