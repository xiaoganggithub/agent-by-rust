//! `list_dir`：列出工作区内的目录内容（只读，幂等）。
//!
//! L0 进程内隔离：路径边界 + 超时 + 取消。不跟随符号链接（防逃逸与环）。

use std::path::Path;

use agent_core::error::{AgentError, Result};
use agent_core::traits::tool::{
    Artifact, RiskLevel, SideEffect, Tool, ToolContext, ToolOutput, ToolSource, ToolSpec,
    read_only_spec,
};
use serde_json::Value;

use super::{BUILTIN_MAX_OUTPUT_CHARS, display_path, opt_bool, opt_str, opt_u64};
use crate::governance::limit_output;
use crate::isolation::resolve_path;

/// 默认返回条目上限。
pub const DEFAULT_ENTRY_LIMIT: u64 = 500;
/// 条目上限最大值。
pub const MAX_ENTRY_LIMIT: u64 = 5000;
/// 最大递归深度。
pub const MAX_DEPTH: u64 = 8;

/// 目录条目。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirEntryInfo {
    pub rel_path: String,
    pub is_dir: bool,
    pub is_symlink: bool,
    pub bytes: u64,
}

/// `list_dir` 工具。
#[derive(Debug)]
pub struct ListDirTool {
    spec: ToolSpec,
    max_output_chars: usize,
}

impl Default for ListDirTool {
    fn default() -> Self {
        Self::new()
    }
}

impl ListDirTool {
    pub fn new() -> Self {
        let mut spec = read_only_spec(
            "list_dir",
            "列出工作区内目录的内容（文件名、类型、大小）。用于确认路径存在与了解目录结构。",
        );
        spec.parameters = serde_json::json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "default": ".",
                    "description": "目录路径（相对工作区根）"
                },
                "depth": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_DEPTH,
                    "default": 1,
                    "description": "递归深度（1 = 只列当前目录）"
                },
                "include_hidden": {
                    "type": "boolean",
                    "default": false,
                    "description": "是否包含以 `.` 开头的条目"
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_ENTRY_LIMIT,
                    "default": DEFAULT_ENTRY_LIMIT,
                    "description": "返回条目上限"
                }
            },
            "required": [],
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
        let raw = opt_str(args, "path").unwrap_or(".");
        let depth = opt_u64(args, "depth").unwrap_or(1).clamp(1, MAX_DEPTH);
        let include_hidden = opt_bool(args, "include_hidden").unwrap_or(false);
        let limit = opt_u64(args, "limit")
            .unwrap_or(DEFAULT_ENTRY_LIMIT)
            .min(MAX_ENTRY_LIMIT) as usize;

        let root = resolve_path(ctx, Path::new(raw))?;
        let meta = tokio::fs::metadata(&root).await.map_err(|e| {
            AgentError::tool(
                &self.spec.name,
                format!("目录 `{}` 不可访问：{e}", root.display()),
            )
            .with_code("tool.not_found")
            .with_hint("用相对工作区根的路径，或先确认目录存在")
            .with_source(e)
        })?;
        if !meta.is_dir() {
            return Ok(ToolOutput::error(format!(
                "`{}` 不是目录；用 read_file 读取文件",
                display_path(&ctx.workspace_root, &root)
            )));
        }

        let mut entries: Vec<DirEntryInfo> = Vec::new();
        let mut queue: Vec<(std::path::PathBuf, u64)> = vec![(root.clone(), 1)];
        let mut hit_limit = false;

        while let Some((dir, level)) = queue.pop() {
            if ctx.cancel.is_cancelled() {
                return Err(AgentError::cancelled("cancel token triggered"));
            }
            let mut reader = match tokio::fs::read_dir(&dir).await {
                Ok(r) => r,
                Err(err) => {
                    tracing::warn!(dir = %dir.display(), error = %err, "读取目录失败，跳过");
                    continue;
                }
            };
            let mut level_entries = Vec::new();
            while let Some(entry) = reader.next_entry().await.map_err(|e| {
                AgentError::tool(&self.spec.name, format!("读取目录项失败：{e}")).with_source(e)
            })? {
                let name = entry.file_name().to_string_lossy().into_owned();
                if !include_hidden && name.starts_with('.') {
                    continue;
                }
                let ft = match entry.file_type().await {
                    Ok(ft) => ft,
                    Err(_) => continue,
                };
                let is_symlink = ft.is_symlink();
                // 不跟随符号链接：既防越权逃逸，也避免环
                let is_dir = ft.is_dir();
                let bytes = if ft.is_file() {
                    entry.metadata().await.map(|m| m.len()).unwrap_or(0)
                } else {
                    0
                };
                level_entries.push(DirEntryInfo {
                    rel_path: display_path(&ctx.workspace_root, &entry.path()),
                    is_dir,
                    is_symlink,
                    bytes,
                });
                if is_dir && !is_symlink && level < depth {
                    queue.push((entry.path(), level + 1));
                }
            }
            level_entries.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
            entries.extend(level_entries);
            if entries.len() >= limit {
                hit_limit = true;
                break;
            }
        }

        entries.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
        if entries.len() > limit {
            entries.truncate(limit);
            hit_limit = true;
        }

        let mut body = String::new();
        for e in &entries {
            let kind = if e.is_symlink {
                "link"
            } else if e.is_dir {
                "dir "
            } else {
                "file"
            };
            let size = if e.is_dir || e.is_symlink {
                "-".to_string()
            } else {
                e.bytes.to_string()
            };
            body.push_str(&format!("{kind}\t{size:>10}\t{}\n", e.rel_path));
        }
        if body.is_empty() {
            body.push_str("（空目录）\n");
        }

        let mut out = ToolOutput::ok(body);
        out.metadata.insert(
            "path".into(),
            serde_json::json!(display_path(&ctx.workspace_root, &root)),
        );
        out.metadata
            .insert("entries".into(), serde_json::json!(entries.len()));
        out.metadata
            .insert("depth".into(), serde_json::json!(depth));
        out.metadata
            .insert("limit_hit".into(), serde_json::json!(hit_limit));
        if hit_limit {
            out.metadata.insert(
                "hint".into(),
                serde_json::json!("条目达到上限；提高 limit 或缩小 path 范围"),
            );
            out.truncated = true;
        }

        let artifact = Artifact {
            kind: "dir".into(),
            reference: root.display().to_string(),
            bytes: entries.len() as u64,
        };
        Ok(limit_output(out, self.max_output_chars, Some(artifact)))
    }
}

#[async_trait::async_trait]
impl Tool for ListDirTool {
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
    use std::path::PathBuf;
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
        std::fs::create_dir_all(root.join("sub/deep")).expect("mkdir");
        std::fs::write(root.join("a.txt"), "hello").expect("write");
        std::fs::write(root.join("sub/b.txt"), "world").expect("write");
        std::fs::write(root.join("sub/deep/c.txt"), "deep").expect("write");
        std::fs::write(root.join(".hidden"), "h").expect("write");
    }

    #[tokio::test]
    async fn lists_entries_sorted_with_types_and_sizes() {
        let (_d, root) = temp_root();
        seed(&root);
        let out = ListDirTool::new()
            .call(serde_json::json!({"path": "."}), ctx(&root))
            .await
            .expect("ok");
        assert!(out.content.contains("a.txt"));
        assert!(out.content.contains("sub"));
        assert!(!out.content.contains(".hidden"), "默认不含隐藏项");
        assert!(!out.content.contains("b.txt"), "depth=1 不递归");
        assert_eq!(out.metadata["entries"], 2);
    }

    #[tokio::test]
    async fn depth_and_hidden_options() {
        let (_d, root) = temp_root();
        seed(&root);
        let out = ListDirTool::new()
            .call(
                serde_json::json!({"path": ".", "depth": 3, "include_hidden": true}),
                ctx(&root),
            )
            .await
            .expect("ok");
        assert!(out.content.contains("sub/b.txt"));
        assert!(out.content.contains("sub/deep/c.txt"));
        assert!(out.content.contains(".hidden"));
    }

    #[tokio::test]
    async fn limit_is_enforced_and_marked() {
        let (_d, root) = temp_root();
        for i in 0..20 {
            std::fs::write(root.join(format!("f{i}.txt")), "x").expect("write");
        }
        let out = ListDirTool::new()
            .call(serde_json::json!({"path": ".", "limit": 5}), ctx(&root))
            .await
            .expect("ok");
        assert_eq!(out.metadata["entries"], 5);
        assert_eq!(out.metadata["limit_hit"], true);
        assert!(out.truncated);
    }

    #[tokio::test]
    async fn symlinks_are_listed_but_not_followed() {
        let (_d, root) = temp_root();
        let outside = tempfile::tempdir().expect("outside");
        std::fs::write(outside.path().join("secret.txt"), "s").expect("write");
        std::os::unix::fs::symlink(outside.path(), root.join("link")).expect("symlink");

        let out = ListDirTool::new()
            .call(serde_json::json!({"path": ".", "depth": 3}), ctx(&root))
            .await
            .expect("ok");
        assert!(out.content.contains("link"));
        assert!(
            !out.content.contains("secret.txt"),
            "不得跟随符号链接列出外部内容"
        );
    }

    #[tokio::test]
    async fn empty_dir_is_reported() {
        let (_d, root) = temp_root();
        std::fs::create_dir(root.join("empty")).expect("mkdir");
        let out = ListDirTool::new()
            .call(serde_json::json!({"path": "empty"}), ctx(&root))
            .await
            .expect("ok");
        assert!(out.content.contains("空目录"));
    }

    #[tokio::test]
    async fn file_path_returns_error_output() {
        let (_d, root) = temp_root();
        std::fs::write(root.join("a.txt"), "x").expect("write");
        let out = ListDirTool::new()
            .call(serde_json::json!({"path": "a.txt"}), ctx(&root))
            .await
            .expect("ok");
        assert!(out.is_error);
        assert!(out.content.contains("read_file"));
    }

    #[tokio::test]
    async fn path_boundary_is_enforced() {
        let (_d, root) = temp_root();
        let tool = ListDirTool::new();
        assert!(
            tool.call(serde_json::json!({"path": "../.."}), ctx(&root))
                .await
                .expect_err("穿越")
                .is_permission_denied()
        );
        assert!(
            tool.call(serde_json::json!({"path": "/etc"}), ctx(&root))
                .await
                .expect_err("越界")
                .is_permission_denied()
        );
    }

    #[tokio::test]
    async fn missing_dir_returns_actionable_error() {
        let (_d, root) = temp_root();
        let err = ListDirTool::new()
            .call(serde_json::json!({"path": "nope"}), ctx(&root))
            .await
            .expect_err("不存在");
        assert_eq!(err.sub_code(), "tool.not_found");
        assert!(err.model_message().contains("hint:"));
    }

    #[tokio::test]
    async fn large_listing_is_truncated_with_artifact() {
        let (_d, root) = temp_root();
        for i in 0..500 {
            std::fs::write(root.join(format!("file_{i:04}.txt")), "x").expect("write");
        }
        let out = ListDirTool::new()
            .with_max_output_chars(300)
            .call(serde_json::json!({"path": "."}), ctx(&root))
            .await
            .expect("ok");
        assert!(out.truncated);
        assert_eq!(out.artifacts[0].kind, "dir");
    }

    #[test]
    fn spec_declares_read_only() {
        let spec = ListDirTool::new().spec().clone();
        assert_eq!(spec.side_effect, SideEffect::ReadLocal);
        assert_eq!(spec.risk, RiskLevel::Low);
        assert!(spec.idempotent);
    }
}
