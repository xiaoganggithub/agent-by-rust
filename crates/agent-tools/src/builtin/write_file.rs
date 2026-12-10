//! `write_file`：在工作区内写入文本文件（写操作，副作用 `WriteLocal`，非幂等）。
//!
//! 隔离与安全：
//! - 路径边界（含符号链接逃逸）由 [`resolve_path`] 保证；
//! - **原子写**：先写同目录临时文件再 `rename`，中断不会留下半个文件；
//! - 不经过 shell、不执行任何代码（D5 的 L1 子进程隔离针对「执行代码」类工具，
//!   纯文件写不引入进程；权限判定仍走 PERM，默认 Ask）。
//! - 取消：写入前检查令牌；写入过程由执行器的超时/取消兜底。

use std::path::Path;

use agent_core::error::{AgentError, Result};
use agent_core::traits::tool::{
    Artifact, RiskLevel, SideEffect, Tool, ToolContext, ToolOutput, ToolSource, ToolSpec,
    write_spec,
};
use serde_json::Value;

use super::{display_path, opt_bool, req_str};
use crate::isolation::resolve_path;

/// 单次写入的最大字节数（防止模型一次写入撑爆磁盘/上下文）。
pub const MAX_WRITE_BYTES: usize = 4 * 1024 * 1024;

/// `write_file` 工具。
#[derive(Debug)]
pub struct WriteFileTool {
    spec: ToolSpec,
}

impl Default for WriteFileTool {
    fn default() -> Self {
        Self::new()
    }
}

impl WriteFileTool {
    pub fn new() -> Self {
        let mut spec = write_spec(
            "write_file",
            "把文本内容写入工作区内的文件（整文件覆盖）。用于创建或修改源码、配置与文档；\
             需要局部修改时请先 read_file 再整文件写回。",
        );
        spec.parameters = serde_json::json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "description": "目标文件路径（相对工作区根）"
                },
                "content": {
                    "type": "string",
                    "description": "要写入的完整文本内容"
                },
                "create_dirs": {
                    "type": "boolean",
                    "default": false,
                    "description": "父目录不存在时是否自动创建"
                },
                "overwrite": {
                    "type": "boolean",
                    "default": true,
                    "description": "目标已存在时是否允许覆盖"
                }
            },
            "required": ["path", "content"],
            "additionalProperties": false
        });
        spec.side_effect = SideEffect::WriteLocal;
        spec.risk = RiskLevel::Medium;
        spec.idempotent = false;
        spec.source = ToolSource::Builtin;
        Self { spec }
    }

    async fn execute(&self, args: &Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let raw_path = req_str(args, "path", &self.spec.name)?;
        let content = req_str(args, "content", &self.spec.name)?;
        let create_dirs = opt_bool(args, "create_dirs").unwrap_or(false);
        let overwrite = opt_bool(args, "overwrite").unwrap_or(true);

        if content.len() > MAX_WRITE_BYTES {
            return Ok(ToolOutput::error(format!(
                "内容 {bytes} 字节，超过单次写入上限 {MAX_WRITE_BYTES} 字节",
                bytes = content.len()
            ))
            .with_hint_metadata("分多次写入，或用 run_command 追加"));
        }

        let path = resolve_path(ctx, Path::new(raw_path))?;
        let rel = display_path(&ctx.workspace_root, &path);

        let existed = match tokio::fs::symlink_metadata(&path).await {
            Ok(meta) => {
                if meta.is_dir() {
                    return Ok(
                        ToolOutput::error(format!("`{rel}` 是目录，不能当作文件写入"))
                            .with_hint_metadata("改用目录内的具体文件名"),
                    );
                }
                if !overwrite {
                    return Ok(
                        ToolOutput::error(format!("`{rel}` 已存在，且 overwrite=false"))
                            .with_hint_metadata("确认覆盖请传 overwrite=true，或换一个路径"),
                    );
                }
                true
            }
            Err(_) => false,
        };

        if let Some(parent) = path.parent() {
            if !parent.exists() {
                if create_dirs {
                    tokio::fs::create_dir_all(parent).await.map_err(|e| {
                        AgentError::tool(
                            &self.spec.name,
                            format!("创建目录 `{}` 失败：{e}", parent.display()),
                        )
                        .with_code("tool.io_error")
                        .with_source(e)
                    })?;
                } else {
                    return Ok(ToolOutput::error(format!(
                        "父目录 `{}` 不存在",
                        display_path(&ctx.workspace_root, parent)
                    ))
                    .with_hint_metadata("传 create_dirs=true，或先创建目录"));
                }
            }
        }

        if ctx.cancel.is_cancelled() {
            return Err(AgentError::cancelled("cancel token triggered"));
        }

        // 原子写：同目录临时文件 + rename
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "file".to_string());
        let tmp = path.with_file_name(format!(
            ".{file_name}.{}.tmp",
            agent_core::ids::EventId::new()
        ));

        let write_result = async {
            let mut f = tokio::fs::File::create(&tmp).await?;
            tokio::io::AsyncWriteExt::write_all(&mut f, content.as_bytes()).await?;
            f.sync_all().await?;
            drop(f);
            tokio::fs::rename(&tmp, &path).await
        }
        .await;

        if let Err(e) = write_result {
            let _ = tokio::fs::remove_file(&tmp).await;
            return Err(
                AgentError::tool(&self.spec.name, format!("写入 `{rel}` 失败：{e}"))
                    .with_code("tool.io_error")
                    .with_hint("检查目录写权限与磁盘空间")
                    .with_source(e),
            );
        }

        let mut out = ToolOutput::ok(format!(
            "已写入 `{rel}`（{bytes} 字节，{lines} 行）",
            bytes = content.len(),
            lines = content.lines().count()
        ));
        out.metadata.insert("path".into(), serde_json::json!(rel));
        out.metadata
            .insert("bytes".into(), serde_json::json!(content.len()));
        out.metadata
            .insert("created".into(), serde_json::json!(!existed));
        out.metadata
            .insert("overwritten".into(), serde_json::json!(existed));
        out.artifacts.push(Artifact {
            kind: "file".into(),
            reference: path.display().to_string(),
            bytes: content.len() as u64,
        });
        Ok(out)
    }
}

/// 把提示写进 metadata（`ToolOutput` 无 hint 字段）。
trait WithHintMetadata {
    fn with_hint_metadata(self, hint: &str) -> Self;
}

impl WithHintMetadata for ToolOutput {
    fn with_hint_metadata(mut self, hint: &str) -> Self {
        self.metadata.insert("hint".into(), serde_json::json!(hint));
        self
    }
}

#[async_trait::async_trait]
impl Tool for WriteFileTool {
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

    #[tokio::test]
    async fn creates_new_file() {
        let (_d, root) = temp_root();
        let out = WriteFileTool::new()
            .call(
                serde_json::json!({"path": "a.txt", "content": "hello\nworld\n"}),
                ctx(&root),
            )
            .await
            .expect("ok");
        assert!(!out.is_error);
        assert_eq!(out.metadata["created"], true);
        assert_eq!(out.metadata["bytes"], 12);
        assert_eq!(
            std::fs::read_to_string(root.join("a.txt")).expect("read"),
            "hello\nworld\n"
        );
        assert_eq!(out.artifacts[0].kind, "file");
    }

    #[tokio::test]
    async fn overwrites_existing_file_and_reports_it() {
        let (_d, root) = temp_root();
        std::fs::write(root.join("a.txt"), "old").expect("write");
        let out = WriteFileTool::new()
            .call(
                serde_json::json!({"path": "a.txt", "content": "new"}),
                ctx(&root),
            )
            .await
            .expect("ok");
        assert_eq!(out.metadata["overwritten"], true);
        assert_eq!(out.metadata["created"], false);
        assert_eq!(
            std::fs::read_to_string(root.join("a.txt")).expect("read"),
            "new"
        );
    }

    #[tokio::test]
    async fn overwrite_false_refuses_existing_file() {
        let (_d, root) = temp_root();
        std::fs::write(root.join("a.txt"), "old").expect("write");
        let out = WriteFileTool::new()
            .call(
                serde_json::json!({"path": "a.txt", "content": "new", "overwrite": false}),
                ctx(&root),
            )
            .await
            .expect("ok");
        assert!(out.is_error);
        assert!(out.metadata["hint"].as_str().is_some());
        assert_eq!(
            std::fs::read_to_string(root.join("a.txt")).expect("read"),
            "old",
            "不得改动原文件"
        );
    }

    #[tokio::test]
    async fn missing_parent_dir_requires_create_dirs() {
        let (_d, root) = temp_root();
        let out = WriteFileTool::new()
            .call(
                serde_json::json!({"path": "deep/dir/a.txt", "content": "x"}),
                ctx(&root),
            )
            .await
            .expect("ok");
        assert!(out.is_error);
        assert!(!root.join("deep/dir/a.txt").exists());

        let out = WriteFileTool::new()
            .call(
                serde_json::json!({"path": "deep/dir/a.txt", "content": "x", "create_dirs": true}),
                ctx(&root),
            )
            .await
            .expect("ok");
        assert!(!out.is_error);
        assert!(root.join("deep/dir/a.txt").exists());
    }

    #[tokio::test]
    async fn no_temp_file_is_left_behind() {
        let (_d, root) = temp_root();
        WriteFileTool::new()
            .call(
                serde_json::json!({"path": "a.txt", "content": "x"}),
                ctx(&root),
            )
            .await
            .expect("ok");
        let leftovers: Vec<String> = std::fs::read_dir(&root)
            .expect("read_dir")
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with(".tmp"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "原子写不应留下临时文件：{leftovers:?}"
        );
    }

    #[tokio::test]
    async fn path_traversal_and_absolute_outside_are_denied() {
        let (_d, root) = temp_root();
        let tool = WriteFileTool::new();
        assert!(
            tool.call(
                serde_json::json!({"path": "../evil.txt", "content": "x"}),
                ctx(&root)
            )
            .await
            .expect_err("穿越")
            .is_permission_denied()
        );
        assert!(
            tool.call(
                serde_json::json!({"path": "/tmp/evil-outside.txt", "content": "x"}),
                ctx(&root)
            )
            .await
            .expect_err("越界")
            .is_permission_denied()
        );
        assert!(!Path::new("/tmp/evil-outside.txt").exists());
    }

    #[tokio::test]
    async fn symlink_escape_is_denied_for_new_file() {
        let (_d, root) = temp_root();
        let outside = tempfile::tempdir().expect("outside");
        std::os::unix::fs::symlink(outside.path(), root.join("link")).expect("symlink");

        let err = WriteFileTool::new()
            .call(
                serde_json::json!({"path": "link/new.txt", "content": "x"}),
                ctx(&root),
            )
            .await
            .expect_err("符号链接逃逸必须被拒");
        assert!(err.is_permission_denied());
        assert!(!outside.path().join("new.txt").exists());
    }

    #[tokio::test]
    async fn writing_to_directory_path_is_rejected() {
        let (_d, root) = temp_root();
        std::fs::create_dir(root.join("sub")).expect("mkdir");
        let out = WriteFileTool::new()
            .call(
                serde_json::json!({"path": "sub", "content": "x"}),
                ctx(&root),
            )
            .await
            .expect("ok");
        assert!(out.is_error);
    }

    #[tokio::test]
    async fn oversized_content_is_rejected_without_writing() {
        let (_d, root) = temp_root();
        let big = "x".repeat(MAX_WRITE_BYTES + 1);
        let out = WriteFileTool::new()
            .call(
                serde_json::json!({"path": "a.txt", "content": big}),
                ctx(&root),
            )
            .await
            .expect("ok");
        assert!(out.is_error);
        assert!(!root.join("a.txt").exists());
    }

    #[tokio::test]
    async fn cancel_before_call_returns_cancelled() {
        let (_d, root) = temp_root();
        let c = ctx(&root);
        c.cancel.cancel();
        let err = WriteFileTool::new()
            .call(serde_json::json!({"path": "a.txt", "content": "x"}), c)
            .await
            .expect_err("已取消");
        assert!(err.is_cancelled());
        assert!(!root.join("a.txt").exists());
    }

    #[test]
    fn spec_declares_write_side_effect_and_non_idempotent() {
        let spec = WriteFileTool::new().spec().clone();
        assert_eq!(spec.side_effect, SideEffect::WriteLocal);
        assert_eq!(spec.risk, RiskLevel::Medium);
        assert!(!spec.idempotent, "写操作不得声明幂等，否则会被自动重试");
        assert!(
            !spec.is_read_only(),
            "写操作不得被当作只读（D9 会误判 Auto）"
        );
        assert_eq!(spec.parameters["required"][1], "content");
    }
}
