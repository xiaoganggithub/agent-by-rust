//! `read_file`：按行范围读取工作区内的文本文件（只读，幂等）。
//!
//! L0 进程内隔离：路径边界（[`resolve_path`]）+ 超时（执行器）+ 取消。

use std::path::Path;

use agent_core::error::{AgentError, Result};
use agent_core::traits::tool::{
    Artifact, RiskLevel, SideEffect, Tool, ToolContext, ToolOutput, ToolSource, ToolSpec,
    read_only_spec,
};
use serde_json::Value;
use tokio::io::AsyncReadExt;

use super::{BUILTIN_MAX_OUTPUT_CHARS, display_path, opt_u64, req_str};
use crate::governance::limit_output;
use crate::isolation::resolve_path;

/// 单次最多读取的字节数（超出部分不读入内存，标记字节级截断）。
pub const MAX_READ_BYTES: u64 = 8 * 1024 * 1024;
/// 默认读取行数。
pub const DEFAULT_LIMIT: u64 = 500;
/// 最大读取行数。
pub const MAX_LIMIT: u64 = 2000;

/// 文本解码结果。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedText {
    pub text: String,
    /// `utf-8` / `utf-8-lossy` / `utf-16le` / `utf-16be`。
    pub encoding: &'static str,
    /// 是否出现替换字符（解码有损）。
    pub lossy: bool,
}

/// 编码兜底解码：UTF-8 → UTF-8 lossy → UTF-16（BOM 识别）。
pub fn decode_text(bytes: &[u8]) -> DecodedText {
    // UTF-16 BOM
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xFE {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let text = String::from_utf16_lossy(&units);
        let lossy = text.contains('\u{FFFD}');
        return DecodedText {
            text,
            encoding: "utf-16le",
            lossy,
        };
    }
    if bytes.len() >= 2 && bytes[0] == 0xFE && bytes[1] == 0xFF {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        let text = String::from_utf16_lossy(&units);
        let lossy = text.contains('\u{FFFD}');
        return DecodedText {
            text,
            encoding: "utf-16be",
            lossy,
        };
    }
    // UTF-8 BOM
    let body = if bytes.len() >= 3 && bytes[..3] == [0xEF, 0xBB, 0xBF] {
        &bytes[3..]
    } else {
        bytes
    };
    match std::str::from_utf8(body) {
        Ok(text) => DecodedText {
            text: text.to_string(),
            encoding: "utf-8",
            lossy: false,
        },
        Err(_) => {
            let text = String::from_utf8_lossy(body).into_owned();
            let lossy = text.contains('\u{FFFD}');
            DecodedText {
                text,
                encoding: "utf-8-lossy",
                lossy,
            }
        }
    }
}

/// 判断是否像二进制（含 NUL 且不是 UTF-16）。
fn looks_binary(bytes: &[u8]) -> bool {
    let head = &bytes[..bytes.len().min(4096)];
    if head.len() >= 2 && (head[0] == 0xFF && head[1] == 0xFE || head[0] == 0xFE && head[1] == 0xFF)
    {
        return false;
    }
    head.contains(&0)
}

/// `read_file` 工具。
#[derive(Debug)]
pub struct ReadFileTool {
    spec: ToolSpec,
    max_output_chars: usize,
}

impl Default for ReadFileTool {
    fn default() -> Self {
        Self::new()
    }
}

impl ReadFileTool {
    pub fn new() -> Self {
        let mut spec = read_only_spec(
            "read_file",
            "读取工作区内文本文件的内容（按行范围）。用于查看源码、配置与文档；\
             二进制文件请改用 run_command 处理。",
        );
        spec.parameters = serde_json::json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "description": "工作区内的文件路径（相对工作区根或允许路径内的绝对路径）"
                },
                "offset": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 1,
                    "description": "起始行号（从 1 开始）"
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_LIMIT,
                    "default": DEFAULT_LIMIT,
                    "description": "读取的行数上限"
                }
            },
            "required": ["path"],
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

    /// 覆盖输出字符预算（测试用）。
    pub fn with_max_output_chars(mut self, max: usize) -> Self {
        self.max_output_chars = max;
        self
    }

    async fn execute(&self, args: &Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let raw_path = req_str(args, "path", &self.spec.name)?;
        let offset = opt_u64(args, "offset").unwrap_or(1).max(1);
        let limit = opt_u64(args, "limit")
            .unwrap_or(DEFAULT_LIMIT)
            .min(MAX_LIMIT);

        let path = resolve_path(ctx, Path::new(raw_path))?;
        let meta = tokio::fs::metadata(&path).await.map_err(|e| {
            AgentError::tool(
                &self.spec.name,
                format!("无法读取 `{}`：{e}", path.display()),
            )
            .with_code("tool.not_found")
            .with_hint("先用 list_dir 确认路径存在；注意路径相对工作区根目录")
            .with_source(e)
        })?;
        if meta.is_dir() {
            return Ok(ToolOutput::error(format!(
                "`{}` 是目录，不是文件",
                display_path(&ctx.workspace_root, &path)
            ))
            .truncated(false)
            .with_metadata_hint("用 list_dir 列出目录内容"));
        }

        let file = tokio::fs::File::open(&path).await.map_err(|e| {
            AgentError::tool(
                &self.spec.name,
                format!("打开 `{}` 失败：{e}", path.display()),
            )
            .with_code("tool.io_error")
            .with_source(e)
        })?;
        let mut buf = Vec::new();
        let mut limited = file.take(MAX_READ_BYTES + 1);
        limited.read_to_end(&mut buf).await.map_err(|e| {
            AgentError::tool(&self.spec.name, format!("读取失败：{e}")).with_source(e)
        })?;
        let bytes_truncated = buf.len() as u64 > MAX_READ_BYTES;
        if bytes_truncated {
            buf.truncate(MAX_READ_BYTES as usize);
        }

        if looks_binary(&buf) {
            let mut out = ToolOutput::error(format!(
                "`{}` 看起来是二进制文件（{bytes} 字节），read_file 只处理文本",
                display_path(&ctx.workspace_root, &path),
                bytes = buf.len()
            ));
            out.metadata
                .insert("binary".into(), serde_json::json!(true));
            out.metadata.insert(
                "hint".into(),
                serde_json::json!("用 run_command（如 file/hexdump）或专用工具处理二进制内容"),
            );
            return Ok(out);
        }

        let decoded = decode_text(&buf);
        let lines: Vec<&str> = decoded.text.lines().collect();
        let total_lines = lines.len() as u64;

        if total_lines > 0 && offset > total_lines {
            let mut out =
                ToolOutput::error(format!("起始行 {offset} 超出文件总行数 {total_lines}"));
            out.metadata.insert(
                "hint".into(),
                serde_json::json!(format!("把 offset 调整到 1..={total_lines}")),
            );
            out.metadata
                .insert("total_lines".into(), serde_json::json!(total_lines));
            return Ok(out);
        }

        let start = (offset - 1) as usize;
        let end = (start + limit as usize).min(lines.len());
        let mut body = String::new();
        for (i, line) in lines[start.min(end)..end].iter().enumerate() {
            let lineno = start + i + 1;
            body.push_str(&format!("{lineno:>6}\t{line}\n"));
        }

        let mut out = ToolOutput::ok(body);
        out.metadata.insert(
            "path".into(),
            serde_json::json!(display_path(&ctx.workspace_root, &path)),
        );
        out.metadata
            .insert("total_lines".into(), serde_json::json!(total_lines));
        out.metadata
            .insert("offset".into(), serde_json::json!(offset));
        out.metadata.insert(
            "returned_lines".into(),
            serde_json::json!(end - start.min(end)),
        );
        out.metadata
            .insert("encoding".into(), serde_json::json!(decoded.encoding));
        out.metadata
            .insert("lossy".into(), serde_json::json!(decoded.lossy));
        out.metadata
            .insert("bytes".into(), serde_json::json!(buf.len()));
        if bytes_truncated {
            out.metadata
                .insert("bytes_truncated".into(), serde_json::json!(true));
            out.truncated = true;
        }
        if end < lines.len() {
            out.metadata.insert(
                "hint".into(),
                serde_json::json!(format!(
                    "还有 {} 行未读；用 offset={} 继续读取",
                    lines.len() - end,
                    end + 1
                )),
            );
        }

        let artifact = Artifact {
            kind: "file".into(),
            reference: path.display().to_string(),
            bytes: buf.len() as u64,
        };
        Ok(limit_output(out, self.max_output_chars, Some(artifact)))
    }
}

/// `ToolOutput` 没有 hint 字段，这里用扩展方法把提示塞进 metadata（回灌模型时可见）。
trait WithMetadataHint {
    fn with_metadata_hint(self, hint: &str) -> Self;
}

impl WithMetadataHint for ToolOutput {
    fn with_metadata_hint(mut self, hint: &str) -> Self {
        self.metadata.insert("hint".into(), serde_json::json!(hint));
        self
    }
}

#[async_trait::async_trait]
impl Tool for ReadFileTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(&self, args: Value, ctx: ToolContext) -> Result<ToolOutput> {
        // 必须监听取消：取消后立即返回，资源（文件句柄）随 future 丢弃释放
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
    async fn reads_line_range_with_numbers() {
        let (_d, root) = temp_root();
        std::fs::write(root.join("a.txt"), "l1\nl2\nl3\nl4\n").expect("write");
        let tool = ReadFileTool::new();
        let out = tool
            .call(
                serde_json::json!({"path": "a.txt", "offset": 2, "limit": 2}),
                ctx(&root),
            )
            .await
            .expect("ok");
        assert!(out.content.contains("     2\tl2"));
        assert!(out.content.contains("     3\tl3"));
        assert!(!out.content.contains("l4"));
        assert_eq!(out.metadata["total_lines"], 4);
        assert_eq!(out.metadata["returned_lines"], 2);
        assert!(
            out.metadata["hint"].as_str().is_some(),
            "未读完应给分页提示"
        );
    }

    #[tokio::test]
    async fn default_limit_and_metadata() {
        let (_d, root) = temp_root();
        std::fs::write(root.join("a.txt"), "x\n".repeat(10)).expect("write");
        let out = ReadFileTool::new()
            .call(serde_json::json!({"path": "a.txt"}), ctx(&root))
            .await
            .expect("ok");
        assert_eq!(out.metadata["offset"], 1);
        assert_eq!(out.metadata["returned_lines"], 10);
        assert_eq!(out.metadata["encoding"], "utf-8");
        assert!(!out.truncated);
    }

    #[tokio::test]
    async fn offset_beyond_eof_returns_error_output_with_hint() {
        let (_d, root) = temp_root();
        std::fs::write(root.join("a.txt"), "one\n").expect("write");
        let out = ReadFileTool::new()
            .call(
                serde_json::json!({"path": "a.txt", "offset": 99}),
                ctx(&root),
            )
            .await
            .expect("错误结果也应是 Ok 输出，便于回灌模型");
        assert!(out.is_error);
        assert!(out.metadata["hint"].as_str().is_some());
    }

    #[tokio::test]
    async fn missing_file_returns_actionable_error() {
        let (_d, root) = temp_root();
        let err = ReadFileTool::new()
            .call(serde_json::json!({"path": "nope.txt"}), ctx(&root))
            .await
            .expect_err("不存在");
        assert_eq!(err.sub_code(), "tool.not_found");
        assert!(err.model_message().contains("hint:"));
    }

    #[tokio::test]
    async fn directory_is_rejected_as_error_output() {
        let (_d, root) = temp_root();
        std::fs::create_dir(root.join("sub")).expect("mkdir");
        let out = ReadFileTool::new()
            .call(serde_json::json!({"path": "sub"}), ctx(&root))
            .await
            .expect("ok");
        assert!(out.is_error);
        assert!(out.content.contains("目录"));
    }

    #[tokio::test]
    async fn encoding_fallback_handles_invalid_utf8_and_utf16() {
        let (_d, root) = temp_root();
        // 非法 UTF-8 字节 → lossy 兜底
        std::fs::write(root.join("bad.txt"), [b'a', 0xFF, 0xFE, b'b']).expect("write");
        let out = ReadFileTool::new()
            .call(serde_json::json!({"path": "bad.txt"}), ctx(&root))
            .await
            .expect("ok");
        assert_eq!(out.metadata["encoding"], "utf-8-lossy");

        // UTF-16LE BOM
        let mut bytes = vec![0xFF, 0xFE];
        for u in "你好".encode_utf16() {
            bytes.extend_from_slice(&u.to_le_bytes());
        }
        std::fs::write(root.join("u16.txt"), bytes).expect("write");
        let out = ReadFileTool::new()
            .call(serde_json::json!({"path": "u16.txt"}), ctx(&root))
            .await
            .expect("ok");
        assert_eq!(out.metadata["encoding"], "utf-16le");
        assert!(out.content.contains("你好"));
    }

    #[tokio::test]
    async fn binary_file_is_rejected_as_error_output() {
        let (_d, root) = temp_root();
        std::fs::write(root.join("bin.dat"), [0x00, 0x01, 0x02, 0x00]).expect("write");
        let out = ReadFileTool::new()
            .call(serde_json::json!({"path": "bin.dat"}), ctx(&root))
            .await
            .expect("ok");
        assert!(out.is_error);
        assert_eq!(out.metadata["binary"], true);
    }

    #[tokio::test]
    async fn huge_file_is_truncated_with_artifact() {
        let (_d, root) = temp_root();
        let big = "0123456789abcdef\n".repeat(20_000);
        std::fs::write(root.join("big.txt"), &big).expect("write");
        let out = ReadFileTool::new()
            .with_max_output_chars(400)
            .call(serde_json::json!({"path": "big.txt"}), ctx(&root))
            .await
            .expect("ok");
        assert!(out.truncated, "超大输出必须截断");
        assert!(out.content.chars().count() <= 400);
        assert_eq!(out.artifacts.len(), 1);
        assert_eq!(out.artifacts[0].kind, "file");
        assert!(out.artifacts[0].reference.ends_with("big.txt"));
    }

    #[tokio::test]
    async fn path_traversal_and_absolute_outside_are_denied() {
        let (_d, root) = temp_root();
        let tool = ReadFileTool::new();
        let err = tool
            .call(serde_json::json!({"path": "../../etc/passwd"}), ctx(&root))
            .await
            .expect_err("穿越必须被拒");
        assert!(err.is_permission_denied());

        let err = tool
            .call(serde_json::json!({"path": "/etc/passwd"}), ctx(&root))
            .await
            .expect_err("越界绝对路径必须被拒");
        assert!(err.is_permission_denied());
    }

    #[tokio::test]
    async fn symlink_escape_is_denied() {
        let (_d, root) = temp_root();
        let outside = tempfile::tempdir().expect("outside");
        std::fs::write(outside.path().join("secret.txt"), "secret").expect("write");
        std::os::unix::fs::symlink(outside.path(), root.join("link")).expect("symlink");

        let err = ReadFileTool::new()
            .call(serde_json::json!({"path": "link/secret.txt"}), ctx(&root))
            .await
            .expect_err("符号链接逃逸必须被拒");
        assert!(err.is_permission_denied());
    }

    #[tokio::test]
    async fn cancel_before_call_returns_cancelled() {
        let (_d, root) = temp_root();
        std::fs::write(root.join("a.txt"), "x").expect("write");
        let c = ctx(&root);
        c.cancel.cancel();
        let err = ReadFileTool::new()
            .call(serde_json::json!({"path": "a.txt"}), c)
            .await
            .expect_err("已取消");
        assert!(err.is_cancelled());
    }

    #[test]
    fn spec_declares_read_only_and_idempotent() {
        let spec = ReadFileTool::new().spec().clone();
        assert_eq!(spec.side_effect, SideEffect::ReadLocal);
        assert_eq!(spec.risk, RiskLevel::Low);
        assert!(spec.idempotent);
        assert!(spec.is_read_only());
        assert_eq!(spec.source, ToolSource::Builtin);
        assert_eq!(spec.parameters["required"][0], "path");
    }
}
