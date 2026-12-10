//! 参数预览（PERM-03 / PERM-04 / PERM-06）。
//!
//! 预览是「给用户看的原始参数」，不是模型描述（防注入，PERM-08）。
//! 所有出口（审批提示、事件、审计）都必须过注入的 [`Redactor`]。

use agent_core::event::Redactor;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 默认预览字节上限。
pub const DEFAULT_PREVIEW_MAX_BYTES: usize = 4096;

/// 脱敏 + 截断后的参数预览。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArgumentPreview {
    /// 脱敏（并可能截断）后的文本。
    pub text: String,
    /// 是否被截断。
    pub truncated: bool,
    /// 脱敏后原始渲染的字节数。
    pub original_bytes: usize,
}

impl ArgumentPreview {
    pub fn as_str(&self) -> &str {
        &self.text
    }
}

/// 生成脱敏预览：先结构化脱敏，再对渲染文本二次脱敏，最后按字节上限截断。
pub fn render_preview(
    arguments: &Value,
    redactor: &dyn Redactor,
    max_bytes: usize,
) -> ArgumentPreview {
    let redacted = redacted_arguments(arguments, redactor);
    let rendered = serde_json::to_string_pretty(&redacted).unwrap_or_else(|_| redacted.to_string());
    let text = redactor.redact_str(&rendered);
    let original_bytes = text.len();

    if text.len() <= max_bytes {
        return ArgumentPreview {
            text,
            truncated: false,
            original_bytes,
        };
    }

    let mut out = String::new();
    for ch in text.chars() {
        if out.len() + ch.len_utf8() > max_bytes {
            break;
        }
        out.push(ch);
    }
    out.push_str(&format!("\n…（已截断，完整内容 {original_bytes} 字节）"));
    ArgumentPreview {
        text: out,
        truncated: true,
        original_bytes,
    }
}

/// 结构化脱敏后的参数副本（用于事件负载）。
pub fn redacted_arguments(arguments: &Value, redactor: &dyn Redactor) -> Value {
    let mut value = arguments.clone();
    redactor.redact_value(&mut value);
    value
}

/// 对已有预览文本做防御性再脱敏（调用方可能传入未脱敏文本）。
pub fn redact_text(redactor: &dyn Redactor, text: &str) -> String {
    redactor.redact_str(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Default)]
    struct MaskRedactor;

    impl Redactor for MaskRedactor {
        fn redact_value(&self, value: &mut Value) {
            if let Some(map) = value.as_object_mut() {
                for (k, v) in map.iter_mut() {
                    if k.contains("token") {
                        *v = Value::String("[REDACTED]".into());
                    } else {
                        self.redact_value(v);
                    }
                }
            }
        }

        fn redact_str(&self, s: &str) -> String {
            s.replace("sk-live-123456", "[REDACTED]")
        }
    }

    #[test]
    fn preview_is_redacted_and_keeps_shape() {
        let args = serde_json::json!({"token": "sk-live-123456", "path": "/tmp/a.txt"});
        let p = render_preview(&args, &MaskRedactor, DEFAULT_PREVIEW_MAX_BYTES);
        assert!(!p.text.contains("sk-live-123456"));
        assert!(p.text.contains("[REDACTED]"));
        assert!(p.text.contains("/tmp/a.txt"), "非敏感参数必须保留原文");
        assert!(!p.truncated);
    }

    #[test]
    fn preview_truncates_on_byte_budget() {
        let args = serde_json::json!({"blob": "x".repeat(5000)});
        let p = render_preview(&args, &MaskRedactor, 128);
        assert!(p.truncated);
        assert!(p.text.contains("已截断"));
        assert!(p.original_bytes > 128);
    }
}
