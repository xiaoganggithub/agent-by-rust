//! CTX-03：稳定前缀指纹。
//!
//! DeepSeek 上下文硬盘缓存按**前缀匹配**（从第 0 token 起、64 token 粒度），
//! 命中价约为未命中的 1/50。因此必须能回答两个问题：
//! 1. 本轮前缀是否与上一轮一致（只追加历史时必须一致）；
//! 2. 前缀何时被破坏（system prompt / skill 指令 / 工具定义变化）。
//!
//! 指纹 = `sha256(system_prompt + skill 指令 + 工具定义 JSON)`，字段带长度前缀，
//! 避免 `"ab" + "c"` 与 `"a" + "bc"` 撞指纹。工具定义**顺序敏感**（顺序变化同样破坏前缀缓存）。

use agent_core::traits::tool::ToolSpec;
use sha2::{Digest, Sha256};

/// 指纹域分隔符（升级编码方式时必须变更，避免跨版本误判命中）。
const PREFIX_DOMAIN: &[u8] = b"agent-context/prefix/v1\0";

/// 计算稳定前缀指纹（sha256 hex，64 字符）。
pub fn prefix_fingerprint(
    system_prompt: &str,
    skill_instructions: &[String],
    tools: &[ToolSpec],
) -> String {
    let tools_json = serde_json::to_string(tools).unwrap_or_default();
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(PREFIX_DOMAIN);
    push_field(&mut buf, system_prompt.as_bytes());
    buf.extend_from_slice(&(skill_instructions.len() as u64).to_be_bytes());
    for skill in skill_instructions {
        push_field(&mut buf, skill.as_bytes());
    }
    push_field(&mut buf, tools_json.as_bytes());
    hash_hex(&[&buf])
}

fn push_field(buf: &mut Vec<u8>, data: &[u8]) {
    buf.extend_from_slice(&(data.len() as u64).to_be_bytes());
    buf.extend_from_slice(data);
}

/// sha256 hex（不引入额外依赖）。
pub fn hash_hex(parts: &[&[u8]]) -> String {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part);
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest.iter() {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}
