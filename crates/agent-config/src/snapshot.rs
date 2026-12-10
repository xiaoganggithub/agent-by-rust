//! turn 级配置快照与稳定 hash（CFG-05）。
//!
//! 目标：任一 turn 可追溯到「当时生效的完整配置」，评测可按 hash 复现。
//!
//! - [`TurnConfigSnapshot::config_hash`]：完整生效配置的稳定 hash（键序无关）。
//! - [`TurnConfigSnapshot::key_items`]：turn 级关键项（模型、能力矩阵 hash、参数、
//!   上下文/工具/权限/预算、该模型价目），随 `TurnStarted` 事件落盘。
//! - **快照不含任何密钥**：配置树里只有 [`crate::schema::SecretRef`] 引用。
//!
//! 稳定性保证：hash 基于 [`canonical_json`]（对象键按字典序、数组保序），
//! 与 `serde_json` 的 `preserve_order` 特性无关。

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::load::EffectiveConfig;
use crate::providers;
use crate::schema::Config;

/// 快照 schema 版本。
pub const SNAPSHOT_SCHEMA_VERSION: u16 = 1;

/// turn 级配置快照。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnConfigSnapshot {
    pub schema_version: u16,
    /// 完整生效配置的稳定 hash（hex sha256）。
    pub config_hash: String,
    /// turn 级关键项。
    pub key_items: BTreeMap<String, Value>,
    /// 捕获时间（Unix ms，由注入时钟提供）。
    pub captured_ms: i64,
}

impl TurnConfigSnapshot {
    /// 从强类型配置捕获。
    pub fn capture(cfg: &Config, now_ms: i64) -> Self {
        let config_json = serde_json::to_value(cfg).unwrap_or(Value::Null);
        let key_items = key_items(cfg);
        Self {
            schema_version: SNAPSHOT_SCHEMA_VERSION,
            config_hash: stable_hash(&config_json),
            key_items,
            captured_ms: now_ms,
        }
    }

    /// 从生效配置捕获（与 [`Self::capture`] 等价，保留来源信息便于排查）。
    pub fn from_effective(effective: &EffectiveConfig, now_ms: i64) -> Self {
        Self::capture(effective.config(), now_ms)
    }

    pub fn hash(&self) -> &str {
        &self.config_hash
    }

    /// 关键项的稳定 hash（比 `config_hash` 更粗粒度，便于按档位聚合）。
    pub fn key_items_hash(&self) -> String {
        let value = serde_json::to_value(&self.key_items).unwrap_or(Value::Null);
        stable_hash(&value)
    }

    /// 事件负载（随 `TurnStarted` 落盘）。
    pub fn to_payload(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// turn 级关键项。
fn key_items(cfg: &Config) -> BTreeMap<String, Value> {
    let mut items: BTreeMap<String, Value> = BTreeMap::new();
    let resolved = providers::resolve_model(&cfg.llm.provider, &cfg.llm.model);

    items.insert("llm.provider".into(), json(&cfg.llm.provider));
    items.insert("llm.model_requested".into(), json(&cfg.llm.model));
    items.insert(
        "llm.model_canonical".into(),
        json(resolved.as_ref().map(|r| r.canonical).unwrap_or("")),
    );
    items.insert(
        "llm.model_via_alias".into(),
        json(resolved.as_ref().map(|r| r.via_alias).unwrap_or(false)),
    );
    items.insert(
        "llm.base_url".into(),
        json(
            cfg.llm
                .base_url
                .clone()
                .or_else(|| {
                    providers::provider(&cfg.llm.provider).map(|p| {
                        if cfg.llm.strict_tools {
                            p.beta_base_url.clone()
                        } else {
                            p.base_url.clone()
                        }
                    })
                })
                .unwrap_or_default(),
        ),
    );
    items.insert("llm.strict_tools".into(), json(cfg.llm.strict_tools));
    items.insert("llm.thinking".into(), json(cfg.llm.thinking));
    items.insert(
        "llm.sampling".into(),
        serde_json::json!({
            "temperature": cfg.llm.temperature,
            "top_p": cfg.llm.top_p,
            "presence_penalty": cfg.llm.presence_penalty,
            "frequency_penalty": cfg.llm.frequency_penalty,
        }),
    );
    let caps_max_output = resolved
        .as_ref()
        .map(|r| r.facts.capabilities.max_output_tokens)
        .unwrap_or(0);
    items.insert(
        "llm.max_output_tokens".into(),
        json(
            cfg.llm
                .max_output_tokens
                .map(|v| v as usize)
                .unwrap_or(caps_max_output),
        ),
    );
    items.insert("llm.stream".into(), json(cfg.llm.stream));

    if let Some(r) = &resolved {
        let caps_json = serde_json::to_value(&r.facts.capabilities).unwrap_or(Value::Null);
        items.insert("capabilities_hash".into(), json(stable_hash(&caps_json)));
        items.insert("model_snapshot".into(), json(r.facts.snapshot.as_str()));
        items.insert(
            "pricing.model".into(),
            serde_json::json!({
                "model": r.facts.canonical,
                "peak": r.facts.peak,
                "off_peak": r.facts.off_peak,
                "effective_from": r.facts.price_effective_from,
                "placeholder": r.facts.price_is_placeholder,
            }),
        );
    }
    let table = crate::pricing::price_table_for_config(cfg);
    let table_json = serde_json::to_value(&table).unwrap_or(Value::Null);
    items.insert("pricing.table_hash".into(), json(stable_hash(&table_json)));

    items.insert(
        "request".into(),
        serde_json::json!({
            "timeout_ms": cfg.request.timeout_ms,
            "stream_idle_timeout_ms": cfg.request.stream_idle_timeout_ms,
            "max_retries": cfg.request.max_retries,
        }),
    );
    items.insert(
        "limits.max_concurrency".into(),
        json(
            cfg.limits
                .max_concurrency
                .or_else(|| {
                    resolved
                        .as_ref()
                        .map(|r| r.facts.capabilities.max_concurrency)
                })
                .unwrap_or(0),
        ),
    );
    items.insert("limits.budget".into(), json(&cfg.limits.budget));
    items.insert(
        "context".into(),
        serde_json::json!({
            "max_input_tokens": cfg.context.max_input_tokens,
            "reserve_output_tokens": cfg.context.reserve_output_tokens,
            "compaction_trigger_ratio": cfg.context.compaction_trigger_ratio,
            "keep_recent_turns": cfg.context.keep_recent_turns,
            "stable_prefix": cfg.context.stable_prefix,
        }),
    );
    items.insert("tools".into(), json(&cfg.tools));
    items.insert("permissions.mode".into(), json(cfg.permissions.mode));
    let rules_json = serde_json::to_value(&cfg.permissions.rules).unwrap_or(Value::Null);
    items.insert(
        "permissions.rules_hash".into(),
        json(stable_hash(&rules_json)),
    );
    items.insert("telemetry.redaction".into(), json(cfg.telemetry.redaction));

    items
}

fn json<T: Serialize>(value: T) -> Value {
    serde_json::to_value(value).unwrap_or(Value::Null)
}

/// 规范化 JSON 文本：对象键按字典序，数组保序，标量用 serde_json 紧凑表示。
pub fn canonical_json(value: &Value) -> String {
    let mut out = String::new();
    write_canonical(value, &mut out);
    out
}

fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, key) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(key).unwrap_or_else(|_| "\"\"".into()));
                out.push(':');
                if let Some(v) = map.get(*key) {
                    write_canonical(v, out);
                }
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        other => out.push_str(&serde_json::to_string(other).unwrap_or_else(|_| "null".into())),
    }
}

/// 稳定 hash（hex sha256）。
pub fn stable_hash(value: &Value) -> String {
    hash_str(&canonical_json(value))
}

/// 字符串的 hex sha256。
pub fn hash_str(s: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(s.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest.iter() {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_json_sorts_keys() {
        let a: Value = serde_json::json!({"b": 1, "a": {"y": 2, "x": 3}});
        let b: Value = serde_json::json!({"a": {"x": 3, "y": 2}, "b": 1});
        assert_eq!(canonical_json(&a), canonical_json(&b));
        assert_eq!(canonical_json(&a), r#"{"a":{"x":3,"y":2},"b":1}"#);
    }

    #[test]
    fn arrays_keep_order() {
        let a: Value = serde_json::json!([1, 2, 3]);
        let b: Value = serde_json::json!([3, 2, 1]);
        assert_ne!(stable_hash(&a), stable_hash(&b));
    }

    #[test]
    fn hash_is_sha256_hex() {
        let h = hash_str("");
        assert_eq!(h.len(), 64);
        assert_eq!(
            h,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }
}
