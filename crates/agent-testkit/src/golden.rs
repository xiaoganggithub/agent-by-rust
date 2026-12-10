//! Golden transcript 格式与 `insta` 快照辅助。
//!
//! 事件里天然带有易变字段（ULID、时间戳、耗时）。直接对事件做快照必然 flaky，
//! 因此 [`Transcript::normalized`] 会：把 ID 换成确定性占位、把时间戳换成相对偏移、
//! 并把 payload 中的易变键替换为固定值。

use std::collections::BTreeMap;
use std::path::Path;
use std::str::FromStr;

use agent_core::error::{AgentError, Result};
use agent_core::event::{AgentEvent, EVENT_SCHEMA_VERSION};
use agent_core::ids::{EventId, StepId, TaskId, TraceId, TurnId};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 默认需要抹掉的 payload 键。
pub const DEFAULT_SCRUB_KEYS: &[&str] = &[
    "ts_ms",
    "duration_ms",
    "elapsed_ms",
    "latency_ms",
    "request_id",
    "trace_id",
    "event_id",
    "uuid",
    "nonce",
];

/// 归一化选项。
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizeOptions {
    /// 把 ID 换成确定性占位。
    pub deterministic_ids: bool,
    /// 把 `ts_ms` 换成相对首条事件的偏移。
    pub relative_timestamps: bool,
    /// 需要抹掉的 payload 键。
    pub scrub_keys: Vec<String>,
    /// 抹掉后的替换值。
    pub scrub_replacement: Value,
}

impl Default for NormalizeOptions {
    fn default() -> Self {
        Self {
            deterministic_ids: true,
            relative_timestamps: true,
            scrub_keys: DEFAULT_SCRUB_KEYS.iter().map(|s| s.to_string()).collect(),
            scrub_replacement: Value::Null,
        }
    }
}

impl NormalizeOptions {
    pub fn no_scrub(mut self) -> Self {
        self.scrub_keys.clear();
        self
    }

    pub fn keep_ids(mut self) -> Self {
        self.deterministic_ids = false;
        self
    }

    pub fn absolute_timestamps(mut self) -> Self {
        self.relative_timestamps = false;
        self
    }

    pub fn scrub_key(mut self, key: impl Into<String>) -> Self {
        self.scrub_keys.push(key.into());
        self
    }

    pub fn scrub_replacement(mut self, value: Value) -> Self {
        self.scrub_replacement = value;
        self
    }
}

/// 一次 turn 的完整交互记录。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Transcript {
    pub schema_version: u16,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<TurnId>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
    pub events: Vec<AgentEvent>,
}

impl Transcript {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            schema_version: EVENT_SCHEMA_VERSION,
            name: name.into(),
            turn_id: None,
            metadata: BTreeMap::new(),
            events: Vec::new(),
        }
    }

    pub fn from_events(name: impl Into<String>, events: Vec<AgentEvent>) -> Self {
        let turn_id = events.iter().find_map(|e| e.ctx.turn_id);
        Self {
            schema_version: EVENT_SCHEMA_VERSION,
            name: name.into(),
            turn_id,
            metadata: BTreeMap::new(),
            events,
        }
    }

    pub fn with_metadata(mut self, key: impl Into<String>, value: Value) -> Self {
        self.metadata.insert(key.into(), value);
        self
    }

    pub fn push(&mut self, event: AgentEvent) {
        self.events.push(event);
    }

    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// 落盘（pretty JSON，便于 code review）。
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let text = self.to_json()?;
        std::fs::write(path.as_ref(), text).map_err(|e| {
            AgentError::internal(format!("无法写入 transcript {:?}：{e}", path.as_ref()))
                .with_source(e)
        })
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let text = std::fs::read_to_string(path.as_ref()).map_err(|e| {
            AgentError::internal(format!("无法读取 transcript {:?}：{e}", path.as_ref()))
                .with_source(e)
        })?;
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let t: Self = serde_json::from_str(text).map_err(|e| {
            AgentError::invalid_argument("transcript", format!("解析失败：{e}")).with_source(e)
        })?;
        if t.schema_version > EVENT_SCHEMA_VERSION {
            return Err(AgentError::invalid_argument(
                "transcript.schema_version",
                format!(
                    "transcript 版本 {} 高于当前支持的 {}",
                    t.schema_version, EVENT_SCHEMA_VERSION
                ),
            ));
        }
        Ok(t)
    }

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| AgentError::internal(format!("transcript 序列化失败：{e}")).with_source(e))
    }

    /// 归一化后的 transcript（用于快照/对比）。
    pub fn normalized(&self) -> Self {
        self.normalized_with(&NormalizeOptions::default())
    }

    pub fn normalized_with(&self, opts: &NormalizeOptions) -> Self {
        let mut id_map: BTreeMap<String, u64> = BTreeMap::new();
        let mut next_seq = 0u64;
        let base_ts = self.events.first().map(|e| e.ts_ms).unwrap_or(0);

        let mut events = Vec::with_capacity(self.events.len());
        for e in self.events.iter() {
            let mut e = e.clone();
            if opts.relative_timestamps {
                e.ts_ms = e.ts_ms.saturating_sub(base_ts);
            }
            if opts.deterministic_ids {
                let seq = *id_map.entry(e.event_id.to_string()).or_insert_with(|| {
                    let s = next_seq;
                    next_seq += 1;
                    s
                });
                e.event_id = deterministic_event_id(seq);

                if let Some(t) = e.ctx.trace_id {
                    let s = *id_map.entry(t.to_string()).or_insert_with(|| {
                        let s = next_seq;
                        next_seq += 1;
                        s
                    });
                    e.ctx.trace_id = Some(deterministic_trace_id(s));
                }
                if let Some(t) = e.ctx.turn_id {
                    let s = *id_map.entry(t.to_string()).or_insert_with(|| {
                        let s = next_seq;
                        next_seq += 1;
                        s
                    });
                    e.ctx.turn_id = Some(deterministic_turn_id(s));
                }
                if let Some(t) = e.ctx.task_id {
                    let s = *id_map.entry(t.to_string()).or_insert_with(|| {
                        let s = next_seq;
                        next_seq += 1;
                        s
                    });
                    e.ctx.task_id = Some(deterministic_task_id(s));
                }
                if let Some(t) = e.ctx.step_id {
                    let s = *id_map.entry(t.to_string()).or_insert_with(|| {
                        let s = next_seq;
                        next_seq += 1;
                        s
                    });
                    e.ctx.step_id = Some(deterministic_step_id(s));
                }
            }
            scrub(&mut e.payload, &opts.scrub_keys, &opts.scrub_replacement);
            events.push(e);
        }

        Self {
            schema_version: self.schema_version,
            name: self.name.clone(),
            turn_id: if opts.deterministic_ids {
                None
            } else {
                self.turn_id
            },
            metadata: self.metadata.clone(),
            events,
        }
    }

    pub fn normalized_json(&self) -> Result<String> {
        self.normalized().to_json()
    }

    /// 与另一份 transcript 的差异描述（按事件序号比较种类与 payload）。
    pub fn diff(&self, other: &Transcript) -> Vec<String> {
        let mut out = Vec::new();
        if self.events.len() != other.events.len() {
            out.push(format!(
                "事件数量不同：{} vs {}",
                self.events.len(),
                other.events.len()
            ));
        }
        for (i, (a, b)) in self.events.iter().zip(other.events.iter()).enumerate() {
            if a.kind != b.kind {
                out.push(format!(
                    "events[{i}].kind 不同：{:?} vs {:?}",
                    a.kind, b.kind
                ));
            }
            if a.payload != b.payload {
                out.push(format!(
                    "events[{i}].payload 不同：{} vs {}",
                    a.payload, b.payload
                ));
            }
        }
        out
    }
}

/// 确定性 ULID 字符串：时间部分全 0，随机部分编码序号。
fn deterministic_ulid(seq: u64) -> String {
    const ALPHABET: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
    let mut s = String::with_capacity(26);
    for _ in 0..10 {
        s.push('0');
    }
    let mut v = seq.saturating_add(1);
    let mut chars = [b'0'; 16];
    for i in (0..16).rev() {
        chars[i] = ALPHABET[(v & 31) as usize];
        v >>= 5;
    }
    for c in chars {
        s.push(c as char);
    }
    s
}

fn deterministic_event_id(seq: u64) -> EventId {
    EventId::from_str(&deterministic_ulid(seq)).unwrap_or_default()
}

fn deterministic_trace_id(seq: u64) -> TraceId {
    TraceId::from_str(&deterministic_ulid(seq)).unwrap_or_default()
}

fn deterministic_turn_id(seq: u64) -> TurnId {
    TurnId::from_str(&deterministic_ulid(seq)).unwrap_or_default()
}

fn deterministic_task_id(seq: u64) -> TaskId {
    TaskId::from_str(&deterministic_ulid(seq)).unwrap_or_default()
}

fn deterministic_step_id(seq: u64) -> StepId {
    StepId::from_str(&deterministic_ulid(seq)).unwrap_or_default()
}

fn scrub(value: &mut Value, keys: &[String], replacement: &Value) {
    match value {
        Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                if keys.iter().any(|key| key == k) {
                    *v = replacement.clone();
                } else {
                    scrub(v, keys, replacement);
                }
            }
        }
        Value::Array(items) => {
            for item in items.iter_mut() {
                scrub(item, keys, replacement);
            }
        }
        _ => {}
    }
}

/// 对归一化后的 transcript 做 `insta` 快照断言。
pub fn assert_transcript_snapshot(name: &str, transcript: &Transcript) {
    let json = transcript
        .normalized_json()
        .unwrap_or_else(|e| format!("{{\"error\": \"{e}\"}}"));
    insta::assert_snapshot!(name.to_string(), json);
}

/// 对事件序列做 `insta` 快照断言（自动包成 transcript 并归一化）。
pub fn assert_events_snapshot(name: &str, events: &[AgentEvent]) {
    let transcript = Transcript::from_events(name, events.to_vec());
    assert_transcript_snapshot(name, &transcript);
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::event::EventKind;
    use serde_json::json;

    fn transcript() -> Transcript {
        let turn = TurnId::new();
        Transcript::from_events(
            "demo",
            vec![
                AgentEvent::builder(EventKind::TurnStarted)
                    .trace(TraceId::new())
                    .turn(turn)
                    .payload(json!({"user_input": "hi", "ts_ms": 1}))
                    .build(1_000),
                AgentEvent::builder(EventKind::ToolCallFinished)
                    .turn(turn)
                    .tool_call("call_1")
                    .payload(json!({"tool": "read_file", "duration_ms": 42}))
                    .build(1_050),
            ],
        )
    }

    #[test]
    fn normalization_is_stable_across_runs() {
        let a = transcript().normalized_json().expect("json");
        let b = transcript().normalized_json().expect("json");
        assert_eq!(a, b, "归一化后必须完全一致");
        assert!(a.contains("\"duration_ms\": null"), "易变键应被抹掉");
        assert!(a.contains("\"ts_ms\": 50"), "时间戳应变为相对偏移");
    }

    #[test]
    fn normalization_preserves_meaningful_payload() {
        let n = transcript().normalized();
        assert_eq!(n.events[0].payload["user_input"], "hi");
        assert_eq!(n.events[1].payload["tool"], "read_file");
        assert_eq!(n.events[1].ctx.tool_call_id.as_deref(), Some("call_1"));
    }

    #[test]
    fn json_roundtrip_and_save_load() {
        let t = transcript();
        let json_text = t.to_json().expect("json");
        let back = Transcript::from_json(&json_text).expect("parse");
        assert_eq!(back, t);

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("t.json");
        t.save(&path).expect("save");
        assert_eq!(Transcript::load(&path).expect("load"), t);
    }

    #[test]
    fn future_schema_version_is_rejected() {
        let mut t = transcript();
        t.schema_version = EVENT_SCHEMA_VERSION + 1;
        let text = t.to_json().expect("json");
        let err = Transcript::from_json(&text).expect_err("must reject");
        assert_eq!(err.code(), "invalid_argument");
    }

    #[test]
    fn diff_reports_kind_and_payload_changes() {
        let a = transcript();
        let mut b = a.clone();
        b.events[1].payload = json!({"tool": "write_file"});
        let d = a.diff(&b);
        assert_eq!(d.len(), 1);
        assert!(d[0].contains("payload"));

        let mut c = a.clone();
        c.events.pop();
        assert!(a.diff(&c).iter().any(|s| s.contains("事件数量不同")));
    }

    #[test]
    fn deterministic_ids_are_parseable_ulids() {
        let id = deterministic_event_id(0);
        assert_eq!(id.to_string().len(), 26);
        assert_ne!(deterministic_event_id(0), deterministic_event_id(1));
    }

    #[test]
    fn scrub_reaches_nested_values() {
        let mut v = json!({"a": {"duration_ms": 5, "keep": 1}, "list": [{"ts_ms": 2}]});
        scrub(
            &mut v,
            &["duration_ms".to_string(), "ts_ms".to_string()],
            &Value::Null,
        );
        assert_eq!(v["a"]["duration_ms"], Value::Null);
        assert_eq!(v["a"]["keep"], 1);
        assert_eq!(v["list"][0]["ts_ms"], Value::Null);
    }
}
