//! 事件录制（JSONL）与重放。
//!
//! - 录制：把 [`AgentEvent`] 逐行写成 JSON（保留 `schema_version`），默认跳过
//!   [`EventKind::persistable`] 为 `false` 的事件（`LlmDelta` 默认不落盘）。
//! - 重放：读 JSONL 还原事件流；**必须容忍未知事件种类**与更高的 `schema_version`，
//!   坏行在宽松模式下跳过并计入 warnings（严格模式返回错误）。
//! - 支持「回放指定 turn」，满足 INF-06「一条命令可回放指定 turn 的完整交互」。

use std::fmt;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use agent_core::error::{AgentError, Result};
use agent_core::event::{AgentEvent, EVENT_SCHEMA_VERSION, EventSink, EventSubscriber, Redactor};
use agent_core::ids::TurnId;

/// 录制选项。
#[derive(Clone)]
pub struct RecordOptions {
    /// 是否跳过不可落盘的事件（`LlmDelta`）。
    pub skip_non_persistable: bool,
    /// 落盘前脱敏。
    pub redactor: Option<Arc<dyn Redactor>>,
    /// 单条事件 payload 序列化后的字节上限；超限不写原文，改为截断标记（合规 + 防日志膨胀）。
    /// `None` 表示不限制。
    pub max_payload_bytes: Option<usize>,
}

impl fmt::Debug for RecordOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RecordOptions")
            .field("skip_non_persistable", &self.skip_non_persistable)
            .field("redactor", &self.redactor.is_some())
            .field("max_payload_bytes", &self.max_payload_bytes)
            .finish()
    }
}

impl Default for RecordOptions {
    fn default() -> Self {
        Self {
            skip_non_persistable: true,
            redactor: None,
            max_payload_bytes: None,
        }
    }
}

impl RecordOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn keep_non_persistable(mut self) -> Self {
        self.skip_non_persistable = false;
        self
    }

    pub fn redactor(mut self, redactor: Arc<dyn Redactor>) -> Self {
        self.redactor = Some(redactor);
        self
    }

    /// 限制单条 payload 大小：超限的原文不落盘，只保留截断标记（合规要求）。
    pub fn max_payload_bytes(mut self, max: usize) -> Self {
        self.max_payload_bytes = Some(max);
        self
    }
}

/// 事件录制器：既是 [`EventSink`] 也是 [`EventSubscriber`]。
pub struct EventRecorder {
    writer: Mutex<Box<dyn Write + Send>>,
    opts: RecordOptions,
    written: AtomicU64,
    filtered: AtomicU64,
    errors: AtomicU64,
    last_error: Mutex<Option<String>>,
}

impl fmt::Debug for EventRecorder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EventRecorder")
            .field("opts", &self.opts)
            .field("written", &self.written())
            .field("filtered", &self.filtered())
            .field("errors", &self.errors())
            .finish()
    }
}

impl EventRecorder {
    pub fn new(writer: impl Write + Send + 'static) -> Self {
        Self::with_options(writer, RecordOptions::default())
    }

    pub fn with_options(writer: impl Write + Send + 'static, opts: RecordOptions) -> Self {
        Self {
            writer: Mutex::new(Box::new(writer)),
            opts,
            written: AtomicU64::new(0),
            filtered: AtomicU64::new(0),
            errors: AtomicU64::new(0),
            last_error: Mutex::new(None),
        }
    }

    /// 录制到文件（覆盖写）。
    pub fn to_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::to_file_with(path, RecordOptions::default())
    }

    pub fn to_file_with(path: impl AsRef<Path>, opts: RecordOptions) -> Result<Self> {
        let file = std::fs::File::create(path.as_ref()).map_err(|e| {
            AgentError::internal(format!("无法创建录制文件 {:?}：{e}", path.as_ref()))
                .with_source(e)
        })?;
        Ok(Self::with_options(std::io::BufWriter::new(file), opts))
    }

    /// 录制到内存缓冲，返回录制器与共享缓冲。
    pub fn in_memory() -> (Self, Arc<Mutex<Vec<u8>>>) {
        Self::in_memory_with(RecordOptions::default())
    }

    /// 录制到内存缓冲（自定义选项）。
    pub fn in_memory_with(opts: RecordOptions) -> (Self, Arc<Mutex<Vec<u8>>>) {
        let buf = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&buf);
        struct Shared(Arc<Mutex<Vec<u8>>>);
        impl Write for Shared {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        (Self::with_options(Shared(sink), opts), buf)
    }

    pub fn written(&self) -> u64 {
        self.written.load(Ordering::Relaxed)
    }

    pub fn filtered(&self) -> u64 {
        self.filtered.load(Ordering::Relaxed)
    }

    pub fn errors(&self) -> u64 {
        self.errors.load(Ordering::Relaxed)
    }

    pub fn last_error(&self) -> Option<String> {
        self.last_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn flush(&self) -> Result<()> {
        let mut guard = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .flush()
            .map_err(|e| AgentError::internal(format!("刷新录制缓冲失败：{e}")).with_source(e))
    }

    fn write_line(&self, mut event: AgentEvent) {
        if self.opts.skip_non_persistable && !event.kind.persistable() {
            self.filtered.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if let Some(redactor) = &self.opts.redactor {
            redactor.redact_value(&mut event.payload);
        }
        // 单条 payload 超限时只记录截断标记，不落原文：
        // 防止日志膨胀，也避免 prompt / 工具结果里的敏感内容长期留存。
        if let Some(max) = self.opts.max_payload_bytes {
            if let Ok(encoded) = serde_json::to_string(&event.payload)
                && encoded.len() > max
            {
                event.payload = serde_json::json!({
                    "__truncated__": true,
                    "original_bytes": encoded.len(),
                    "limit_bytes": max,
                });
            }
        }
        match event_to_line(&event) {
            Ok(line) => {
                let mut guard = self.writer.lock().unwrap_or_else(|e| e.into_inner());
                match guard
                    .write_all(line.as_bytes())
                    .and_then(|()| guard.write_all(b"\n"))
                {
                    Ok(()) => {
                        self.written.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(e) => self.record_error(format!("写录制行失败：{e}")),
                }
            }
            Err(e) => self.record_error(e.to_string()),
        }
    }

    fn record_error(&self, message: String) {
        self.errors.fetch_add(1, Ordering::Relaxed);
        *self.last_error.lock().unwrap_or_else(|e| e.into_inner()) = Some(message);
    }
}

impl EventSink for EventRecorder {
    fn emit(&self, event: AgentEvent) {
        self.write_line(event);
    }
}

#[async_trait::async_trait]
impl EventSubscriber for EventRecorder {
    async fn on_event(&self, event: &AgentEvent) {
        self.write_line(event.clone());
    }
}

/// 单条事件 → JSONL 行（不含换行）。
pub fn event_to_line(event: &AgentEvent) -> Result<String> {
    serde_json::to_string(event)
        .map_err(|e| AgentError::internal(format!("事件序列化失败：{e}")).with_source(e))
}

/// 事件序列 → JSONL 文本。
pub fn events_to_jsonl(events: &[AgentEvent]) -> Result<String> {
    let mut out = String::new();
    for e in events {
        out.push_str(&event_to_line(e)?);
        out.push('\n');
    }
    Ok(out)
}

/// 重放选项。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplayOptions {
    /// 严格模式：坏行直接报错（默认宽松：跳过并记 warning）。
    pub strict: bool,
    /// 只重放该 turn（`None` 表示全部）。
    pub turn: Option<TurnId>,
}

impl Default for ReplayOptions {
    fn default() -> Self {
        Self {
            strict: false,
            turn: None,
        }
    }
}

impl ReplayOptions {
    pub fn strict(mut self) -> Self {
        self.strict = true;
        self
    }

    pub fn turn(mut self, turn: TurnId) -> Self {
        self.turn = Some(turn);
        self
    }
}

/// 重放结果。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Replayed {
    pub events: Vec<AgentEvent>,
    /// 非致命问题（坏行、被过滤的事件、更高的 schema 版本）。
    pub warnings: Vec<String>,
    /// 观察到的最大 `schema_version`。
    pub max_schema_version: u16,
}

impl Replayed {
    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }
}

/// 重放器。
#[derive(Debug, Clone, Copy, Default)]
pub struct EventReplayer {
    opts: ReplayOptions,
}

impl EventReplayer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_options(opts: ReplayOptions) -> Self {
        Self { opts }
    }

    /// 从任意 `BufRead` 重放。
    pub fn from_reader(&self, reader: impl BufRead) -> Result<Replayed> {
        let mut out = Replayed::default();
        for (line_no, line) in reader.lines().enumerate() {
            let line = match line {
                Ok(l) => l,
                Err(e) => {
                    if self.opts.strict {
                        return Err(AgentError::internal(format!(
                            "读取 JSONL 第 {} 行失败：{e}",
                            line_no + 1
                        ))
                        .with_source(e));
                    }
                    out.warnings
                        .push(format!("第 {} 行读取失败：{e}", line_no + 1));
                    continue;
                }
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<AgentEvent>(trimmed) {
                Ok(event) => {
                    if event.schema_version > EVENT_SCHEMA_VERSION {
                        out.warnings.push(format!(
                            "第 {} 行 schema_version={} 高于当前 {}，按兼容模式继续",
                            line_no + 1,
                            event.schema_version,
                            EVENT_SCHEMA_VERSION
                        ));
                    }
                    out.max_schema_version = out.max_schema_version.max(event.schema_version);
                    if let Some(turn) = self.opts.turn
                        && event.ctx.turn_id != Some(turn)
                    {
                        continue;
                    }
                    out.events.push(event);
                }
                Err(e) => {
                    if self.opts.strict {
                        return Err(AgentError::invalid_argument(
                            format!("jsonl[{}]", line_no + 1),
                            format!("事件反序列化失败：{e}"),
                        ));
                    }
                    out.warnings
                        .push(format!("第 {} 行无法解析，已跳过：{e}", line_no + 1));
                }
            }
        }
        Ok(out)
    }

    pub fn from_str(&self, text: &str) -> Result<Replayed> {
        self.from_reader(BufReader::new(text.as_bytes()))
    }

    pub fn from_file(&self, path: impl AsRef<Path>) -> Result<Replayed> {
        let file = std::fs::File::open(path.as_ref()).map_err(|e| {
            AgentError::internal(format!("无法打开 JSONL {:?}：{e}", path.as_ref())).with_source(e)
        })?;
        self.from_reader(BufReader::new(file))
    }

    /// 重放并把事件按序交给 sink，返回转发条数。
    pub fn replay_to(&self, reader: impl BufRead, sink: &dyn EventSink) -> Result<usize> {
        let replayed = self.from_reader(reader)?;
        for event in &replayed.events {
            sink.emit(event.clone());
        }
        Ok(replayed.events.len())
    }

    /// 重放文件到 sink。
    pub fn replay_file_to(&self, path: impl AsRef<Path>, sink: &dyn EventSink) -> Result<usize> {
        let file = std::fs::File::open(path.as_ref()).map_err(|e| {
            AgentError::internal(format!("无法打开 JSONL {:?}：{e}", path.as_ref())).with_source(e)
        })?;
        self.replay_to(BufReader::new(file), sink)
    }
}

/// 便捷：回放指定 turn（`None` 为全部）到 sink。
pub fn replay_turn_file(
    path: impl AsRef<Path>,
    turn: Option<TurnId>,
    sink: &dyn EventSink,
) -> Result<usize> {
    let mut opts = ReplayOptions::default();
    opts.turn = turn;
    EventReplayer::with_options(opts).replay_file_to(path, sink)
}

/// 便捷：读文件得到事件序列。
pub fn load_events(path: impl AsRef<Path>) -> Result<Vec<AgentEvent>> {
    Ok(EventReplayer::new().from_file(path)?.events)
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::event::EventKind;
    use serde_json::json;

    fn sample_events() -> Vec<AgentEvent> {
        let turn = TurnId::new();
        vec![
            AgentEvent::builder(EventKind::TurnStarted)
                .turn(turn)
                .payload(json!({"user_input": "hi"}))
                .build(1_000),
            AgentEvent::builder(EventKind::LlmDelta)
                .turn(turn)
                .payload(json!({"content": "a"}))
                .build(1_010),
            AgentEvent::builder(EventKind::ToolCallStarted)
                .turn(turn)
                .tool_call("call_1")
                .payload(json!({"tool": "read_file"}))
                .build(1_020),
            AgentEvent::builder(EventKind::TurnFinished)
                .turn(turn)
                .payload(json!({"stop_reason": "final_answer"}))
                .build(1_030),
        ]
    }

    #[test]
    fn recorder_skips_llm_delta_by_default() {
        let (rec, buf) = EventRecorder::in_memory();
        for e in sample_events() {
            rec.emit(e);
        }
        rec.flush().expect("flush");
        assert_eq!(rec.written(), 3);
        assert_eq!(rec.filtered(), 1);
        let text =
            String::from_utf8(buf.lock().unwrap_or_else(|e| e.into_inner()).clone()).expect("utf8");
        assert_eq!(text.lines().count(), 3);
        assert!(!text.contains("llm_delta"));
    }

    #[test]
    fn recorder_can_keep_llm_delta() {
        let (rec, _buf) =
            EventRecorder::in_memory_with(RecordOptions::new().keep_non_persistable());
        for e in sample_events() {
            rec.emit(e);
        }
        assert_eq!(rec.written(), 4);
        assert_eq!(rec.filtered(), 0);
    }

    #[test]
    fn roundtrip_is_lossless() {
        let events = sample_events();
        let jsonl = events_to_jsonl(&events).expect("to jsonl");
        let replayed = EventReplayer::new().from_str(&jsonl).expect("replay");
        assert_eq!(replayed.events, events);
        assert!(replayed.warnings.is_empty());
        assert_eq!(replayed.max_schema_version, EVENT_SCHEMA_VERSION);
    }

    #[test]
    fn unknown_event_kind_and_future_schema_are_tolerated() {
        let turn = TurnId::new();
        let known = event_to_line(
            &AgentEvent::builder(EventKind::TurnStarted)
                .turn(turn)
                .build(1),
        )
        .expect("line");
        let unknown = json!({
            "schema_version": 99,
            "event_id": agent_core::ids::EventId::new().to_string(),
            "ts_ms": 2,
            "kind": "some_future_kind",
            "turn_id": turn.to_string(),
            "payload": { "x": 1 }
        })
        .to_string();
        let text = format!("{known}\n{unknown}\nnot json at all\n\n");
        let replayed = EventReplayer::new().from_str(&text).expect("lenient");
        assert_eq!(replayed.events.len(), 2);
        assert_eq!(
            replayed.events[1].kind,
            EventKind::Other("some_future_kind".into())
        );
        assert_eq!(replayed.max_schema_version, 99);
        assert_eq!(replayed.warnings.len(), 2, "高版本 + 坏行");
    }

    #[test]
    fn strict_mode_rejects_bad_lines() {
        let err = EventReplayer::with_options(ReplayOptions::default().strict())
            .from_str("{\"broken\":true}\n")
            .expect_err("strict must fail");
        assert_eq!(err.code(), "invalid_argument");
    }

    #[test]
    fn turn_filter_selects_a_single_turn() {
        let a = TurnId::new();
        let b = TurnId::new();
        let events = vec![
            AgentEvent::builder(EventKind::TurnStarted).turn(a).build(1),
            AgentEvent::builder(EventKind::TurnStarted).turn(b).build(2),
            AgentEvent::builder(EventKind::TurnFinished)
                .turn(a)
                .build(3),
        ];
        let jsonl = events_to_jsonl(&events).expect("jsonl");
        let replayed = EventReplayer::with_options(ReplayOptions::default().turn(a))
            .from_str(&jsonl)
            .expect("replay");
        assert_eq!(replayed.events.len(), 2);
        assert!(replayed.events.iter().all(|e| e.ctx.turn_id == Some(a)));
    }

    #[test]
    fn replay_to_sink_forwards_in_order() {
        struct Collect(Mutex<Vec<EventKind>>);
        impl EventSink for Collect {
            fn emit(&self, event: AgentEvent) {
                self.0
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(event.kind);
            }
        }
        let jsonl = events_to_jsonl(&sample_events()).expect("jsonl");
        let sink = Collect(Mutex::new(Vec::new()));
        let n = EventReplayer::new()
            .replay_to(BufReader::new(jsonl.as_bytes()), &sink)
            .expect("replay");
        assert_eq!(n, 4);
        let kinds = sink.0.lock().unwrap_or_else(|e| e.into_inner()).clone();
        assert_eq!(kinds[0], EventKind::TurnStarted);
        assert_eq!(kinds[3], EventKind::TurnFinished);
    }

    #[test]
    fn recorder_applies_redactor_before_persisting() {
        struct Mask;
        impl Redactor for Mask {
            fn redact_value(&self, value: &mut serde_json::Value) {
                if let Some(obj) = value.as_object_mut()
                    && let Some(v) = obj.get_mut("api_key")
                {
                    *v = json!("***");
                }
            }
            fn redact_str(&self, _s: &str) -> String {
                "***".into()
            }
        }
        let (rec, buf) =
            EventRecorder::in_memory_with(RecordOptions::new().redactor(Arc::new(Mask)));
        rec.emit(
            AgentEvent::builder(EventKind::LlmRequestStarted)
                .payload(json!({"api_key": "sk-secret"}))
                .build(1),
        );
        let text =
            String::from_utf8(buf.lock().unwrap_or_else(|e| e.into_inner()).clone()).expect("utf8");
        assert!(!text.contains("sk-secret"), "密钥不得落盘");
        assert!(text.contains("***"));
    }

    #[test]
    fn recorder_reports_write_errors_without_panicking() {
        struct Broken;
        impl Write for Broken {
            fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("disk full"))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let rec = EventRecorder::new(Broken);
        rec.emit(AgentEvent::builder(EventKind::TurnStarted).build(1));
        assert_eq!(rec.errors(), 1);
        assert!(rec.last_error().is_some());
    }
}
