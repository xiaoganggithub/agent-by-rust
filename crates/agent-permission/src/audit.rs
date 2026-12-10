//! append-only 审计日志（PERM-06）。
//!
//! - 每次询问 / 决策 / 审批 / 策略变更都落一条 JSONL，**只追加不覆盖**；
//! - 记录在写入前统一过 [`Redactor`]（密钥/令牌不得落盘）；
//! - 支持按工具 / 会话 / 时间 / 种类检索导出。

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use agent_core::error::{AgentError, Result};
use agent_core::event::Redactor;
use agent_core::ids::Clock;
use agent_core::traits::permission::{DecisionSource, PermissionDecision};
use agent_core::traits::tool::{RiskLevel, SideEffect};
use serde::{Deserialize, Serialize};

/// 审计记录种类。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditKind {
    PermissionAsked,
    PermissionDecided,
    ApprovalRecorded,
    PolicyChanged,
    GrantRevoked,
}

/// 一条审计记录（who / what / when / result / 参数摘要）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditRecord {
    /// 单调序号（由 [`AuditLogger`] 分配）。
    pub seq: u64,
    /// Unix 毫秒时间戳。
    pub ts_ms: i64,
    pub kind: AuditKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub side_effect: Option<SideEffect>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared_risk: Option<RiskLevel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_risk: Option<RiskLevel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<PermissionDecision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<DecisionSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approval_id: Option<String>,
    /// 脱敏后的参数摘要。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments_preview: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// 策略版本（策略变更记录用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_revision: Option<u64>,
}

impl AuditRecord {
    pub fn new(kind: AuditKind) -> Self {
        Self {
            seq: 0,
            ts_ms: 0,
            kind,
            tool: None,
            side_effect: None,
            declared_risk: None,
            effective_risk: None,
            decision: None,
            source: None,
            rule_id: None,
            reason: None,
            approval_id: None,
            arguments_preview: None,
            session_id: None,
            task_id: None,
            trace_id: None,
            tool_call_id: None,
            policy_revision: None,
        }
    }
}

/// 检索过滤条件（全部为 AND）。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AuditFilter {
    pub kind: Option<AuditKind>,
    pub tool: Option<String>,
    pub session_id: Option<String>,
    pub task_id: Option<String>,
    pub since_ms: Option<i64>,
    pub until_ms: Option<i64>,
}

impl AuditFilter {
    pub fn matches(&self, record: &AuditRecord) -> bool {
        if let Some(kind) = self.kind
            && record.kind != kind
        {
            return false;
        }
        if let Some(tool) = &self.tool
            && record.tool.as_deref() != Some(tool.as_str())
        {
            return false;
        }
        if let Some(session) = &self.session_id
            && record.session_id.as_deref() != Some(session.as_str())
        {
            return false;
        }
        if let Some(task) = &self.task_id
            && record.task_id.as_deref() != Some(task.as_str())
        {
            return false;
        }
        if let Some(since) = self.since_ms
            && record.ts_ms < since
        {
            return false;
        }
        if let Some(until) = self.until_ms
            && record.ts_ms > until
        {
            return false;
        }
        true
    }
}

/// 审计落地端。
pub trait AuditSink: Send + Sync {
    /// 追加一条记录（不得覆盖已有内容）。
    fn append(&self, record: &AuditRecord) -> Result<()>;

    /// 已存在的记录条数（用于续接序号，保证跨进程/跨会话单调）。
    fn existing_records(&self) -> u64 {
        0
    }
}

/// 空实现（关闭审计；生产环境应使用 [`JsonlAuditLog`]）。
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopAudit;

impl AuditSink for NoopAudit {
    fn append(&self, _record: &AuditRecord) -> Result<()> {
        Ok(())
    }
}

/// 内存审计（测试与短期会话）。
#[derive(Debug, Default)]
pub struct MemoryAuditLog {
    records: Mutex<Vec<AuditRecord>>,
}

impl MemoryAuditLog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn snapshot(&self) -> Vec<AuditRecord> {
        lock(&self.records).clone()
    }

    pub fn len(&self) -> usize {
        lock(&self.records).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn query(&self, filter: &AuditFilter) -> Vec<AuditRecord> {
        lock(&self.records)
            .iter()
            .filter(|r| filter.matches(r))
            .cloned()
            .collect()
    }
}

impl AuditSink for MemoryAuditLog {
    fn append(&self, record: &AuditRecord) -> Result<()> {
        lock(&self.records).push(record.clone());
        Ok(())
    }

    fn existing_records(&self) -> u64 {
        self.len() as u64
    }
}

/// JSONL 文件审计（append-only）。
#[derive(Debug)]
pub struct JsonlAuditLog {
    path: PathBuf,
    file: Mutex<File>,
    existing: u64,
}

impl JsonlAuditLog {
    /// 打开（必要时创建）审计文件，**始终以追加模式**。
    pub fn open(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                AgentError::config(format!("创建审计目录 `{}` 失败：{e}", parent.display()))
                    .with_code("audit.io")
            })?;
        }
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| {
                AgentError::config(format!("打开审计文件 `{}` 失败：{e}", path.display()))
                    .with_code("audit.io")
            })?;
        let existing = std::fs::read(&path)
            .map(|bytes| bytes.iter().filter(|b| **b == b'\n').count() as u64)
            .unwrap_or(0);
        Ok(Self {
            path,
            file: Mutex::new(file),
            existing,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// 读取全部记录（导出 / 检索）。
    pub fn read_all(&self) -> Result<Vec<AuditRecord>> {
        read_records(&self.path)
    }

    pub fn query(&self, filter: &AuditFilter) -> Result<Vec<AuditRecord>> {
        Ok(self
            .read_all()?
            .into_iter()
            .filter(|r| filter.matches(r))
            .collect())
    }
}

impl AuditSink for JsonlAuditLog {
    fn append(&self, record: &AuditRecord) -> Result<()> {
        let line = serde_json::to_string(record)
            .map_err(|e| AgentError::internal(format!("审计记录序列化失败：{e}")))?;
        let mut file = lock(&self.file);
        file.write_all(line.as_bytes())
            .and_then(|()| file.write_all(b"\n"))
            .and_then(|()| file.flush())
            .map_err(|e| {
                AgentError::internal(format!("写入审计文件 `{}` 失败：{e}", self.path.display()))
                    .with_source(e)
            })?;
        if let Err(e) = file.sync_data() {
            tracing::warn!(error = %e, path = %self.path.display(), "审计落盘 sync 失败");
        }
        Ok(())
    }

    fn existing_records(&self) -> u64 {
        self.existing
    }
}

/// 读取 JSONL 审计文件。
pub fn read_records(path: &Path) -> Result<Vec<AuditRecord>> {
    let file = File::open(path).map_err(|e| {
        AgentError::config(format!("读取审计文件 `{}` 失败：{e}", path.display()))
            .with_code("audit.io")
    })?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for (i, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| {
            AgentError::internal(format!("读取审计文件第 {} 行失败：{e}", i + 1)).with_source(e)
        })?;
        if line.trim().is_empty() {
            continue;
        }
        let record: AuditRecord = serde_json::from_str(&line).map_err(|e| {
            AgentError::internal(format!("审计文件第 {} 行解析失败：{e}", i + 1)).with_source(e)
        })?;
        out.push(record);
    }
    Ok(out)
}

/// 审计写入器：分配序号/时间戳，并在落盘前统一脱敏。
pub struct AuditLogger {
    sink: std::sync::Arc<dyn AuditSink>,
    redactor: std::sync::Arc<dyn Redactor>,
    clock: std::sync::Arc<dyn Clock>,
    seq: AtomicU64,
}

impl AuditLogger {
    pub fn new(
        sink: std::sync::Arc<dyn AuditSink>,
        redactor: std::sync::Arc<dyn Redactor>,
        clock: std::sync::Arc<dyn Clock>,
    ) -> Self {
        let existing = sink.existing_records();
        Self {
            sink,
            redactor,
            clock,
            seq: AtomicU64::new(existing),
        }
    }

    /// 记录一条审计（返回写入的记录）。审计失败必须让调用方感知（不允许静默放行）。
    pub fn record(&self, mut record: AuditRecord) -> Result<AuditRecord> {
        record.seq = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
        record.ts_ms = self.clock.now_ms();
        self.redact(&mut record);
        self.sink.append(&record)?;
        Ok(record)
    }

    fn redact(&self, record: &mut AuditRecord) {
        if let Some(reason) = &record.reason {
            record.reason = Some(self.redactor.redact_str(reason));
        }
        if let Some(preview) = &record.arguments_preview {
            record.arguments_preview = Some(self.redactor.redact_str(preview));
        }
    }
}

impl std::fmt::Debug for AuditLogger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuditLogger")
            .field("seq", &self.seq.load(Ordering::SeqCst))
            .finish_non_exhaustive()
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::ids::FixedClock;
    use std::sync::Arc;

    #[derive(Debug, Default)]
    struct MaskRedactor;

    impl Redactor for MaskRedactor {
        fn redact_value(&self, value: &mut serde_json::Value) {
            if let Some(map) = value.as_object_mut() {
                for (k, v) in map.iter_mut() {
                    if k.contains("token") {
                        *v = serde_json::Value::String("[REDACTED]".into());
                    }
                }
            }
        }

        fn redact_str(&self, s: &str) -> String {
            s.replace("sk-live-999", "[REDACTED]")
        }
    }

    fn logger(sink: Arc<dyn AuditSink>) -> AuditLogger {
        AuditLogger::new(
            sink,
            Arc::new(MaskRedactor),
            Arc::new(FixedClock::new(1_700_000_000_000)),
        )
    }

    #[test]
    fn memory_sink_keeps_order_and_assigns_seq() {
        let sink = Arc::new(MemoryAuditLog::new());
        let log = logger(sink.clone());
        let mut a = AuditRecord::new(AuditKind::PermissionAsked);
        a.tool = Some("fs_write".into());
        let mut b = AuditRecord::new(AuditKind::PermissionDecided);
        b.tool = Some("fs_write".into());
        b.decision = Some(PermissionDecision::Ask);
        log.record(a).expect("append");
        log.record(b).expect("append");

        let all = sink.snapshot();
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].seq, 1);
        assert_eq!(all[1].seq, 2);
        assert_eq!(all[0].ts_ms, 1_700_000_000_000);
    }

    #[test]
    fn jsonl_is_append_only_and_redacted() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("audit.jsonl");

        {
            let sink = Arc::new(JsonlAuditLog::open(&path).expect("open"));
            let log = logger(sink);
            let mut rec = AuditRecord::new(AuditKind::PermissionDecided);
            rec.tool = Some("send_message".into());
            rec.reason = Some("token=sk-live-999".into());
            rec.arguments_preview = Some("{\"api_key\":\"sk-live-999\"}".into());
            log.record(rec).expect("append");
        }
        {
            // 重新打开同一文件：必须追加而不是覆盖
            let sink = Arc::new(JsonlAuditLog::open(&path).expect("reopen"));
            let log = logger(sink.clone());
            let mut rec = AuditRecord::new(AuditKind::PermissionDecided);
            rec.tool = Some("fs_write".into());
            log.record(rec).expect("append");
            let all = sink.read_all().expect("read");
            assert_eq!(all.len(), 2, "重新打开后应保留旧记录");
        }

        let raw = std::fs::read_to_string(&path).expect("read raw");
        assert_eq!(raw.lines().count(), 2);
        assert!(!raw.contains("sk-live-999"), "审计不得包含密钥");
        assert!(raw.contains("[REDACTED]"));
    }

    #[test]
    fn filter_by_kind_tool_and_time() {
        let sink = Arc::new(MemoryAuditLog::new());
        let log = logger(sink.clone());
        for (kind, tool) in [
            (AuditKind::PermissionAsked, "fs_write"),
            (AuditKind::PermissionDecided, "fs_write"),
            (AuditKind::PermissionDecided, "send_message"),
        ] {
            let mut rec = AuditRecord::new(kind);
            rec.tool = Some(tool.into());
            log.record(rec).expect("append");
        }

        let filter = AuditFilter {
            kind: Some(AuditKind::PermissionDecided),
            tool: Some("fs_write".into()),
            ..AuditFilter::default()
        };
        assert_eq!(sink.query(&filter).len(), 1);

        let by_time = AuditFilter {
            since_ms: Some(1_700_000_000_001),
            ..AuditFilter::default()
        };
        assert!(sink.query(&by_time).is_empty());
    }
}
