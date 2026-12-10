//! 运行期动态配置（CFG-04）。
//!
//! - [`ConfigStore::current`] 返回 `Arc<EffectiveConfig>`：**在途请求持旧快照不受影响**。
//! - [`ConfigStore::update`]：patch → 合并 → 校验 → 原子替换（`ArcSwap`）；
//!   **非法更新被拒并保留旧值**。
//! - 每次变更（含被拒）都发**审计事件**（谁改的、改了什么、结果），并通知订阅者。
//! - 版本号单调递增，可与 [`crate::snapshot::TurnConfigSnapshot`] 一起落盘复现。

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use agent_core::error::Result;
use agent_core::event::{EventKind, EventSink};
use agent_core::ids::Clock;
use arc_swap::ArcSwap;

use crate::load::{EffectiveConfig, Overrides};

/// 审计事件种类名（`EventKind::Other`）。
pub const CONFIG_CHANGED_EVENT: &str = "config_changed";

/// 配置版本。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigVersion {
    pub version: u64,
    /// 该版本完整配置的稳定 hash。
    pub hash: String,
}

/// 一次变更的审计记录。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigChange {
    pub version: u64,
    pub actor: String,
    pub changed_keys: Vec<String>,
    pub accepted: bool,
    /// 被拒原因（成功时为 `None`）。
    pub reason: Option<String>,
    pub ts_ms: i64,
}

type Listener = Box<dyn Fn(&ConfigChange, &EffectiveConfig) + Send + Sync>;

/// 运行期配置仓库。
pub struct ConfigStore {
    current: ArcSwap<EffectiveConfig>,
    version: AtomicU64,
    sink: Arc<dyn EventSink>,
    clock: Arc<dyn Clock>,
    listeners: Mutex<Vec<Listener>>,
}

impl std::fmt::Debug for ConfigStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConfigStore")
            .field("version", &self.version())
            .field("listeners", &self.listener_count())
            .finish_non_exhaustive()
    }
}

impl ConfigStore {
    /// 已注册订阅者数量。
    pub fn listener_count(&self) -> usize {
        self.listeners.lock().map(|g| g.len()).unwrap_or(0)
    }
    pub fn new(initial: EffectiveConfig, sink: Arc<dyn EventSink>, clock: Arc<dyn Clock>) -> Self {
        let version = initial.version();
        Self {
            current: ArcSwap::from_pointee(initial),
            version: AtomicU64::new(version),
            sink,
            clock,
            listeners: Mutex::new(Vec::new()),
        }
    }

    /// 当前生效配置（在途请求持旧 Arc 不受影响）。
    pub fn current(&self) -> Arc<EffectiveConfig> {
        self.current.load_full()
    }

    /// 当前版本号。
    pub fn version(&self) -> u64 {
        self.version.load(Ordering::SeqCst)
    }

    /// 订阅变更（按 `changed_keys` 粒度自行过滤）。
    pub fn on_change<F>(&self, listener: F)
    where
        F: Fn(&ConfigChange, &EffectiveConfig) + Send + Sync + 'static,
    {
        if let Ok(mut guard) = self.listeners.lock() {
            guard.push(Box::new(listener));
        }
    }

    /// 应用 patch。非法更新被拒并保留旧值。
    pub fn update(&self, patch: &Overrides, actor: &str) -> Result<ConfigVersion> {
        let base = self.current();
        let next_version = self.version() + 1;
        let changed_keys = patch.paths();

        match base.with_overrides(patch, next_version) {
            Ok(next) => {
                let hash = crate::snapshot::TurnConfigSnapshot::capture(next.config(), 0)
                    .hash()
                    .to_string();
                self.current.store(Arc::new(next));
                self.version.store(next_version, Ordering::SeqCst);
                let change = ConfigChange {
                    version: next_version,
                    actor: actor.to_string(),
                    changed_keys,
                    accepted: true,
                    reason: None,
                    ts_ms: self.clock.now_ms(),
                };
                self.audit(&change);
                self.notify(&change);
                Ok(ConfigVersion {
                    version: next_version,
                    hash,
                })
            }
            Err(err) => {
                let change = ConfigChange {
                    version: self.version(),
                    actor: actor.to_string(),
                    changed_keys,
                    accepted: false,
                    reason: Some(err.user_message()),
                    ts_ms: self.clock.now_ms(),
                };
                self.audit(&change);
                self.notify(&change);
                Err(err)
            }
        }
    }

    fn audit(&self, change: &ConfigChange) {
        let payload = serde_json::json!({
            "version": change.version,
            "actor": change.actor,
            "changed_keys": change.changed_keys,
            "accepted": change.accepted,
            "reason": change.reason,
        });
        let event = agent_core::event::AgentEvent::builder(EventKind::Other(
            CONFIG_CHANGED_EVENT.to_string(),
        ))
        .payload(payload)
        .build(change.ts_ms);
        self.sink.emit(event);
    }

    fn notify(&self, change: &ConfigChange) {
        let current = self.current();
        if let Ok(guard) = self.listeners.lock() {
            for listener in guard.iter() {
                listener(change, &current);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load::{LoadOptions, load};
    use agent_core::event::NoopSink;
    use agent_core::ids::FixedClock;

    fn store() -> ConfigStore {
        let effective = load(LoadOptions::new()).expect("default config must be valid");
        ConfigStore::new(
            effective,
            Arc::new(NoopSink),
            Arc::new(FixedClock::new(1_700_000_000_000)),
        )
    }

    #[test]
    fn accepted_update_bumps_version_and_keeps_old_snapshot() {
        let store = store();
        let before = store.current();
        // 切到 pro 时必须同时关闭并行工具调用：pro 未确认支持，校验器会拒绝不兼容组合。
        let patch = Overrides::new()
            .set("llm.model", "deepseek-v4-pro")
            .set("tools.parallel_tool_calls", false);
        let version = store.update(&patch, "tester").expect("update");
        assert_eq!(version.version, 1);
        assert_eq!(store.version(), 1);
        assert_eq!(before.config().llm.model, "deepseek-flash");
        assert_eq!(store.current().config().llm.model, "deepseek-v4-pro");
    }

    #[test]
    fn rejected_update_keeps_old_value() {
        let store = store();
        let patch = Overrides::new().set("llm.temperature", 9.9f64);
        let err = store.update(&patch, "tester").expect_err("must reject");
        assert_eq!(err.code(), "config");
        assert_eq!(store.version(), 0);
        assert!(store.current().config().llm.temperature.is_none());
    }
}
