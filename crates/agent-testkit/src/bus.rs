//! 事件总线实现（生产可用）。
//!
//! 契约来自 `agent_core::event`：
//! - [`EventSink::emit`] **永不阻塞**：只做 `try_send`，满则丢弃并计数。
//! - 丢弃必须可观测：[`EventBusStats::dropped`] + 按 [`DropReason`] 细分 + [`DropHandler`] 回调。
//! - 订阅者断开（`Receiver` 被 drop）后自动清理，不 panic。
//! - 脱敏在出口统一执行（[`Redactor`]）。
//!
//! 关于 `LlmDelta`：**默认不落盘**由 [`crate::record::EventRecorder`] 负责（它按
//! [`EventKind::persistable`] 过滤）；总线默认仍把增量转发给实时订阅者（CLI/UI 需要），
//! 可通过 [`BusConfig::forward_llm_delta`] 关闭。

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use agent_core::event::{
    AgentEvent, DropHandler, DropReason, EventBusStats, EventKind, EventSink, EventSubscriber,
    Redactor,
};
use futures::stream::{self, Stream};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

/// 默认每订阅者通道容量。
pub const DEFAULT_CAPACITY: usize = 1_024;

/// 总线配置。
#[derive(Clone)]
pub struct BusConfig {
    /// 每订阅者有界通道容量（至少为 1）。
    pub capacity: usize,
    /// 是否把 `LlmDelta` 转发给订阅者。默认 `true`（实时 UI 需要）；落盘侧另有过滤。
    pub forward_llm_delta: bool,
    /// 无订阅者时是否把事件计为 `NoSubscriber` 丢弃。默认 `false`（无订阅者是正常状态）。
    pub count_no_subscriber: bool,
    /// 出口脱敏器。
    pub redactor: Option<Arc<dyn Redactor>>,
    /// 丢弃回调（计数 + 告警）。
    pub drop_handler: Option<DropHandler>,
}

impl fmt::Debug for BusConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BusConfig")
            .field("capacity", &self.capacity)
            .field("forward_llm_delta", &self.forward_llm_delta)
            .field("count_no_subscriber", &self.count_no_subscriber)
            .field("redactor", &self.redactor.is_some())
            .field("drop_handler", &self.drop_handler.is_some())
            .finish()
    }
}

impl Default for BusConfig {
    fn default() -> Self {
        Self {
            capacity: DEFAULT_CAPACITY,
            forward_llm_delta: true,
            count_no_subscriber: false,
            redactor: None,
            drop_handler: None,
        }
    }
}

impl BusConfig {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn capacity(mut self, capacity: usize) -> Self {
        self.capacity = capacity.max(1);
        self
    }

    pub fn forward_llm_delta(mut self, forward: bool) -> Self {
        self.forward_llm_delta = forward;
        self
    }

    pub fn count_no_subscriber(mut self, count: bool) -> Self {
        self.count_no_subscriber = count;
        self
    }

    pub fn redactor(mut self, redactor: Arc<dyn Redactor>) -> Self {
        self.redactor = Some(redactor);
        self
    }

    pub fn drop_handler(mut self, handler: DropHandler) -> Self {
        self.drop_handler = Some(handler);
        self
    }
}

/// 按原因细分的丢弃计数。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DropCounts {
    pub slow_subscriber: u64,
    pub no_subscriber: u64,
    pub filtered: u64,
    pub serialization_failed: u64,
}

impl DropCounts {
    pub fn total(&self) -> u64 {
        self.slow_subscriber + self.no_subscriber + self.filtered + self.serialization_failed
    }

    pub fn get(&self, reason: DropReason) -> u64 {
        match reason {
            DropReason::SlowSubscriber => self.slow_subscriber,
            DropReason::NoSubscriber => self.no_subscriber,
            DropReason::Filtered => self.filtered,
            DropReason::SerializationFailed => self.serialization_failed,
        }
    }
}

struct Subscription {
    id: u64,
    tx: mpsc::Sender<AgentEvent>,
}

struct BusInner {
    cfg: BusConfig,
    subs: Mutex<Vec<Subscription>>,
    next_id: AtomicU64,
    emitted: AtomicU64,
    dropped: AtomicU64,
    slow: AtomicU64,
    none: AtomicU64,
    filtered: AtomicU64,
    serfail: AtomicU64,
    handler_panics: AtomicU64,
}

impl BusInner {
    fn lock(&self) -> MutexGuard<'_, Vec<Subscription>> {
        self.subs.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn count(&self, reason: DropReason) {
        let slot = match reason {
            DropReason::SlowSubscriber => &self.slow,
            DropReason::NoSubscriber => &self.none,
            DropReason::Filtered => &self.filtered,
            DropReason::SerializationFailed => &self.serfail,
        };
        slot.fetch_add(1, Ordering::Relaxed);
        self.dropped.fetch_add(1, Ordering::Relaxed);
    }

    /// 计数并通知回调。回调 panic 不得影响主流程。
    fn record_drop(&self, reason: DropReason, event: &AgentEvent) {
        self.count(reason);
        if let Some(handler) = &self.cfg.drop_handler {
            let result =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handler(reason, event)));
            if result.is_err() {
                self.handler_panics.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn emit(&self, mut event: AgentEvent) {
        if let Some(redactor) = &self.cfg.redactor {
            redactor.redact_value(&mut event.payload);
        }
        self.emitted.fetch_add(1, Ordering::Relaxed);

        if !self.cfg.forward_llm_delta && matches!(event.kind, EventKind::LlmDelta) {
            self.record_drop(DropReason::Filtered, &event);
            return;
        }

        // 回调可能重入 emit，因此先释放锁再通知。
        let mut drops: Vec<DropReason> = Vec::new();
        {
            let mut guard = self.lock();
            if guard.is_empty() {
                if self.cfg.count_no_subscriber {
                    drops.push(DropReason::NoSubscriber);
                }
            } else {
                let mut closed: Vec<u64> = Vec::new();
                for sub in guard.iter() {
                    match sub.tx.try_send(event.clone()) {
                        Ok(()) => {}
                        Err(mpsc::error::TrySendError::Full(_)) => {
                            drops.push(DropReason::SlowSubscriber)
                        }
                        Err(mpsc::error::TrySendError::Closed(_)) => closed.push(sub.id),
                    }
                }
                if !closed.is_empty() {
                    guard.retain(|s| !closed.contains(&s.id));
                }
            }
        }
        for reason in drops {
            self.record_drop(reason, &event);
        }
    }
}

/// 事件总线：扇出到多个有界订阅者，`emit` 永不阻塞。
#[derive(Clone)]
pub struct EventBus {
    inner: Arc<BusInner>,
}

impl fmt::Debug for EventBus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EventBus")
            .field("config", &self.inner.cfg)
            .field("stats", &self.stats())
            .finish()
    }
}

impl Default for EventBus {
    fn default() -> Self {
        Self::with_config(BusConfig::default())
    }
}

impl EventBus {
    pub fn new(capacity: usize) -> Self {
        Self::with_config(BusConfig::default().capacity(capacity))
    }

    pub fn with_config(cfg: BusConfig) -> Self {
        Self {
            inner: Arc::new(BusInner {
                cfg,
                subs: Mutex::new(Vec::new()),
                next_id: AtomicU64::new(1),
                emitted: AtomicU64::new(0),
                dropped: AtomicU64::new(0),
                slow: AtomicU64::new(0),
                none: AtomicU64::new(0),
                filtered: AtomicU64::new(0),
                serfail: AtomicU64::new(0),
                handler_panics: AtomicU64::new(0),
            }),
        }
    }

    /// 新增一个订阅者，返回接收端。
    pub fn subscribe(&self) -> EventReceiver {
        let (tx, rx) = mpsc::channel(self.inner.cfg.capacity);
        let id = self.inner.next_id.fetch_add(1, Ordering::Relaxed);
        self.inner.lock().push(Subscription { id, tx });
        EventReceiver {
            id,
            rx,
            bus: Arc::downgrade(&self.inner),
        }
    }

    /// 订阅并把事件异步转发给 [`EventSubscriber`]（EVAL 聚合、OPS 归档）。
    pub fn spawn_forwarder(
        &self,
        subscriber: Arc<dyn EventSubscriber>,
    ) -> tokio::task::JoinHandle<()> {
        let mut rx = self.subscribe();
        tokio::spawn(async move {
            while let Some(event) = rx.recv().await {
                subscriber.on_event(&event).await;
            }
        })
    }

    pub fn subscriber_count(&self) -> u64 {
        let mut guard = self.inner.lock();
        guard.retain(|s| !s.tx.is_closed());
        guard.len() as u64
    }

    pub fn stats(&self) -> EventBusStats {
        EventBusStats {
            emitted: self.inner.emitted.load(Ordering::Relaxed),
            dropped: self.inner.dropped.load(Ordering::Relaxed),
            subscribers: self.subscriber_count(),
        }
    }

    pub fn drop_counts(&self) -> DropCounts {
        DropCounts {
            slow_subscriber: self.inner.slow.load(Ordering::Relaxed),
            no_subscriber: self.inner.none.load(Ordering::Relaxed),
            filtered: self.inner.filtered.load(Ordering::Relaxed),
            serialization_failed: self.inner.serfail.load(Ordering::Relaxed),
        }
    }

    /// 丢弃回调发生 panic 的次数（回调不得影响主流程）。
    pub fn handler_panics(&self) -> u64 {
        self.inner.handler_panics.load(Ordering::Relaxed)
    }

    pub fn reset_stats(&self) {
        for slot in [
            &self.inner.emitted,
            &self.inner.dropped,
            &self.inner.slow,
            &self.inner.none,
            &self.inner.filtered,
            &self.inner.serfail,
            &self.inner.handler_panics,
        ] {
            slot.store(0, Ordering::Relaxed);
        }
    }
}

impl EventSink for EventBus {
    fn emit(&self, event: AgentEvent) {
        self.inner.emit(event);
    }
}

/// 非阻塞接收的错误类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecvError {
    /// 通道暂时为空。
    Empty,
    /// 所有发送端已关闭（总线已丢弃该订阅者）。
    Closed,
}

/// 订阅接收端。drop 后下一次 `emit` 会自动清理对应订阅。
pub struct EventReceiver {
    id: u64,
    rx: mpsc::Receiver<AgentEvent>,
    bus: Weak<BusInner>,
}

impl fmt::Debug for EventReceiver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EventReceiver")
            .field("id", &self.id)
            .finish()
    }
}

impl EventReceiver {
    pub fn id(&self) -> u64 {
        self.id
    }

    /// 异步等待下一条事件。
    pub async fn recv(&mut self) -> Option<AgentEvent> {
        self.rx.recv().await
    }

    /// 非阻塞取一条事件。
    pub fn try_recv(&mut self) -> Result<AgentEvent, RecvError> {
        match self.rx.try_recv() {
            Ok(e) => Ok(e),
            Err(mpsc::error::TryRecvError::Empty) => Err(RecvError::Empty),
            Err(mpsc::error::TryRecvError::Disconnected) => Err(RecvError::Closed),
        }
    }

    /// 转为 `Stream`，便于与 `futures` 组合。
    pub fn into_stream(self) -> impl Stream<Item = AgentEvent> + Send {
        let rx = self.rx;
        stream::unfold(rx, |mut rx| async move {
            match rx.recv().await {
                Some(event) => Some((event, rx)),
                None => None,
            }
        })
    }

    /// 主动关闭（等价于 drop）。
    pub fn close(&mut self) {
        self.rx.close();
    }

    /// 把事件逐条交给 [`EventSubscriber`]，直到通道关闭。
    pub async fn forward_to(mut self, subscriber: Arc<dyn EventSubscriber>) {
        while let Some(event) = self.recv().await {
            subscriber.on_event(&event).await;
        }
    }

    /// 所属总线是否仍存活。
    pub fn bus_alive(&self) -> bool {
        self.bus.strong_count() > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::ids::TurnId;
    use serde_json::json;
    use std::time::Duration;

    fn event(kind: EventKind, ts: i64) -> AgentEvent {
        AgentEvent::builder(kind)
            .turn(TurnId::new())
            .payload(json!({"n": ts}))
            .build(ts)
    }

    #[tokio::test]
    async fn fanout_delivers_to_all_subscribers() {
        let bus = EventBus::new(8);
        let mut a = bus.subscribe();
        let mut b = bus.subscribe();
        bus.emit(event(EventKind::TurnStarted, 1));
        let (ea, eb) = (a.recv().await, b.recv().await);
        assert!(ea.is_some() && eb.is_some());
        assert_eq!(bus.stats().emitted, 1);
        assert_eq!(bus.stats().dropped, 0);
        assert_eq!(bus.subscriber_count(), 2);
    }

    #[tokio::test]
    async fn slow_subscriber_does_not_block_producer_and_drops_are_counted() {
        let bus = EventBus::new(2);
        let mut slow = bus.subscribe();
        for i in 0..10 {
            bus.emit(event(EventKind::ToolCallStarted, i));
        }
        // 生产者未阻塞：10 条都已 emit，通道容量 2 → 至少 8 条被丢弃。
        let stats = bus.stats();
        assert_eq!(stats.emitted, 10);
        assert_eq!(stats.dropped, 8);
        assert_eq!(bus.drop_counts().slow_subscriber, 8);
        let first = slow.recv().await;
        assert!(first.is_some(), "容量内的事件仍应送达");
    }

    #[tokio::test]
    async fn disconnected_subscriber_is_pruned_without_panic() {
        let bus = EventBus::new(4);
        let rx = bus.subscribe();
        assert_eq!(bus.subscriber_count(), 1);
        drop(rx);
        bus.emit(event(EventKind::TurnFinished, 1));
        assert_eq!(bus.subscriber_count(), 0);
        assert_eq!(bus.stats().dropped, 0, "断开不算丢弃");
    }

    #[tokio::test]
    async fn drop_handler_sees_reason_and_never_breaks_emit() {
        let seen: Arc<Mutex<Vec<DropReason>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let bus = EventBus::with_config(BusConfig::new().capacity(1).drop_handler(Arc::new(
            move |reason, _e| {
                sink.lock().unwrap_or_else(|e| e.into_inner()).push(reason);
            },
        )));
        let _rx = bus.subscribe();
        for i in 0..4 {
            bus.emit(event(EventKind::Error, i));
        }
        let reasons = seen.lock().unwrap_or_else(|e| e.into_inner()).clone();
        assert_eq!(reasons.len(), 3);
        assert!(reasons.iter().all(|r| *r == DropReason::SlowSubscriber));
    }

    #[tokio::test]
    async fn panicking_drop_handler_is_contained() {
        let bus = EventBus::with_config(
            BusConfig::new()
                .capacity(1)
                .drop_handler(Arc::new(|_r, _e| panic!("boom"))),
        );
        let _rx = bus.subscribe();
        for i in 0..3 {
            bus.emit(event(EventKind::Error, i));
        }
        assert_eq!(bus.handler_panics(), 2);
        assert_eq!(bus.stats().emitted, 3);
    }

    #[tokio::test]
    async fn llm_delta_can_be_filtered_and_is_counted() {
        let bus = EventBus::with_config(BusConfig::new().forward_llm_delta(false));
        let mut rx = bus.subscribe();
        bus.emit(event(EventKind::LlmDelta, 1));
        bus.emit(event(EventKind::LlmRequestFinished, 2));
        assert_eq!(bus.drop_counts().filtered, 1);
        let got = rx.recv().await;
        assert_eq!(
            got.map(|e| e.kind),
            Some(EventKind::LlmRequestFinished),
            "delta 被过滤，其余事件正常送达"
        );
    }

    #[tokio::test]
    async fn redactor_runs_at_the_exit() {
        struct Mask;
        impl Redactor for Mask {
            fn redact_value(&self, value: &mut serde_json::Value) {
                if let Some(obj) = value.as_object_mut() {
                    for v in obj.values_mut() {
                        if v.is_string() {
                            *v = serde_json::Value::String("***".into());
                        }
                    }
                }
            }
            fn redact_str(&self, _s: &str) -> String {
                "***".into()
            }
        }

        let bus = EventBus::with_config(BusConfig::new().redactor(Arc::new(Mask)));
        let mut rx = bus.subscribe();
        bus.emit(
            AgentEvent::builder(EventKind::LlmRequestStarted)
                .payload(json!({"api_key": "sk-secret"}))
                .build(1),
        );
        let got = rx.recv().await;
        let payload = got.map(|e| e.payload).unwrap_or(serde_json::Value::Null);
        assert_eq!(payload["api_key"], "***");
    }

    #[tokio::test]
    async fn no_subscriber_counting_is_opt_in() {
        let bus = EventBus::with_config(BusConfig::new());
        bus.emit(event(EventKind::TurnStarted, 1));
        assert_eq!(bus.stats().dropped, 0);

        let bus = EventBus::with_config(BusConfig::new().count_no_subscriber(true));
        bus.emit(event(EventKind::TurnStarted, 1));
        assert_eq!(bus.drop_counts().no_subscriber, 1);
    }

    #[tokio::test]
    async fn receiver_try_recv_and_forward_to_subscriber() {
        struct Collect(Mutex<Vec<EventKind>>);
        #[async_trait::async_trait]
        impl EventSubscriber for Collect {
            async fn on_event(&self, event: &AgentEvent) {
                self.0
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(event.kind.clone());
            }
        }

        let bus = EventBus::new(4);
        let mut rx = bus.subscribe();
        assert_eq!(rx.try_recv(), Err(RecvError::Empty));
        bus.emit(event(EventKind::TurnStarted, 1));
        assert!(rx.try_recv().is_ok());

        let collector = Arc::new(Collect(Mutex::new(Vec::new())));
        let handle = bus.spawn_forwarder(Arc::clone(&collector) as Arc<dyn EventSubscriber>);
        bus.emit(event(EventKind::TurnFinished, 2));
        tokio::time::sleep(Duration::from_millis(50)).await;
        handle.abort();
        let kinds = collector
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        assert_eq!(kinds, vec![EventKind::TurnFinished]);
    }
}
