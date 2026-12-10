//! ID、时钟与随机源抽象（INF-04）。
//!
//! 目标：可测试性与可复现性。ID 单调可排序（ULID），测试可注入固定时钟与随机源避免 flaky。

use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// 全局单调 ULID 生成器。
///
/// 普通 `Ulid::new()` 在同一毫秒内只依赖随机熵，不能保证递增；而事件溯源要求
/// 同一 turn 内的事件 ID 严格递增（字典序 == 生成顺序），否则录制/重放顺序会漂移。
/// `ulid::Generator` 在同毫秒内递增随机位，时钟回拨时也递增，满足该契约。
///
/// 随机位耗尽（同毫秒 2^80 次调用）时降级为随机 ULID；实际不可达。
fn monotonic_ulid() -> ulid::Ulid {
    static GENERATOR: OnceLock<Mutex<ulid::Generator>> = OnceLock::new();
    let generator = GENERATOR.get_or_init(|| Mutex::new(ulid::Generator::new()));
    let mut guard = generator
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.generate().unwrap_or_else(|_| ulid::Ulid::new())
}

macro_rules! ulid_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(pub ulid::Ulid);

        impl $name {
            /// 生成新 ID（全局单调递增；测试中请用 [`IdGen`] 注入）。
            pub fn new() -> Self {
                Self(monotonic_ulid())
            }

            pub fn from_ulid(u: ulid::Ulid) -> Self {
                Self(u)
            }

            pub fn as_ulid(&self) -> ulid::Ulid {
                self.0
            }

            /// 毫秒时间戳部分。
            pub fn timestamp_ms(&self) -> u64 {
                self.0.timestamp_ms()
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}", self.0)
            }
        }

        impl FromStr for $name {
            type Err = ulid::DecodeError;
            fn from_str(s: &str) -> Result<Self, Self::Err> {
                Ok(Self(ulid::Ulid::from_string(s)?))
            }
        }
    };
}

ulid_id!(
    /// 全链路追踪根 ID。一次用户请求一个 trace。
    TraceId
);
ulid_id!(
    /// 一次 turn（用户输入 → 最终回答）。
    TurnId
);
ulid_id!(
    /// 任务 ID（可能跨多个 turn，长时任务）。
    TaskId
);
ulid_id!(
    /// 循环内单步 ID（一次 LLM 调用或一次工具调用）。
    StepId
);
ulid_id!(
    /// 事件 ID。单调可排序，保证同批事件按 ID 排序与时间序一致。
    EventId
);
ulid_id!(
    /// 会话 ID。
    SessionId
);
ulid_id!(
    /// 长期记忆条目 ID。
    MemoryId
);

/// ID 生成器抽象。生产用系统源，测试用确定性源。
pub trait IdGen: Send + Sync {
    fn trace_id(&self) -> TraceId;
    fn turn_id(&self) -> TurnId;
    fn task_id(&self) -> TaskId;
    fn step_id(&self) -> StepId;
    fn event_id(&self) -> EventId;
    fn session_id(&self) -> SessionId;
}

/// 基于系统时间 + 系统随机源的生产实现。
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemIdGen;

impl IdGen for SystemIdGen {
    fn trace_id(&self) -> TraceId {
        TraceId::new()
    }
    fn turn_id(&self) -> TurnId {
        TurnId::new()
    }
    fn task_id(&self) -> TaskId {
        TaskId::new()
    }
    fn step_id(&self) -> StepId {
        StepId::new()
    }
    fn event_id(&self) -> EventId {
        EventId::new()
    }
    fn session_id(&self) -> SessionId {
        SessionId::new()
    }
}

/// 时钟抽象。业务代码禁止直接调用 `SystemTime::now()`。
pub trait Clock: Send + Sync {
    /// 当前 Unix 毫秒时间戳。
    fn now_ms(&self) -> i64;

    /// 单调时钟读数，用于计算耗时（不受系统时间调整影响）。
    fn monotonic_ms(&self) -> i64 {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let start = START.get_or_init(std::time::Instant::now);
        start.elapsed().as_millis() as i64
    }
}

/// 生产时钟。
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_ms(&self) -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0)
    }
}

/// 可注入的固定/可推进时钟，用于确定性测试。
#[derive(Debug)]
pub struct FixedClock {
    now: AtomicI64,
}

impl FixedClock {
    pub fn new(now_ms: i64) -> Self {
        Self {
            now: AtomicI64::new(now_ms),
        }
    }

    pub fn set(&self, now_ms: i64) {
        self.now.store(now_ms, Ordering::SeqCst);
    }

    pub fn advance(&self, delta_ms: i64) {
        self.now.fetch_add(delta_ms, Ordering::SeqCst);
    }
}

impl Clock for FixedClock {
    fn now_ms(&self) -> i64 {
        self.now.load(Ordering::SeqCst)
    }

    fn monotonic_ms(&self) -> i64 {
        self.now_ms()
    }
}

/// 随机源抽象。用于退避抖动、采样、分桶，禁止在库内直接用 `rand`。
pub trait RandomSource: Send + Sync {
    /// 返回 `[0.0, 1.0)` 的均匀分布浮点数。
    fn next_f64(&self) -> f64;

    /// 返回 `[0, n)` 的均匀分布整数；`n == 0` 返回 0。
    fn next_u64_below(&self, n: u64) -> u64 {
        if n == 0 {
            return 0;
        }
        (self.next_f64() * n as f64) as u64 % n
    }
}

/// 生产随机源：基于系统熵（无外部依赖）。
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemRandom;

impl RandomSource for SystemRandom {
    fn next_f64(&self) -> f64 {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};
        // RandomState 每次进程启动由系统熵播种；叠加纳秒时间避免同进程内重复。
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_i64(SystemClock.now_ms());
        hasher.write_u128(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0),
        );
        (hasher.finish() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// 确定性随机源（xorshift64*），用于测试与可复现回放。
#[derive(Debug)]
pub struct SeededRandom {
    state: AtomicI64,
}

impl SeededRandom {
    pub fn new(seed: u64) -> Self {
        Self {
            state: AtomicI64::new((seed | 1) as i64),
        }
    }

    fn next_u64(&self) -> u64 {
        let mut x = self.state.load(Ordering::Relaxed) as u64;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state.store(x as i64, Ordering::Relaxed);
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

impl RandomSource for SeededRandom {
    fn next_f64(&self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_monotonic_and_sortable_within_same_millisecond() {
        // 不 sleep：必须覆盖同一毫秒内连续生成的场景（事件录制就是这种情况）。
        let ids: Vec<EventId> = (0..256).map(|_| EventId::new()).collect();
        for pair in ids.windows(2) {
            assert!(pair[0] < pair[1], "同批事件 ID 必须严格递增");
        }
        let mut sorted = ids.clone();
        sorted.sort();
        assert_eq!(ids, sorted, "ID 生成顺序应与字典序一致");
    }

    #[test]
    fn id_roundtrips_through_string_and_json() {
        let id = TurnId::new();
        let s = id.to_string();
        assert_eq!(TurnId::from_str(&s).expect("parse"), id);
        let json = serde_json::to_string(&id).expect("ser");
        let back: TurnId = serde_json::from_str(&json).expect("de");
        assert_eq!(back, id);
    }

    #[test]
    fn fixed_clock_is_deterministic() {
        let clock = FixedClock::new(1_000);
        assert_eq!(clock.now_ms(), 1_000);
        clock.advance(500);
        assert_eq!(clock.now_ms(), 1_500);
    }

    #[test]
    fn seeded_random_is_reproducible_and_in_range() {
        let a = SeededRandom::new(42);
        let b = SeededRandom::new(42);
        for _ in 0..100 {
            let (x, y) = (a.next_f64(), b.next_f64());
            assert_eq!(x, y);
            assert!((0.0..1.0).contains(&x));
        }
        let r = SeededRandom::new(7);
        for _ in 0..100 {
            assert!(r.next_u64_below(10) < 10);
        }
        assert_eq!(r.next_u64_below(0), 0);
    }
}
