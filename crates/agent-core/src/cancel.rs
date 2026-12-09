//! 取消与超时原语（INF-05）。
//!
//! 分层取消：session → turn → step → tool_call → sub_agent，每层 token 是父 token 的 child，
//! 父级取消自动级联到所有子级。子 Agent 的取消必须级联到其所有在途调用。
//!
//! 约定：所有 IO 等待必须 `select!` 监听取消；取消后 100ms 内必须释放资源。

use std::time::Duration;

use tokio_util::sync::CancellationToken;

use crate::error::{AgentError, Result};

/// 分层取消令牌。克隆后共享同一取消状态；[`CancelToken::child`] 产生可独立取消的子级。
#[derive(Debug, Clone)]
pub struct CancelToken {
    inner: CancellationToken,
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

impl CancelToken {
    /// 创建根令牌。
    pub fn new() -> Self {
        Self {
            inner: CancellationToken::new(),
        }
    }

    /// 创建子令牌。父级取消时子级自动取消；子级取消不影响父级与兄弟级。
    pub fn child(&self) -> Self {
        Self {
            inner: self.inner.child_token(),
        }
    }

    /// 触发取消。
    pub fn cancel(&self) {
        self.inner.cancel();
    }

    pub fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }

    /// 等待取消。取消已发生则立即返回。
    pub async fn cancelled(&self) {
        self.inner.cancelled().await;
    }

    /// 在取消时返回 [`AgentError::Cancelled`]。
    pub async fn cancelled_err(&self) -> AgentError {
        self.cancelled().await;
        AgentError::cancelled("cancel token triggered")
    }

    /// 为 future 附加取消：future 先完成则返回 `Ok(v)`，令牌先取消则返回 `Err(Cancelled)`。
    ///
    /// 注意：future 会被丢弃，因此被丢弃的 future 必须在 `Drop` 中释放资源，
    /// 且不能持有需要显式收尾的连接（例如未 flush 的流）。
    pub async fn run_until_cancelled<F, T>(&self, fut: F) -> Result<T>
    where
        F: std::future::Future<Output = T>,
    {
        tokio::select! {
            biased;
            () = self.inner.cancelled() => Err(AgentError::cancelled("cancel token triggered")),
            v = fut => Ok(v),
        }
    }

    /// 附加取消与超时：先到者生效。超时返回 [`AgentError::Timeout`]。
    pub async fn run_with_deadline<F, T>(&self, fut: F, timeout: Duration, scope: &str) -> Result<T>
    where
        F: std::future::Future<Output = T>,
    {
        tokio::select! {
            biased;
            () = self.inner.cancelled() => Err(AgentError::cancelled("cancel token triggered")),
            res = tokio::time::timeout(timeout, fut) => match res {
                Ok(v) => Ok(v),
                Err(_) => Err(AgentError::timeout(scope, timeout.as_millis() as u64)),
            },
        }
    }

    /// 访问底层令牌（供需要直接 `select!` 的场景使用）。
    pub fn raw(&self) -> &CancellationToken {
        &self.inner
    }
}

/// 常用超时档位（REQ-04 三段超时：连接 / 首字节 / 整体）。
#[derive(Debug, Clone, Copy)]
pub struct Timeouts {
    /// 建连超时。
    pub connect: Duration,
    /// 首字节超时（TTFB）。DeepSeek 保活帧不算首字节。
    pub first_byte: Duration,
    /// 单次请求整体超时。注意服务端 10 分钟未开始推理会断连。
    pub overall: Duration,
}

impl Default for Timeouts {
    fn default() -> Self {
        Self {
            connect: Duration::from_secs(10),
            first_byte: Duration::from_secs(60),
            overall: Duration::from_secs(600),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[tokio::test]
    async fn parent_cancel_cascades_to_children() {
        let root = CancelToken::new();
        let child = root.child();
        let grandchild = child.child();

        assert!(!grandchild.is_cancelled());
        root.cancel();
        assert!(child.is_cancelled());
        assert!(grandchild.is_cancelled());
    }

    #[tokio::test]
    async fn child_cancel_does_not_affect_parent_or_sibling() {
        let root = CancelToken::new();
        let a = root.child();
        let b = root.child();

        a.cancel();
        assert!(a.is_cancelled());
        assert!(!b.is_cancelled());
        assert!(!root.is_cancelled());
    }

    #[tokio::test]
    async fn run_until_cancelled_returns_value_when_not_cancelled() {
        let token = CancelToken::new();
        let v = token.run_until_cancelled(async { 42 }).await.expect("ok");
        assert_eq!(v, 42);
    }

    #[tokio::test]
    async fn run_until_cancelled_aborts_on_cancel() {
        let token = CancelToken::new();
        let t2 = token.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(10)).await;
            t2.cancel();
        });
        let err = token
            .run_until_cancelled(async {
                tokio::time::sleep(Duration::from_secs(30)).await;
            })
            .await
            .expect_err("should be cancelled");
        assert!(err.is_cancelled());
    }

    #[tokio::test]
    async fn cancel_releases_resources_within_100ms() {
        struct DropGuard(Arc<AtomicBool>);
        impl Drop for DropGuard {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let dropped = Arc::new(AtomicBool::new(false));
        let token = CancelToken::new();
        let t2 = token.clone();
        let flag = dropped.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(5)).await;
            t2.cancel();
        });

        let guard = DropGuard(flag.clone());
        let start = std::time::Instant::now();
        let _ = token
            .run_until_cancelled(async move {
                let _hold = guard;
                tokio::time::sleep(Duration::from_secs(30)).await;
            })
            .await;
        assert!(
            start.elapsed() < Duration::from_millis(100),
            "取消应在 100ms 内返回"
        );
        assert!(dropped.load(Ordering::SeqCst), "资源应已释放");
    }

    #[tokio::test]
    async fn deadline_returns_timeout_error() {
        let token = CancelToken::new();
        let err = token
            .run_with_deadline(
                async { tokio::time::sleep(Duration::from_secs(5)).await },
                Duration::from_millis(20),
                "llm",
            )
            .await
            .expect_err("timeout");
        assert!(matches!(err, AgentError::Timeout { .. }));
        assert!(err.retryable());
    }
}
