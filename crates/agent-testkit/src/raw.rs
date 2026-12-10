//! 原始 TCP 故障/流式服务器。
//!
//! wiremock 无法表达「写到一半断连」「分片之间有真实间隔」「接受连接但永不响应」，
//! 而这些正是 REQ-04/LLM-05/连接器容错必须覆盖的场景，因此这里用裸 socket 实现。
//!
//! 全部绑定 `127.0.0.1:0`（随机端口），**无外网依赖**。

use std::fmt;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use agent_core::error::{AgentError, Result};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;

use crate::sse::{SseChunk, SseScript};

/// 读请求头的最长时间。
const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(5);
/// `Hang` 行为保持连接的最长时间。
const HANG_DURATION: Duration = Duration::from_secs(120);

/// 服务器行为脚本。
#[derive(Debug, Clone)]
pub enum FaultBehaviour {
    /// 接受连接、读完请求后永不响应（用于客户端超时测试）。
    Hang,
    /// 声明 `Content-Length` 但只写部分字节后关闭（半包断连）。
    HalfClose {
        status: u16,
        content_length: usize,
        body_prefix: Vec<u8>,
    },
    /// 只写响应头就关闭（流式场景下的半包断连）。
    AbortAfterHeaders,
    /// 按脚本逐帧写出 SSE；`abort_after_frames` 写满后直接断连。
    Sse {
        script: SseScript,
        abort_after_frames: Option<usize>,
        /// 写响应头之前的延迟（模拟服务端迟迟不开始推理）。
        headers_delay_ms: u64,
    },
    /// 正常响应但 body 分块慢写（慢消费者 / 慢上游）。
    SlowBody {
        status: u16,
        body: Vec<u8>,
        chunk_size: usize,
        chunk_delay_ms: u64,
    },
}

impl FaultBehaviour {
    /// 一次正常的 SSE 流（无断连）。
    pub fn sse(script: SseScript) -> Self {
        Self::Sse {
            script,
            abort_after_frames: None,
            headers_delay_ms: 0,
        }
    }

    /// 写到第 `frames` 帧后断连的 SSE 流。
    pub fn sse_aborted(script: SseScript, frames: usize) -> Self {
        Self::Sse {
            script,
            abort_after_frames: Some(frames),
            headers_delay_ms: 0,
        }
    }
}

/// 裸 socket 测试服务器。
pub struct RawServer {
    addr: SocketAddr,
    stop: watch::Sender<bool>,
    requests: Arc<AtomicU64>,
    handle: Option<tokio::task::JoinHandle<()>>,
}

impl fmt::Debug for RawServer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RawServer")
            .field("addr", &self.addr)
            .field("requests", &self.requests.load(Ordering::Relaxed))
            .finish()
    }
}

impl RawServer {
    /// 启动服务器（随机本地端口）。
    pub async fn start(behaviour: FaultBehaviour) -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|e| AgentError::internal(format!("无法绑定测试端口：{e}")).with_source(e))?;
        let addr = listener
            .local_addr()
            .map_err(|e| AgentError::internal(format!("无法读取本地端口：{e}")).with_source(e))?;
        let (stop, mut stop_rx) = watch::channel(false);
        let requests = Arc::new(AtomicU64::new(0));
        let counter = Arc::clone(&requests);

        let handle = tokio::spawn(async move {
            loop {
                tokio::select! {
                    changed = stop_rx.changed() => {
                        if changed.is_err() || *stop_rx.borrow() {
                            break;
                        }
                    }
                    accepted = listener.accept() => {
                        match accepted {
                            Ok((stream, _peer)) => {
                                counter.fetch_add(1, Ordering::Relaxed);
                                let b = behaviour.clone();
                                tokio::spawn(async move {
                                    // 单连接失败不得影响服务器。
                                    let _ = handle_conn(stream, b).await;
                                });
                            }
                            Err(_) => break,
                        }
                    }
                }
            }
        });

        Ok(Self {
            addr,
            stop,
            requests,
            handle: Some(handle),
        })
    }

    /// `http://127.0.0.1:<port>`
    pub fn uri(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// 已接受的连接数。
    pub fn request_count(&self) -> u64 {
        self.requests.load(Ordering::Relaxed)
    }

    /// 优雅关闭。
    pub fn shutdown(&mut self) {
        let _ = self.stop.send(true);
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

impl Drop for RawServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

async fn handle_conn(mut stream: TcpStream, behaviour: FaultBehaviour) -> Result<()> {
    read_request_head(&mut stream).await?;

    match behaviour {
        FaultBehaviour::Hang => {
            tokio::time::sleep(HANG_DURATION).await;
        }
        FaultBehaviour::HalfClose {
            status,
            content_length,
            body_prefix,
        } => {
            let head = format!(
                "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {content_length}\r\nConnection: close\r\n\r\n",
                reason_phrase(status)
            );
            write_all(&mut stream, head.as_bytes()).await?;
            write_all(&mut stream, &body_prefix).await?;
            let _ = stream.shutdown().await;
        }
        FaultBehaviour::AbortAfterHeaders => {
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            write_all(&mut stream, head.as_bytes()).await?;
            let _ = stream.shutdown().await;
        }
        FaultBehaviour::Sse {
            script,
            abort_after_frames,
            headers_delay_ms,
        } => {
            if headers_delay_ms > 0 {
                tokio::time::sleep(Duration::from_millis(headers_delay_ms)).await;
            }
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            write_all(&mut stream, head.as_bytes()).await?;

            let mut written = 0usize;
            for chunk in script.chunks() {
                if let SseChunk::Delay(ms) = chunk {
                    tokio::time::sleep(Duration::from_millis(*ms)).await;
                    continue;
                }
                if let Some(limit) = abort_after_frames
                    && written >= limit
                {
                    break;
                }
                if let Some(frame) = crate::sse::render_chunk(chunk) {
                    write_all(&mut stream, frame.as_bytes()).await?;
                    written += 1;
                }
            }
            let _ = stream.shutdown().await;
        }
        FaultBehaviour::SlowBody {
            status,
            body,
            chunk_size,
            chunk_delay_ms,
        } => {
            let head = format!(
                "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                reason_phrase(status),
                body.len()
            );
            write_all(&mut stream, head.as_bytes()).await?;
            let size = chunk_size.max(1);
            for piece in body.chunks(size) {
                write_all(&mut stream, piece).await?;
                if chunk_delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(chunk_delay_ms)).await;
                }
            }
            let _ = stream.shutdown().await;
        }
    }
    Ok(())
}

async fn write_all(stream: &mut TcpStream, bytes: &[u8]) -> Result<()> {
    stream.write_all(bytes).await.map_err(|e| {
        AgentError::connector("raw_server", format!("写响应失败：{e}")).with_source(e)
    })?;
    stream.flush().await.map_err(|e| {
        AgentError::connector("raw_server", format!("刷新响应失败：{e}")).with_source(e)
    })
}

/// 读掉请求头（以及可判定长度的 body），避免对端写缓冲被填满。
async fn read_request_head(stream: &mut TcpStream) -> Result<()> {
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    let deadline = tokio::time::Instant::now() + HEADER_READ_TIMEOUT;

    let head_end = loop {
        if let Some(pos) = find_double_crlf(&buf) {
            break pos;
        }
        let n = tokio::time::timeout_at(deadline, stream.read(&mut chunk))
            .await
            .map_err(|_| {
                AgentError::timeout(
                    "raw_server.read_headers",
                    HEADER_READ_TIMEOUT.as_millis() as u64,
                )
            })?
            .map_err(|e| {
                AgentError::connector("raw_server", format!("读请求失败：{e}")).with_source(e)
            })?;
        if n == 0 {
            return Ok(());
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.len() > 64 * 1024 {
            return Ok(());
        }
    };

    // 尽力读完 body（不关心内容）。
    if let Some(len) = content_length(&buf[..head_end]) {
        let already = buf.len() - (head_end + 4);
        if already < len {
            let mut remaining = len - already;
            while remaining > 0 {
                let n = tokio::time::timeout_at(deadline, stream.read(&mut chunk))
                    .await
                    .map_err(|_| {
                        AgentError::timeout(
                            "raw_server.read_body",
                            HEADER_READ_TIMEOUT.as_millis() as u64,
                        )
                    })?
                    .map_err(|e| {
                        AgentError::connector("raw_server", format!("读请求体失败：{e}"))
                            .with_source(e)
                    })?;
                if n == 0 {
                    break;
                }
                remaining = remaining.saturating_sub(n);
            }
        }
    }
    Ok(())
}

fn find_double_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn content_length(head: &[u8]) -> Option<usize> {
    let text = String::from_utf8_lossy(head);
    for line in text.lines() {
        if let Some((name, value)) = line.split_once(':')
            && name.eq_ignore_ascii_case("content-length")
        {
            return value.trim().parse::<usize>().ok();
        }
    }
    None
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        402 => "Payment Required",
        403 => "Forbidden",
        404 => "Not Found",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        504 => "Gateway Timeout",
        _ => "Status",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_header_end_and_content_length() {
        let raw = b"POST /x HTTP/1.1\r\nContent-Length: 12\r\n\r\n";
        let pos = find_double_crlf(raw);
        assert_eq!(pos, Some(raw.len() - 4));
        assert_eq!(content_length(&raw[..pos.unwrap_or(0)]), Some(12));
    }

    #[test]
    fn missing_content_length_is_none() {
        let raw = b"GET /x HTTP/1.1\r\nHost: a\r\n\r\n";
        let pos = find_double_crlf(raw).unwrap_or(0);
        assert_eq!(content_length(&raw[..pos]), None);
    }

    #[test]
    fn reason_phrase_is_stable() {
        assert_eq!(reason_phrase(429), "Too Many Requests");
        assert_eq!(reason_phrase(418), "Status");
    }
}
