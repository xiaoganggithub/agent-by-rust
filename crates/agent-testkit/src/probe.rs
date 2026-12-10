//! 极简 HTTP/SSE 探针客户端（测试专用，无外网）。
//!
//! 目的：让测试可以在不引入重量级客户端的情况下断言服务端行为（状态码、半包断连、
//! keep-alive、分片间隔、超时）。只支持 `http://host:port` 的明文 HTTP/1.1。

use std::time::{Duration, Instant};

use agent_core::error::{AgentError, Result};
use serde_json::Value;

/// 一次请求。
#[derive(Debug, Clone)]
pub struct ProbeRequest {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Option<Vec<u8>>,
    /// 整体超时（读响应头 + body）。
    pub timeout: Duration,
}

impl ProbeRequest {
    pub fn get(path: impl Into<String>) -> Self {
        Self {
            method: "GET".into(),
            path: path.into(),
            headers: Vec::new(),
            body: None,
            timeout: Duration::from_secs(5),
        }
    }

    pub fn post_json(path: impl Into<String>, body: &Value) -> Self {
        Self {
            method: "POST".into(),
            path: path.into(),
            headers: vec![("content-type".into(), "application/json".into())],
            body: Some(body.to_string().into_bytes()),
            timeout: Duration::from_secs(5),
        }
    }

    pub fn header(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((key.into(), value.into()));
        self
    }

    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

/// 一次响应。
#[derive(Debug, Clone)]
pub struct ProbeResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    /// body 字节数是否少于 `Content-Length`（半包断连）。
    pub truncated: bool,
    pub elapsed_ms: u64,
}

impl ProbeResponse {
    pub fn body_string(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    pub fn json(&self) -> Result<Value> {
        serde_json::from_slice(&self.body).map_err(|e| {
            AgentError::connector("http_probe", format!("响应不是合法 JSON：{e}")).with_source(e)
        })
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// 解析出的一条 SSE 帧。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SseFrame {
    /// `data:` 行内容。
    Data(String),
    /// `data: [DONE]`。
    Done,
    /// 注释帧（`: keep-alive`）。
    Comment(String),
}

/// 一次 SSE 抓取结果。
#[derive(Debug, Clone, Default)]
pub struct SseCapture {
    pub frames: Vec<SseFrame>,
    /// 连接是否在帧边界不完整时断开（半包）。
    pub truncated: bool,
    /// 首帧到达耗时（毫秒）。
    pub first_frame_ms: Option<u64>,
    pub elapsed_ms: u64,
}

impl SseCapture {
    /// 所有 `data:` 行（按序，含 `[DONE]`）。
    pub fn data_lines(&self) -> Vec<&str> {
        self.frames
            .iter()
            .filter_map(|f| match f {
                SseFrame::Data(d) => Some(d.as_str()),
                _ => None,
            })
            .collect()
    }

    pub fn comment_count(&self) -> usize {
        self.frames
            .iter()
            .filter(|f| matches!(f, SseFrame::Comment(_)))
            .count()
    }

    pub fn has_done(&self) -> bool {
        self.frames.iter().any(|f| matches!(f, SseFrame::Done))
    }
}

/// 探针客户端。
#[derive(Debug, Clone)]
pub struct HttpProbe {
    host: String,
    port: u16,
}

impl HttpProbe {
    /// 从 `http://host:port` 构造。
    pub fn new(uri: &str) -> Result<Self> {
        let rest = uri.strip_prefix("http://").ok_or_else(|| {
            AgentError::invalid_argument("uri", format!("仅支持 http:// ：{uri}"))
        })?;
        let authority = rest.split('/').next().unwrap_or(rest);
        let (host, port) = match authority.rsplit_once(':') {
            Some((h, p)) => (
                h.to_string(),
                p.parse::<u16>().map_err(|_| {
                    AgentError::invalid_argument("uri", format!("端口非法：{authority}"))
                })?,
            ),
            None => (authority.to_string(), 80),
        };
        Ok(Self { host, port })
    }

    fn addr(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }

    /// 发起一次请求并读完响应（到 EOF 或超时）。
    pub async fn request(&self, req: ProbeRequest) -> Result<ProbeResponse> {
        let started = Instant::now();
        let fut = self.request_inner(&req);
        tokio::time::timeout(req.timeout, fut)
            .await
            .map_err(|_| AgentError::timeout("http_probe", req.timeout.as_millis() as u64))?
            .map(|mut r| {
                r.elapsed_ms = started.elapsed().as_millis() as u64;
                r
            })
    }

    async fn request_inner(&self, req: &ProbeRequest) -> Result<ProbeResponse> {
        use tokio::io::AsyncWriteExt;
        let mut stream = tokio::net::TcpStream::connect(self.addr())
            .await
            .map_err(|e| {
                AgentError::connector("http_probe", format!("连接失败：{e}")).with_source(e)
            })?;

        let mut head = format!(
            "{} {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n",
            req.method,
            req.path,
            self.addr()
        );
        for (k, v) in &req.headers {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
        let body = req.body.clone().unwrap_or_default();
        head.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
        stream.write_all(head.as_bytes()).await.map_err(|e| {
            AgentError::connector("http_probe", format!("写请求失败：{e}")).with_source(e)
        })?;
        if !body.is_empty() {
            stream.write_all(&body).await.map_err(|e| {
                AgentError::connector("http_probe", format!("写请求体失败：{e}")).with_source(e)
            })?;
        }
        stream.flush().await.map_err(|e| {
            AgentError::connector("http_probe", format!("刷新失败：{e}")).with_source(e)
        })?;

        let raw = read_to_end(&mut stream).await?;
        parse_response(&raw)
    }

    /// 抓取 SSE 流（逐帧解析，记录首帧时间与是否半包）。
    pub async fn sse(&self, req: ProbeRequest) -> Result<SseCapture> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let started = Instant::now();
        let deadline = tokio::time::Instant::now() + req.timeout;

        let mut stream = tokio::net::TcpStream::connect(self.addr())
            .await
            .map_err(|e| {
                AgentError::connector("http_probe", format!("连接失败：{e}")).with_source(e)
            })?;
        let mut head = format!(
            "{} {} HTTP/1.1\r\nHost: {}\r\nAccept: text/event-stream\r\nConnection: close\r\n",
            req.method,
            req.path,
            self.addr()
        );
        for (k, v) in &req.headers {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
        let body = req.body.clone().unwrap_or_default();
        head.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
        stream.write_all(head.as_bytes()).await.map_err(|e| {
            AgentError::connector("http_probe", format!("写请求失败：{e}")).with_source(e)
        })?;
        if !body.is_empty() {
            stream.write_all(&body).await.map_err(|e| {
                AgentError::connector("http_probe", format!("写请求体失败：{e}")).with_source(e)
            })?;
        }

        let mut capture = SseCapture::default();
        let mut raw = Vec::new();
        let mut chunk = [0u8; 4096];
        let mut header_done = false;
        let mut pending = String::new();

        loop {
            let n = tokio::time::timeout_at(deadline, stream.read(&mut chunk))
                .await
                .map_err(|_| AgentError::timeout("http_probe.sse", req.timeout.as_millis() as u64))?
                .map_err(|e| {
                    AgentError::connector("http_probe", format!("读流失败：{e}")).with_source(e)
                })?;
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&chunk[..n]);

            if !header_done {
                if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    header_done = true;
                    let body_start = pos + 4;
                    pending.push_str(&String::from_utf8_lossy(&raw[body_start..]));
                    raw.truncate(body_start);
                } else {
                    continue;
                }
            } else {
                pending.push_str(&String::from_utf8_lossy(&chunk[..n]));
            }

            while let Some(idx) = pending.find("\n\n") {
                let block: String = pending.drain(..idx + 2).collect();
                for frame in parse_sse_block(&block) {
                    if capture.first_frame_ms.is_none() {
                        capture.first_frame_ms = Some(started.elapsed().as_millis() as u64);
                    }
                    capture.frames.push(frame);
                }
            }
        }

        // 半包判定：尾部残留（未以空行结束）或缺失 [DONE] 终止帧。
        // 服务端中途断连时帧可能刚好完整结束，但流没有 [DONE]，必须判为半包。
        capture.truncated = !pending.trim().is_empty() || !capture.has_done();
        capture.elapsed_ms = started.elapsed().as_millis() as u64;
        Ok(capture)
    }
}

async fn read_to_end(stream: &mut tokio::net::TcpStream) -> Result<Vec<u8>> {
    use tokio::io::AsyncReadExt;
    let mut raw = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let n = stream.read(&mut chunk).await.map_err(|e| {
            AgentError::connector("http_probe", format!("读响应失败：{e}")).with_source(e)
        })?;
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&chunk[..n]);
    }
    Ok(raw)
}

fn parse_response(raw: &[u8]) -> Result<ProbeResponse> {
    let head_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| AgentError::connector("http_probe", "响应缺少头部结束符"))?;
    let head = String::from_utf8_lossy(&raw[..head_end]).into_owned();
    let body = raw[head_end + 4..].to_vec();

    let mut lines = head.lines();
    let status_line = lines
        .next()
        .ok_or_else(|| AgentError::connector("http_probe", "响应缺少状态行"))?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| AgentError::connector("http_probe", format!("状态码非法：{status_line}")))?;

    let mut headers = Vec::new();
    let mut declared_len: Option<usize> = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let (k, v) = (k.trim().to_string(), v.trim().to_string());
            if k.eq_ignore_ascii_case("content-length") {
                declared_len = v.parse::<usize>().ok();
            }
            headers.push((k, v));
        }
    }

    let truncated = declared_len.map(|len| body.len() < len).unwrap_or(false);
    Ok(ProbeResponse {
        status,
        headers,
        body,
        truncated,
        elapsed_ms: 0,
    })
}

fn parse_sse_block(block: &str) -> Vec<SseFrame> {
    let mut frames = Vec::new();
    for line in block.lines() {
        if let Some(rest) = line.strip_prefix(':') {
            frames.push(SseFrame::Comment(rest.trim().to_string()));
        } else if let Some(rest) = line.strip_prefix("data:") {
            let data = rest.trim().to_string();
            if data == "[DONE]" {
                frames.push(SseFrame::Done);
            } else {
                frames.push(SseFrame::Data(data));
            }
        }
    }
    frames
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_authority() {
        let p = HttpProbe::new("http://127.0.0.1:8080/base").expect("parse");
        assert_eq!(p.addr(), "127.0.0.1:8080");
        let p = HttpProbe::new("http://example.com").expect("parse");
        assert_eq!(p.addr(), "example.com:80");
        assert!(HttpProbe::new("https://x").is_err());
    }

    #[test]
    fn parses_response_and_detects_truncation() {
        let raw = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 10\r\n\r\n{\"a\":1}";
        let r = parse_response(raw).expect("parse");
        assert_eq!(r.status, 200);
        assert_eq!(r.header("content-type"), Some("application/json"));
        assert!(r.truncated, "body 少于 Content-Length 应判定为半包");
        assert_eq!(r.body_string(), "{\"a\":1}");
    }

    #[test]
    fn complete_body_is_not_truncated() {
        let raw = b"HTTP/1.1 429 Too Many Requests\r\nContent-Length: 2\r\n\r\n{}";
        let r = parse_response(raw).expect("parse");
        assert_eq!(r.status, 429);
        assert!(!r.truncated);
    }

    #[test]
    fn parses_sse_blocks_including_comments() {
        let frames = parse_sse_block(": keep-alive\ndata: {\"a\":1}\n\n");
        assert_eq!(
            frames,
            vec![
                SseFrame::Comment("keep-alive".into()),
                SseFrame::Data("{\"a\":1}".into())
            ]
        );
        assert_eq!(parse_sse_block("data: [DONE]\n\n"), vec![SseFrame::Done]);
    }
}
