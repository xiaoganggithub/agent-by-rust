//! # agent-testkit
//!
//! 测试基座（INF-06）：可脚本化 mock HTTP 服务、事件录制与重放、golden transcript、
//! 工具沙箱 fixture、事件总线实现。
//!
//! 目标：**CI 全程无外网依赖**，且一条命令可回放指定 turn 的完整交互。
//!
//! ## 模块
//!
//! - [`bus`]：生产可用事件总线（有界通道 + 显式背压 + 丢弃计数 + `DropHandler`）
//! - [`mock`]：基于 wiremock 的可脚本化 mock 服务（响应序列 + 429/402/403/500/504 注入 + 延迟）
//! - [`raw`]：裸 socket 故障服务器（半包断连、永不响应、慢 body、按帧间隔的 SSE）
//! - [`sse`]：SSE 流式响应脚本（content / reasoning_content / tool_calls 增量 + keep-alive）
//! - [`probe`]：极简 HTTP/SSE 探针客户端（测试断言用）
//! - [`record`]：事件录制器（JSONL）与重放器（容忍未知种类与更高 schema 版本）
//! - [`golden`]：golden transcript 格式 + 归一化 + `insta` 快照辅助
//! - [`sandbox`]：工具沙箱 fixture（临时工作区 + 路径边界断言）
//! - [`contract`]：DeepSeek 请求契约校验（`reasoning_content` 回传等）
//!
//! ## 对应任务
//!
//! INF-06（测试与 fixture 基座）、INF-03（事件总线的可运行实现，供 OPS/EVAL 复用）。
//!
//! ## 硬约束
//!
//! 库代码禁止 `unwrap`/`expect`/panic；错误统一用 [`agent_core::AgentError`]。
//! 所有网络服务只绑定 `127.0.0.1`，不产生外网依赖。

pub mod bus;
pub mod contract;
pub mod golden;
pub mod mock;
pub mod probe;
pub mod raw;
pub mod record;
pub mod sandbox;
pub mod sse;

pub use agent_core;

pub use bus::{BusConfig, DropCounts, EventBus, EventReceiver, RecvError};
pub use contract::{ContractViolation, assert_chat_request, check_chat_request};
pub use golden::{
    NormalizeOptions, Transcript, assert_events_snapshot, assert_transcript_snapshot,
};
pub use mock::{MockError, MockLlmServer, MockReply, RequestRecord};
pub use probe::{HttpProbe, ProbeRequest, ProbeResponse, SseCapture, SseFrame};
pub use raw::{FaultBehaviour, RawServer};
pub use record::{
    EventRecorder, EventReplayer, RecordOptions, ReplayOptions, Replayed, events_to_jsonl,
    load_events, replay_turn_file,
};
pub use sandbox::Sandbox;
pub use sse::{SseChunk, SseScript};
