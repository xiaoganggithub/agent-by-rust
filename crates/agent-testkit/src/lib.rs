//! # agent-testkit
//!
//! 测试基座（INF-06）：可脚本化 mock HTTP 服务、事件录制与重放、golden transcript、
//! 工具沙箱 fixture。
//!
//! 目标：**CI 全程无外网依赖**，且一条命令可回放指定 turn 的完整交互。
//!
//! ## 待实现
//! - [ ] INF-06 可脚本化 mock 服务（支持注入 429/500/超时/半包断连/402）
//! - [ ] INF-06 SSE 流式响应脚本（含 keep-alive 注释、tool_calls 增量分片）
//! - [ ] INF-06 事件录制器（JSONL）与重放器
//! - [ ] INF-06 golden transcript 格式 + `insta` 快照辅助
//! - [ ] INF-06 工具沙箱 fixture（临时工作区 + 路径边界断言）

pub use agent_core;
