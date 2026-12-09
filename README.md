# agent-by-rust

> 用 Rust 构建的 AI Agent 框架 —— 高性能、类型安全、可嵌入。

[![Rust](https://img.shields.io/badge/rust-1.75%2B-orange.svg)](https://www.rust-lang.org)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)
[![Build](https://img.shields.io/badge/build-passing-brightgreen.svg)]()

一个基于 Rust 的智能体（Agent）运行时：把大语言模型、工具调用、记忆与任务编排组合成一个可嵌入的库。
目标是在不牺牲类型安全与运行效率的前提下，提供一套足够小、足够清晰、易于扩展的 Agent 基础设施。

> ⚠️ 项目处于早期阶段，接口可能频繁调整。欢迎提 Issue 讨论设计方向。

---

## 目录

- [核心特性](#核心特性)
- [架构概览](#架构概览)
- [快速开始](#快速开始)
- [核心概念](#核心概念)
- [配置](#配置)
- [项目结构](#项目结构)
- [开发](#开发)
- [Roadmap](#roadmap)
- [贡献](#贡献)
- [许可证](#许可证)

---

## 核心特性

- **类型安全的工具调用** —— 通过 trait 定义工具，入参/出参由 serde 与 schema 校验，编译期拦住大部分错配。
- **ReAct 风格的执行循环** —— 思考 → 选工具 → 执行 → 观察 → 收敛，支持最大步数、超时与中断。
- **可插拔的模型后端** —— 统一 `LlmClient` 抽象，可对接 OpenAI 兼容接口、Anthropic、本地模型等。
- **分层记忆（Memory）** —— 短期上下文窗口 + 长期向量/键值存储，支持裁剪与摘要压缩。
- **流式输出** —— 基于 `Stream` 的 token 级流式响应与中间事件回调。
- **并发与取消** —— 基于 `tokio` 的异步运行时，配合 `CancellationToken` 支持随时中止任务。
- **可观测性** —— 内置 tracing span 与结构化日志，便于追踪每一步决策与耗时。
- **可嵌入** —— 既可作为库引入其他 Rust 服务，也可作为独立 CLI / HTTP 服务运行。

## 架构概览

```
            ┌──────────────────────────────┐
            │           Agent              │
            │  (目标 / 系统提示 / 策略)     │
            └──────────────┬───────────────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
   ┌────▼─────┐     ┌──────▼──────┐    ┌──────▼──────┐
   │  Planner │     │  Executor   │    │   Memory    │
   │ 任务拆解  │     │ ReAct 循环   │    │ 短期 / 长期  │
   └────┬─────┘     └──────┬──────┘    └──────┬──────┘
        │                  │                  │
        │           ┌──────▼──────┐           │
        │           │ Tool Router │           │
        │           └──────┬──────┘           │
        │                  │                  │
        │        ┌─────────┼─────────┐        │
        │   ┌────▼───┐ ┌───▼────┐ ┌──▼─────┐  │
        │   │ Tool A │ │ Tool B │ │ Tool C │  │
        │   └────────┘ └────────┘ └────────┘  │
        │                  │                  │
        └──────────┬───────▼───────┬──────────┘
                   │   LlmClient   │
                   │ (模型后端抽象)  │
                   └───────────────┘
```

**数据流**：用户输入 → Agent 组装上下文（系统提示 + 记忆）→ Planner 判断是否需要拆解 →
Executor 进入 ReAct 循环调用 LLM → 若产生工具调用则经 Tool Router 分发执行 →
工具结果回写为 observation → 直至得出最终答案或触发终止条件 → 写入记忆并返回。

## 快速开始

### 环境要求

- Rust `1.75` 或更高版本（推荐使用 [rustup](https://rustup.rs) 管理）
- 一个可用的 LLM API Key（OpenAI 兼容接口或本地模型服务）

### 安装

```bash
git clone https://github.com/xiaoganggithub/agent-by-rust.git
cd agent-by-rust
cargo build --release
```

### 作为库使用

```toml
# Cargo.toml
[dependencies]
agent-by-rust = { git = "https://github.com/xiaoganggithub/agent-by-rust.git" }
tokio = { version = "1", features = ["full"] }
serde_json = "1"
```

```rust
use agent_by_rust::{Agent, AgentConfig, llm::OpenAiClient, tool::{Tool, ToolResult}};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // 1. 准备模型后端
    let llm = OpenAiClient::from_env()?; // 读取 OPENAI_API_KEY / OPENAI_BASE_URL

    // 2. 定义工具
    let tools = vec![
        Tool::new("search", "搜索互联网内容", |args: serde_json::Value| async move {
            // TODO: 替换为真实实现
            ToolResult::ok(format!("搜索结果：{}", args))
        }),
    ];

    // 3. 构建 Agent 并运行
    let agent = Agent::builder()
        .llm(llm)
        .tools(tools)
        .config(AgentConfig {
            max_steps: 10,
            temperature: 0.2,
            ..Default::default()
        })
        .build()?;

    let answer = agent.run("帮我查一下 Rust 的异步运行时有哪些").await?;
    println!("{answer}");
    Ok(())
}
```

### 作为命令行运行

```bash
export OPENAI_API_KEY="sk-..."
cargo run --release -- --prompt "用三句话解释什么是 Agent"
```

## 核心概念

### Tool（工具）

工具是 Agent 与外部世界交互的唯一通道。每个工具需要提供：名称、给模型看的描述、JSON Schema 入参定义，以及一个异步执行函数。

```rust
#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    fn parameters(&self) -> serde_json::Value; // JSON Schema
    async fn call(&self, args: serde_json::Value) -> ToolResult;
}
```

### Memory（记忆）

- **短期记忆**：当前会话的消息序列，超过窗口上限时按策略裁剪或摘要压缩。
- **长期记忆**：跨会话持久化的键值 / 向量存储，供检索增强。

### Executor（执行器）

负责 ReAct 循环的收敛控制：最大步数、单步超时、整体超时、工具失败重试策略、终止条件判断。

### Planner（规划器）

可选组件，负责把复杂目标拆解为子任务列表，并维护任务状态（待办 / 进行中 / 已完成）。

## 配置

支持环境变量与配置文件（`agent.toml`）两种方式，环境变量优先级更高。

| 配置项 | 环境变量 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `llm.api_key` | `OPENAI_API_KEY` | — | 模型服务密钥 |
| `llm.base_url` | `OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI 兼容接口地址 |
| `llm.model` | `AGENT_MODEL` | `gpt-4o-mini` | 模型名称 |
| `agent.max_steps` | `AGENT_MAX_STEPS` | `10` | 单次任务最大循环步数 |
| `agent.step_timeout_ms` | `AGENT_STEP_TIMEOUT_MS` | `60000` | 单步超时时间 |
| `memory.window_size` | `AGENT_MEMORY_WINDOW` | `20` | 短期记忆保留消息数 |
| `log.level` | `RUST_LOG` | `info` | 日志级别 |

```toml
# agent.toml
[llm]
base_url = "https://api.openai.com/v1"
model = "gpt-4o-mini"
temperature = 0.2

[agent]
max_steps = 10
step_timeout_ms = 60000

[memory]
window_size = 20
```

## 项目结构

```
agent-by-rust/
├── Cargo.toml
├── agent.toml              # 默认配置文件
├── src/
│   ├── lib.rs              # 库入口，导出公共 API
│   ├── main.rs             # CLI 入口
│   ├── agent.rs            # Agent 组装与对外门面
│   ├── config.rs           # 配置加载与校验
│   ├── llm/                # 模型后端抽象与各实现
│   │   ├── mod.rs          # LlmClient trait、消息与用量类型
│   │   ├── openai.rs       # OpenAI 兼容接口实现
│   │   └── sse.rs          # 流式解析
│   ├── tool/               # 工具注册、分发与内置工具
│   ├── memory/             # 短期 / 长期记忆实现
│   ├── executor.rs         # ReAct 执行循环
│   ├── planner.rs          # 任务拆解
│   └── error.rs            # 统一错误类型
├── examples/               # 可运行示例
├── tests/                  # 集成测试
└── benches/                # 性能基准
```

> 当前仓库尚处于初始化阶段，上述结构为规划蓝图，会随实现推进逐步落地。

## 开发

```bash
# 格式化
cargo fmt --all

# 静态检查
cargo clippy --all-targets -- -D warnings

# 运行测试
cargo test --all

# 运行示例
cargo run --example basic_agent

# 性能基准
cargo bench
```

提交前建议执行一次完整检查：

```bash
cargo fmt --all && cargo clippy --all-targets -- -D warnings && cargo test --all
```

## Roadmap

- [ ] 核心 `LlmClient` 抽象与 OpenAI 兼容后端
- [ ] 工具注册表与 JSON Schema 校验
- [ ] ReAct 执行循环（含超时、重试、取消）
- [ ] 短期记忆裁剪与摘要压缩
- [ ] 流式响应与中间事件回调
- [ ] 长期记忆（向量检索）接入
- [ ] 多 Agent 协作 / 子任务委派
- [ ] HTTP 服务模式（`agent serve`）
- [ ] 完整的 tracing 埋点与指标导出
- [ ] 文档站点与更多示例

## 贡献

欢迎任何形式的贡献：Issue 讨论设计、PR 补齐实现、文档与示例改进。

1. Fork 本仓库
2. 创建特性分支：`git checkout -b feat/your-feature`
3. 提交改动：`git commit -m "feat: add your feature"`
4. 推送分支：`git push origin feat/your-feature`
5. 提交 Pull Request

提交信息建议遵循 [Conventional Commits](https://www.conventionalcommits.org/) 规范。

## 许可证

本项目基于 [MIT License](./LICENSE) 开源。

---

如果这个项目对你有帮助，欢迎点个 ⭐️ Star 支持一下。
