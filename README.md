# agent-by-rust

> 用 Rust 构建的 AI Agent 框架 —— 契约优先、可嵌入、可观测。

[![Rust](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](https://www.rust-lang.org)
[![Edition](https://img.shields.io/badge/edition-2024-blue.svg)](https://doc.rust-lang.org/edition-guide/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)
[![Tests](https://img.shields.io/badge/tests-513%20passed-brightgreen.svg)](#开发)

一个基于 Rust 的智能体运行时：把大语言模型、工具调用、上下文与权限编排组合成一个**可嵌入的库**和一个**独立 CLI**。架构上先定义契约层 `agent-core`，各模块只依赖 trait、不依赖彼此实现，因此可以并行开发、独立测试、任意替换。

> 当前状态：**M1 最小闭环已完成**（2026-12-10）。M1 三条出口标准全部通过，全 workspace 513 项测试全绿。接口仍可能在 M2–M5 调整，但契约层的核心约束已固化。

---

## 目录

- [已落地能力](#已落地能力)
- [核心设计约束](#核心设计约束)
- [架构概览](#架构概览)
- [快速开始](#快速开始)
- [配置](#配置)
- [安全边界](#安全边界)
- [项目结构](#项目结构)
- [开发](#开发)
- [Roadmap](#roadmap)
- [设计文档](#设计文档)
- [贡献](#贡献)
- [许可证](#许可证)

---

## 已落地能力

| 能力 | 状态 | 实现位置 |
| --- | --- | --- |
| 契约层（错误/ID/事件/消息/能力矩阵/任务/trait） | ✅ | `agent-core` |
| 四层配置合并 + 字段路径级 fail-fast 校验 | ✅ | `agent-config` |
| DeepSeek Chat Completions 适配器（流式 + 工具调用） | ✅ | `agent-llm` |
| ReAct 运行时（状态机 / 请求管线 / 参数决策 / 取消 / 成本账本） | ✅ | `agent-runtime` |
| 工具注册表 + 5 个内置工具 | ✅ | `agent-tools` |
| D9 权限（只读 Auto / 写 Ask / 不可逆永不 Auto）+ 审批 + 审计 | ✅ | `agent-permission` |
| 上下文稳定前缀组装 + 保配对压缩 | ✅ | `agent-context` |
| 事件录制 / 脱敏 / JSONL 重放 | ✅ | `agent-testkit` |
| 评测指标 / 事件聚合 / 评测集 / 离线对比 | ✅ | `agent-eval` |
| CLI 装配层（`run` / `config check` / `config info`） | ✅ | `agent-cli` |
| 长期记忆（短期/长期、会话/全局） | 🚧 | `agent-memory` 骨架，M2 实现 |
| Skill 动态加载 / RAG / 连接器 / 多模态 / 多 Agent | 🚧 | 规划中，见 [Roadmap](#roadmap) |

**M1 出口标准（全部通过）**

1. 需要 2 次工具调用的任务端到端通过，history 中 `reasoning_content` 与工具调用配对完整；
2. 危险操作必被询问，拒绝后不执行；不可逆工具不提供「本会话始终允许」；
3. 一次 turn 的事件可完整录制 → 重放，且 ID 严格单调递增（`docs/development-task-list.md` §3.1）。

---

## 核心设计约束

这些不是风格偏好，是**红线**，改动时先读 `agent-core/src/lib.rs` 的模块说明：

1. **契约优先**：所有模块只依赖 `agent-core` 的 trait；`agent-core` 零业务 IO（依赖树里没有 reqwest / rusqlite / sqlx）。
2. **事件先行**：`AgentEvent` 带 `schema_version`，事件总线是 EVAL/OPS 的唯一数据源，事后补埋点等于重写。
3. **`reasoning_content` 是一等字段**：携带 tools 时必须完整回传历史思考内容，否则 DeepSeek 返回 400；运行时有前置校验。
4. **能力矩阵驱动**：provider 差异一律经 `ModelCapabilities` 判断，禁止 `if model == "deepseek-..."`；被剔除的参数必须记录 `ParamDecision` 原因。
5. **缓存前缀稳定**：上下文「稳定前缀在前、只追加不回改」，并生成 `prefix_fingerprint`。DeepSeek 缓存未命中价约为命中的 50 倍。
6. **权限底线**：只读 Auto、写操作 Ask、不可逆操作永不 Auto；审批策略由设计者定义，不由 Agent 自决。
7. **密钥不进 argv**：CLI 没有 `--api-key` 参数，密钥只通过 `SecretRef` 从环境变量 / keyring / 外部命令解析。

---

## 架构概览

### 拓扑

```
                        ┌──────────────────────────────────┐
                        │   agent-cli / 库调用方             │
                        │   run · config check|info         │
                        └────────────────┬─────────────────┘
                                         │ 装配（依赖注入）
   ┌──────────────┐  ┌──────────────┐  ┌──▼─────────────┐  ┌──────────────┐
   │ agent-config │  │  agent-llm   │  │ agent-runtime  │  │  agent-eval  │
   │ 四层配置     │  │ DeepSeek适配 │  │ ReAct/预算/取消│  │ 指标/离线评测│
   └──────┬───────┘  └──────┬───────┘  └──┬─────────────┘  └──────────────┘
          │                 │             │
          │        ┌────────▼───────┐  ┌──▼─────────────┐  ┌────────────────┐
          │        │  agent-tools   │  │  agent-context │  │ agent-permission│
          │        │ 5 个内置工具   │  │ 稳定前缀/压缩  │  │ D9 审批/审计   │
          │        └────────────────┘  └────────────────┘  └────────────────┘
          │
   ┌──────▼──────────────────────────────────────────────────────────────────┐
   │                    agent-core（契约层，零业务 IO）                       │
   │ traits(llm/tool/permission/context) · event · message · capabilities    │
   │ ids · cancel · pricing · task · error                                    │
   └─────────────────────────────────────────────────────────────────────────┘
```

### 角色职责

| crate | 职责 | 依赖 | 可替换点 |
| --- | --- | --- | --- |
| `agent-core` | 类型、trait、事件契约；零业务 IO | 仅基础库 | —（改契约需 ADR） |
| `agent-config` | 四层配置、fail-fast 校验、密钥引用与脱敏 | `agent-core` | provider 事实表 |
| `agent-llm` | DeepSeek Chat Completions、SSE、错误映射 | `agent-core` | `LlmClient` 实现 |
| `agent-tools` | 注册表、超时/取消执行、5 个内置工具 | `agent-core` | `Tool` 实现 |
| `agent-permission` | D9 决策、审批通道、审计、风险分级 | `agent-core` | `PermissionEngine` |
| `agent-context` | 稳定前缀组装、保配对压缩、预算 | `agent-core` | `ContextAssembler` / `ContextCompactor` |
| `agent-runtime` | ReAct 状态机、请求管线、参数决策、成本账本 | **`agent-core` trait** | 全部能力由构造参数注入 |
| `agent-eval` | 指标字典、事件聚合、评测集、离线对比 | `agent-core` | `Judge` |
| `agent-testkit` | mock HTTP/SSE、故障注入、事件录制重放 | `agent-core` | —（测试基座） |
| `agent-cli` | 加载配置 → 注入实现 → 调 runtime → 映射退出码 | 上述实现 | 配置文件 |
| `agent-memory` | 长期记忆（M2 实现） | `agent-core` | 存储后端 |

### 数据流

用户输入 → CLI 解析参数 → 四层配置合并（`SecretRef` 解析密钥）→ 装配运行时 →
上下文组装（稳定前缀在前）→ 参数决策（能力矩阵过滤 + 留痕）→ LLM 请求 →
工具调用经权限门（只读 Auto / 写 Ask）→ observation 回灌 → 直到最终答案或终止条件 →
事件总线（脱敏后写 JSONL）→ EVAL 可离线重放与对比。

---

## 快速开始

### 环境要求

- Rust `1.85+`，`edition 2024`（仓库自带 `rust-toolchain.toml`，推荐 [rustup](https://rustup.rs)）
- 一个可用的 DeepSeek API Key（当前唯一实现的 provider）

### 构建与运行 CLI

```bash
git clone https://github.com/xiaoganggithub/agent-by-rust.git
cd agent-by-rust
cargo build --release -p agent-cli

export DEEPSEEK_API_KEY="sk-..."        # 密钥只走环境变量，不是命令行参数
cargo run -p agent-cli -- config check  # 启动前校验配置
cargo run -p agent-cli -- config info   # 查看脱敏后的生效配置

cargo run -p agent-cli -- run --prompt "读 README.md 并总结"
echo "读 README.md 并总结" | cargo run -p agent-cli -- run
```

`run` 参数：`--model/-m`（模型别名）、`--prompt/-p`（省略则读 stdin）、`--max-steps`、`--budget`（元）。全局参数 `--config <PATH>`、`--log-level <LEVEL>`。

退出码：`0` 成功 · `1` 其他错误 · `2` 配置/参数错误 · `3` 权限拒绝或需人工介入 · `4` 预算超限 · `130` 用户取消（Ctrl-C）。

### 作为库使用

快速嵌入（复用 CLI 已装配好的链路）：

```rust
use agent_cli::{Cli, CliEnv, run_command};
use agent_core::CancelToken;
use clap::Parser;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::try_parse_from(["agent", "run", "--prompt", "读 README.md 并总结"])?;
    let outcome = run_command(cli, &CliEnv::from_process(), None, CancelToken::new()).await?;
    println!("{outcome:?}");
    Ok(())
}
```

深度定制：直接用 `agent-runtime`，注入自己的 `LlmClient`、`ToolRegistry`、`PermissionEngine`、`ContextAssembler` 和 `EventSink`（可运行范式见 `crates/agent-runtime/tests/m1_acceptance.rs`）：

```rust
use std::sync::Arc;
use agent_runtime::{AgentRuntime, TurnRequest};
use agent_core::traits::{llm::LlmClient, tool::ToolRegistry, permission::PermissionEngine, context::ContextAssembler};
use agent_core::event::EventSink;

# async fn run(
#     llm: Arc<dyn LlmClient>,
#     tools: Arc<dyn ToolRegistry>,
#     permission: Arc<dyn PermissionEngine>,
#     context: Arc<dyn ContextAssembler>,
#     events: Arc<dyn EventSink>,
# ) -> agent_core::Result<()> {
let runtime = AgentRuntime::builder(llm, tools, permission, context, events).build()?;
let outcome = runtime.run_turn(TurnRequest::new("读一下 README 并总结")).await?;
println!("{:?}: {:?}", outcome.stop_reason, outcome.final_answer);
# Ok(())
# }
```

对应依赖（本仓库尚未发布到 crates.io）：

```toml
[dependencies]
agent-cli = { git = "https://github.com/xiaoganggithub/agent-by-rust.git", package = "agent-cli" }
agent-core = { git = "https://github.com/xiaoganggithub/agent-by-rust.git", package = "agent-core" }
clap = { version = "4", features = ["derive"] }
tokio = { version = "1", features = ["full"] }
```

---

## 配置

默认读取 `~/.config/agent-by-rust/config.toml`，不存在时用内置默认。分层优先级：

```
内置默认  <  配置文件  <  环境变量（AGENT_CONFIG__ 前缀）  <  运行时覆盖
```

环境变量用双下划线表示路径层级，例如 `AGENT_CONFIG__LLM__MODEL=deepseek-v4-pro`。写错任何字段名都会启动失败并指出字段路径。

一份最小可用配置（省略字段走内置默认）：

```toml
schema_version = 1

[llm]
provider = "deepseek"
model = "deepseek-flash"     # 别名由 provider 事实表解析
stream = true

[llm.thinking]
enabled = false              # DeepSeek 默认开启思考；显式关闭以控成本与延迟

[request]
timeout_ms = 120_000
stream_idle_timeout_ms = 300_000   # 必须 < 600_000，否则服务端断连

[limits.budget]
max_cost_cny = 20.0
max_steps = 50

[context]
stable_prefix = true         # 红线：禁止关闭
compaction_trigger_ratio = 0.85

[tools]
enabled = true
parallel_tool_calls = true

[permissions]
mode = "default"             # 只读 Auto + 写 Ask
allow_session_grant = true   # 不可逆操作永不提供

[telemetry]
redaction = "full"           # 生产唯一允许值
persist_events = true
max_payload_bytes = 262_144

[secrets]
allow_plaintext = false      # 必须为 false

[secrets.api_key]
kind = "env"
var = "DEEPSEEK_API_KEY"

[pricing]
use_placeholder_prices = true  # 占位价；生产必须 false 并提供 overrides
```

内置工具：`read_file`、`list_dir`、`search_text`、`write_file`、`run_command`。写工具和执行命令默认走 Ask。

---

## 安全边界

按「必须 / 建议 / 可选」分档，取舍理由一并给出：

**必须**

- 密钥只经 `SecretRef`（env / keyring / command）解析；`secrets.allow_plaintext = false`，CLI 无 `--api-key`，避免密钥进入 argv、shell 历史和进程列表。
- `permissions.mode = "default"`，不可逆操作永不 Auto；这是防误删/误执行的最后一道门。
- `context.stable_prefix = true`；DeepSeek 缓存未命中价约为命中的 50 倍，回改前缀会直接放大成本。
- `telemetry.redaction = "full"`；事件是 EVAL/OPS 唯一数据源，落盘原文一旦泄漏无法事后补救。
- 带 tools 的历史消息必须保留 `reasoning_content`；缺失会导致 400，运行时已前置拦截。

**建议**

- 生产环境关闭 `pricing.use_placeholder_prices` 并配置 `pricing.overrides`；内置单价是按量级估算的占位值，直接用于生产账本会严重低估成本。
- 按部署规模收紧 `limits.budget`；DeepSeek 峰谷价差约 2 倍，pro 约为 flash 的 4 倍，模型路由与思考强度是成本控制第一杠杆。
- 单步超时与流式空闲超时分开设置；10 分钟无推理会让服务端断连。

**可选**

- keyring 密钥源：需显式开启 feature（当前默认关闭）。
- strict 工具 schema：DeepSeek Beta 能力，开启时 `base_url` 必须指向 `/beta`。

涉及用户数据的部署请另外评估隐私与合规边界（是否记录完整 prompt/响应、保留期、敏感数据外发拦截）。

---

## 项目结构

```
agent-by-rust/
├── Cargo.toml                  # workspace + 统一依赖版本
├── rust-toolchain.toml         # 固定 stable 工具链
├── docs/
│   ├── development-task-list.md   # 20 模块 / 184 任务 / D1–D22 决策
│   ├── tasks/01~06-*.md            # 模块任务明细
│   └── adr/0001-m1-decisions.md    # M1 决策记录
└── crates/
    ├── agent-core/       # 契约层：trait / 类型 / 事件
    ├── agent-config/     # 四层配置 / 校验 / 密钥 / 价目
    ├── agent-llm/        # DeepSeek Chat Completions
    ├── agent-tools/      # 注册表 / 执行器 / 内置工具
    ├── agent-permission/ # 权限 / 审批 / 审计
    ├── agent-context/    # 上下文组装 / 压缩
    ├── agent-memory/     # 长期记忆（M2）
    ├── agent-runtime/    # ReAct 循环 / 请求管线 / 成本
    ├── agent-eval/       # 指标 / 评测集 / 离线 runner
    ├── agent-testkit/    # mock / 录制重放 / 断言
    └── agent-cli/        # CLI 装配与退出码
```

---

## 开发

```bash
# 格式化
cargo fmt --all

# 静态检查（当前有 unused-dependency 与测试 expect 告警，故不强制 -D warnings）
cargo clippy --workspace --all-targets

# 全量测试（含 doctests）
cargo test --workspace

# M1 出口验收
cargo test -p agent-runtime --test m1_acceptance
```

提交前建议：`cargo fmt --all && cargo clippy --workspace --all-targets && cargo test --workspace`。

---

## Roadmap

- [x] **M0 地基**：workspace、契约层、工具链固定
- [x] **M1 最小闭环**：CLI + 库、DeepSeek 适配、两次工具调用、危险操作审批、事件录制重放
- [ ] **M2 可靠可控**：失败自愈、长时任务、长期记忆、预算熔断与峰谷调度、成本可控
- [ ] **M3 能力扩展**：Skill 动态加载、RAG 知识库、连接器、多模态
- [ ] **M4 持续改进**：在线评估与运行时改进、提示与参数自优化
- [ ] **M5 平台扩展**：多 Agent 协作、平台集成与生态接口

M2 开工前需确认的决策：D6（长期记忆检索）、D7（记忆写入策略）、D8（上下文压缩）、D13（成本调度）、D14（模型路由）。

---

## 设计文档

- [开发任务清单 v0.2](./docs/development-task-list.md) — 能力覆盖矩阵、里程碑、任务索引、决策、DeepSeek 事实基线
- [模块任务明细](./docs/tasks/) — 每项任务的目标/范围/接口/验收标准
- [M1 决策 ADR](./docs/adr/0001-m1-decisions.md) — D1/D3/D5/D9 的最终选择
- [v0.1 归档](./docs/archive/development-task-list-v0.1.md)

---

## 贡献

欢迎任何形式的贡献：Issue 讨论设计、PR 补齐实现、文档与示例改进。

1. Fork 本仓库
2. 创建特性分支：`git checkout -b feat/your-feature`
3. 提交改动：`git commit -m "feat: add your feature"`
4. 推送分支：`git push origin feat/your-feature`
5. 提交 Pull Request

提交信息建议遵循 [Conventional Commits](https://www.conventionalcommits.org/) 规范。

---

## 许可证

本项目基于 [MIT License](./LICENSE) 开源。
