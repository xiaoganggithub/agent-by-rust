# 01 · 地基、配置与平台横切（INF / CFG / XC）

> 所属：`docs/development-task-list.md`（总览）· 优先级：P0 起步 · 里程碑：M0–M5
> 本文件任务：INF 6 项、CFG 6 项、XC 11 项

---

## MOD-INF 工程地基

### INF-01 Workspace 与 crate 划分（P0 · 必须）
- **目标**：用编译期边界固化模块依赖方向，避免后期循环依赖与"什么都塞进一个 crate"。
- **范围**：In：workspace 划分、依赖方向约束、feature 划分；Out：具体业务代码。
- **关键结构**：建议 `agent-core`（纯类型与 trait，零 IO）、`agent-llm`、`agent-tools`、`agent-connectors`、`agent-multimodal`、`agent-memory`、`agent-knowledge`、`agent-runtime`（loop/task/perm）、`agent-eval`、`agent-cli`（+ 可选 `agent-server`）。
- **实现要点**：① `agent-core` 禁止依赖 reqwest/sqlite/tokio-runtime 级 IO；② 依赖只能单向指向 core；③ 用 `cargo deny`/`cargo tree` 检查无环；④ 新增模块（CONN/MM/RAG/AGENT）各自独立 crate，避免知识检索与记忆存储耦合。
- **依赖**：无。
- **验收**：依赖方向有自动化检查；`agent-core` 依赖树无 IO crate；全 workspace 构建通过。

### INF-02 分层错误模型（P0 · 必须）
- **目标**：让每个错误都能被程序判定"能否重试 / 是否致命 / 给用户看什么"。
- **范围**：In：错误类型体系、可判定方法、错误上下文；Out：错误上报/告警。
- **关键接口**：`enum AgentError { Config, Llm, Tool, Connector, Multimodal, Memory, Knowledge, PermissionDenied, ContextOverflow, Cancelled, BudgetExceeded, Internal }`；`fn retryable(&self) -> bool`、`fn user_message(&self) -> String`、`fn code(&self) -> &'static str`；库内禁用 `anyhow`（仅 CLI 层用）。
- **实现要点**：① 用 `thiserror`；② 保留 `source` 链；③ 工具/连接器错误需结构化（类型 + 可操作建议）以便回灌模型；④ **外部接口错误码映射表集中管理**（如 Search/Fetch 的 402/403/404/429 语义各不相同）。
- **依赖**：INF-01。
- **验收**：每个变体都有 `retryable/user_message`；库代码无 `unwrap/expect`（clippy 规则启用）；错误码稳定可枚举。

### INF-03 事件总线与可观测性基座（P0 · 必须 · **最高优先**）
- **目标**：为 EVAL 与 OPS 提供统一、版本化、可重放的数据源。
- **范围**：In：`AgentEvent` 定义、发布订阅、trace/span 关联、JSONL 落盘；Out：指标聚合（EVAL-02）、看板。
- **关键结构**：`AgentEvent { schema_version, event_id, turn_id, task_id, step_id, ts, kind, payload }`；事件种类至少覆盖：TurnStarted / IntentResolved / CognitiveTaskRun / ContextAssembled / ContextCompacted / LlmRequestStarted / LlmDelta / LlmRequestFinished / ToolCallStarted / ToolCallFinished / ToolRestarted / ConnectorCalled / DocumentParsed / PermissionAsked / PermissionDecided / MemoryWritten / MemoryRetrieved / KnowledgeRetrieved / SkillLoaded / SubAgentDelegated / TaskStateChanged / TurnFinished / Error。
- **实现要点**：① 事件结构带 `schema_version` 并向后兼容；② `tokio::broadcast`（多订阅者）+ 有界通道 + 显式背压策略（丢弃策略必须可观测）；③ 全链路 id 串联（trace → turn → step → tool_call → sub_agent）；④ 敏感字段统一脱敏（CFG-03）；⑤ **文档/图片类事件只记录元数据与 token 成本，不记录原文**（合规）。
- **依赖**：INF-01、INF-02、INF-04。
- **验收**：一次 turn 产生完整事件序列且可离线重放为 JSONL；订阅者慢/断开不阻塞主流程（压测）；schema 变更不破坏旧日志读取。

### INF-04 ID、时钟与随机源抽象（P0 · 必须）
- **目标**：保证可测试性与可复现性。
- **范围**：In：ID 生成（ULID/UUIDv7）、`Clock` trait、可注入随机源；Out：分布式 ID 协调。
- **实现要点**：ID 单调可排序；测试注入固定时钟避免 flaky。
- **依赖**：INF-01。
- **验收**：同批事件按 ID 排序与时间序一致；测试可注入时钟与随机源。

### INF-05 取消与超时原语（P0 · 必须）
- **目标**：任何层级的取消都能在限定时间内释放资源。
- **范围**：In：分层 `CancellationToken`（session → turn → step → tool_call → sub_agent）、deadline 传播；Out：跨进程取消。
- **实现要点**：① 每层 token 为父 token 的 child；② 所有 IO 等待必须 `select!` 监听取消；③ 长时工具/连接器需响应取消；④ **子 Agent 的取消必须级联到其所有在途调用**。
- **依赖**：INF-01。
- **验收**：取消后 100ms 内所有在途 LLM 请求、工具调用、连接器请求中止（测试断言 + 资源计数无泄漏）。

### INF-06 测试与 fixture 基座（P0 · 必须）
- **目标**：让后续所有模块都能在无网络、确定性环境下测试。
- **范围**：In：mock LLM server（可脚本化响应/错误/分片）、mock Search/Fetch/Files、工具沙箱 fixture、golden transcript 格式、快照测试；Out：真实 API 冒烟（XC-03 定时任务）。
- **实现要点**：① 支持"录制真实响应 → 回放"；② 支持注入 429/500/超时/半包断连/402 余额不足；③ 快照用 `insta`；④ 文档解析需可 mock（避免测试依赖真实上传）。
- **依赖**：INF-01、INF-03。
- **验收**：CI 全程无外网依赖；一条命令可回放指定 turn 的完整交互。

---

## MOD-CFG 配置管理

### CFG-01 分层配置与合并（P0 · 必须）
- **目标**：配置来源可叠加、优先级明确、行为可预测。
- **范围**：In：四层合并（内置默认 < 配置文件 < 环境变量 < 运行时覆盖）；Out：远程配置中心。
- **关键结构**：强类型 `Config` 树；**provider 事实集中于此**（模型名与别名、base_url、价目表与生效日期、并发上限、QPS 上限、参数能力表）。
- **实现要点**：① 未知字段报错（`deny_unknown_fields`）而非静默忽略；② 合并结果可导出"生效配置"用于排查；③ 价目表带生效日期与版本，避免价格变更导致历史账本错乱。
- **依赖**：INF-01。
- **验收**：优先级有单测矩阵；配置写错字段名时启动失败并指出字段路径；provider 事实无散落硬编码（grep 检查）。

### CFG-02 配置校验与 fail-fast（P0 · 必须）
- **目标**：把配置错误挡在启动期。
- **范围**：In：区间校验、互斥/依赖组合校验、跨字段一致性；Out：运行期动态校验（CFG-04）。
- **实现要点**：错误信息含字段路径、实际值、期望范围；校验器可单独调用（供热更新复用）。
- **依赖**：CFG-01。
- **验收**：≥20 条非法配置用例均有精确报错；错误信息可直接定位到配置文件行。

### CFG-03 密钥管理与脱敏（P0 · 必须）
- **目标**：密钥不进配置文件明文、不进日志、不进事件、不进评测数据集。
- **范围**：In：密钥来源（env / 系统 keyring / 外部命令）、全局脱敏器；Out：自建 KMS。
- **实现要点**：① 脱敏器覆盖 `sk-*`、Bearer、常见 token/cookie/私钥模式；② 脱敏在事件与日志统一出口执行；③ 评测数据集入库前过脱敏；④ **连接器凭据（CONN-07）与模型 API Key 走同一套机制**。
- **依赖**：INF-03。
- **验收**：脱敏单测覆盖全部模式；集成测试断言"密钥不出现在任何输出"（grep 断言）。

### CFG-04 运行期动态配置（P1 · 建议）
- **目标**：不重启即可调整参数档位、限流、压缩阈值、skill 开关、权限规则。
- **范围**：In：配置分"启动期不可变/运行期可变"、原子替换（`ArcSwap`）、变更事件、版本号、非法更新拒绝；Out：远程下发、配置审批流。
- **关键接口**：`ConfigStore::current() -> Arc<Config>`、`update(patch) -> Result<ConfigVersion>`、`subscribe()`。
- **实现要点**：① 在途请求持旧快照不受影响；② 每次变更发审计事件（谁改的、改了什么、结果）；③ 订阅者按 key 粒度响应。
- **依赖**：CFG-01、CFG-02、INF-03。
- **验收**：变更 1s 内生效且不影响在途请求；非法更新被拒并保留旧值；变更可审计。

### CFG-05 配置快照与可复现（P1 · 建议）
- **目标**：任一 turn 可追溯到"当时生效的完整配置"。
- **范围**：In：turn 级配置快照 hash + 关键项快照；Out：全量快照存储。
- **实现要点**：快照随 `TurnStarted` 事件落盘；评测复现按 hash 还原。
- **依赖**：CFG-01、INF-03。
- **验收**：同快照 + 同 fixture → 请求体完全一致（除时间戳/ID）。

### CFG-06 配置文档自动生成（P2 · 可选）
- **目标**：消除"文档与实现不一致"。
- **范围**：从 `Config` 导出 JSON Schema 与 markdown 参考表。
- **验收**：CI 校验文档与 schema 一致，漂移即失败。

---

## MOD-XC 平台与横切

### XC-01 安全基线（P0 · 必须）
- **目标**：把安全要求固化进工程流程。
- **范围**：In：密钥不落盘明文、路径与命令边界、注入防护、依赖审计（cargo-audit / cargo-deny）、供应链检查；Out：渗透测试。
- **实现要点**：安全用例集（越权路径、越权命令、注入、敏感文件上传）纳入 CI。
- **依赖**：CFG-03、TOOL-08、PERM-08。
- **验收**：安全用例集全通过；依赖漏洞扫描无高危。

### XC-02 文档体系（P1 · 建议）
- **目标**：让新成员能独立理解与运维。
- **范围**：架构文档、模块契约、运维手册、评测说明、**provider 事实表（含核对日期）**、ADR（架构决策记录）。
- **实现要点**：每个 D 决策落一份 ADR，记录选项、结论、日期——避免"为什么这么设计"失传。
- **验收**：新人可据此跑通并理解边界；provider 事实表有核对日期与来源链接。

### XC-03 CI/CD（P0 · 必须）
- **目标**：质量门禁自动化。
- **范围**：fmt / clippy / test / audit / 评测冒烟；每日真实 API 冒烟（单独放行，不阻塞 PR）。
- **实现要点**：CI 主流程无外网依赖；真实冒烟失败发告警而非阻塞。
- **依赖**：INF-06。
- **验收**：PR 流水线 <10 分钟；真实冒烟覆盖 chat/tools/thinking/files/search 五条链路。

### XC-04 性能基准（P1 · 建议）
- **目标**：知道框架自身开销。
- **范围**：上下文组装、记忆/知识检索、事件写入、工具调度、嵌入计算。
- **实现要点**：建立基准集与回归阈值；重点关注**事件写入与检索是否成为瓶颈**。
- **验收**：loop 自身开销 <5% 请求耗时；事件写入不阻塞主流程。

### XC-05 兼容性与版本（P1 · 建议）
- **目标**：升级不丢数据。
- **范围**：事件 schema 版本、配置迁移、存储迁移（记忆/知识/任务）。
- **验收**：升级后旧数据可读；迁移可回滚。

### XC-06 声明式 Agent 定义（P1 · 建议 · 依赖 D21）
- **目标**：用 YAML/JSON 定义 Agent 的身份、指令、工具集、行为边界，支撑配置化 A/B 与版本管理。
- **范围**：In：声明式 schema（agent/指令/工具集/skill/权限/参数档位/预算）、与代码的双向校验、加载与热更新；Out：可视化编排。
- **关键结构**：`AgentSpec { id, version, system_prompt, tools[], skills[], permissions[], param_profiles{}, budget{}, memory_strategy, knowledge_sources[] }`。
- **实现要点**：① 声明式定义必须能被"编译"成运行时配置并做静态校验；② 声明式与代码定义冲突时以显式优先级裁决；③ 与 OPS-06 版本管理打通。
- **依赖**：CFG-01、SKILL-01、TOOL-01、PERM-02、OPS-06。
- **验收**：一个 YAML 即可定义可用 Agent；非法定义启动期报错；同一 spec 可用于 A/B 分桶。

### XC-07 Agent 模板（P2 · 可选）
- **目标**：常见场景快速起步。
- **范围**：预置模板（代码助手、文档问答、数据分析、运维巡检等）及其参数档位与权限预设。
- **依赖**：XC-06。
- **验收**：模板可直接实例化并跑通内置冒烟用例。

### XC-08 多渠道发布（P2 · 可选）
- **目标**：同一 Agent 多端可用。
- **范围**：CLI（本期）、HTTP API、Web、IM（飞书/钉钉/企微）。
- **实现要点**：渠道层只做协议适配，不承载业务逻辑；IM 渠道需处理消息去重、幂等与并发会话。
- **依赖**：D1、PERM-04（询问交互需渠道适配）。
- **验收**：新增渠道不改动核心模块。

### XC-09 模型路由与切换（P1 · 建议）
- **目标**：不改 Agent 代码即可切换模型。
- **范围**：In：模型注册表（别名 → provider/模型/能力/价目）、路由策略（固定/按意图/按难度/按成本）、切换生效方式；Out：跨 provider 自动故障转移。
- **实现要点**：与 REQ-05/06 联动；能力矩阵必须随模型切换同步更新（否则参数过滤失效）。
- **依赖**：LLM-02、REQ-05、REQ-06。
- **验收**：改配置即可切换模型且行为符合能力矩阵；切换后参数决策与成本计算正确。

### XC-10 技能/工具注册与发现（P1 · 建议）
- **目标**：集中管理工具与技能，支持版本、共享与发现。
- **范围**：In：统一注册表（工具 + skill + MCP 工具）、版本管理、来源标记、启停、检索；Out：在线市场。
- **实现要点**：与 TOOL-01、SKILL-02、CONN-02 共用同一注册表视图；发现结果必须带来源与可信度。
- **依赖**：TOOL-01、SKILL-02、CONN-02。
- **验收**：任一工具/skill 可回答"来自哪、什么版本、谁启用、权限级别"。

### XC-11 可视化编排（P2 · 明确不做）
- **结论**：**本期不做**。自研画布成本极高、收益低，且与代码化开发路径冲突。建议：如需可视化，用现成平台做原型，本项目保持代码/声明式定义。
- **替代方案**：XC-06 声明式定义 + 良好的 CLI/日志已能满足大部分编排与调试需求。
