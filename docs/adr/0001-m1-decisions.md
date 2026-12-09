# ADR-0001 · M1 开工前决策（D1 / D3 / D5 / D9）

- **日期**：2026-12-09
- **状态**：已确认（用户确认，按推荐方案执行）
- **背景**：`docs/development-task-list.md` v0.2 要求 M1 开工前必须确认 D1、D3、D5、D9。

---

## D1 交互形态 = C（CLI + 库）

**结论**：核心交付物是库（`agent-core` + 各模块 crate），`agent-cli` 只是薄壳；HTTP 服务本期不实现，只保留接口可能。

**理由**
- 库形态让每个模块可独立单测（配合 `agent-testkit` 无外网 CI）。
- 服务化留到 XC-08，届时渠道层只做协议适配，不改核心。

**影响**
- crate 划分：`agent-core`（契约，零业务 IO）+ 9 个功能 crate + `agent-cli`。
- 并发模型：库内不假设单进程单会话；会话状态由调用方持有。

---

## D3 DeepSeek API 表面 = A（Chat Completions）

**结论**：适配器对接 `/chat/completions`；不实现 Anthropic / Responses 表面。

**理由**
- 生态最稳，工具调用语义明确，错误码与流式格式成熟。
- 代价：Chat Completions **不支持延迟加载工具**（无 `defer_loading` / `tool_search`），
  因此 SKILL-03「按需加载」必须自建元工具 + 指令注入。

**影响**
- `agent-llm` 只实现 Chat Completions；LLM-09（评估 Anthropic/Responses 表面）留作后续。
- Skill 按需加载的 token 成本要靠「未激活 skill 零额外上下文」验收。

---

## D5 工具执行隔离 = D（分级隔离）

**结论**：按 `SideEffect` 分级。

| 级别 | 适用 | 隔离手段 | 里程碑 |
| --- | --- | --- | --- |
| L0 进程内 | `None` / `ReadLocal` | 路径边界（`ToolContext::check_path`）+ 超时 + 取消 | M1 |
| L1 子进程 | `Execute` / `WriteLocal` | 独立进程 + env 白名单 + 超时 + 输出截断 + 取消即杀进程组 | M1 |
| L2 沙箱 | 高风险 `Execute` | 容器/受限沙箱 | M2（TOOL-08 增量） |

**理由**：全进程内无法约束代码执行；全容器带来 Docker 依赖与启动开销；分级兼顾安全与成本。

**影响**
- 工具必须通过 `ToolSpec.side_effect` 如实自报，运行时据此选择隔离级别。
- `ToolContext` 提供 `workspace_root` / `allowed_paths` / `allow_network`，工具不得绕过。

---

## D9 权限默认级别 = B（只读 Auto + 写操作 Ask）

**结论**
- 只读（`None` / `ReadLocal` / `Network`）→ **Auto**
- 有副作用（`WriteLocal` / `Execute`）→ **Ask**
- 不可逆（`ExternalSend` / `Destructive`）→ **Ask，且永不 Auto**（D22 同理）

**理由**：全局 Ask 会让多步任务无法连续执行；全局 Auto 风险不可接受。

**影响**
- `agent_core::traits::permission::default_decision` 已实现该兜底策略，
  即使工具把风险自报为 `Low`，不可逆操作也不会被自动放行。
- 显式规则可覆盖默认策略，但**不可**把不可逆操作改为 Auto（PERM-14 红线）。
- 策略由设计者定义（配置/代码），不由模型输出决定。

---

## 后续仍待确认

- M2 开工前：D6、D7、D8、D13、D14
- M3 开工前：D11、D12、D16、D17、D18
- M5 开工前：D19、D20、D21、D22
- 合规：P1 追踪隐私（是否记录完整 prompt/响应、保留期）、P2 数据出境与文档上传拦截
