# 03 · LLM 适配器与请求参数管理（LLM / REQ）

> 所属：`docs/development-task-list.md`（总览）· 里程碑：M1–M3
> 本文件任务：LLM 12 项、REQ 9 项
> **本文件含全项目最高风险项 LLM-04 与成本核心 REQ-05、LLM-07**

---

## MOD-LLM 适配器抽象与 DeepSeek 实现

### LLM-01 provider 无关的消息与请求模型（P0 · 必须）
- **目标**：一套领域模型表达所有 provider 语义，且**无损**（尤其 thinking 片段与文档/图片引用）。
- **范围**：In：`Role`、`ContentPart`（Text/Image/Thinking/ToolUse/ToolResult/Document）、`Message`、`ToolSpec`、`ToolCall`、`FinishReason`、`Usage`、`ChatRequest`、`ChatResponse`、`StreamEvent`；Out：provider 私有语义（放 `extensions`）。
- **关键结构**：`Usage { prompt_tokens, completion_tokens, reasoning_tokens, cache_hit_tokens, cache_miss_tokens, total }`；`Message.extensions: Map<String, Value>` 保留未知字段；`DocumentRef { file_id, purpose, page_count?, token_estimate }`。
- **实现要点**：① Thinking 必须是独立 part，不能塞进 text；② 往返（provider → domain → provider）不得丢字段；③ 工具调用 ID 保持原样（DeepSeek 校验配对与重复）；④ 文档/图片引用需可表达"引用计数"（同一 file_id 多次引用按多次计费）。
- **依赖**：INF-01。
- **验收**：往返测试字段无损；未知 provider 字段保留；工具调用消息配对规则有单测；文档引用可表达且可计量。

### LLM-02 `LlmClient` trait 与能力矩阵（P0 · 必须）
- **目标**：让上层按"能力"编程，而不是按"模型名"编程。
- **范围**：In：`chat()`、`stream()`、`capabilities(model)`、`count_tokens()`（可选）；Out：重试/限流/排队（REQ 负责）。
- **关键结构**：`ModelCapabilities { supports_tools, supports_parallel_tool_calls, supports_thinking, thinking_default_on, supports_vision, supports_json_mode, supports_strict_schema, supports_prefix_cache, supports_lazy_tools, supports_reasoning_roundtrip_with_tools, supports_document_refs, max_context, max_output, concurrency_limit, ignored_params_in_thinking, top_p_semantics }`。
- **实现要点**：① 能力矩阵是唯一允许出现 provider 差异的地方；② 声明为不支持的能力，调用时返回 `UnsupportedCapability` 而非等 provider 报 400；③ **视觉/文档能力按模型分**（仅 flash 支持图像），路由时必须校验。
- **依赖**：LLM-01。
- **验收**：能力声明与实际行为一致（每个 false 能力有负向测试）；上层代码 grep 无模型名硬编码。

### LLM-03 DeepSeek Chat Completions 适配器（P0 · 必须）
- **目标**：打通 DeepSeek 的非流式/流式/工具/思考四条主链路。
- **范围**：In：请求构造（base_url、auth、模型别名映射、`user_id`、extra body 的 `thinking`）、响应解析、错误码映射；Out：strict Beta、Anthropic/Responses 表面。
- **实现要点**：① 模型别名表（`deepseek-flash`/`deepseek-v4-pro` 及历史别名）集中配置；② 错误映射：429/5xx/网络/超时 → retryable，400/401/403/404 → 不可重试，400 中"reasoning_content 缺失"单独识别（便于自愈）；③ 保留原始响应体（截断）用于排障。
- **依赖**：LLM-01、LLM-02、CFG-01。
- **验收**：契约测试覆盖非流式/流式/工具调用/思考模式/各错误码；真实账号冒烟通过。

### LLM-04 思考模式正确性（P0 · 必须 · **最高风险**）
- **目标**：避免 400 报错与"参数静默失效"两类隐蔽故障。
- **范围**：In：`reasoning_content` 的保留与回传规则、思考模式参数剔除、`top_p` 分模型语义；Out：思考内容的展示策略。
- **实现要点**：
  1. **携带 tools 时，历史所有轮次的 `reasoning_content` 必须完整回传**（含未实际调用工具的轮次），否则 400；不带 tools 时不回传（传了被忽略）。
  2. 思考模式下必须剔除 `temperature/presence_penalty/frequency_penalty`（传了不生效），并发出 warn 事件记录"被忽略的参数"。
  3. `top_p`：flash 仅思考模式生效（<0.95 按 0.95 处理），非思考模式恒为 1.0；pro 思考模式忽略（启用工具时固定 0.95，否则 1.0），非思考模式生效。
  4. 默认思考开启 + effort high 需显式管理（联动 REQ-05）。
  5. 压缩/裁剪历史时必须校验 reasoning 回传完整性（联动 CTX-04）。
- **依赖**：LLM-01、LLM-03、REQ-05、CTX-04。
- **验收**：思考+工具多轮回归用例全部 200（含"某轮无工具调用"场景）；参数剔除有单测与事件；压缩裁剪后仍不触发 400。

### LLM-05 流式解析与增量工具调用组装（P0 · 必须）
- **目标**：正确处理 SSE 的所有现实情况（分片、保活、乱序、半包）。
- **范围**：In：SSE 解析、`delta.content` / `delta.reasoning_content` / `delta.tool_calls[].index` 增量拼接、finish_reason、usage 帧、保活帧；Out：流式重连。
- **实现要点**：① 容忍空行与 `: keep-alive` 注释；② arguments 为增量字符串，累积到合法 JSON 再解析；③ 跨帧 UTF-8 边界；④ 收到首 token 后失败不可简单重试（标记 partial，联动 REQ-03）；⑤ **服务端 10 分钟未开始推理会断连**，需与 REQ-04 超时配合。
- **依赖**：LLM-03。
- **验收**：大响应分片、跨帧 UTF-8、重复/乱序帧、保活帧、半包断连均有测试；工具调用拼接结果与原始数据一致。

### LLM-06 Token 计量与用量核算（P0 · 必须）
- **目标**：本地预估用于预算控制，服务端 usage 用于结算与校正。
- **范围**：In：本地 token 估算、usage 解析（含 cache hit/miss、reasoning tokens）、成本计算（峰谷价目表）；Out：账单对账系统。
- **实现要点**：① 价目表配置化并带生效日期；② 峰谷判定按北京时间工作日 9–12/14–18，法定节假日可配置覆盖；③ 图片按尺寸换算 token；④ 文档引用按实际拼入上下文的输入 token 计；⑤ 本地估算偏差持续监控并校正。
- **依赖**：LLM-03、CFG-01。
- **验收**：本地估算与服务端 usage 偏差 <5%（录制样本）；成本单测覆盖峰/谷/跨时段/缓存命中/图片/文档；模型或价格变更只需改配置。

### LLM-07 上下文缓存友好性（P1 · 建议 · **成本关键**）
- **目标**：把硬盘缓存命中率变成可控指标，而不是运气。
- **范围**：In：前缀稳定性约束、cache hit ratio 指标、破坏前缀的告警；Out：缓存预热。
- **实现要点**：① 缓存按前缀匹配（从第 0 token 起）、64 token 粒度、尽力而为 → **历史只追加、不重排、不回改**；② 稳定内容（system、已激活 skill 指令、工具定义）排序固定，变动内容（最新用户消息、临时注入）放末尾；③ 工具定义顺序固定（字典序）；④ 压缩产物以"追加新摘要 + 停止引用旧段"实现；⑤ **文档/图片引用会破坏前缀稳定性**（同一 file_id 多次引用按多次计），需专门策略。
- **依赖**：LLM-06、CTX-03。
- **验收**：多轮对话 cache hit ratio ≥80%（真实账号实测）；任何破坏前缀的操作都发出事件；指标进入 EVAL 看板。

### LLM-08 strict 模式与工具 Schema 规范化（P1 · 建议）
- **目标**：在 Beta 能力与严格 schema 约束下，安全地提升工具调用参数正确率。
- **范围**：In：schema 规范化器（补 `additionalProperties:false`、全属性 required、剔除不支持关键字）、能力探测、base_url 切换（`/beta`）、失败降级为非 strict；Out：schema 自动生成。
- **实现要点**：① 不支持的特性（minLength/maxLength/minItems/maxItems）在**注册期**报错或改写，而非运行期 400；② 支持类型集：object/string/number/integer/boolean/array/enum/anyOf、`$ref`/`$def`；③ strict 需所有 function 同时开启，需全局开关；④ Beta 不可用时自动降级。
- **依赖**：LLM-02、TOOL-01、TOOL-02。
- **验收**：规范化器单测覆盖全部约束；strict 开启时参数错误率下降（评测对比）；降级无感。

### LLM-09 第二 API 表面评估（Anthropic / Responses）（P1 · 建议）
- **目标**：评估是否值得为"延迟加载工具"等能力切换 API 表面。
- **范围**：In：差异矩阵（延迟加载、中途插入工具调用的消息排列约束、思考回传要求、流式形态）、迁移成本；Out：实际实现（P2）。
- **实现要点**：关键差异——Chat Completions 工具从请求起全部可见（换工具集需重发完整 `tools` 数组，历史不记录工具定义）；Anthropic 支持 `defer_loading` + `tool_reference`；Responses 支持客户端执行的 `tool_search`（不能与 `deepseek_web_search`/`deepseek_read_url` 同时使用）；三者对"中途插入工具调用"的消息排列要求不同。
- **依赖**：LLM-02、SKILL-03。
- **验收**：产出差异矩阵与迁移成本评估；抽象层不因 provider 细节泄漏而返工。

### LLM-10 契约回归与真实冒烟（P1 · 建议）
- **目标**：provider 行为变化能及时发现。
- **范围**：In：官方文档样例作为 golden、每日真实冒烟（chat/tools/thinking/files/search）、行为变更告警；Out：自动适配。
- **依赖**：INF-06、LLM-03、LLM-12。
- **验收**：冒烟失败有告警；契约变更在 CI 中可见。

### LLM-11 多模态与文档内容块建模（P1 · 建议）
- **目标**：把文档/图片作为一等公民纳入消息模型与预算。
- **范围**：In：`DocumentRef`/`ImagePart` 的请求构造、file_id 生命周期、引用计数、token 估算、**引用降级策略**（摘要化 / 改为检索 / 移除引用）；Out：视频。
- **关键要点（必须处理）**：
  1. 每请求最多 20 个文档、文档文字合计 ≤8 MiB（同一 file_id 多次引用按多次计算），超限 400。
  2. **多轮历史中 file_id 文档内容完整保留在上下文中**；**上下文超长返回 400，不会静默截断** → 压缩策略对文档无效，必须前置预算与降级。
  3. `rich_layout_recognition` 裁出的图占输入 token 并计入图片数量上限。
  4. 用 `purpose` 上传的文档不能当图片用（图片块中引用返回 400）。
- **实现要点**：① 引用前必须做预算校验（CTX-02）；② 长会话中自动降级：优先把旧文档引用替换为摘要，必要时改为 RAG 检索；③ 降级必须发事件并可追溯；④ 文档 token 成本纳入 REQ-07 账本。
- **依赖**：LLM-01、MM-01、CTX-02、CTX-04。
- **验收**：20 文档/8 MiB 边界有测试；超长场景 100% 被前置拦截或降级（不出现 400）；降级后模型仍能回答文档关键问题（评测）。

### LLM-12 扩展能力接口客户端基座（P1 · 建议）
- **目标**：把 DeepSeek 的非对话接口（Search / Fetch / Files / ASR / TTS / OCR）纳入统一客户端层。
- **范围**：In：鉴权、**独立限流**（Search QPS 100、Fetch QPS 25 + 域名级、Files 并发上传 15）、错误码映射、计费记账、超时与重试；Out：业务语义（CONN/MM 负责）。
- **关键要点**：① 错误码语义：408/429/5xx 可重试；**402 余额不足不重试**（先充值）；403 安全策略拒绝不重试；404 无可用内容不重试；② 计费：Search/Fetch 各 5 元/千次成功请求（仅 200 且有结果计费）；文件解析按页 1.5 元/千页；TTS 按字符、ASR 按小时；③ Files 上传需 `purpose` 在 `file` 字段之前；解析完成才返回响应，**客户端断开仍会解析并计费**。
- **实现要点**：① 限流器与模型并发**分开计算**；② 记账必须区分"成功计费"与"失败不计费"；③ 上传需支持超时=上传时间+解析时间（解析 120s 上限）。
- **依赖**：CFG-01、REQ-02、REQ-07。
- **验收**：各接口错误码映射有单测；限流独立生效；计费与官方规则一致（可对账）。

---

## MOD-REQ 请求管理与参数动态管理

### REQ-01 请求管线统一入口（P0 · 必须）
- **目标**：所有 LLM 调用经过同一入口，保证限流/重试/记账/事件不出现旁路。
- **范围**：In：`RequestManager` 包裹 `LlmClient`（排队、并发、超时、重试、取消、记账、事件）；Out：业务语义。
- **关键接口**：`RequestManager::execute(req: ChatRequest, ctx: RequestContext) -> Result<ChatResponse>`、`stream(...)`。
- **实现要点**：用架构测试或可见性约束禁止业务层直接持有 `LlmClient`。
- **依赖**：LLM-02、INF-03、INF-05。
- **验收**：代码中不存在绕过管线的调用（自动化检查）；每次请求都有完整事件与账本记录。

### REQ-02 并发与限流（P0 · 必须）
- **目标**：把 429 挡在本地，且不浪费配额。
- **范围**：In：按模型的本地信号量（flash 2500 / pro 500，配置化）、`user_id` 维度分桶、429 自适应（AIMD：降速快、恢复慢）；**扩展接口独立限流**（Search/Fetch/Files）；Out：跨进程全局限流（P2）。
- **实现要点**：① 账号级并发为硬上限；② 收到 429 按 `Retry-After` 或指数退避，并临时下调本地上限；③ 排队要有超时与优先级（前台交互优先于后台任务）；④ Fetch 需按目标域名再做一层限流。
- **依赖**：REQ-01、LLM-02、LLM-12。
- **验收**：压测下 429 率 <1%、吞吐达上限 90%；自适应收敛有测试；排队超时行为明确。

### REQ-03 重试与退避（P0 · 必须）
- **目标**：只重试该重试的，且不产生重复副作用。
- **范围**：In：可重试判定、指数退避 + 抖动、重试预算（次数/总时长）、流式 partial 处理；Out：业务级重试（LOOP-07）。
- **实现要点**：① 429/5xx/网络/超时可重试；400/401/403/404/402 不可重试；② 流式已产出 token 后失败 → 标记 partial；③ 重试需带幂等标识并记录次数；④ 工具调用参数非法不重试（回灌错误由 loop 决定）。
- **依赖**：REQ-01、INF-02。
- **验收**：每种错误码故障注入测试；重试不导致重复计费副作用（账本可核对）；预算耗尽后快速失败。

### REQ-04 超时与保活处理（P0 · 必须）
- **目标**：不挂死、不误判。
- **范围**：In：三段超时（连接 / 首 token / 整体）、保活帧刷新活跃时间、服务端 10 分钟未推理断连的处理；Out：流式续传。
- **实现要点**：① 首 token 超时需大于排队预期，并与保活帧配合（收到空行/注释即刷新 last-activity）；② 整体超时按任务 deadline 收敛；③ Files 上传超时需覆盖解析时间。
- **依赖**：REQ-01、LLM-05、LLM-12。
- **验收**：注入慢响应/长时间无输出，行为符合预期；无挂死连接。

### REQ-05 参数动态管理（P0 · 必须 · **核心**）
- **目标**：让"这次请求该用什么参数"成为可配置、可审计、可热调的决策。
- **范围**：In：`ParamProfile`、五层解析链、能力过滤与改写、冲突/越界校验、`ParamDecision` 事件；Out：自动调参（OPS-05）。
- **关键结构**：`ParamProfile { model, temperature, top_p, max_tokens, thinking(enabled/disabled), reasoning_effort, tool_choice, response_format, stop, presence_penalty, frequency_penalty, extra }`；解析链：全局默认 → 模型默认 → 场景/意图 profile → 任务级覆盖 → 单次请求覆盖。
- **实现要点**：① **能力过滤层**按 `ModelCapabilities` 剔除无效参数（思考模式剔除 temperature/presence/frequency；top_p 按模型语义改写或忽略）；② 越界归一化并留痕；③ `max_tokens` 与 CTX 预算联动；④ 每次决策产出 `ParamDecision{来源链, 最终值, 被剔除项+原因}` 事件；⑤ profile 支持热更新；⑥ **思考开关与 effort 必须显式设置**（默认 high 会显著抬高成本）。
- **依赖**：LLM-02、LLM-04、CFG-04、INT-06。
- **验收**：组合单测矩阵（profile × 能力 × 覆盖 × 越界）；非法组合在发请求前被拦截；任一请求可回答"为什么用这组参数"。

### REQ-06 场景化参数档位与灰度（P1 · 建议）
- **目标**：把经验固化为档位，并支持安全试验。
- **范围**：In：预置档位、按 session/user 灰度分桶、A/B（与 OPS-05 联动）；Out：自动寻优。
- **建议档位**（初值，需评测校准）：意图分类 `flash + thinking off + temp 0 + JSON`；工具调用 `flash + thinking low`；复杂规划 `pro + thinking high`；摘要压缩 `flash + thinking off + temp 0.3`；闲聊 `flash + thinking off`；认知任务 `flash + thinking off`；数值/代码 `flash + thinking low`。
- **依赖**：REQ-05、OPS-05。
- **验收**：档位可热切换；同 session 分桶稳定；档位变更对指标的影响可对比。

### REQ-07 用量与成本账本（P1 · 建议）
- **目标**：成本可见、可控、可熔断。
- **范围**：In：逐请求记账（model、tokens 分类、成本、峰谷、TTFT/总耗时、重试次数、**扩展接口费用**）、按 session/task/user/工具聚合、预算上限与熔断；Out：财务对账。
- **实现要点**：① 账本必须覆盖**所有计费项**（模型 token、文档解析按页、Search/Fetch 按次、语音按字符/小时），否则成本被低估；② 熔断优先降级（pro→flash、thinking high→low→off），再拒绝；③ 熔断留事件与用户可读原因。
- **依赖**：LLM-06、LLM-12、REQ-01、INF-03。
- **验收**：账本与官方控制台用量偏差 ±5% 内可核对；预算熔断有测试与事件；扩展接口费用单独可查。

### REQ-08 请求合并与幂等（P2 · 可选）
- **目标**：消除重复请求。
- **范围**：singleflight 合并相同 messages+参数的并发请求；注意与缓存友好性、副作用工具的交互。
- **验收**：并发重复请求只发一次；合并行为有事件。

### REQ-09 降级与故障转移（P1 · 建议）
- **目标**：主模型不可用时任务不中断。
- **范围**：In：降级链（pro→flash、thinking high→low→off、关闭工具重试、文档引用降级为摘要/检索）；降级留痕与用户透明；Out：跨 provider 转移。
- **依赖**：REQ-01、REQ-05、LLM-02、LLM-11。
- **验收**：注入 503 触发降级，任务不中断且事件记录降级路径；文档降级不导致 400。
