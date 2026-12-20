# 2026 年 Agent Harness 架构设计题答卷

> **提交结构说明**（严格遵守笔试“5 个模块，每模块选 1 题”的要求）：
> - **第一部分 · 正式答卷（5 题）**：`1-2`、`2-1`、`3-1`、`4-2`、`5-1`
> - **第二部分 · 技术附录（5 题扩展设计）**：`1-1`、`2-2`、`3-2`、`4-1`、`5-2`
> - **统一架构与实验支撑**：十道题统一落在同一套轻量级 Agent Harness 架构中（详见 [docs/architecture.md](architecture.md)），代表性核心机制均已在 `Mini-Agent` 源码中落地并通过 10 项离线验收实验验证（真实数据见 [docs/evaluation.md](evaluation.md)）。每题均明确区分**已实现能力**与**生产级演进设想**。

---

# 第一部分：正式答卷（每模块 1 题，共 5 题）

---

## 模块一 · 题 2：连续聊天 200 轮，如何压缩 Context 并保持流畅？

### 1. 为什么简单压缩在 200 轮里会失效？
1. **协议断裂**：按消息条数粗暴截断，容易把 `assistant(tool_calls)` 和 `tool(result)` 从中间切开，直接触发推理接口 HTTP 400。
2. **摘要漂移（Summary Drift）**：自由文本“摘要再摘要”十几次后，早期硬约束和具体实体（路径、数据库名）静默丢失。
3. **前缀抖动与体感断片**：每超 1 轮就改前缀会反复打碎 Prompt Cache；压缩过狠会让用户觉得 Agent 刚聊完两句就失忆。

### 2. 五层 Context 结构与三级压缩策略

#### 五层 Context 结构（已在 `ContextManager` 实现基础分层）
| 层级 | 内容 | 管理方式 | 参考初始预算（32K 窗口示例） |
|---|---|---|---|
| **L1** | `System Prompt` + `Tool Schema` | 静态固定前缀 | 4K |
| **L2** | 当前 `TaskState`（目标、约束、进度） | 独立持久化注入，永不随聊天历史被挤出 | 2K |
| **L3** | 结构化历史增量摘要 | 达到水位时增量合并 | 3K |
| **L4** | 近期完整对话轮次（Working Window） | 按完整 Turn 原子保留（6–10 轮） | 12K |
| **L5** | 动态召回的 `Memory` + 当前用户输入 | 靠近末尾注入，减少对前文前缀的修改 | 3K + 4K（另留 4K 输出余量） |

#### 三级渐进压缩策略
1. **一级：Tool Output Micro-compaction（使用率 60%–75%）**
   - 200 轮中 60%–80% Token 通常来自历史工具大文本。最近 2 轮工具输出原样保留；更早轮次的超长 `tool` 输出替换为头尾预览 + 引用 ID，零 LLM 成本延缓重压缩。
2. **二级：高/低双水位批量结构化增量摘要（使用率 75%–90%）**
   - 按完整用户轮次（`group_messages_by_turn`）原子切分，**100% 保证 `tool_call / tool_result` 成对不拆散**；
   - 采用结构化活状态卡（`goal / constraints / completed / pending / decisions / source_turns`）做增量合并，避免自由文本摘要漂移；生产环境可在 65% 水位后台异步预生成候选摘要，触达 75% 时 O(1) 切换以消除同步卡顿。
3. **三级：无损原文冷存储 + 按需主动回查（`messages_archive`）**
   - 压缩只裁剪“发送给模型的 Context”，原始 200 轮 Conversation 独立无损落盘至 SQLite `messages_archive`；
   - 向 Agent 暴露 `search_history(query, start_turn, end_turn)` 与 `get_message(message_id)` 工具。当第 200 轮追问“第 20 轮给你的项目路径是什么”而摘要未保留细节时，模型主动回查原文精准作答。
4. **每次发送前硬预算兜底（超过 90% 或单步工具回填超限）**
   - 每次调用 LLM 前（包括同一轮内的工具回填步骤）复算请求预算，单条输入本身爆窗时提示拆分，超大工具返回按预算动态裁剪。

### 3. 流畅度保障与实测验证
- **流畅度**：保留最近完整轮次原貌以延续代词指代；在摘要块中约束模型不要复述摘要或重新寒暄。
- **落地与验证**：`Mini-Agent` 已在 `context/manager.py` 与 `context/history.py` 实现轮次对齐压缩、头尾精简、发送前预算兜底与无损冷存回查；在离线 200 轮基准实验（`Exp 01`）中，预设 4 项跨轮关键事实召回率 **100% (4/4)**，全过程工具配对完整率 **100%**（详实指标见 [docs/evaluation.md](evaluation.md)）。

---

## 模块二 · 题 1：熟悉半个月后被问历史问题，如何合理做 Memory 召回？

### 1. 第一步不是“检索”，而是“意图与时效分类”
半个月后的追问，核心风险是把**过时的旧结论当成当前事实**：

| 用户提问示例 | 正确召回/处理路径 | 原因 |
|---|---|---|
| “我之前说我叫什么 / 偏好什么格式？” | 召回长期事实/偏好记忆（`profile`） | 稳定事实，应长期保留且遵循最新版本 |
| “上次怎么解决 Redis 超时的？” | 召回历史经验记忆（`episodic`） | 可复用解决思路，标注发生时间 |
| “上次你给我的那段 SQL 是什么？” | 调用 `search_history` 查原始消息归档 | 需精确原文证据，不能靠模糊摘要 |
| “今天广州天气怎么样？” | **拒绝复用旧记忆**，直接调 `weather` 工具 | 外部实时状态具有强时效性 |
| “我上次记的待办完成了吗？” | **拒绝凭记忆猜**，直接调 `todo.list` 查询 | 业务状态始终以实时存储为唯一真源 |

### 2. 先治写，再治读（避免垃圾入库与矛盾偏好）
- **写入门控**：仅在 `status == "completed"` 时触发观察；过滤疑问句（如“我叫什么名字？”），识别显式遗忘指令（如“不要记住…”）执行删除而非保存否定句。
- **版本覆盖（Supersede）**：给同类偏好赋予归一化 `fact_key`（如 `pref:like`、`profile:name`），当第 10 天用户从“我喜欢简洁”改为“我喜欢详细”时，新值自动淘汰同作用域旧值，防止矛盾偏好同时被召回。

### 3. 上下文感知 Query 构造与两阶段召回
- **Query 构造**：不仅用当前单句，还融合近 3 条用户消息与当前 `Task.goal` 进行指代消解（解决“那上次那个问题解决了吗？”这类省略问句）：
  `recall_query = {current_query(高权), recent_user_messages[-3:], active_task_goal}`。
- **两阶段召回**：
  1. **阶段一（Turn Start 自动召回）**：每轮新问题到达时按作用域过滤（当前 `session` + 显式 `user` 级）执行一次混合检索（生产级：BM25 + 向量 + 结构化事实 RRF 融合；`Mini-Agent` 离线版：词项重叠 + 综合重排），按门槛取 Top-K：
     $$S(m) = 0.50 R(m) + 0.20 T(m) + 0.20 I(m) + 0.10 C(m)$$
     其中稳定 `profile` 采用慢时间衰减（如半衰期 180 天），情景记忆采用常规衰减（30 天）；权重为初始设计参数，需按业务评测集调优。
  2. **阶段二（Agent Loop 主动召回）**：提供 `memory_search(query, scope, top_k)` 与 `memory_get(memory_id)` 工具。初始 Context 只注入少量高置信记忆，模型发现证据不足时自主深查。
- **放置方式**：召回结果附带时间戳与来源类型，以 `<recalled_memory>` 放在本轮最新 `user` 消息附近，不改写静态 `system_prompt` 前缀；并在提示中声明“若涉及时效变化请以工具实时核验为准”。

> **落地边界**：`Mini-Agent`（`memory/manager.py`、`tools/extended.py`）已落地疑问过滤、遗忘删除、`fact_key` 覆盖、综合排序公式与两阶段主动工具；向量 RRF 融合为生产级演进设计。

---

## 模块三 · 题 1：长程任务中大模型忘掉目标的解决方案与优缺点

### 1. 根因
几十步工具循环后，原始目标被淹没在数万 Token 之前的开头，模型尾部视野被局部报错栈、日志和中间检索结果填满，从而陷入局部修补或偏离交付标准。

### 2. 主流方案对比

| 方案 | 核心做法 | 优点 | 缺点 / 风险 |
|---|---|---|---|
| **重复注入原始目标** | 定期把初始 Prompt 再贴一遍 | 实现最简单 | 占 Token，缺少阶段进度与约束演化 |
| **显式 Todo / Plan Recitation**（如 Manus `todo.md`） | 维护计划清单并在更新后推到末尾 | 进度直观，直接借末尾近因注意力拉回焦点 | 早期规划有误时容易机械按错计划执行，需支持 Re-plan |
| **Sub-agent 上下文隔离** | 主 Agent 持全局目标，脏活下发一次性子 Agent | 主上下文信噪比最高，从物理上隔离噪音 | 成本与延迟增加，子 Agent 缺隐式上下文时易跑偏 |
| **独立 Task State + Checkpoint + Goal Verification** | 由 Runtime 独立持久化目标、约束、进度与验收标准，工具前后记检查点，结束前校验验收项 | 确定性强，不依赖聊天历史存活，且支持崩溃恢复与防重 | 需维护任务状态更新与验收口径，编排稍复杂 |

### 3. 推荐组合与工程落地（`TaskManager` + `CheckpointStore`）
将**目标、约束、已完成动作、下一步**从聊天历史中解耦，独立持久化为结构化 `TaskState`（带乐观版本号 `version`）：
- **何时注入**：作为 L2 `<task_state>` 锚点紧随静态系统提示注入（压缩聊天历史时永不丢失），并在关键里程碑/偏离检测时更新。
- **何时记录 Checkpoint**：
  - 工具调用前（`pre_tool`）：记录工具名、参数、幂等 `operation_key`、当前任务状态；
  - 工具调用后（`post_tool`）：记录结果与副作用状态；
  - Context 压缩后与 Run 结束后：固化最新摘要引用与未完成项。
- **崩溃恢复防重**：例如 `todo.add` 执行成功后进程崩溃、尚未保存 Session；重启恢复重试同轮同参数操作时，Runtime 先查 SQLite `checkpoints` 表命中已成功的 `operation_key`，直接复用结果而不重复创建待办（已在 `Mini-Agent` 的 `Exp 04` 验证：崩溃恢复后副作用严格 = 1）。
- **收口验收（Goal Verification）**：结束前对照 `acceptance_criteria` 检查是否遗漏必选项，未通过则继续推进或明确回报缺口。

---

## 模块四 · 题 2：Session 为 `busy` 时，新用户消息或异步工具完成事件到达怎么处理？

### 1. 核心架构：Per-Session Actor + 独立事件队列 + 乐观并发版本控制
绝对不能在 Session `busy` 时起第二个并行 Loop 同时改写同一份 `session.messages`（必然导致 `tool_call/tool_result` 交错损坏和重复副作用）。正确做法是：
- **不同 Session 并行，同一 Session 严格串行**：所有外部输入（新用户消息、改目标指令、取消信号、异步工具完成回调）统一转为带 `event_id` 的不可变事件，由 `EventRouter` 路由至对应 `SessionActor` 的独占队列，先做 `(session_id, event_id)` 幂等去重再消费。
- **绝不在 LLM 请求期间长持数据库锁**：采用乐观并发控制——读取 Session 与 `task_version` → 释放 DB 锁 → 执行 LLM/工具 → 写副作用或提交状态前按 `expected_version` 条件更新，冲突时重新决策。

### 2. 分类事件处理矩阵

| 到达事件 | Busy 期间的处理策略 |
|---|---|
| **普通新用户消息** | 进入该会话有序 Inbox 排队（短时间连发可合并），当前 Run 结束回到 Safe Point 后顺序消费 |
| **用户纠偏/补充约束**（如“改成厦门”） | 高优先级 `STEER_UPDATE`：**立刻递增 `task_version`（v1 → v2）**，在下一个 Safe Point（当前工具回填完、下次调 LLM 前）合并新意图 |
| **用户取消任务** | 高优先级 `CANCEL_REQUESTED`：置取消态并递增 `task_version`，禁止该任务后续任何新写操作 |
| **异步工具完成事件** | 携带 `(job_id, session_id, user_id, task_version)`；绝不插进正在进行的 `assistant(tool_calls) -> tool` 原子区间 |
| **重复完成事件** | 按 `event_id / job_id` 幂等去重直接忽略 |
| **迟到/过期版本结果** | 发现 `event.task_version < current_task_version` 或任务已取消 → 仅归档为历史只读证据（`stale_archived`），**严禁触发写副作用** |

### 3. 典型并发竞态示例（已在 `EventRouter` 实现并通过 `Exp 06` 验证）
1. 用户发起“查广州天气并记待办”（`task_version=1`），天气查询执行中（Session `BUSY`）；
2. 用户突然发来“改成厦门” → `STEER_UPDATE` 立即将 `task_version` 升至 `2`；
3. 此时广州天气结果（`task_version=1`）恰好返回 → Actor 校验 `1 < 2`，将其归档至 `stale_evidence` 并阻断写待办；
4. 新版本厦门结果（`task_version=2`）返回 → 版本匹配，正常放行并完成记待办。

---

## 模块五 · 题 1：Claude Code 工具输出方式 vs 国内 GLM / 豆包等 OpenAI-compatible Function Calling

### 1. 先划分三个层次，避免混为一谈
1. **产品与运行时层**：Claude Code 是完整的 Agent CLI/Runtime，支持 `text`、`json`、`stream-json`（实时结构化事件流）输出，并在 Harness 侧对工具返回做行号标注、diff 格式化、超长输出截断落盘。
2. **底层 API 协议层**：Claude Code 底层依赖 **Anthropic Messages API**（`/v1/messages`）；国内智谱 GLM、字节豆包（火山方舟）等主流对外接口主要兼容 **OpenAI Chat Completions API**（`/v1/chat/completions`）（具体能力随模型与接口版本存在差异）。
3. **模型训练层**：模型对长工具链、并行调用、拒绝幻觉调用的指令遵循表现。

### 2. 核心协议差异对照

| 对比维度 | Anthropic Messages API（Claude Code 底层） | OpenAI-compatible Chat Completions（GLM / 豆包等） |
|---|---|---|
| **工具调用表达** | `assistant.content` 中的 `{"type": "tool_use", "id", "name", "input"}` 内容块 | `assistant.tool_calls` 数组，嵌套 `function.name` 与 `function.arguments` |
| **参数格式** | `input` 直接为**结构化 JSON Object**（减少二次字符串转义出错） | `arguments` 通常为**二次转义的 JSON 字符串**（含多行代码/引号时易出现语法损坏） |
| **工具结果回填** | 紧随其后的 `role="user"` 消息内携带 `{"type": "tool_result", "tool_use_id", "content", "is_error"}`；原生支持多模态内容块（文本+图片） | 紧随其后的独立 `role="tool"` 消息（携带 `tool_call_id`），通常仅限纯文本字符串，无标准 `is_error` 字段 |
| **协议约束与缓存** | 严格要求 `tool_result` 紧邻对应 `tool_use` 且支持显式 `cache_control` 断点 | 生态兼容最广，但各厂商存在细节方言差异（如 `tool_calls` 时 `content` 可否为 `null`、`reasoning_content` 字段名、并行调用支持度） |

### 3. 各自优缺点与自家 Runtime 统一适配方案
- **Anthropic / Claude Code 风格**：对象级 `input` + 原生 `is_error` + 多模态 `tool_result` + Harness 层面向模型认知的输出裁剪，非常契合重工具 Coding/Browser Agent；缺点是跨厂商迁移需写协议转换器。
- **OpenAI-compatible 风格**：事实工业标准，一套客户端可在 OpenAI / DeepSeek / GLM / 豆包 / 通义千问之间低成本切换与路由降级；缺点是需要调用方自建参数容错解析、批内 `tool_call_id` 唯一性校验与厂商方言适配层。
- **Mini-Agent 统一抽象实践**：内部统一为 `LLMResponse` / `ToolCall` / `ToolResult`，外围并存 `OpenAICompatibleClient` 与 `AnthropicAdapter`（`llm/anthropic_client.py`），并已通过双协议离线契约测试（`Exp 10`）验证二者归一化后的内部调用语义 100% 一致。

---
---

# 第二部分：技术附录（其余 5 道扩展架构设计）

> 本附录作为扩展架构思考，与正式答卷共享同一套 Agent Harness 运行时设计。

---

## 附录 A（模块一 · 题 1）：如何将首 Token 延迟（TTFT）从 5–10 秒稳定压缩到 2 秒？

### 1. TTFT 拆解与核心判断
$$T_{\mathrm{TTFT}} = T_{\mathrm{network}} + T_{\mathrm{queue}} + T_{\mathrm{preprocess}} + T_{\mathrm{prefill}} + T_{\mathrm{first\ decode}}$$

必须先明确两个工程前提：
1. **严格区分三项指标**：
   - **TTFA（Time To First Ack）**：系统在 300ms 内返回“正在解析文档”等进度反馈，改善体感，但**不能冒充模型真实 TTFT**；
   - **TTFT（Time To First Token）**：推理模型生成首个有效内容 Token 的真实延迟；
   - **TTFC（Time To Final Completion）**：完整回复结束耗时。
2. **不承诺无条件 2 秒**：在无法控制任意首次超长输入规模与公网推理排队的情况下，目标应定义为**指定负载与输入分级条件下的 P95 TTFT ≤ 2s**，并对超重任务单独度量 TTFA 与 TTFC。

### 2. 低成本、体验好的四阶段优化方案
1. **上传与推理分离（消除 $T_{\mathrm{network}} + T_{\mathrm{preprocess}}$）**：用户选中文件/图片后立即后台异步触发 OCR、PDF 解析、分块索引、缩略图生成与内容哈希缓存，利用用户打字提问的几秒空档把预处理提前做完。
2. **分层意图路由 + 局部按需召回（大幅削减 $T_{\mathrm{prefill}}$）**：简单问句走轻量快模型；长文档局部查询先检索 Top-K 片段再送主模型，而不是首轮把整本 100 页 PDF 硬塞进 Prefill；仅全局分析任务才进重推理通道。
3. **多模态分辨率动态选择**：普通场景理解用低分辨率/降帧；表格/文字密集图才切高分辨率或先做 ROI 区域裁剪。
4. **Prompt 前缀排序优化 Prompt Cache**：按变化频率从低到高严格固定顺序——`System Prompt → Tool Schema → 固定项目知识 → 历史摘要 → 近期消息 → Memory 召回 → 当前用户输入`。需注意：前缀缓存依赖精确前缀匹配，**首次出现的全新长文档通常无法命中既有前缀缓存**，必须靠上述“预解析 + 片段检索”来压低首轮 Prefill。

> **Mini-Agent 实践**：已在 `llm/openai_client.py` 实现 `chat_stream()` SSE 流式解析与 `LatencyMetrics(ttfa_ms, ttft_ms, ttfc_ms)` 分离统计，并保持静态系统前缀与尾部 Memory 注入。

---

## 附录 B（模块二 · 题 2）：经典 Agent Memory 框架、演化与头部产品实践

### 1. 经典记忆分类与统一映射
工业界普遍沿用认知科学的四类记忆划分：
- **Working Memory（工作记忆）**：当前活跃 Context、任务状态与本轮工具观察；
- **Semantic Memory（语义记忆）**：用户长期事实、稳定偏好、领域/项目知识；
- **Episodic Memory（情景记忆）**：历史任务交互记录、排错经验与决策依据；
- **Procedural Memory（程序性记忆）**：可复用的操作流程、工作流与经过验证的 Skill。

### 2. 记忆形成闭环（Memory Reflection）
高质量记忆不是“把每句话无脑塞向量库”，而是 `Run 完成 → 提取候选事实/经验 → 价值门控（过滤疑问/闲聊/临时态） → 去重与冲突消解（同键覆盖/显式遗忘） → 分流落库（事实 / 经验 / 项目知识 / 候选 Skill，其中 Skill 需验证审核后再入技能库）`。

### 3. 头部产品公开机制借鉴（严格区分公开机制与内部推测）
- **ChatGPT**：公开形态将“保存的明确记忆（Saved Memories）”与“历史聊天参考”分层管理，并为用户提供透明的查看、编辑与单条删除入口，解决“记忆不可控”的信任问题。
- **Claude Code**：公开采用项目级 `CLAUDE.md` + 索引式自动记忆（启动时仅加载受限摘要，按需主动检索会话/文件），证明了**文件系统/结构化索引 + Agent 主动检索**往往比盲目灌入全量向量召回更可控、信噪比更高。
- **OpenHands**：通过 Conversation State 与追加式事件流保存完整执行证据，强调记忆与任务恢复/审计的强关联。

### 4. 发展趋势判断
1. 从“整段历史硬塞”走向**按需主动检索**（Agent 自主调用 `memory_search` / `search_history`）；
2. 从“纯文本碎片”走向**结构化事实（可覆盖/可遗忘）+ 原始无损证据**双轨并存；
3. 从“只记录过去”走向**经验证、可复用的程序性 Skill 沉淀**。

---

## 附录 C（模块三 · 题 2）：每天早 9 点根据昨天聊天做复盘总结的系统设计

### 1. 最小可靠架构（三张核心表，无需重型 MQ 即可起步）
- `scheduled_tasks`：保存 `task_id / user_id / cron_expr / timezone / scope / authorized_sessions / enabled`；
- `task_executions`：记录每次业务日执行，核心约束 **`UNIQUE(task_id, business_date)`**；
- `notifications`：记录推送内容与已读状态，核心约束 **`UNIQUE(user_id, task_id, business_date)`**。

### 2. 五个必答工程细节
1. **严格当地时区昨日窗口**：按用户配置时区（如 `Asia/Shanghai`）计算严格左闭右开的昨日区间 $[\text{昨日 } 00{:}00,\ \text{今日 } 00{:}00)$，转换为 UTC 查询原始归档，绝不能简单查“过去 24 小时”（否则会把今天早 08:30 的聊天混进昨日复盘）。
2. **业务日幂等**：依赖数据库唯一索引保证同一任务在同一 `business_date` 只产出一份正式复盘与一条通知。
3. **宕机补执行（Catch-up）**：若 09:00 服务宕机、09:20 恢复，调度器扫描已过触发点且在允许补跑窗口（如 6 小时内）尚无执行记录的任务，安全补跑一次。
4. **隐私授权与空活动处理**：仅读取用户明确授权的 `authorized_sessions`；若昨日无活动，按配置记录 `skipped_empty` 并选择静默跳过或发轻量无活动提示。
5. **长聊天分层汇总**：先对每个会话做分块/会话级摘要，再跨会话综合为“已完成事项、关键结论、遗留问题、今日建议 + 原始会话引用”。

> **Mini-Agent 实践**：已在 `task/scheduler.py` 完整实现 `DailyReviewScheduler` 原型，并通过 `Exp 07` 验证时区边界、隐私隔离、09:20 补跑与二次轮询幂等。

---

## 附录 D（模块四 · 题 1）：同步与异步工具的执行机制与完成通知设计

### 1. 工具元数据声明（`ToolSpec`）
在工具注册层显式标注 `execution_mode (sync | async)`、`timeout`、`retryable`、`side_effect`、`requires_confirmation`，让 Runtime 根据工具性质选择执行路径与重试/确认策略（例如 `calculator / weather` 为无副作用同步工具，`todo.add` 为有副作用同步工具，`generate_report` 为异步长耗时工具）。

### 2. 协议配对的黄金铁律（最容易踩坑的地方）
- 当模型发起异步工具调用（`id="call_001"`）时，Runtime 创建持久化 `ToolJob` 提交后台 Worker 后，**必须立刻返回一条与 `call_001` 配对的工具结果**：`{"status": "accepted", "job_id": "job_123"}`，让当前 Turn 正常收口，用户可立即继续前台聊天；
- 后台任务完成后，**严禁再向已经配对过的 `call_001` 追加第二条 `role="tool"` 消息**（会直接破坏模型消息协议），而是发出一条独立的 `tool_completed` 事件（携带 `job_id / origin_run_id / task_version / result_ref`）回流到 `EventRouter`，由调度器决定在 Safe Point 注入、触发 Wake-up Turn 或发站内通知。

### 3. 作业状态机与可靠性兜底
`PENDING → RUNNING → SUCCEEDED / FAILED / TIMED_OUT / CANCELLED`（可重试失败进入 `RETRY_WAIT → PENDING`），同时配套：Worker 崩溃后基于心跳/超时的租约重领、回调去重、任务取消与迟到结果隔离、以及用户离线时的持久化通知补发。

> **Mini-Agent 实践**：已在 `tools/async_runner.py` 实现 `ToolSpec`、`ToolJobStore`（SQLite）、`AsyncToolExecutor` 与 `AsyncReportTool`，并通过 `Exp 05` 验证前台零阻塞响应。

---

## 附录 E（模块五 · 题 2）：OpenHands 状态机优缺点与更优雅的实现方式

### 1. OpenHands 状态设计剖析
OpenHands SDK 公开状态（`ConversationExecutionStatus`）覆盖 `IDLE / RUNNING / PAUSED / WAITING_FOR_CONFIRMATION / FINISHED / ERROR / STUCK / DELETING` 等生命周期。
- **优点**：生命周期语义直观、原生支持人工确认与暂停恢复、内置 `STUCK` 卡死检测、便于前端状态栏直接映射与排错。
- **单层扁平状态机的结构性成本**：
  1. 状态枚举增多后，合法迁移矩阵呈平方级膨胀，难以穷举验证；
  2. 单一会话状态无法准确表达“前台空闲可续聊，但后台有两个异步工具作业仍在跑”的混合态；
  3. 暂停或取消期间到达的在途 LLM/工具结果容易产生隐式竞态，需要明确哪些副作用可安全重放。

### 2. 更优雅的演进方案：四层正交状态机 + 纯函数事件归约器
将单一扁平状态拆分为四个职责正交的子状态：
- **`Session`**：`IDLE / BUSY`（是否正在执行主循环）
- **`Run`**：`IDLE / RUNNING / COMPLETED / INCOMPLETE / CANCELLED / FAILED`（单次推理过程）
- **`Task`**：`CREATED / RUNNING / WAITING_EXTERNAL / COMPLETED / CANCELLED`（业务目标达成度）
- **`ToolJob`**：`PENDING / RUNNING / SUCCEEDED / FAILED / RETRY_WAIT / TIMED_OUT / CANCELLED`（各后台作业独立态）

例如发起异步报告并回复“已受理”后，系统自然进入：
`{session: IDLE, run: COMPLETED, task: WAITING_EXTERNAL, tool_job: RUNNING}`——语义清晰无歧义。

状态迁移统一收敛到纯函数归约器 `reduce_state(state, event) -> (new_state, effects)`：归约器内部只做**状态校验、事件去重、版本比对与声明式 Effect 生成**，绝不直接做网络或数据库 IO，从而让复杂并发边界具备 100% 确定性的单元测试回放能力（已在 `runtime/state_machine.py` 实现并通过单测验证）。
