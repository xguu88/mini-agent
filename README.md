# Mini-Agent：从零手写的最小可用 Agent Harness 运行时

本项目从零实现了一个**零 Agent 框架依赖**的最小可用 Agent Runtime（核心运行时仅依赖 Python 3.10+ 标准库，已在 Python 3.12.7 验证），聚焦真实 Agent Harness 的工程边界：可控的 Think-Act-Observe 主循环、安全输出解析、带 Schema 校验与会话隔离的工具系统、SQLite 多进程持久化、按轮次对齐的 Context 压缩与预算控制、带写入过滤的 Memory 召回注入，以及异常隔离的执行 Trace。

> **安全说明**：本仓库不包含任何硬编码 LLM API Key。所有真实模型凭证均通过环境变量或本地 `.env` 注入。

---

## 1. 环境与快速开始

- **运行环境**：Python `3.10+`（本机验证版本：`Python 3.12.7`）。
- **依赖边界**：
  - 核心运行时与交互式 `--demo` 模式：**仅使用 Python 标准库**（含 `urllib.request`、`sqlite3`、`ast`、`json`），无需额外安装依赖。
  - 运行自动化测试套件：需要安装 `pytest`（可通过 `python -m pip install -e ".[dev]"` 安装）。

### 1.1 运行自动化测试与 10 项离线基准实验（无需 API Key）

全套测试基于 `ScriptedMockLLM` 与 `RuleBasedDemoLLM` 构建，离线运行、不消耗 Token：

```bash
cd mini-agent
python -m pip install -e ".[dev]"   # 如环境尚未安装 pytest
python -m pytest -v                 # 73 项全链路单元测试、Checkpoint 续跑、Skill 学习、P0/P1 审计回归与双协议契约测试
python benchmarks/run_benchmarks.py # 10 项离线验收实验并生成 docs/evaluation.md
python benchmarks/run_live_eval.py  # 18 项真实大模型全功能测评（需本地 .env）
python -m benchmarks.run_solution_verify # V1/V2/V3 深化方案与 pass^3 稳定性验证（需本地 .env）
```

> **默认运行范围 vs 扩展模式说明**：
> - **默认最小模式**（`AgentApp(llm)` / `python main.py`）：默认注册 4 个内置工具（`todo`、`calculator`、`weather(Mock)`、`search(Mock)`），默认单会话 `max_turns=50`、`max_steps=8`、`max_context_tokens=6000`；同会话并发 `chat()` 串行保护、SQLite WAL 冷启动锁保护、级联删除、任务版本写守卫、本地写工具与检查点同事务落盘以及每轮/每步 Checkpoint 断点续跑（`app.resume_session()` / CLI `/resume`）均**默认生效**。
> - **扩展工具模式**（`AgentApp(llm, enable_extended_tools=True)`）：额外注册 `search_history`、`get_message`、`memory_search`、`memory_get`、`generate_report`（异步工具，带来源溯源与完成通知）。
> - **经验归档与 Skill 渐进式学习模式**（`AgentApp(llm, enable_skill_learning=True)` / CLI `--enable-skills`）：仅在工具轮次 `completed` 时触发筛选归档（同步落盘 `episodic` 情景记忆 + 后台线程异步提炼按 `user_id` 跨窗口共享的结构化 Skill，支持去重合并、延迟负反馈降权、复用晋升 `active`、高失败率自动下线 `deprecated` 与敏感信息脱敏），并注册 `skill_search`（目录）与 `skill_get`（详情）供 LLM 按需调用且不破坏 System Prompt 前缀。
> - **独立可扩展组件**：`DailyReviewScheduler`（定时复盘需外部触发 `poll_and_run_due`）、`EventRouter`（独立多会话事件路由）、`AnthropicAdapter`（Anthropic Messages 离线/在线适配器）与 `OpenAICompatibleClient.chat_stream`（SSE 流式与 TTFA/TTFT/TTFC 统计）均已实现并通过单测/契约验证，按需接入主入口即可。
>
> **延伸架构文档**：
> - **Runtime 全链路状态流转与代码调用指南（推荐先看）**：[docs/runtime_flow.md](docs/runtime_flow.md)
> - 统一 Agent Harness 架构与十题源码映射：[docs/architecture.md](docs/architecture.md)
> - 架构设计题正式答卷（5 题）与技术附录（另 5 题）：[docs/design_questions.md](docs/design_questions.md)
> - 10 项离线验收实验真实实测报告：[docs/evaluation.md](docs/evaluation.md)
> - 18 项真实大模型端到端测评与 Badcase 分析报告：[docs/live_eval_and_badcase_report.md](docs/live_eval_and_badcase_report.md)

### 1.2 零配置本地 Demo 体验（规则模拟模式，无需 API Key）

> 说明：`--demo` 模式使用内置规则驱动的 `RuleBasedDemoLLM`，仅用于离线演示多窗口隔离、工具调用循环与折扣追问流程，不等价于真实大模型的泛化推理能力。

```bash
python main.py --demo
```

推荐现场演示路径（可同时验证追问、工具观察、窗口隔离与重启持久化）：
```text
[window_1] You > 先算 35*4
[window_1] You > /new window_2 报销窗口2
[window_2] You > 先算 50*3
[window_2] You > /switch window_1
[window_1] You > 打八折后记成报销待办       # 应得到 112 元并记入 window_1
[window_1] You > /switch window_2
[window_2] You > 打八折后记成报销待办       # 应得到 120 元并记入 window_2
[window_2] You > /todos
[window_2] You > /trace
```

### 1.3 接入真实大模型（OpenAI / DeepSeek / 智谱 GLM / 豆包 / 通义千问等）

1. 复制 `.env.example` 为 `.env`：
   ```bash
   cp .env.example .env
   ```
2. 在 `.env` 中填入 OpenAI-compatible 接口配置：
   ```env
   LLM_API_KEY=sk-xxxxxxxx
   LLM_BASE_URL=https://api.deepseek.com/v1
   LLM_MODEL=deepseek-chat
   LLM_TIMEOUT=60
   LLM_TEMPERATURE=0.2
   ```
3. 启动交互式 CLI：
   ```bash
   python main.py
   ```

---

## 2. 系统架构设计

```mermaid
flowchart TD
    U[用户输入 + user_id + session_id] --> APP[AgentApp 门面]
    APP --> SM[SessionManager / SQLite WAL<br/>多进程安全持久化 & user_id 归属校验]
    APP --> RT[AgentRuntime 核心循环]

    subgraph Loop [Think -> Act -> Observe 主循环]
        S1[Step 1: Turn Start<br/>轮次/单条输入预算检查 + Memory 召回 + Context 压缩]
        S2[Step 2: LLM 决策<br/>OpenAICompatibleClient + OutputParser]
        S25[安全检查<br/>length 截断 / 空回复 / 重复 call_id 拒绝]
        S3[Step 3: Tool 执行<br/>ToolRegistry Schema 校验 + session_id 注入]
        S4[Step 4: Observe 回填<br/>预算裁剪 + 决定继续 Loop 或返回答案]
        S1 --> S2 --> S25
        S25 -->|valid_tool_calls| S3 --> S4 --> S2
        S25 -->|direct_reply| END[Turn End: 记忆过滤写入 & 旁路 Trace]
    end

    RT --> Loop
    S1 -.-> CM[ContextManager<br/>轮次对齐压缩 + 请求预算兜底]
    S1 -.-> MM[MemoryManager<br/>过滤疑问/支持覆盖与遗忘]
    S3 -.-> TR[内置工具: todo / calculator / weather(Mock) / search(Mock)]
    END -.-> TRC[ExecutionTracer<br/>IO 异常隔离 + 脱敏 JSONL]
```

### 目录结构

```text
mini-agent/
├── main.py                           # CLI 快捷启动入口
├── pyproject.toml                    # 项目与 pytest 配置（零第三方运行时依赖）
├── .env.example                      # 环境变量模板（无真实密钥）
├── README.md                         # 运行方式、默认/扩展边界与 Memory 架构说明
├── SUBMISSION_REVIEW.md              # 笔试要求对照复盘与 GitHub 上传检查清单
├── ARCHITECTURE_DESIGN.md            # 架构答卷与实验报告索引
├── AI_PROMPTS_AND_LOG.md             # AI 协作 Prompt 与问题解决/回归修复记录
├── benchmarks/
│   └── run_benchmarks.py             # 10 项离线验收基准脚本（动态生成 docs/evaluation.md）
├── docs/
│   ├── architecture.md               # 统一 Agent Harness 总览、默认/拟接入路径与源码映射
│   ├── design_questions.md           # 正式答卷（5 题）+ 技术附录（另 5 题）
│   ├── evaluation.md                 # 真实跑出的 10 项离线验收实验报告
│   └── benchmark_results.json        # 机器可读原始基准指标
├── src/mini_agent/
│   ├── types.py                      # 核心数据协议（Message/ToolCall/LLMResponse/SessionState/StepTrace）
│   ├── storage.py                    # 标准库 SQLite WAL 共享存储（冷启动锁保护 + 8 表统一 Schema）
│   ├── app.py                        # 多会话应用门面（同会话串行锁、删除级联清理、异步通知接收）
│   ├── cli.py                        # 交互式多窗口命令行工具（支持 --demo 与真实 LLM）
│   ├── llm/
│   │   ├── base.py                   # BaseLLMClient 抽象接口与异常分层
│   │   ├── parser.py                 # OutputParser（默认仅原生 tool_calls；显式开关支持文本协议并跳过代码块）
│   │   ├── openai_client.py          # OpenAI-compatible HTTP 客户端（含 chat_stream SSE 与提前 EOF 防护）
│   │   ├── anthropic_client.py       # Anthropic Messages API 适配器（双协议统一归一化）
│   │   └── mock_client.py            # ScriptedMockLLM（单测）与 RuleBasedDemoLLM（离线演示）
│   ├── tools/
│   │   ├── base.py                   # BaseTool、ToolContext（含溯源与幂等键）、JSON Schema 校验、ToolRegistry
│   │   ├── builtin.py                # 4 个默认工具：todo（SQLite 原子检查点+分页）、calculator（AST 安全）、weather(Mock)、search(Mock)
│   │   ├── extended.py               # 6 个扩展工具：search_history / get_message / memory_search / memory_get / skill_search / skill_get
│   │   └── async_runner.py           # ToolSpec、ToolJobStore、AsyncToolExecutor（业务与通知重试分离）、AsyncReportTool
│   ├── runtime/
│   │   ├── agent.py                  # 核心 AgentRuntime（四步主循环、任务版本写守卫、截断/空回复/重复 ID 防护）
│   │   ├── state_machine.py          # 四层正交状态机（Session/Run/Task/ToolJob）+ 纯函数 Reducer
│   │   └── event_router.py           # Per-Session Actor 事件队列与乐观 task_version 拦截器
│   ├── session/
│   │   └── manager.py                # SessionStore（级联删除/哈希防碰撞）与 user_id 归属校验
│   ├── context/
│   │   ├── manager.py                # ContextManager（L1~L5 分层、含工具 Schema 的预算兜底、轮次对齐压缩）
│   │   └── history.py                # HistoryArchiveStore（无损冷存储与关键词/轮次/时间窗检索）
│   ├── memory/
│   │   ├── manager.py                # MemoryManager（细粒度偏好键、安全遗忘、延迟负反馈降权、综合重排与两阶段召回）
│   │   └── skills.py                 # SkillManager（筛选归档 episodic 记忆、异步提炼/合并 Skill、晋升与下线、安全脱敏）
│   ├── task/
│   │   ├── manager.py                # TaskManager（乐观锁版本、验收校验）与 CheckpointStore
│   │   └── scheduler.py              # DailyReviewScheduler（时区昨日窗、事务出站通知与宕机补跑）
│   └── observability/
│       ├── tracer.py                 # ExecutionTracer（IO 失败降级不中断主流程 + 默认脱敏落盘）
│       └── metrics.py                # LatencyMetrics（TTFA / TTFT / TTFC 与百分位统计）
└── tests/
    ├── test_phase1_core.py           # Phase 1：解析器、工具校验、AST 安全、核心 Loop 单元测试
    ├── test_phase2_integration.py    # Phase 2：多窗口隔离、追问、Context 压缩完整性、Memory 与 Trace
    ├── test_phase3_resilience_and_demo.py # Phase 3：中途异常回滚、跨窗口追问、记忆覆盖与遗忘
    ├── test_phase4_harness_extensions.py  # Phase 4：SSE、冷存回查、调度、异步、状态机、双协议契约
    ├── test_phase5_audit_hardening.py     # Phase 5：P0/P1 审计专项回归（A02~A15、S02~S03、冷启动并发）
    ├── test_checkpoint_resume.py          # 每轮/每步 Checkpoint 落盘与异常中断续跑专项测试（7 项）
    └── test_skill_learning.py             # 经验归档、Skill 异步提炼/合并、渐进式调用与负反馈演进测试（7 项）
```

---

## 3. 核心工程细节说明

### 3.1 多进程持久化与身份隔离（`storage.py` & `session/manager.py`）
- **SQLite WAL 按行短事务**：当配置 `data_dir` 时，Session、Todo、Memory 统一写入 `mini_agent.db`，避免两个独立 CLI 进程同时启动后各自持旧 JSON 快照互相覆盖写导致待办或记忆丢失；每次操作在短事务后立即关闭连接，模型请求期间不持锁。
- **中文 ID 与跨用户隔离**：SQLite 原生支持 UTF-8 主键（JSON 模式下文件名亦附 SHA-256 哈希防止中文 ID 碰撞）；`SessionManager` 强制校验 `(user_id, session_id)` 归属，拒绝用户 B 访问用户 A 的同名窗口。

### 3.2 输出解析与执行安全边界（`OutputParser` & `AgentRuntime`）
- **默认仅执行原生 `message.tool_calls`**：避免模型在回答“请展示一个调用格式示例”时，把 Markdown 代码块里的 `<tool_call>` 示例误当真实工具执行；仅当显式启用 `allow_text_tool_calls=True` 时才解析代码块之外的顶层文本标签。
- **状态完备性判定**：
  - `finish_reason == "length"`（截断）：严禁执行不完整工具调用，返回 `status="incomplete"` 且不写入长期记忆；
  - 无工具调用且正文为空：返回 `status="error"` 且不写入长期记忆；
  - 同批响应出现重复 `tool_call_id`：整批拒绝执行，防止写操作（如 `todo.add`）重复落库，并回传协议错误提示模型修正；
  - Step 1 失败干净回滚，Step 2+（工具已执行）失败时明确告知已完成操作名，避免用户重复提交。

### 3.3 工具系统与安全防护
- **内置 4 工具**：`todo`（必做，支持 `add / list / complete / update / delete`）、`calculator`（Python `ast` 白名单求值，对 `**` 与 `pow()` 统一限制指数与数值量级）、`weather`（内置 Mock 天气数据）、`search`（内置 Mock 知识库检索）。
- **`todo.list` 合法 JSON 分页**：返回 `total / count / items / next_cursor / truncated`，按完整条目边界控制单页体积，避免长待办列表被字符截断破坏 JSON 结构。

### 3.4 Context 管理、请求预算与观测隔离
- **轮次对齐压缩 + 请求预算兜底**：按完整用户轮次（`group_messages_by_turn`）切分，不拆散 `assistant(tool_calls)` 与 `tool(result)`；对早于最近 2 轮的大段工具输出做头尾预览精简；每次发请求前按 `max_context_tokens` 做预算兜底（单条超长输入提示拆分，超长工具回填动态裁剪），并将 LLM 摘要消耗的 Token（`summary_usage`）一并计入 `total_usage`。
- **旁路 Trace 隔离**：日志文件不可写时仅告警并保留内存轨迹，不中断主对话与业务持久化；默认落盘 JSONL 仅记录脱敏元数据（工具名、状态、耗时、Token），不暴露原始思考链与记忆原文。

---

## 4. Memory 的召回时机与放置方式

### 4.1 写入治理与作用域分层
- **作用域分层**：默认 `session` 级记忆按窗口隔离，防止窗口 1 的任务偏好串台到窗口 2；全局画像通过显式 `user` 级写入共享。
- **写入门控（Turn End）**：仅在 `status == "completed"` 时触发；过滤疑问句（如“我叫什么名字？”），识别遗忘指令（如“不要记住…”）执行删除，对同类偏好键（如 `pref:like`）新值覆盖旧值，避免矛盾偏好同时召回。

### 4.2 召回时机（Turn Start）
- 在每轮新用户输入到达、进入 Step Loop **之前**执行一次相关性召回（关键词/中文 2-gram 重叠打分 + `min_overlap` 阈值 + Top-K）。
- 在单轮内部的多步工具 Loop 中不再反复变更新召回结果，既防止推理中途被动态注入干扰，也保持单轮内部已发送前缀稳定。

### 4.3 放置方式（为什么不改写 System Prompt？）
发给 LLM 的消息组装顺序如下：

```text
[0] system: 静态 System Prompt                              <-- 保持静态，不随单次查询动态改写
[1] system: <conversation_summary> 历史压缩摘要（可选）       <-- 仅在触发压缩时更新
[2..N-1]   近期完整历史轮次（user / assistant / tool）
[N] user:  <recalled_memory>...</recalled_memory>           <-- 本轮召回记忆附着于当前用户输入附近
           [当前用户输入] ...
```

**设计权衡说明**：
1. 召回内容放在本轮 `user` 消息中而非改写第 0 条 `system_prompt`，可减少对长前缀的破坏（注：触发摘要更新、旧工具结果精简以及跨轮移除旧召回内容时仍会改变部分前缀；实际缓存命中率取决于上游推理服务实现，当前尚未在线测量）。
2. 将 `<recalled_memory>` 紧邻当前用户输入放置，利用模型对末尾上下文的较高注意力提升遵循率，同时明确标注“仅供参考”，避免压过用户的最新纠正指令。
