# Mini-Agent 笔试要求对照复盘与 GitHub 上传清单

> **对照基准**：[2026年Agent harness技术笔试题.md](../2026年Agent%20harness技术笔试题.md)  
> **目标上传账号**：`https://github.com/xguu88`  
> **复盘日期**：2026-12-20  
> **当前最新验证基线**：`pytest` **66/66 passed** · 离线基准 **10/10 PASS** · 18 项高风险回归 **18/18 OK** · 真实大模型测评 **18/18 PASS**（`pass^3 = 6/6`）

---

## 一、笔试要求逐项对照验收

### 1. Vibe Coding：从零实现一个最小可用 Agent

| 题目要求 | 达标状态 | 项目实现位置与实测证据 |
|---|---|---|
| **要求 1：从零完成（禁 LangGraph / OpenHands / OpenClaw）** | **完全达标** | [pyproject.toml](pyproject.toml) `dependencies = []`，核心运行时（HTTP/SSE、SQLite WAL、AST 计算器、状态机、Actor）100% 纯 Python 3.10+ 标准库手写，仅 `dev` 依赖 `pytest`。 |
| **要求 2.1：Think-Act-Observe 四步基本循环** | **完全达标** | [src/mini_agent/runtime/agent.py](src/mini_agent/runtime/agent.py) 实现完整 Step 1~4 主循环，含 `max_steps` 防死循环、`length` 截断拦截、空回复拦截、批内重复 `tool_call_id` 整批拒绝、Step 1 失败干净回滚与 Step 2+ 降级保护。 |
| **要求 2.2：至少 3 个工具（`todo` 必做）+ 注册机制 + 输出解析** | **超额达标** | 默认 4 工具（[src/mini_agent/tools/builtin.py](src/mini_agent/tools/builtin.py)）：`todo`（增/查分页/完成/改/删 + SQLite 原子检查点）、`calculator`（Python `ast` 白名单防 RCE/DoS）、`weather(Mock)`、`search(Mock)`；扩展模式另含 5 个回查/异步工具（[extended.py](src/mini_agent/tools/extended.py)、[async_runner.py](src/mini_agent/tools/async_runner.py)）。<br>注册与校验：[tools/base.py](src/mini_agent/tools/base.py)（Schema 必填/类型/枚举/未知字段校验 + 只读瞬态重试）；解析器：[llm/parser.py](src/mini_agent/llm/parser.py)（分离 `thought`/`tool_calls`/`content`，默认仅原生调用防教学示例误触发）。 |
| **要求 2.3：多窗口 Session 隔离与持久续聊** | **超额达标** | [src/mini_agent/session/manager.py](src/mini_agent/session/manager.py) + [storage.py](src/mini_agent/storage.py)：窗口 1（查天气记待办）与窗口 2（写周报记待办）对话、摘要、待办、会话记忆完全隔离；SQLite WAL 支持多进程安全并发与重启恢复；强制 `(user_id, session_id)` 归属校验与删除级联清理；[app.py](src/mini_agent/app.py) 提供同会话互斥锁串行保护。 |
| **要求 2.4：Context 有效管理（轮次限制、状态记忆、追问、基础压缩）** | **超额达标** | [src/mini_agent/context/manager.py](src/mini_agent/context/manager.py)：<br>• `max_turns` 硬上限 + 单条输入超预算守卫；<br>• L1~L5 分层组装（跨轮剥离早期 `thought`、保留最近 2 轮完整工具输出支撑纯对话与带工具追问、旧工具输出头尾 Micro-compaction）；<br>• `group_messages_by_turn` 轮次对齐压缩（100% 不拆散 `tool_call/tool_result`），支持 LLM 增量摘要 + 规则降级，发送前含 `tools` Schema 的硬预算兜底；<br>• 叠加 [context/history.py](src/mini_agent/context/history.py) 无损冷存 `messages_archive` 按需回查。 |
| **要求 2.5：异常处理与工具调用 Trace/日志** | **超额达标** | HTTP 429/5xx/超时退避重试与 400/401/403 快速失败（[llm/openai_client.py](src/mini_agent/llm/openai_client.py)）；工具异常转观测触发模型自修复；[observability/tracer.py](src/mini_agent/observability/tracer.py) 旁路脱敏 JSONL 日志（IO 故障降级内存不中断主流程）+ CLI `/trace` 展示。 |
| **要求 3：测试用例构建** | **超额达标** | 6 个测试文件共 **66 项** `pytest` 自动化单测与集成测试（`tests/test_phase1..5` + `tests/test_checkpoint_resume.py`），外加 10 项离线基准实验（[benchmarks/run_benchmarks.py](benchmarks/run_benchmarks.py)）与 18 项真实大模型端到端测评（[benchmarks/run_live_eval.py](benchmarks/run_live_eval.py)）。 |
| **提交要求：无硬编码 API Key** | **通过（见第五节复查）** | 已全仓扫描非 `.env` 文件，**0 真实 API Key / Bearer Token**；`.env` 已在 `.gitignore` 中排除。 |
| **提交要求：README（运行方式、系统设计、Memory 召回时机与放置方式）** | **达标（建议微调数字）** | [README.md](README.md) 完整覆盖环境依赖、测试/Demo/真实模型运行命令、Mermaid 架构图、目录结构以及第 4 节专门论述 Memory 的写入治理、Turn Start 召回时机与贴近最新 `user` 消息放置的 KV Cache 权衡。 |
| **提交要求：AI Prompt 与问题解决记录** | **完全达标** | [AI_PROMPTS_AND_LOG.md](AI_PROMPTS_AND_LOG.md) 记录分阶段协作 Prompt、初期踩坑以及两轮审查（15 项边界问题 + P0/P1 审计项）的根因定位与回归修复；[docs/live_eval_and_badcase_report.md](docs/live_eval_and_badcase_report.md) 另附 8 个真实大模型 Badcase 与 V1/V2/V3 实证闭环。 |

### 2. 架构设计题（5 个模块，每模块选 1 题）

| 模块 | 正式答卷选题 | 技术附录扩展 | 对应文档与源码落地 |
|---|---|---|---|
| **模块一：Context / Performance** | **题 2**：200 轮对话压缩与流畅度 | 题 1（TTFT 优化） | [docs/design_questions.md](docs/design_questions.md) + `context/manager.py`、`context/history.py`、`llm/openai_client.py:chat_stream`、`observability/metrics.py` |
| **模块二：Memory** | **题 1**：半个月后历史问题召回 | 题 2（经典框架与趋势） | [docs/design_questions.md](docs/design_questions.md) + `memory/manager.py`、`tools/extended.py` |
| **模块三：Task** | **题 1**：长程任务忘掉目标与恢复 | 题 2（每日早 9 点复盘） | [docs/design_questions.md](docs/design_questions.md) + `task/manager.py`、`task/scheduler.py`、`runtime/agent.py` |
| **模块四：Tool / Session Runtime** | **题 2**：Session Busy 并发与版本控制 | 题 1（同步/异步工具通知） | [docs/design_questions.md](docs/design_questions.md) + `runtime/event_router.py`、`tools/async_runner.py` |
| **模块五：Agent Runtime 架构对比** | **题 1**：Claude Code vs GLM/豆包协议 | 题 2（OpenHands 状态机） | [docs/design_questions.md](docs/design_questions.md) + `llm/anthropic_client.py`、`runtime/state_machine.py` |

> **说明**：[ARCHITECTURE_DESIGN.md](ARCHITECTURE_DESIGN.md) 与 [docs/design_questions.md](docs/design_questions.md) 明确区分“第一部分：正式答卷（严格每模块 1 题共 5 题）”与“第二部分：技术附录（另 5 题扩展）”，既严格遵守笔试规则，又展示了统一 Agent Harness 体系的完整性。

---

## 二、核心工程亮点与最新增强复盘

1. **真实的工程防坑而非“玩具 Demo”**
   - 用 SQLite WAL 替代整文件 JSON 覆盖写，解决多进程双窗口写入丢失与中文 `session_id` 碰撞；
   - 解决全新库 10 线程冷启动 `database is locked` 锁竞争（进程内 `_INIT_LOCK` 一次性初始化 + 跨进程退避重试）；
   - 异步工具严格分离“业务执行”与“通知投递重试”（A12），任务更新用乐观锁 `task_version` 在写工具前拦截脏写（A04）。
2. **数据驱动的真实大模型测评与假设证伪闭环**
   - 首轮 18 项实测表面通过率 `17/18`，通过人工逐条审查 Trace 挖出 5 个隐藏 Badcase（BC-04 偏好误写待办、BC-05 风格键退化、BC-06 Turn End 遗忘时机错位、BC-07 极简风格附带冗余客套、BC-08 过度空搜）；
   - 在 V1 治理中，主动实测**证伪并回滚了 V1a**（附带未命中文档标题诱发搜索从 3 次升至 3.67 次），落地 V1b 将 `E05` 搜索降至稳定 `1.0` 次（耗时 `-71%`、Token `-60%`）；
   - 对 6 项高风险写/记忆/安全用例做了 `pass^3`（18 次独立运行）验证，连续 3 轮通过率 **100%**。
3. **最新补齐：每轮 / 每步 Checkpoint 断点续跑**
   - 在 [runtime/agent.py](src/mini_agent/runtime/agent.py) 中落地全生命周期轮次检查点：`turn_start` → `step_end` → `turn_interrupted`（保存不含临时降级文案的干净断点快照）→ `turn_end(completed)`；
   - 将工具幂等键 `op_key` 升级为 `t{turn}:s{step}:i{idx}:{tool}:{args_sig}`，去掉随机 `tool_call_id` 依赖，使**真实大模型崩溃重启后生成新 `call_id` 也能 100% 命中 `post_tool` 防重**；
   - 在 [app.py](src/mini_agent/app.py) 暴露 `can_resume()` / `get_resumable_checkpoint()` / `list_checkpoints()` / `resume_session()`，在 [cli.py](src/mini_agent/cli.py) 增加 `/checkpoints` 与 `/resume` 命令，并新增 7 项端到端测试（[tests/test_checkpoint_resume.py](tests/test_checkpoint_resume.py)）。

---

## 三、诚实的工程边界与面试可展开点（切忌过度包装）

在面试被深挖时，以下 5 点可以主动、坦诚地交代当前实现边界与生产演进思路：

1. **检索层目前是零依赖关键词 / 中文 2-gram 重叠，不是 Embedding 向量检索**
   - 影响：`SearchTool`、`HistoryArchiveStore.search_history`、`MemoryManager.search_entries` 在跨同义词（无字面重合）场景下存在语义漏召回；
   - 尤其是 `SearchTool.description` 中“单次 1 组核心词覆盖全部相关文档”是针对当前 5 篇小知识库的收敛策略，进入大规模真实知识库后应改为后端 `BM25 + Embedding + Rerank` 混合检索 + 返回 `total_hits` 覆盖度信号。
2. **默认最小模式未开启 `search_history` 扩展工具**
   - 虽然 `messages_archive` 每轮都会无损落盘，但只有 `enable_extended_tools=True` 时模型才拿得到 `search_history` / `get_message` 工具去翻冷存；
   - 真实模型 `E10` 仅跑了 6 轮且提问带检索引导，尚未做真实模型“50+ 轮摘要彻底洗掉 + 零提示盲追问”的极限实测。
3. **混合语义记忆抽取（V2）当前为同步执行**
   - `enable_llm_memory_extract=True` 默认关闭；开启后在规则未命中轮次会增加约 `0.6s~5.5s` 延迟，生产高 QPS 下应下沉到 Turn End 异步队列执行。
4. **独立组件尚未全部默认接入 CLI 主入口**
   - `chat_stream`（SSE 流式）、`AnthropicAdapter`、`DailyReviewScheduler`、`EventRouter` 均已实现并通过单测/契约测试，但交互式 CLI 默认走同步 `OpenAICompatibleClient.chat` 与 `AgentApp` 会话锁，按需接线即可。
5. **待办 `todos` 采用“按需工具查询”而非每轮自动塞入 Prompt**
   - 好处是省 Token、护 KV Cache 且以 SQLite 为唯一真源；前提是依赖模型在需要了解现状时主动调 `todo(action="list")`（已由 `E17` 实测验证）。

---

## 四、最新自动化验证汇总

| 校验套件 | 运行命令 | 结果 |
|---|---|---|
| 全量单元与集成测试 | `python -m pytest -v` | **66 / 66 passed**（含新增 7 项 Checkpoint 续跑测试） |
| 10 项离线验收基准 | `python benchmarks/run_benchmarks.py` | **10 / 10 PASS**（自动刷新 [docs/evaluation.md](docs/evaluation.md)） |
| 18 项高风险边界回归 | `python ..\MiniAgent_review_1218\mini_agent_review.py` | **18 / 18 OK** |
| 真实大模型 18 项全功能测评 | `python benchmarks/run_live_eval.py`（需本地 `.env`） | **18 / 18 PASS**（见 [docs/live_eval_results.json](docs/live_eval_results.json)） |
| V1/V2/V3 深化方案与稳定性验证 | `python -m benchmarks.run_solution_verify`（需本地 `.env`） | **V1b `1.0` 次搜 / V2 `100%` 召回 / V3 `pass^3 = 6/6`** |

---

## 五、上传 `https://github.com/xguu88` 前的必查清单（Pre-Push Checklist）

以下 6 项上传前整改已全部完成并复测通过：

### 1. 必须处理（高优先级，防提交密钥/虚拟环境或文档断链）
- [x] **已加固 [.gitignore](.gitignore)**：排除 `.env`、`.env.*`（仅放行纯占位符 `!.env.example`）、`.venv/`、`venv/`、`env/`、`.mini_agent_data/`、`*.db`、`*.db-wal`、`*.db-shm`、`*.jsonl`、`.idea/`。
- [x] **已补建 [.env.example](.env.example)**：仅包含占位符 `LLM_API_KEY=your_api_key_here`，绝不含真实 API Key。

### 2. 代码严谨度与隐私脱敏（中优先级）
- [x] **已修复 [src/mini_agent/app.py](src/mini_agent/app.py)**：修正 `_on_async_job_completed` 中 `self._notified_job_ids.add(job.job_id)` 缩进，恢复内存级去重。
- [x] **已脱敏 [benchmarks/run_live_eval.py](benchmarks/run_live_eval.py)**：改用 `getpass.getuser().lower()` 动态获取当前用户名，移除硬编码本机用户名。
- [x] **已脱敏 [AI_PROMPTS_AND_LOG.md](AI_PROMPTS_AND_LOG.md)**：移除本机绝对路径。
- [x] **已同步 [README.md](README.md)**：`pytest` 数量更新为 `66 项`，补齐 `tests/test_checkpoint_resume.py`、`SUBMISSION_REVIEW.md` 与 Checkpoint 续跑说明。

### 3. 安全扫描结论
- 已对 `mini-agent` 全目录（排除 `.env` / `.venv` / 缓存）执行正则扫描：
  - **0 个真实 API Key**（仅 `run_benchmarks.py` 与 `test_phase4_harness_extensions.py` 各有 1 处离线测试占位符 `offline-key` / `offline-test`）；
  - `.env` 与 `.mini_agent_data/`、`*.jsonl`、`.idea/` 均已在 `.gitignore` 中排除。

### 4. 标准 Git 初始化与推送命令（推送到 `https://github.com/xguu88`）

> 请先在 GitHub `https://github.com/xguu88` 新建一个空仓库（例如 `mini-agent`），再在 `D:\zkw\省心购\mini-agent` 目录下执行：

```powershell
cd D:\zkw\省心购\mini-agent

# 1. 初始化仓库（确认上面 .gitignore 已加入 .venv/ 后再 add）
git init
git branch -M main

# 2. 预演检查：确认 .env、.venv、.mini_agent_data、.idea 均未出现在暂存列表中！
git add .
git status --short

# 3. 二次防泄漏检查（确保暂存区没有任何 .env 或真实 sk- 密钥）
git diff --cached --name-only | Select-String -Pattern "^\.env$|^\.venv/"
git diff --cached | Select-String -Pattern "sk-[a-zA-Z0-9_\-]{12,}"

# 4. 确认以上两条检查均无输出后，提交并推送到 GitHub
git commit -m "feat: implement Mini-Agent harness runtime, checkpoint resume, benchmarks and architecture docs"
git remote add origin https://github.com/xguu88/mini-agent.git
git push -u origin main
```
