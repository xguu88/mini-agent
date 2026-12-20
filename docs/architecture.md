# Mini-Agent 统一 Agent Harness 架构总览

本项目坚持**最小实现原则**（纯 Python 3.10+ 标准库 + `sqlite3` WAL + 线程安全 Actor 队列，零 LangGraph / OpenHands / Redis / RocketMQ 外部重依赖），将笔试题 5 个模块、全部 10 道架构设计题的核心机制统一到同一套可扩展的 Agent Harness 运行时中。

---

## 1. 统一系统架构图

```mermaid
flowchart TD
    A[用户输入 / 定时任务 / 异步事件] --> B[Event Router]
    B --> C[Session Manager]
    C --> D[Per-Session Actor & Event Queue]
    D --> E[Agent Runtime]
    E --> F[Context Manager<br/>L1~L5 分层与预算]
    F --> G[Memory Manager<br/>自动召回 + 主动工具]
    F --> H[Task Manager<br/>目标锚点 + 乐观版本]
    F --> I[History Archive<br/>无损冷存回查]
    F --> J[LLM Adapter<br/>OpenAI / Anthropic]
    J --> K[Output Parser<br/>原生优先 + 容错]
    K --> L{决策与完备性检查}
    L -->|截断 / 空回复 / 重复ID| ERR[受控拦截 / 协议错误回传]
    L -->|直接回复| M[返回用户 & 记忆写入]
    L -->|工具调用| N[Tool Registry<br/>Schema 校验 + Checkpoint 幂等]
    N --> O{执行方式}
    O -->|同步 sync| P[同步执行器]
    O -->|异步 async| Q[后台线程池 Worker]
    P --> E
    Q --> R[ToolJob 状态机]
    R -->|tool_completed 事件| B
    E --> S[Checkpoint Store]
    E --> T[Execution Tracer & Metrics]
    S --> U[(SQLite WAL)]
    T --> U
    G --> U
    H --> U
    I --> U
    R --> U
```

---

## 2. 十道架构题与 Mini-Agent 代码模块映射表（明确区分默认路径 vs 可选/独立组件）

| 模块 | 题目 | 核心组件 | 源码位置 | 接入与验证状态 |
|---|---|---|---|---|
| **Context 1** | 首 Token 延迟（TTFT）优化 | `OpenAICompatibleClient.chat_stream`、`LatencyMetrics` | `src/mini_agent/llm/openai_client.py`、`src/mini_agent/observability/metrics.py` | **可选/独立组件**：已完成 SSE 聚合、提前 EOF 防护与 TTFA/TTFT/TTFC 统计（CLI 默认同步 `chat`，未实测公网 2s TTFT） |
| **Context 2** | 200 轮对话压缩与流畅度 | `ContextManager`、`HistoryArchiveStore`、`SearchHistoryTool` | `src/mini_agent/context/manager.py`、`src/mini_agent/context/history.py`、`src/mini_agent/tools/extended.py` | **默认已接入**轮次对齐压缩、含工具 Schema 的预算兜底与无损归档；`search_history` / `get_message` 经 `enable_extended_tools=True` 开启 |
| **Memory 1** | 半个月后历史问题召回 | `MemoryManager`、`MemorySearchTool`、`MemoryGetTool` | `src/mini_agent/memory/manager.py`、`src/mini_agent/tools/extended.py` | **默认已接入**自动召回、细粒度偏好覆盖与安全遗忘；主动工具经 `enable_extended_tools=True` 开启 |
| **Memory 2** | 经典 Memory 框架与趋势 | `MemoryEntry(memory_type)`、`HistoryArchiveStore`、`ExecutionTracer` | `src/mini_agent/memory/manager.py`、`docs/design_questions.md` | **基础实现 + 架构设计**：已区分记忆类型与权重；向量 RRF 与经验自动归纳为生产演进设想 |
| **Task 1** | 长程任务目标保持与恢复 | `TaskManager`、`CheckpointStore` | `src/mini_agent/task/manager.py`、`src/mini_agent/runtime/agent.py` | **默认已接入**：活跃任务自动注入 L2、写工具前校验 `task_version`、SQLite `todo.add` 与检查点同事务原子提交（需业务侧创建 Task） |
| **Task 2** | 每天早 9 点复盘昨日聊天 | `DailyReviewScheduler` | `src/mini_agent/task/scheduler.py`、`src/mini_agent/storage.py` | **独立组件（需外部定时轮询）**：已实现时区昨日窗、逐任务 `notify_on_empty` 持久化、事务出站通知与宕机补跑 |
| **Tool 1** | 同步与异步工具执行通知 | `ToolSpec`、`ToolJobStore`、`AsyncToolExecutor`、`AsyncReportTool` | `src/mini_agent/tools/async_runner.py`、`src/mini_agent/app.py` | **扩展开关接入**：`enable_extended_tools=True` 注册 `generate_report`，完整透传来源标识，业务与通知重试分离并入站去重通知 |
| **Session 2** | Busy 时新消息与异步事件并发 | `AgentApp` 会话锁、`SessionActor`、`EventRouter` | `src/mini_agent/app.py`、`src/mini_agent/runtime/event_router.py` | **默认已接入**同会话串行锁与写前 `task_version` 校验；`EventRouter` 作为多事件路由独立组件供高并发场景编排接入 |
| **Runtime 1** | Claude Code vs GLM/豆包协议对比 | `AnthropicAdapter`、`OpenAICompatibleClient`、`OutputParser` | `src/mini_agent/llm/anthropic_client.py`、`src/mini_agent/llm/parser.py` | **独立 Adapter + 离线契约验证**：CLI 默认使用 `OpenAICompatibleClient`，`AnthropicAdapter` 已通过离线双协议归一化契约测试 |
| **Runtime 2** | OpenHands 状态机分析与演进 | `HarnessState`、`reduce_state` | `src/mini_agent/runtime/state_machine.py` | **独立核心模块**：已实现四层正交状态机（含失败作业终态与取消后迟到事件防护），供 `EventRouter` / 生产调度层驱动 |

---

## 3. 交付文档导航

- **Runtime 全链路状态流转与代码调用指南（推荐配合源码阅读）**：[docs/runtime_flow.md](runtime_flow.md)
- **正式答卷 + 5 题技术附录**：[docs/design_questions.md](design_questions.md)（同步镜像在根目录 [ARCHITECTURE_DESIGN.md](../ARCHITECTURE_DESIGN.md)）
- **10 项离线基准实验报告（真实脚本实测数据）**：[docs/evaluation.md](evaluation.md)（脚本：[benchmarks/run_benchmarks.py](../benchmarks/run_benchmarks.py)）
- **18 项真实大模型端到端测评与 Badcase 分析报告**：[docs/live_eval_and_badcase_report.md](live_eval_and_badcase_report.md)（脚本：[benchmarks/run_live_eval.py](../benchmarks/run_live_eval.py)）
- **项目运行说明与 Memory 放置细节**：[README.md](../README.md)
- **AI 协作 Prompt 与两轮审查排错日志**：[AI_PROMPTS_AND_LOG.md](../AI_PROMPTS_AND_LOG.md)
