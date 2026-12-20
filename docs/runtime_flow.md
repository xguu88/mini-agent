# Mini-Agent Runtime 全链路状态流转与代码调用指南

> 本文档专门用于**理顺整个项目的代码调用链与状态流转**：从单用户单轮输入、多轮长对话压缩、多用户/多窗口并发，到长程任务版本拦截、异步工具非阻塞通知与崩溃恢复幂等，每一步都精确标注**涉及的文件、函数名与状态变化**。

---

## 一、单用户输入全链路总览（一图看懂主干）

```mermaid
sequenceDiagram
    participant U as 用户 / CLI (cli.py)
    participant APP as AgentApp (app.py)
    participant SM as SessionManager (session/manager.py)
    participant RT as AgentRuntime (runtime/agent.py)
    participant MM as MemoryManager (memory/manager.py)
    participant CM as ContextManager (context/manager.py)
    participant LLM as LLMClient + OutputParser (llm/)
    participant TR as ToolRegistry + Builtin (tools/)
    participant DB as SQLite WAL (storage.py)

    U->>APP: chat(session_id, user_input, user_id)
    APP->>APP: _get_session_lock(ns, session_id) 同会话加锁
    APP->>SM: get_or_create_session() 校验 user_id 归属
    SM->>DB: SELECT sessions (短事务)
    APP->>RT: runtime.run(user_input, session)

    Note over RT: 守卫层：空输入 / max_turns / 单条输入超预算检查
    RT->>MM: recall() [Turn Start 召回一次]
    RT->>CM: maybe_compact() [超阈值按完整轮次压缩]
    RT->>RT: 追加 user Message, turn_count += 1

    loop step_idx = 1 .. max_steps
        RT->>RT: 快照活跃任务 (step_task_id, step_task_version)
        RT->>CM: build_llm_messages() [组装 L1~L5 + 含工具 Schema 预算兜底]
        RT->>LLM: llm.chat(messages, tools) -> OutputParser
        Note over RT: 完备性三关：length 截断 / 空正文 / 重复 call_id

        alt 无 tool_calls（直接回复）
            RT->>MM: observe_turn() [仅 completed 时过滤并写入记忆]
            RT-->>APP: 返回 AgentRunResult(status="completed")
        else 有 tool_calls（工具执行）
            RT->>RT: A04 写前版本守卫 + Checkpoint 幂等查重
            RT->>TR: tool_registry.execute(tc, ToolContext)
            TR->>DB: 原子事务（todo.add + post_tool checkpoint）
            RT->>RT: 追加 role="tool" 配对结果，进入下一轮 Loop
        end
    end

    APP->>DB: history_archive.append() [无损冷存本轮新消息]
    APP->>SM: save_session(session) [落盘最新活跃窗口与摘要]
    APP-->>U: 返回 AgentRunResult
```

---

## 二、场景 1：单用户输入 + 多步工具调用的逐步状态变化

以**「查一下广州今天天气，下雨就帮我记个带伞待办」**为例，追踪每一步代码调用与状态变化：

| 阶段 | 文件与函数 | 做了什么 | 状态变化（内存 / SQLite） |
|---|---|---|---|
| **1. 入口加锁与加载** | `src/mini_agent/cli.py:run_cli`<br>`src/mini_agent/app.py:AgentApp.chat` | 获取 `(namespace, session_id)` 互斥锁，调用 `session_manager.get_or_create_session()` 加载会话并校验 `user_id` 归属 | 若会话不存在则在 `sessions` 表新建一行；记录 `prev_turn = session.turn_count` |
| **2. 前置三道守卫** | `src/mini_agent/runtime/agent.py:AgentRuntime.run` | 依次校验：非空输入 → `_is_turn_limit_exceeded`（默认 ≤50 轮）→ `context_manager.is_single_input_over_budget` | 未通过直接返回 `error` 或 `max_turns_reached`，不改 `session.messages` |
| **3. Turn Start 召回与压缩** | `memory/manager.py:MemoryManager.recall`<br>`context/manager.py:ContextManager.maybe_compact` | 1）仅在轮次开始召回一次相关记忆（按 `0.50R+0.20T+0.20I+0.10C` 综合排序）；<br>2）若历史超阈值则按完整轮次压缩旧历史，并把摘要消耗记入 `summary_usage` | `recalled_memories` 就绪；若触发压缩则 `session.summary` 更新、`session.compaction_count += 1` |
| **4. 写入本轮 User 快照** | `runtime/agent.py:AgentRuntime.run` | 记录 `prev_msg_count` 与 `prev_turn_count`（供 Step 1 失败回滚），追加 `Message(role="user", turn_id=next_turn_id)` | `session.turn_count += 1`，`session.messages` 末尾增加 `user` 消息 |
| **5. Step 1 组装与决策** | `runtime/agent.py:_build_messages`<br>`context/manager.py:build_llm_messages`<br>`llm/openai_client.py:chat`<br>`llm/parser.py:OutputParser.parse_openai_response` | 1）快照活跃任务 `(step_task_id, step_task_version)`；<br>2）按 **L1(静态 System) → L2(TaskState) → L3(Summary) → L4(近期轮次) → L5(Memory+User)** 组装并执行 `_enforce_request_budget`；<br>3）调 LLM 并解析原生 `tool_calls`（默认关闭文本 `<tool_call>` 扫描防示例代码误执行） | 得到 `LLMResponse(tool_calls=[weather(city="广州")])`；`total_usage` 累加本步 Token |
| **6. 完备性三关校验** | `runtime/agent.py:AgentRuntime.run` | 检查：<br>① `finish_reason == "length"` → 直接返回 `incomplete` 不调工具不写记忆；<br>② 无调用且空正文 → 返回 `error`；<br>③ 批内 `tool_call.id` 重复 → 整批拒绝防重复写 | 全部合法后把 `Message(role="assistant", tool_calls=[...])` 写入 `session.messages` |
| **7. Step 1 工具执行** | `runtime/agent.py` → `tools/base.py:ToolRegistry.execute`<br>`tools/builtin.py:WeatherTool.run` | 生成 `op_key = f"t{turn}:{id}:{name}:{args_sig}"` → 查 `checkpoints` 幂等 → 记 `pre_tool` → 校验 JSON Schema → 执行 `weather` → 记 `post_tool` → 追加 `Message(role="tool", tool_call_id=tc.id)` | `session.messages` 形成合法配对 `[user, assistant(tool_calls), tool(weather)]` |
| **8. Step 2 二次思考与写待办** | `runtime/agent.py` → `tools/builtin.py:TodoTool.run` → `TodoStore.add_item` | 模型看到“广州有阵雨”，发出 `todo(action="add", title="带伞")`；Runtime 先过 **A04 任务版本守卫**，再由 `TodoStore.add_item` 在 **SQLite 同一个原子事务** 中同时写入 `todos` 与 `checkpoints(post_tool, succeeded)` | `todos` 表新增 `#1`，同事务落盘幂等检查点；`session.messages` 追加 `assistant(todo)` + `tool(todo)` |
| **9. Step 3 收口与落盘** | `runtime/agent.py` → `memory/manager.py:observe_turn` → `observability/tracer.py:record_run`<br>`app.py:AgentApp.chat` | 1）模型无新调用，返回最终中文回复；<br>2）`observe_turn()` 过滤疑问句/处理遗忘/按细粒度 `fact_key` 更新记忆；<br>3）`ExecutionTracer.record_run()` 旁路写入脱敏 JSONL（IO 失败降级仅内存保存）；<br>4）`app.py` 将本轮新消息无损写入 `messages_archive`，最后 `save_session()` 并释放会话锁 | `sessions` 表、`messages_archive` 表、`todos` 表与 `traces.jsonl` 全部落盘一致 |

---

## 三、场景 2：多轮对话、200 轮压缩与冷存回查流转

当一个会话持续聊天超过 `max_messages_before_compact` 或 `max_context_tokens` 时：

1. **触发点**：`AgentRuntime.run()` Step 1 调用 `ContextManager.maybe_compact(active_session, self.llm)`（`src/mini_agent/context/manager.py`）。
2. **原子分组（绝不拆散工具对）**：`group_messages_by_turn(session.messages)` 按 `role == "user"` 切分成完整轮次组，保留最后 `keep_recent_turns` 个完整组在活跃窗口，仅折叠更早的完整组进 `session.summary`。
3. **旧工具微压缩 + 发送前硬预算**：
   - `build_llm_messages()` 对早于最近 2 轮的超长 `tool` 结果执行头 65% + 尾 35% 精简；
   - `_enforce_request_budget(result, tools=tools)` 统一估算 **正文 + `tool_calls` 参数 + `tools` Schema**；若仍超预算，先按完整用户轮次淘汰最早历史轮，再按比例头尾裁剪超长消息。
4. **无损冷存回查**：
   - 压缩只缩小发给模型的 `session.messages`，原始全量对话早已由 `AgentApp.chat()` 逐轮写入 SQLite `messages_archive`（`src/mini_agent/context/history.py`）；
   - 开启 `enable_extended_tools=True` 后，模型在第 200 轮可主动调用 `search_history(query, start_turn, end_turn)` 与 `get_message(message_id)`（`src/mini_agent/tools/extended.py`）精准捞回第 5 / 20 轮原文。

---

## 四、场景 3：多用户、多窗口与同会话并发流转

| 并发/隔离场景 | 涉及文件与函数 | 运行时如何保证不串台、不覆盖 |
|---|---|---|
| **同一用户开双窗口**（`window_1` 查天气、`window_2` 写周报） | `app.py:_get_session_lock`<br>`storage.py:_init_database_once` | 两个窗口拿的是不同的锁，完全并发执行；SQLite WAL 经 `_INIT_LOCK` 一次性冷启动初始化后按行短事务提交，零覆盖、零串台 |
| **同一会话并发两次 `chat()`** | `app.py:AgentApp.chat` | 命中同一 `(namespace, session_id)` 互斥锁，线程 2 等线程 1 完成 `save_session()` 后再加载最新 `turn_count=1` 执行，严格产出 `turn 1`、`turn 2`，活跃历史与归档条数完全一致 |
| **用户 B 尝试访问用户 A 的 `window_1`** | `session/manager.py:SessionManager.get_or_create_session` | 读取 `sessions` 表发现 `existing.user_id != user_id`，直接抛出 `PermissionError` 拒绝访问 |
| **用户 A 删除 `window_1` 后用户 B 同名新建** | `session/manager.py:SessionStore.delete`<br>`app.py:_on_session_deleted` | 删除会话时在 SQLite 同事务级联清空 `todos / memories(session) / messages_archive / tasks / checkpoints / tool_jobs`，用户 B 拿到的是彻底干净的新窗口 |

---

## 五、场景 4：长程任务 + 异步工具 + Busy 改目标 + 崩溃恢复流转

以**「异步生成报告 + 运行中把目标从广州 v1 改成厦门 v2 + 崩溃恢复」**为例：

### 4.1 四层正交状态机流转（`src/mini_agent/runtime/state_machine.py:reduce_state`）

| 触发事件 (`RuntimeEvent`) | `Session` | `Run` | `Task` | `ToolJob(j1)` | 产生的 `Effect` |
|---|---|---|---|---|---|
| 初始状态 | `IDLE` | `IDLE` | `CREATED` | — | — |
| `USER_MESSAGE("生成报告")` | **`BUSY`** | **`RUNNING`** | **`RUNNING`** | — | `start_run` |
| `ASYNC_TOOL_ACCEPTED(j1)` | `BUSY` | `RUNNING` | **`WAITING_EXTERNAL`** | **`RUNNING`** | `[]` |
| `RUN_COMPLETED`（前台已回复“已受理”） | **`IDLE`** | **`COMPLETED`** | **`WAITING_EXTERNAL`** | **`RUNNING`** | `[]`（此时前台可自由续聊！） |
| `TOOL_COMPLETED(j1, success=True)` | `IDLE` | `COMPLETED` | **`COMPLETED`** | **`SUCCEEDED`** | `deliver_async_result` |
| *若 `TOOL_COMPLETED(j1, success=False)`* | `IDLE` | `COMPLETED` | **`FAILED`** | **`FAILED`** | `deliver_async_result`（不会误判为 COMPLETED） |
| *若 `CANCEL_REQUESTED` 后收到迟到 `RUN_COMPLETED`* | `IDLE` | **`CANCELLED`** | **`CANCELLED`** | — | `[]`（拒绝把 CANCELLED 改回 COMPLETED） |

### 4.2 Busy 改目标与旧版本拦截（两道防线）
1. **事件路由层（`src/mini_agent/runtime/event_router.py:SessionActor`）**：
   - `STEER_UPDATE("改成厦门")` 旁路排队立即将 `task_version` 从 `1` 升至 `2`；
   - 迟到的广州结果 `TOOL_COMPLETED(task_version=1)` 到达时，`reduce_state()` 判定 `1 < 2`，返回 `Effect("archive_stale_result")`，Actor 仅将其记入 `stale_evidence`，绝不触发业务写回调。
2. **主循环写工具层（`src/mini_agent/runtime/agent.py:AgentRuntime.run`）**：
   - 每次调用 LLM 前快照 `(step_task_id, step_task_version)`；
   - 若模型思考期间 `TaskManager.update_task()` 把任务升至 `v2` 或置为 `cancelled`，随后模型吐出的 `todo.add("广州带伞")` 在执行前会被版本守卫拦截，返回 `[任务版本已变更]` 观测引导模型按 `v2` 重规划。

### 4.3 异步工具执行与通知重试隔离（`src/mini_agent/tools/async_runner.py`）
- `AsyncReportTool.run()` 透传 `ToolContext` 中的 `origin_run_id / origin_tool_call_id / task_id / task_version` 给 `AsyncToolExecutor.submit()`，**立刻**返回 `{"status": "accepted", "job_id": ...}` 与原 `tool_call_id` 配对；
- 后台线程 `_run_worker()` 先跑业务并落库 `SUCCEEDED`，再在**独立 `try/except`** 中调用 `on_complete(job)`（即 `AgentApp._on_async_job_completed` 按 `job_id` 去重写入通知）；通知抛异常仅重试通知，**绝不重跑业务或改写 `SUCCEEDED`**。

### 4.4 崩溃恢复幂等（`src/mini_agent/tools/builtin.py:TodoStore.add_item` & `runtime/agent.py`）
- `todo.add` 在 SQLite **同一原子事务**中写入 `todos` 行与 `checkpoints(phase='post_tool', operation_key=op_key, status='succeeded')`；
- 若进程在 `save_session()` 前崩溃，重启重放同一轮次相同调用时，`AgentRuntime` 在 Step 3 先查 `checkpoint_store.find_succeeded_operation(session_id, op_key)` 命中历史成功记录，直接复用输出，**零重复创建待办**。

---

## 六、异常与安全拦截分支速查表

| 异常 / 边界场景 | 拦截位置（文件:函数） | 最终状态与对 Session 的影响 |
|---|---|---|
| **HTTP 429 / 503 / 超时** | `llm/openai_client.py:OpenAICompatibleClient.chat` | 指数退避重试 `max_retries` 次；400/401/403 快速失败不重试 |
| **Step 1 LLM 失败** | `runtime/agent.py:AgentRuntime.run` | 回滚本轮 `user` 消息与 `turn_count`，返回 `status="error"`，会话干净可重试 |
| **Step 2+ LLM 失败（工具已跑）** | `runtime/agent.py:AgentRuntime.run` | 保留工具记录，补齐 `assistant` 说明“已完成工具操作(xxx)，总结失败”，防止重复写 |
| **`finish_reason == "length"`** | `runtime/agent.py:AgentRuntime.run` | 返回 `status="incomplete"`，**禁止执行截断工具、禁止写入记忆** |
| **SSE 流提前 EOF** | `llm/openai_client.py:chat_stream` | 无 `finish_reason` 且无 `[DONE]` 时强制标 `incomplete` 并清空残缺 `tool_calls` |
| **空正文且无调用** | `runtime/agent.py:AgentRuntime.run` | 返回 `status="error"`（`empty_llm_response`），不写入记忆 |
| **代码块中 `<tool_call>` 示例** | `llm/parser.py:OutputParser.parse_openai_response` | 默认 `allow_text_tool_calls=False` 不扫描正文，示例纯文本原样返回 |
| **批内重复 `tool_call_id`** | `runtime/agent.py:AgentRuntime.run` | 整批拒绝执行写操作，回传协议错误要求模型用唯一 ID 重试 |
| **工具瞬态异常（只读/幂等）** | `tools/base.py:ToolRegistry.execute` | 仅对 `ToolSpec(retryable=True, side_effect=False)` 遇 `TimeoutError/ConnectionError/URLError/TransientToolError` 指数退避重试（默认最多 2 次），并在 `ToolResult.attempts` 记录次数；写工具（`side_effect=True`）严禁盲目原地重试 |
| **工具参数缺字段/错类型/确定性报错** | `tools/base.py:ToolRegistry.execute` | 不原地重试、不崩溃，直接封装为 `role="tool"` 错误观测回传模型触发自修复 |
| **超 `max_steps` 死循环** | `runtime/agent.py:AgentRuntime.run` | 跳出循环补齐 `assistant` 降级回复，返回 `status="max_steps_reached"` |
| **Trace 日志目录不可写** | `observability/tracer.py:ExecutionTracer.record_run` | 捕获 `OSError` 记录告警并降级为内存保存，绝不中断 `chat()` 与业务落盘 |
