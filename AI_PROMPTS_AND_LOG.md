# AI Prompt 与问题解决记录

本文档记录在从零开发 `Mini-Agent` 过程中，如何分阶段借助 AI 拆解设计、编写核心代码，以及在离线审查与 18 项高风险边界回归中定位并修复关键工程问题的完整过程。

---

## 1. 开发推进策略（分阶段增量实现）

1. **Phase 1（最小闭环）**：数据协议 (`types.py`) -> LLM 抽象与输出解析 (`OutputParser`, `OpenAICompatibleClient`, `ScriptedMockLLM`) -> 工具注册与安全校验 (`ToolRegistry`, `todo/calculator/weather/search`) -> 核心 `AgentRuntime` 四步循环 -> 14 个核心单元测试全通过。
2. **Phase 2（生产化 Harness 能力）**：多窗口 `SessionManager` 持久化 -> `ContextManager`（轮次对齐压缩 + 旧工具 Micro-compaction + 最大轮次守卫）-> `MemoryManager` -> `ExecutionTracer` -> 10 个集成与边界测试全通过。
3. **Phase 3（健壮性加固 + 交互交付）**：中途 LLM 故障回滚 -> 多窗口交互式 CLI（支持 `--demo`）-> 3 个容错与端到端测试。
4. **Phase 4（离线对照审查与 18 项高风险边界回归）**：针对双进程并发持久化、正文示例误执行、截断/空回复误判、重复 `tool_call_id`、请求 Token 预算、长待办 JSON 完整性、Memory 写入过滤、Trace IO 隔离等问题逐一修复并通过 18/18 回归验证。

---

## 2. 关键 Prompt 记录（精选）

### Prompt 1：需求拆解与架构约束对齐
> “阅读 `2026年Agent harness技术笔试题.md`，拆解 Vibe Coding 部分的所有显性与隐性工程要求。注意：严禁依赖 LangGraph/OpenHands 等框架、严禁硬编码 API Key、实现细节要求高，覆盖多窗口 Session 隔离、Context 压缩、Memory 召回放置与完整测试。”

### Prompt 2：核心数据结构与输出解析器设计
> “先实现基础功能然后一步步测试扩充，核心代码必须写清楚注释方便后续理解。重点设计 `Message`、`LLMResponse` 与 `OutputParser`，分离 `thought` 与 `content`，支持原生 Function Calling 与畸形参数容错。”

### Prompt 3：离线审查清单逐项攻坚
> “对照 `MiniAgent_笔试对照审查.md` 和 18 项高风险边界回归脚本，逐项修复双进程持久化覆盖、中文 session_id 碰撞、用户归属校验、Markdown 代码块示例误执行、截断/空回复错误标记完成、重复 call_id 副作用、请求预算兜底、todo 分页 JSON 完整性、Memory 疑问句过滤与偏好覆盖、以及 Trace IO 异常隔离。”

---

## 3. 初期开发中的关键问题与解决

1. **Windows `python` 指向 Microsoft Store 别名**：切换至本机 Anaconda Python 3.12.7 解释器，并在 `main.py` 自动注入 `src/` 路径，保证未 `pip install` 也能运行。
2. **Context 压缩可能拆散 `assistant(tool_calls)` 与 `tool(result)`**：引入 `group_messages_by_turn()` 按完整轮次原子切分，并编写状态机配对断言。
3. **中途 LLM 报错后的消息序列污染**：Step 1 失败直接回滚未完成 `user` 消息与轮次计数；Step 2+（已有工具执行）失败时补齐 `assistant` 降级消息并列出已完成工具操作，防止用户重复提交。
4. **计算器代码注入与 DoS 风险**：使用 Python `ast.parse` 白名单求值替代 `eval()`，并对 `**`、`pow()` 指数与结果位宽统一设上限。

---

## 4. 离线审查暴露的 15 项高风险边界问题与回归修复记录

在完成初版（27/27 pytest 通过）后，运行专门针对高风险边界的 18 项离线回归脚本，初版暴露出 15 项隐患；逐一复现、定位根因并修复后，全部 18/18 与 29/29 pytest 均通过：

| 问题类别 | 复现输入 / 场景 | 根因定位 | 修复方案 | 复测结果 |
|---|---|---|---|---|
| **双进程待办/记忆覆盖写** | 同目录启动两个 `AgentApp`，窗口 1 写天气待办、窗口 2 写周报待办，重启恢复 | 原 JSON Store 启动时读一次全表，保存时整表覆写，后写进程覆盖先写进程 | 新增标准库 `storage.py`（SQLite WAL 模式按行短事务），每次读写显式 `close()` 释放 Windows 文件句柄 | `test_02`、`test_18` 通过 |
| **中文 session_id 碰撞 & 跨用户访问** | 创建 `天气`、`周报` 会话；用户 B 用用户 A 的 `window_1` 查待办 | 原正则把中文全替换成 `_` 导致同名文件；`get_or_create_session` 未校验 `user_id` | SQLite 原生 UTF-8 主键（JSON 模式附加 SHA-256 哈希）；`SessionManager` 强制校验归属，冲突抛 `PermissionError` | `test_03`、`test_04` 通过 |
| **Markdown 示例误触发工具** | 用户要求“只展示调用格式，不要执行”，模型在代码块中输出 `<tool_call>` | `OutputParser` 无原生调用时无条件扫描正文 `<tool_call>` | 默认关闭文本标签解析（`allow_text_tool_calls=False`）；显式开启时亦跳过 Markdown 代码块 | `test_07` 通过 |
| **重复 `tool_call_id` 重复写入** | 同一次响应携带两个相同 `id="c1"` 的 `todo.add` | Runtime 直接遍历执行，未先校验批内 ID 唯一性 | 执行前先校验整批 ID，发现重复整批拒绝执行并回传协议错误提示修正 | `test_08` 通过 |
| **截断与空回复被标为完成** | `finish_reason="length"` 半句回复，或 `stop` 空正文 | Runtime 未检查 `finish_reason` 与空正文即标 `completed` 并触发记忆写入 | `length` 返回 `status="incomplete"` 且禁止执行工具/写记忆；空正文返回 `status="error"` | `test_05`、`test_06` 通过 |
| **请求 Token 预算与摘要用量** | 首轮 5000 汉字、工具回填超大待办、开启 LLM 摘要 | 压缩只在追加前检查一次且受保留轮数跳过；摘要 `usage` 未传回 Runtime | 增加单条输入超预算守卫 + 发送前 `_enforce_request_budget` 动态裁剪；累计 `summary_usage` 至 `total_usage` | `test_09`、`test_10`、`test_16` 通过 |
| **长待办列表 JSON 被截断损坏** | 会话中 30 条待办调用 `todo.list` | 外层按字符硬截断破坏了 JSON 语法 | `todo.list` 按完整条目分页返回 `total/items/next_cursor/truncated`，保证输出始终为合法 JSON | `test_17` 通过 |
| **Memory 误存疑问句 & 矛盾偏好** | 输入“我叫什么名字？”；依次输入“我喜欢简洁”“我喜欢详细”“不要记住…” | 原触发词未过滤疑问句/否定句，也无同键覆盖 | 增加疑问句过滤、遗忘指令删除及 `fact_key` 同键覆盖旧值 | `test_11` 及新增单测通过 |
| **Demo 折扣追问 & Trace IO 隔离** | 先算 `35*4` 再问“那打八折呢？”；日志路径为目录不可写 | Demo 未读取历史 `calculator` 结果；Trace 写文件异常直接上抛打断 `chat` | Demo 读取最近计算结果构造折扣表达式；Tracer 捕获 `OSError` 降级为内存保存并告警 | `test_12`、`test_13` 通过 |
| **Windows SQLite 句柄清理** | `unittest` `TemporaryDirectory.cleanup()` 报 `WinError 32` | Python `sqlite3` 的 `with conn:` 仅提交事务，不关闭连接 | `open_sqlite` 改为 `@contextmanager` 并在 `finally` 中显式 `conn.close()` | 全部 18/18 通过 |

---

## 5. 第二轮深度模块验收报告（P0/P1 审计）专项修复记录

在完成十题架构扩展与初版基准后，对照《Mini-Agent 模块验收与回归测试报告》暴露的全部 P0 与 P1 边界问题逐一修复并补齐 `tests/test_phase5_audit_hardening.py`（全量 pytest 增至 50 项）：

| 审计编号 | 复现问题 | 根因定位 | 修复方案 | 复测结论 |
|---|---|---|---|---|
| **Exp 02 冷启动** | 全新空库 10 线程并发偶发 `database is locked` | `open_sqlite()` 每次建连都执行 `PRAGMA journal_mode=WAL` 与 DDL 建表 | 引入进程内 `_INIT_LOCK + _INITIALIZED_PATHS` 一次性初始化 + 跨进程有界退避重试；普通读写仅设 `busy_timeout` | 连续 5 轮全新库 10 线程并发 5/5 全通过（0 报错） |
| **A02** | 同会话并发两次 `chat()` 均返回 `turn_id=1`，活跃历史覆盖 | `AgentApp.chat()` 缺少同会话串行锁 | 引入按 `(namespace, session_id)` 细粒度会话锁，同会话串行产出 turn 1/2、不同会话完全并行 | `test_a02` 通过 |
| **A03** | 用户 A 删除会话后用户 B 用同名 ID 新建可看到 A 的残留待办 | `SessionStore.delete()` 仅删 `sessions` 表，未级联清理附属表 | SQLite 同事务级联删除 `todos/memories/messages_archive/tasks/checkpoints/tool_jobs`（内存模式同步 `on_delete` 清理） | `test_a03` 通过 |
| **A04** | LLM 思考期间任务从 v1（广州）改为 v2（厦门），旧决策仍写入广州待办 | `AgentRuntime` 执行写工具前未校验活跃任务版本与取消态 | 决策前快照 `(task_id, version)`，执行副作用写工具前重读校验，版本不符/已取消则拦截并回传重规划观测 | `test_a04` 通过 |
| **A05** | `todo.add` 落盘后、`post_tool` 检查点写入前中断导致重放双写 | 业务写入与检查点写入分属两个独立事务 | SQLite `TodoStore.add_item` 在**同一原子事务**中查重并同时写入 `todos` 与 `post_tool` 检查点 | `test_a05` 通过 |
| **A12** | 异步通知回调抛异常导致已成功的业务 Worker 重跑且被改写为 FAILED | `on_complete(job)` 位于业务重试 `try/except` 块内 | 严格分离业务执行循环与通知投递重试；业务 `SUCCEEDED` 落库后永不因通知失败重跑或改写终态 | `test_a12` 通过 |
| **A06 / A07** | “我喜欢咖啡”覆盖“我喜欢简洁”；遗忘“我喜欢小林的画”误删“我叫小林” | `pref:like` 粒度过粗；遗忘仅按单个词重叠匹配 | 回复风格细分 `pref:response_style`、其他喜好按主题哈希分键；遗忘要求同维度或高覆盖度并新增 `delete_memory(id)` | `test_a06_a07` 通过 |
| **A08 / A09** | 请求预算未计入 9 个工具 Schema；预算 600 时多条短消息超限 | `_enforce_request_budget` 仅统计 `content` 且不淘汰旧轮 | 统一计入 `tools` Schema 与 `tool_calls` 参数；超限时先按完整用户轮淘汰旧轮，再按比例裁剪长消息 | `test_a08_a09` 通过 |
| **A11** | 异步作业缺失 `origin_run_id / tool_call_id / task_id / version` 且无通知回调 | `ToolContext` 未透传来源字段、`AgentApp` 未绑定 `on_complete` | 扩展 `ToolContext` 全量透传来源标识，`AgentApp` 绑定按 `job_id` 去重的通知接收器 | `test_a11` 通过 |
| **A13 / A14** | 调度器未持久化逐任务 `notify_on_empty`；通知缺失后补跑无法补发 | 缺表字段且执行记录与通知分事务写入 | 持久化 `notify_on_empty`；采用事务出站模式同事务写入执行记录与通知，并在重试路径自动补发缺失通知 | `test_a13_a14` 通过 |
| **A15** | SSE 流提前 EOF（无 `finish_reason` 与 `[DONE]`）仍返回 `stop` | 默认初值设为 `stop` | 仅在显式 `finish_reason` 或 `[DONE]` 时视为正常结束，提前 EOF 标为 `incomplete` 并丢弃残缺 `tool_calls` | `test_a15` 通过 |
| **S02 / S03** | 唯一必要 Job 失败后 Task 仍为 `COMPLETED`；取消后迟到 `RUN_COMPLETED` 覆写 `CANCELLED` | 终态未聚合失败 Job；`RUN_COMPLETED` 未校验当前 `RUNNING` 与 `active_run_id` | 存在失败/超时 Job 时 Task 终态置 `FAILED`；`RUN_COMPLETED / RUN_FAILED` 严格校验 `BUSY + RUNNING + active_run_id` | `test_s02_s03` 通过 |
| **基准报告与文档** | 报告生成器硬编码“全部通过/0 丢失”；异步绝对毫秒阈值受 CPU 抖动影响 | 模板写死文案与脆性时间断言 | 改为基于实际 JSON 动态生成标题、失败明细与实测摘要；异步测试改用事件屏障确定性验证非阻塞 | 基准 10/10 PASS，pytest 50/50，回归 18/18 |
