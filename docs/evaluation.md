# Mini-Agent 离线验收实验报告

> **实测环境**：`Windows 11` · `Python 3.12.7`  
> **运行命令**：`python benchmarks/run_benchmarks.py`  
> **边界声明**：以下全部指标均由本地离线脚本真实跑出（使用 `ScriptedMockLLM` / `RuleBasedDemoLLM`、本地 SQLite WAL 与模拟 HTTP 响应，无真实公网推理服务调用，因此延迟仅反映本地 Harness 开销而非远端 LLM TTFT；Exp 01 4/4 为预设定向检索条件下的冷存回查命中率）。

## 总览：10/10 项实验全部通过

| 编号 | 实验名称 | 状态 | 实测核心指标 |
|---|---|---|---|
| Exp 01 | 200 轮连续对话与压缩回查 | **PASS** | `turns=200`; `compaction_count=43`; `archived_messages=433`; `active_window_messages=23`; `compression_ratio=87.1%`; `fact_recall_rate=100.0% (4/4)`; `preference_update_accurate=True`; `tool_pair_integrity=215/215 (100%)`; `elapsed_ms=9268.2` |
| Exp 02 | 10 窗口多线程并发持久化 | **PASS** | `concurrent_sessions=10`; `errors=0`; `lost_writes=0`; `crosstalk_count=0`; `elapsed_ms=931.6` |
| Exp 03 | Memory 冲突更新与显式遗忘 | **PASS** | `entries_after_update_and_question=1`; `old_preference_invalidated=True`; `entries_after_forget=0` |
| Exp 04 | 写工具幂等与崩溃恢复 | **PASS** | `recovery_status=completed`; `side_effect_count=1`; `duplicate_writes=0` |
| Exp 05 | 异步工具非阻塞前台交互 | **PASS** | `foreground_ack_ms=104.7`; `job_running_during_fg_chat=True`; `foreground_chats_completed=2`; `final_job_status=SUCCEEDED` |
| Exp 06 | Busy 改目标与旧版本写操作拦截 | **PASS** | `bumped_version=2`; `stale_v1_disposition=stale_archived`; `fresh_v2_disposition=delivered`; `stale_writes_executed=0` |
| Exp 07 | 定时复盘时区窗口与宕机补跑幂等 | **PASS** | `catchup_0920_status=succeeded`; `retry_0925_status=already_executed`; `notifications_sent=1` |
| Exp 08 | 不同会话规模 Context 组装 P95 耗时与预算 | **PASS** | `short_10t_p95_ms=0.39`; `medium_50t_p95_ms=0.49`; `long_150t_p95_ms=0.49`; `budget_4000_respected=True` |
| Exp 09 | 模型异常容错（429/503/401/截断/空正文） | **PASS** | `http_retry_policy_ok=True`; `length_status=incomplete`; `empty_status=error`; `memory_polluted_on_error=False` |
| Exp 10 | 双协议解析契约一致性（Anthropic vs OpenAI） | **PASS** | `semantic_parity=100%` |

## 实测结果摘要（基于当次 JSON 指标自动生成）

1. **200 轮长对话压缩与预设条件回查（Exp 01 · PASS）**：累计压缩 `43` 次，原始冷存 `433` 条、活跃窗口 `23` 条（同口径估算压缩率 `87.1%`），预设条件事实命中 `100.0% (4/4)`，工具配对完整率 `215/215 (100%)`。
2. **10 窗口冷启动并发持久化（Exp 02 · PASS）**：并发 `10` 会话，`errors=0`、`lost_writes=0`、`crosstalk_count=0`。
3. **崩溃恢复幂等与异步非阻塞（Exp 04 & Exp 05）**：崩溃恢复副作用计数 `1`（重复写入 `0`）；异步工具后台保持 `RUNNING` 期间前台完成 `2` 轮对话，受理耗时 `104.7ms`，最终作业状态 `SUCCEEDED`。
4. **Busy 版本拦截、定时复盘与双协议契约（Exp 06 / 07 / 10）**：旧版本结果处置 `stale_archived`（脏写 `0`）；定时复盘 09:20 补跑 `succeeded`、09:25 幂等 `already_executed`、通知 `1` 条；离线双协议契约一致率 `100%`。
