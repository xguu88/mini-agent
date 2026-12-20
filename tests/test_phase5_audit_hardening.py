"""
Phase 5 专项审计回归测试（逐一覆盖验收报告中的全部 P0 与 P1 问题）：
- Exp 02 冷启动：全新空库 10 线程并发启动，连续 5 轮 0 锁冲突
- A02：同一会话并发两次 chat，串行产出 turn 1 与 turn 2，活跃窗口与归档完全一致
- A03：用户 A 删除会话后用户 B 用同名 ID 新建，看不到 A 的任何待办/归档/记忆/任务/检查点
- A04：模型决策期间任务由 v1（广州）改为 v2（厦门），旧版本 todo.add 被拦截不得写入
- A05：SQLite todo.add 与 post_tool 检查点同事务原子提交，重放同一操作不产生重复待办
- A06 & A07：细粒度偏好键不互覆（“我喜欢咖啡”不覆“我喜欢简洁”），遗忘不误删姓名
- A08 & A09：请求预算计入全部工具 Schema，多条短消息超 600 预算时按完整轮淘汰
- A11 & A12：异步作业完整透传 origin_run_id/tool_call_id/task_id/version 且回调异常不重跑业务
- A13 & A14：调度器持久化逐任务 notify_on_empty，通知缺失/失败后重试自动补发且不重跑复盘
- A15：SSE 流提前 EOF（无 finish_reason 且无 [DONE]）返回 incomplete 且禁止执行残缺工具
- S02 & S03：状态机中唯一必要 Job 失败导致 Task=FAILED；取消后迟到 RUN_COMPLETED 不覆写 CANCELLED
"""

from __future__ import annotations

import io
import json
import threading
import time
from datetime import datetime, timezone
from unittest.mock import patch

from mini_agent.app import AgentApp
from mini_agent.context.history import HistoryArchiveStore
from mini_agent.context.manager import ContextManager, estimate_tokens
from mini_agent.llm.mock_client import ScriptedMockLLM
from mini_agent.llm.openai_client import OpenAICompatibleClient
from mini_agent.runtime.state_machine import HarnessState, RuntimeEvent, reduce_state
from mini_agent.storage import open_sqlite
from mini_agent.task.scheduler import DailyReviewScheduler, ScheduledTaskConfig
from mini_agent.tools.async_runner import AsyncToolExecutor, ToolJobStore
from mini_agent.types import LLMResponse, Message, ToolCall


class TestP0ConcurrencyOwnershipAndIdempotency:
    def test_cold_start_10_threads_fresh_db_5_rounds(self, tmp_path):
        """Exp 02 冷启动回归：每次使用全新空数据库直接并发起 10 线程，连续 5 轮均 0 报错。"""
        for round_idx in range(5):
            data_dir = tmp_path / f"cold_{round_idx}"
            errors: list[str] = []

            def _worker(i: int) -> None:
                try:
                    llm = ScriptedMockLLM(
                        [
                            LLMResponse(
                                tool_calls=[
                                    ToolCall(
                                        id=f"c_{i}",
                                        name="todo",
                                        arguments={"action": "add", "title": f"任务{i}"},
                                    )
                                ],
                                finish_reason="tool_calls",
                            ),
                            LLMResponse(content=f"完成{i}"),
                        ]
                    )
                    app = AgentApp(llm=llm, data_dir=data_dir)
                    res = app.chat(f"w_{i}", f"记任务{i}", user_id=f"u_{i}")
                    if res.status != "completed":
                        errors.append(f"w_{i}:{res.status}")
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"w_{i}:{type(exc).__name__}:{exc}")

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(10)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()

            assert errors == [], f"Round {round_idx} 出现并发错误: {errors}"
            verifier = AgentApp(llm=ScriptedMockLLM([]), data_dir=data_dir)
            for i in range(10):
                assert len(verifier.get_todos(f"w_{i}")) == 1

    def test_a02_same_session_concurrent_chat_serializes_turns(self, tmp_path):
        """A02：同一会话并发发起两次 chat，应串行提交 turn 1 和 turn 2 且活跃历史与归档一致。"""
        def _slow_reply(msgs, tools):
            time.sleep(0.05)
            return LLMResponse(content=f"已回复:{msgs[-1]['content']}")

        app = AgentApp(llm=ScriptedMockLLM([_slow_reply, _slow_reply]), data_dir=tmp_path)
        app.create_session(session_id="shared", user_id="u1")

        results: list = []

        def _call(text: str) -> None:
            results.append(app.chat("shared", text, user_id="u1"))

        t1 = threading.Thread(target=_call, args=("消息一",))
        t2 = threading.Thread(target=_call, args=("消息二",))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert sorted(r.turn_id for r in results) == [1, 2]
        sess = app.session_manager.get_session("shared")
        assert sess is not None and sess.turn_count == 2
        assert len(sess.messages) == 4
        assert app.history_archive.count("shared") == 4

    def test_a03_delete_session_and_reuse_by_another_user_leaks_nothing(self, tmp_path):
        """A03：A 创建待办并删除会话后，B 用同名 ID 新建并列出待办，绝不能看到 A 的任何数据。"""
        llm = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[ToolCall(id="a1", name="todo", arguments={"action": "add", "title": "A的机密周报"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="已记录 A 的待办"),
                LLMResponse(
                    tool_calls=[ToolCall(id="b1", name="todo", arguments={"action": "list"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="当前待办为空"),
            ]
        )
        app = AgentApp(llm=llm, data_dir=tmp_path)
        app.task_manager.create_task(session_id="window_1", user_id="A", goal="A 的任务")
        app.chat("window_1", "记住我叫老A并记周报待办", user_id="A")
        assert len(app.get_todos("window_1")) == 1
        assert app.history_archive.count("window_1") > 0

        # A 删除会话
        assert app.session_manager.delete_session("window_1") is True

        # B 用同名 window_1 新建并查询
        r_b = app.chat("window_1", "列出待办", user_id="B")
        assert r_b.status == "completed"
        tool_out = r_b.steps[0].tool_results[0]["output"]
        assert "A的机密周报" not in tool_out
        assert len(app.get_todos("window_1")) == 0
        assert app.task_manager.get_active_task("window_1") is None
        assert app.memory_manager.list_memories(session_id="window_1", user_id="A") == []

    def test_a04_mid_flight_task_version_change_blocks_stale_write(self, tmp_path):
        """A04：LLM 思考期间任务由 v1（广州）改为 v2（厦门），旧决策的 todo.add 必须被拦截。"""
        app_holder: list[AgentApp] = []
        task_holder: list[str] = []

        def _step1_llm(msgs, tools):
            # 模拟在模型推理期间，外部将任务从 v1 改为 v2（改成厦门）
            app_holder[0].task_manager.update_task(
                task_holder[0],
                expected_version=1,
                goal="查厦门天气并记待办",
            )
            return LLMResponse(
                tool_calls=[
                    ToolCall(id="gz_1", name="todo", arguments={"action": "add", "title": "广州带伞"})
                ],
                finish_reason="tool_calls",
            )

        llm = ScriptedMockLLM(
            [
                _step1_llm,
                # Step 2：收到版本冲突拦截后，改按最新目标 v2 写入厦门待办
                LLMResponse(
                    tool_calls=[
                        ToolCall(id="xm_1", name="todo", arguments={"action": "add", "title": "厦门防晒"})
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="已按最新目标记录厦门防晒待办。"),
            ]
        )
        app = AgentApp(llm=llm, data_dir=tmp_path)
        app_holder.append(app)
        t = app.task_manager.create_task(session_id="s_ver", goal="查广州天气并记待办")
        task_holder.append(t.task_id)

        res = app.chat("s_ver", "帮我记待办")
        assert res.status == "completed"
        # Step 1 的广州待办被拦截，最终只有厦门待办
        assert res.steps[0].tool_results[0]["success"] is False
        assert "版本已变更" in res.steps[0].tool_results[0]["output"]
        todos = app.get_todos("s_ver")
        assert len(todos) == 1 and todos[0].title == "厦门防晒"

    def test_a05_atomic_todo_and_checkpoint_prevents_duplicate_on_mid_crash(self, tmp_path):
        """A05：todo.add 与 post_tool 检查点在 SQLite 同事务原子落盘，即使外部补记抛异常重放也不双写。"""
        llm1 = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[ToolCall(id="op_1", name="todo", arguments={"action": "add", "title": "提交代码"})],
                    finish_reason="tool_calls",
                ),
                RuntimeError("模拟工具刚落盘后进程崩溃"),
            ]
        )
        app1 = AgentApp(llm=llm1, data_dir=tmp_path)
        sess = app1.session_manager.get_or_create_session("s_atomic")
        app1.runtime.run("记提交代码", session=sess)
        assert len(app1.get_todos("s_atomic")) == 1
        # 检查点与 todo 已在同一事务原子落盘
        ckpts = app1.checkpoint_store.list_for_session("s_atomic")
        assert any(c.phase == "post_tool" and c.status == "succeeded" for c in ckpts)

        # 重启重放相同调用 -> 命中原子检查点，待办数量仍为 1
        llm2 = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[ToolCall(id="op_1", name="todo", arguments={"action": "add", "title": "提交代码"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="恢复完成"),
            ]
        )
        app2 = AgentApp(llm=llm2, data_dir=tmp_path)
        res = app2.chat("s_atomic", "记提交代码")
        assert res.status == "completed"
        assert len(app2.get_todos("s_atomic")) == 1

    def test_a12_async_notification_failure_does_not_rerun_business_worker(self, tmp_path):
        """A12：通知回调抛异常时，仅重试通知，绝不重跑已成功的业务 Worker，也不把 SUCCEEDED 改回 FAILED。"""
        business_runs = 0
        notify_attempts = 0

        def _business(args):
            nonlocal business_runs
            business_runs += 1
            return "报告生成成功"

        def _flaky_notify(job):
            nonlocal notify_attempts
            notify_attempts += 1
            raise RuntimeError("模拟通知通道异常")

        store = ToolJobStore(db_path=tmp_path / "jobs.db")
        executor = AsyncToolExecutor(job_store=store, on_complete=_flaky_notify)
        try:
            job = executor.submit(
                tool_name="generate_report",
                arguments={"topic": "T"},
                worker_fn=_business,
                session_id="s1",
                max_retries=1,
            )
            done = executor.wait_for(job.job_id, timeout=3.0)
            time.sleep(0.08)
            assert done is not None and done.status == "SUCCEEDED"
            assert business_runs == 1  # 业务严格只执行 1 次！
            assert notify_attempts == 2  # 仅重试了通知
        finally:
            executor.shutdown(wait=True)


class TestP1MemoryBudgetSchedulerSSEAndStateMachine:
    def test_a06_a07_memory_fine_keys_and_safe_forget(self, tmp_path):
        """A06 & A07：“我喜欢咖啡”不覆盖“我喜欢简洁”；遗忘“我喜欢小林的画”绝不误删“我叫小林”。"""
        app = AgentApp(llm=ScriptedMockLLM([LLMResponse(content="ok")] * 6), data_dir=tmp_path)
        app.chat("w", "我叫小林")
        app.chat("w", "我喜欢简洁")
        app.chat("w", "我喜欢咖啡")
        app.chat("w", "我喜欢小林的画")

        mems = [m.content for m in app.memory_manager.list_memories(session_id="w")]
        assert "我叫小林" in mems
        assert "我喜欢简洁" in mems
        assert "我喜欢咖啡" in mems

        # 遗忘“我喜欢小林的画” -> 姓名“我叫小林”必须完好保留！
        app.chat("w", "不要记住我喜欢小林的画")
        mems_after = [m.content for m in app.memory_manager.list_memories(session_id="w")]
        assert "我叫小林" in mems_after
        assert "我喜欢小林的画" not in mems_after
        assert "我喜欢简洁" in mems_after

    def test_a08_a09_request_budget_includes_tools_and_evicts_old_short_turns(self):
        """A08 & A09：预算计入 9 个工具 Schema；预算 600 时多轮短消息按完整轮淘汰不超限。"""
        # A08：含 9 个工具定义时总估算 <= 6000
        llm = ScriptedMockLLM([LLMResponse(content="ok")])
        app = AgentApp(llm=llm, max_context_tokens=6000, enable_extended_tools=True)
        app.chat("s_tools", "测" * 3200)
        req = llm.call_history[0]
        total_est = ContextManager._estimate_request_tokens(req["messages"], req["tools"])
        assert total_est <= 6000

        # A09：预算 600 下连续多轮短对话，每轮发给 LLM 的总估算都不超 600
        llm2 = ScriptedMockLLM([LLMResponse(content="回复" * 30)] * 5)
        app2 = AgentApp(llm=llm2, max_context_tokens=600, system_prompt="你是助手。")
        # 注：空工具表以便纯测短消息淘汰
        app2.tool_registry._tools.clear()
        for i in range(5):
            app2.chat("s_short", f"第{i}轮：" + "短消息内容" * 12)
        for call in llm2.call_history:
            est = ContextManager._estimate_request_tokens(call["messages"], call["tools"])
            assert est <= 600

    def test_a11_async_job_provenance_and_app_notification(self, tmp_path):
        """A11：v2 任务下创建的异步作业保留完整 origin_run_id / tool_call_id / task_id / version 并触发通知。"""
        llm = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="tc_rep_v2",
                            name="generate_report",
                            arguments={"topic": "架构审计", "delay_sec": 0.01},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="报告已受理"),
            ]
        )
        app = AgentApp(llm=llm, data_dir=tmp_path, enable_extended_tools=True)
        try:
            task = app.task_manager.create_task(session_id="s_prov", user_id="u1", goal="目标 v1")
            task = app.task_manager.update_task(task.task_id, expected_version=1, goal="目标 v2")
            assert task.version == 2

            res = app.chat("s_prov", "生成架构审计报告", user_id="u1")
            job_id = json.loads(res.steps[0].tool_results[0]["output"])["job_id"]
            done = app.async_executor.wait_for(job_id, timeout=3.0)
            time.sleep(0.05)

            assert done is not None and done.status == "SUCCEEDED"
            assert done.origin_run_id == res.run_id
            assert done.origin_tool_call_id == "tc_rep_v2"
            assert done.task_id == task.task_id
            assert done.task_version == 2
            notifs = app.list_async_notifications("s_prov")
            assert len(notifs) == 1 and notifs[0]["job_id"] == job_id
        finally:
            app.async_executor.shutdown(wait=True)

    def test_a13_a14_scheduler_notify_on_empty_persisted_and_notification_retry(self, tmp_path):
        """A13 & A14：持久化逐任务 notify_on_empty；复盘记录已存在但通知缺失时重试自动补发。"""
        db = tmp_path / "sched.db"
        archive = HistoryArchiveStore(db_path=db)
        sched = DailyReviewScheduler(db_path=db, history_store=archive)

        # A13：空日配置 notify_on_empty=True 经注册再 poll_and_run_due 必须生效
        sched.register_task(
            ScheduledTaskConfig(
                task_id="empty_notify",
                user_id="u_empty",
                cron_expr="0 9 * * *",
                timezone="Asia/Shanghai",
                authorized_sessions=["s1"],
                notify_on_empty=True,
            )
        )
        now = datetime(2026, 12, 18, 1, 10, tzinfo=timezone.utc)
        runs = sched.poll_and_run_due(now_utc=now)
        assert len(runs) == 1 and runs[0].status == "skipped_empty"
        assert runs[0].notification_created is True
        assert len(sched.list_notifications("u_empty")) == 1

        # A14：模拟已存在 succeeded 执行记录但通知缺失 -> 再次轮询自动补发通知而不重跑复盘
        with open_sqlite(db) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO task_executions
                    (execution_id, task_id, business_date, status, summary_text, source_sessions_json, created_at)
                    VALUES ('exec_x', 't_recover', '2026-12-17', 'succeeded', '昨日复盘正文', '["w1"]', '2026-12-18T01:00:00+00:00')
                    """
                )
        sched.register_task(
            ScheduledTaskConfig(
                task_id="t_recover",
                user_id="u_rec",
                cron_expr="0 9 * * *",
                timezone="Asia/Shanghai",
                authorized_sessions=["w1"],
            )
        )
        r_retry = sched.poll_and_run_due(now_utc=now)
        rec_run = [r for r in r_retry if r.task_id == "t_recover"][0]
        assert rec_run.status == "already_executed"
        assert rec_run.notification_created is True
        assert len(sched.list_notifications("u_rec")) == 1

    def test_a15_sse_premature_eof_marked_incomplete_and_drops_partial_tools(self):
        """A15：SSE 流在无 finish_reason 且无 [DONE] 时 EOF，必须返回 incomplete 且清空残缺 tool_calls。"""
        truncated_sse = (
            b'data: {"choices":[{"delta":{"content":"\xe5\x8d\x8a\xe5\x8f\xa5\xe6\x96\x87\xe6\x9c\xac",'
            b'"tool_calls":[{"index":0,"id":"c1","function":{"name":"todo","arguments":"{\\"action\\":\\"ad"}}]}}]}\n'
        )

        class _FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        client = OpenAICompatibleClient(
            api_key="offline",
            base_url="https://example.invalid/v1",
            model="test",
        )
        with patch("urllib.request.urlopen", return_value=_FakeResp(truncated_sse)):
            resp, _ = client.chat_stream([{"role": "user", "content": "hi"}])
        assert resp.finish_reason == "incomplete"
        assert resp.has_tool_calls is False

    def test_s02_s03_state_machine_failed_job_and_cancelled_run_guards(self):
        """S02 & S03：唯一必要 Job 失败使 Task=FAILED；取消后迟到 RUN_COMPLETED 不覆写 CANCELLED。"""
        # S02：唯一 Job 失败 -> Task 必须是 FAILED 而非 COMPLETED
        s = HarnessState(session_id="s1")
        s, _ = reduce_state(s, RuntimeEvent("e1", "USER_MESSAGE", "s1", {"text": "跑报告", "run_id": "r1"}))
        s, _ = reduce_state(s, RuntimeEvent("e2", "ASYNC_TOOL_ACCEPTED", "s1", {"job_id": "j1"}))
        s, _ = reduce_state(s, RuntimeEvent("e3", "RUN_COMPLETED", "s1", {"run_id": "r1"}))
        assert s.task_status == "WAITING_EXTERNAL"
        s, _ = reduce_state(s, RuntimeEvent("e4", "TOOL_COMPLETED", "s1", {"job_id": "j1", "success": False}))
        assert s.job_status_map()["j1"] == "FAILED"
        assert s.task_status == "FAILED"

        # S03：取消后迟到的 RUN_COMPLETED 绝不能把 run_status 从 CANCELLED 改回 COMPLETED
        c = HarnessState(session_id="s2")
        c, _ = reduce_state(c, RuntimeEvent("c1", "USER_MESSAGE", "s2", {"text": "任务", "run_id": "r_old"}))
        c, _ = reduce_state(c, RuntimeEvent("c2", "CANCEL_REQUESTED", "s2"))
        assert c.run_status == "CANCELLED" and c.task_status == "CANCELLED"
        c2, eff = reduce_state(c, RuntimeEvent("c3", "RUN_COMPLETED", "s2", {"run_id": "r_old"}))
        assert c2.run_status == "CANCELLED"
        assert c2.task_status == "CANCELLED"
        assert eff == []


class TestSyncToolTransientRetry:
    def test_retryable_readonly_tool_recovers_on_transient_timeout(self):
        """只读同步工具（retryable=True, side_effect=False）遇 TimeoutError 自动退避重试并恢复成功。"""
        from mini_agent.tools.base import BaseTool, ToolContext, ToolRegistry, ToolSpec

        calls = 0

        class _FlakyWeather(BaseTool):
            name = "flaky_weather"
            description = "模拟偶发超时的只读天气查询"
            parameters = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
            spec = ToolSpec(
                name="flaky_weather",
                execution_mode="sync",
                retryable=True,
                max_retries=2,
                retry_backoff_sec=0.0,
                side_effect=False,
            )

            def run(self, arguments, context: ToolContext) -> str:
                nonlocal calls
                calls += 1
                if calls < 3:
                    raise TimeoutError("上游天气接口瞬态超时")
                return f"{arguments['city']}: 晴 22°C"

        reg = ToolRegistry()
        reg.register(_FlakyWeather())
        res = reg.execute(ToolCall(id="c1", name="flaky_weather", arguments={"city": "厦门"}))
        assert res.success is True
        assert res.attempts == 3
        assert calls == 3
        assert "厦门" in res.output

    def test_deterministic_error_fails_fast_without_retry(self):
        """确定性错误（ValueError）即使在 retryable=True 工具上也必须快速失败，不浪费重试次数。"""
        from mini_agent.tools.base import BaseTool, ToolContext, ToolRegistry, ToolSpec

        calls = 0

        class _BadArgSearch(BaseTool):
            name = "bad_arg_search"
            description = "模拟参数逻辑错误"
            parameters = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}
            spec = ToolSpec(
                name="bad_arg_search",
                execution_mode="sync",
                retryable=True,
                max_retries=2,
                retry_backoff_sec=0.0,
                side_effect=False,
            )

            def run(self, arguments, context: ToolContext) -> str:
                nonlocal calls
                calls += 1
                raise ValueError("不支持的查询语法")

        reg = ToolRegistry()
        reg.register(_BadArgSearch())
        res = reg.execute(ToolCall(id="c2", name="bad_arg_search", arguments={"q": "???bad"}))
        assert res.success is False
        assert res.attempts == 1
        assert calls == 1

    def test_side_effect_tool_never_blindly_retried_in_place(self):
        """有副作用写工具（side_effect=True），即使误配 retryable=True 也严禁盲目原地重试，防止重复写。"""
        from mini_agent.tools.base import BaseTool, ToolContext, ToolRegistry, ToolSpec

        calls = 0

        class _WriteTool(BaseTool):
            name = "create_order"
            description = "模拟有副作用的写接口"
            parameters = {"type": "object", "properties": {"item": {"type": "string"}}, "required": ["item"]}
            spec = ToolSpec(
                name="create_order",
                execution_mode="sync",
                retryable=True,  # 故意误配为 True，验证安全边界仍强制拦截
                max_retries=2,
                retry_backoff_sec=0.0,
                side_effect=True,
            )

            def run(self, arguments, context: ToolContext) -> str:
                nonlocal calls
                calls += 1
                raise TimeoutError("写接口响应超时（服务端可能已落库）")

        reg = ToolRegistry()
        reg.register(_WriteTool())
        res = reg.execute(ToolCall(id="c3", name="create_order", arguments={"item": "book"}))
        assert res.success is False
        assert res.attempts == 1
        assert calls == 1

    def test_transient_retry_exhausted_reports_attempts(self):
        """瞬态异常耗尽重试次数后，返回清晰错误观测并注明重试次数供 LLM 或用户决策。"""
        from mini_agent.tools.base import BaseTool, ToolContext, ToolRegistry, ToolSpec, TransientToolError

        class _AlwaysDown(BaseTool):
            name = "always_down"
            description = "模拟持续 503"
            parameters = {"type": "object", "properties": {}, "required": []}
            spec = ToolSpec(
                name="always_down",
                execution_mode="sync",
                retryable=True,
                max_retries=2,
                retry_backoff_sec=0.0,
                side_effect=False,
            )

            def run(self, arguments, context: ToolContext) -> str:
                raise TransientToolError("上游 503 不可用")

        reg = ToolRegistry()
        reg.register(_AlwaysDown())
        res = reg.execute(ToolCall(id="c4", name="always_down", arguments={}))
        assert res.success is False
        assert res.attempts == 3
        assert "已自动重试 2 次仍失败" in res.output


class TestLiveEvalBadcaseRegressions:
    def test_bc01_completions_url_deduplicates_suffix(self):
        """BC-01：.env 填写完整 .../v1/chat/completions 时不再二次拼接。"""
        c1 = OpenAICompatibleClient(
            api_key="offline",
            base_url="https://example.invalid/v1/chat/completions",
            model="m",
        )
        c2 = OpenAICompatibleClient(
            api_key="offline",
            base_url="https://example.invalid/v1/",
            model="m",
        )
        assert c1._completions_url() == "https://example.invalid/v1/chat/completions"
        assert c2._completions_url() == "https://example.invalid/v1/chat/completions"

    def test_bc05_bc06_style_key_and_turn_start_forget_before_recall(self, tmp_path):
        """BC-05 & BC-06：带场景词的风格偏好归入 pref:response_style；遗忘在 Turn Start 召回前执行。"""
        llm = ScriptedMockLLM([LLMResponse(content="ok")] * 4)
        app = AgentApp(llm=llm, data_dir=tmp_path)
        app.chat("s", "我叫陈工。")
        app.chat("s", "请记住我写周报喜欢用极简分点风格，每点不超过15字。")
        mems = app.memory_manager.list_memories(session_id="s")
        assert any(m.fact_key == "pref:response_style" for m in mems)

        app.chat("s", "我喜欢陈工的架构图。")
        r_forget = app.chat("s", "不要记住我喜欢陈工的架构图。")
        # 关键断言：本轮 Turn Start 已经删除目标记忆，绝不会把它召回进本轮上下文
        assert all("架构图" not in m for m in r_forget.recalled_memories)
        assert any("已按用户要求立即删除" in m for m in r_forget.recalled_memories)
        remaining = [m.content for m in app.memory_manager.list_memories(session_id="s")]
        assert "我叫陈工。" in remaining
        assert all("架构图" not in m for m in remaining)

    def test_v1_search_tool_returns_kb_size_without_secondary_title_bait(self):
        """V1b：小知识库返回 kb_total_docs 与收敛提示，不再附带诱发二次搜索的未命中标题清单。"""
        from mini_agent.tools.base import ToolContext
        from mini_agent.tools.builtin import SearchTool

        tool = SearchTool()
        out = json.loads(tool.run({"query": "KV Cache"}, ToolContext(session_id="s1")))
        assert out["kb_total_docs"] == 5
        assert out["hit_count"] >= 1
        assert "other_available_titles" not in out
        assert "无需继续重复搜索" in out["message"]

    def test_v2_rule_key_disambiguates_project_vs_location_and_habit_style(self):
        """V2 细化：'我在负责...'归入 profile:project 而非 location；'我习惯先看结论'归入 pref:response_style。"""
        from mini_agent.memory.manager import _infer_fact_key

        assert _infer_fact_key("最近我在负责广州电商中台的支付网关改造项目。") == "profile:project"
        assert _infer_fact_key("我在广州天河区工作") == "profile:location"
        assert _infer_fact_key("平时看技术方案我习惯先看结论再看细节，别整长篇大论。") == "pref:response_style"

    def test_v2_optional_llm_memory_extract_and_safe_fallback(self, tmp_path):
        """V2：开启 enable_llm_memory_extract 后可抽取隐晦偏好、过滤闲聊，且抽取异常绝不影响主流程。"""
        llm = ScriptedMockLLM(
            [
                # Turn 1 主回复 + 语义抽取返回 should_store=true
                LLMResponse(content="明白了，之后我会先给结论。"),
                LLMResponse(
                    content='{"should_store": true, "fact_key": "pref:response_style", "memory_type": "profile", "summary": "看技术方案习惯先看结论再看细节"}'
                ),
                # Turn 2 闲聊主回复 + 语义抽取返回 should_store=false
                LLMResponse(content="听起来不错！"),
                LLMResponse(content='{"should_store": false, "fact_key": "", "memory_type": "semantic", "summary": ""}'),
                # Turn 3 主回复 + 语义抽取抛异常（必须静默降级，不影响主对话 completed）
                LLMResponse(content="好的，收到。"),
                RuntimeError("模拟抽取器超时"),
            ]
        )
        app = AgentApp(llm=llm, data_dir=tmp_path, enable_llm_memory_extract=True)
        r1 = app.chat("s_sem", "平时看技术方案习惯先给结论再展开。")
        r2 = app.chat("s_sem", "今天中午吃了一碗牛肉面挺香的。")
        r3 = app.chat("s_sem", "下午准备重构支付网关超时配置。")

        assert r1.status == "completed" and r2.status == "completed" and r3.status == "completed"
        mems = app.memory_manager.list_memories(session_id="s_sem")
        assert len(mems) == 1
        assert mems[0].fact_key == "pref:response_style"
        assert "先看结论" in mems[0].content
