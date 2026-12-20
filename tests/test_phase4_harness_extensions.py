"""
Phase 4 扩展机制单元测试与双协议契约测试：
覆盖全部 10 道架构设计题在 Mini-Agent 中的真实落地能力：
1. Context 1：SSE 流式解析与 TTFA / TTFT / TTFC 延迟统计
2. Context 2：原始历史冷存 + `search_history` / `get_message` 压缩后按需回查
3. Memory 1/2：综合排序公式 + `memory_search` / `memory_get` 两阶段召回
4. Task 1：独立 Task State L2 注入、乐观版本冲突、验收检查与崩溃恢复检查点幂等
5. Task 2：每日早 9 点昨日复盘调度器（当地时区窗口、隐私隔离、宕机补跑、业务日幂等）
6. Tool 1：异步工具受理不阻塞前台聊天 + 后台状态机持久化
7. Session 2 & Runtime 2：四层状态机纯函数 Reducer + Per-Session Actor + Busy 改目标过期版本拦截
8. Runtime 1：Anthropic Messages API 与 OpenAI Chat Completions 双协议离线契约一致性
"""

from __future__ import annotations

import io
import json
import time
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from mini_agent.app import AgentApp
from mini_agent.context.history import HistoryArchiveStore
from mini_agent.llm.anthropic_client import AnthropicAdapter
from mini_agent.llm.mock_client import ScriptedMockLLM
from mini_agent.llm.openai_client import OpenAICompatibleClient
from mini_agent.llm.parser import OutputParser
from mini_agent.runtime.event_router import EventRouter
from mini_agent.runtime.state_machine import HarnessState, RuntimeEvent, reduce_state
from mini_agent.task.manager import VersionConflictError
from mini_agent.task.scheduler import (
    DailyReviewScheduler,
    ScheduledTaskConfig,
    compute_yesterday_window,
)
from mini_agent.types import LLMResponse, Message, TokenUsage, ToolCall


class TestStreamingAndHistoryArchive:
    def test_openai_sse_stream_metrics_ttfa_ttft_ttfc(self):
        sse_lines = [
            b'data: {"choices":[{"delta":{"content":"\xe4\xbd\xa0\xe5\xa5\xbd"},"finish_reason":null}]}\n',
            b'data: {"choices":[{"delta":{"content":"\xef\xbc\x8c\xe4\xb8\x96\xe7\x95\x8c"},"finish_reason":null}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":4,"total_tokens":16}}\n',
            b"data: [DONE]\n",
        ]

        class _FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        client = OpenAICompatibleClient(
            api_key="offline-test",
            base_url="https://example.invalid/v1",
            model="test-model",
        )
        tokens: list[str] = []
        acks: list[str] = []
        with patch("urllib.request.urlopen", return_value=_FakeResp(b"".join(sse_lines))):
            resp, metrics = client.chat_stream(
                messages=[{"role": "user", "content": "hi"}],
                on_token=tokens.append,
                on_ack=acks.append,
            )

        assert resp.content == "你好，世界"
        assert resp.usage.total_tokens == 16
        assert tokens == ["你好", "，世界"]
        assert acks == ["正在请求模型..."]
        assert metrics.ttfa_ms is not None
        assert metrics.ttft_ms is not None
        assert metrics.ttfc_ms >= metrics.ttft_ms

    def test_search_history_recovers_fact_after_compaction(self, tmp_path):
        # 构造 10 轮对话并在第 2 轮注入精确数据库名，触发压缩后再用 search_history 精确捞回
        responses = []
        for i in range(1, 10):
            responses.append(LLMResponse(content=f"收到第 {i} 轮信息"))
        # 第 10 轮：模型调用 search_history -> 再调用 get_message -> 返回精确答案
        responses.append(
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="h1",
                        name="search_history",
                        arguments={"query": "pg_prod_orders", "start_turn": 1, "end_turn": 5},
                    )
                ],
                finish_reason="tool_calls",
            )
        )
        responses.append(LLMResponse(content="你在第 2 轮提供的数据库名称是 pg_prod_orders。"))

        llm = ScriptedMockLLM(responses)
        app = AgentApp(
            llm=llm,
            data_dir=tmp_path,
            max_messages_before_compact=6,
            keep_recent_turns=2,
            enable_extended_tools=True,
        )
        for i in range(1, 10):
            msg = "第 2 轮关键配置：数据库名称是 pg_prod_orders" if i == 2 else f"普通讨论第 {i} 轮内容"
            app.chat("s_hist", msg)

        res = app.chat("s_hist", "我第 2 轮给你的数据库名称是什么？")
        assert res.status == "completed"
        assert "pg_prod_orders" in res.final_answer
        # 验证工具结果确实命中了第 2 轮的冷存消息
        tool_out = json.loads(res.steps[0].tool_results[0]["output"])
        assert tool_out["hit_count"] >= 1
        assert tool_out["matches"][0]["turn_id"] == 2
        assert "pg_prod_orders" in tool_out["matches"][0]["content"]


class TestMemoryTwoStageAndTaskCheckpoint:
    def test_active_memory_search_and_get_tools(self, tmp_path):
        llm = ScriptedMockLLM(
            [
                LLMResponse(content="已记录偏好"),
                LLMResponse(
                    tool_calls=[ToolCall(id="m1", name="memory_search", arguments={"query": "周报"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="已找到周报偏好记忆。"),
            ]
        )
        app = AgentApp(llm=llm, data_dir=tmp_path, enable_extended_tools=True)
        app.chat("s_mem", "记住我写周报偏好用三段式表格")
        res = app.chat("s_mem", "帮我查一下周报习惯")
        assert res.status == "completed"
        search_out = json.loads(res.steps[0].tool_results[0]["output"])
        assert search_out["hit_count"] == 1
        mem_id = search_out["memories"][0]["memory_id"]
        entry = app.memory_manager.get_memory(mem_id, session_id="s_mem", user_id="default_user")
        assert entry is not None and "三段式表格" in entry.content

    def test_task_l2_anchor_optimistic_version_and_crash_idempotency(self, tmp_path):
        # 1. 创建独立持久化的长程任务并校验 L2 注入 + 乐观锁冲突 + 验收校验
        llm = ScriptedMockLLM([LLMResponse(content="继续推进任务")])
        app = AgentApp(llm=llm, data_dir=tmp_path)
        task = app.task_manager.create_task(
            session_id="s_task",
            goal="完成 Mini-Agent 架构升级",
            constraints=["仅使用标准库", "禁止提交 API Key"],
            acceptance_criteria=["单测通过", "双协议兼容"],
            current_step="实现 TaskManager",
        )
        app.chat("s_task", "汇报当前目标")
        sent_blob = json.dumps(llm.call_history[0]["messages"], ensure_ascii=False)
        assert "<task_state>" in sent_blob
        assert "完成 Mini-Agent 架构升级" in sent_blob

        updated = app.task_manager.update_task(task.task_id, expected_version=1, complete_step="实现 TaskManager")
        assert updated.version == 2
        with pytest.raises(VersionConflictError):
            app.task_manager.update_task(task.task_id, expected_version=1, current_step="过期写入")

        ok, missing = app.task_manager.verify_acceptance(task.task_id, ["单测通过"])
        assert ok is False and missing == ["双协议兼容"]

        # 2. 模拟进程在 todo.add 执行成功之后、save_session 之前崩溃 -> 重启重跑同一操作不产生重复待办
        crash_llm = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(id="crash_c1", name="todo", arguments={"action": "add", "title": "唯一待办"})
                    ],
                    finish_reason="tool_calls",
                ),
                RuntimeError("模拟工具执行后进程崩溃"),
            ]
        )
        app_before_crash = AgentApp(llm=crash_llm, data_dir=tmp_path)
        # 直接通过 runtime.run 且不调用 save_session，精确模拟写库前崩溃
        sess = app_before_crash.session_manager.get_or_create_session("s_crash")
        app_before_crash.runtime.run("记个唯一待办", session=sess)
        # 崩溃前未 save_session，但 todo 和 post_tool checkpoint 已落盘 SQLite
        assert len(app_before_crash.get_todos("s_crash")) == 1

        # 进程重启恢复并重跑同一请求与同一 tool_call_id/args
        recover_llm = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(id="crash_c1", name="todo", arguments={"action": "add", "title": "唯一待办"})
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="已恢复并确认待办存在，未重复创建。"),
            ]
        )
        app_after_crash = AgentApp(llm=recover_llm, data_dir=tmp_path)
        res = app_after_crash.chat("s_crash", "记个唯一待办")
        assert res.status == "completed"
        # 关键断言：崩溃恢复后待办总数仍严格为 1，无重复副作用！
        assert len(app_after_crash.get_todos("s_crash")) == 1


class TestDailyReviewScheduler:
    def test_yesterday_window_privacy_catchup_and_idempotency(self, tmp_path):
        db_path = tmp_path / "mini_agent.db"
        archive = HistoryArchiveStore(db_path=db_path)

        # 模拟东八区 2026-12-18 09:20（假设 09:00 宕机、09:20 恢复补跑）
        # 昨日窗口应严格为 2026-12-17 00:00+08:00 ~ 2026-12-18 00:00+08:00
        # 即 UTC 2026-12-16T16:00:00+00:00 ~ 2026-12-17T16:00:00+00:00
        now_utc = datetime(2026, 12, 18, 1, 20, tzinfo=timezone.utc)  # 北京时间 09:20
        bdate, start_iso, end_iso = compute_yesterday_window(now_utc, "Asia/Shanghai")
        assert bdate == "2026-12-17"

        # 1) 昨日授权会话记录（应纳入）
        archive.append(
            session_id="work_chat",
            user_id="user_a",
            message=Message(
                role="user",
                content="昨天完成了 SQLite 迁移",
                turn_id=1,
                created_at="2026-12-17T03:00:00+00:00",
            ),
        )
        # 2) 昨日未授权隐私会话（不应纳入）
        archive.append(
            session_id="private_chat",
            user_id="user_a",
            message=Message(
                role="user",
                content="这是私密会话内容_不应出现在复盘中",
                turn_id=1,
                created_at="2026-12-17T04:00:00+00:00",
            ),
        )
        # 3) 今日早上 08:30 的消息（属于今天而非昨天，不应纳入昨日复盘！）
        archive.append(
            session_id="work_chat",
            user_id="user_a",
            message=Message(
                role="user",
                content="今天早上刚说的话_不应混入昨日复盘",
                turn_id=2,
                created_at="2026-12-18T00:30:00+00:00",
            ),
        )

        scheduler = DailyReviewScheduler(db_path=db_path, history_store=archive)
        scheduler.register_task(
            ScheduledTaskConfig(
                task_id="daily_review_a",
                user_id="user_a",
                cron_expr="0 9 * * *",
                timezone="Asia/Shanghai",
                scope="authorized_sessions",
                authorized_sessions=["work_chat"],
            )
        )

        # 09:20 补跑命中昨日复盘
        runs1 = scheduler.poll_and_run_due(now_utc=now_utc)
        assert len(runs1) == 1
        assert runs1[0].status == "succeeded"
        assert runs1[0].business_date == "2026-12-17"
        assert "SQLite 迁移" in runs1[0].summary_text
        assert "私密会话" not in runs1[0].summary_text
        assert "今天早上刚说的话" not in runs1[0].summary_text

        # 09:25 再次轮询 -> 业务日幂等保护，绝不重复生成或重复发通知
        runs2 = scheduler.poll_and_run_due(now_utc=datetime(2026, 12, 18, 1, 25, tzinfo=timezone.utc))
        assert len(runs2) == 1
        assert runs2[0].status == "already_executed"
        assert len(scheduler.list_notifications("user_a")) == 1


class TestLayeredStateMachineAsyncAndBusyRouter:
    def test_four_layer_orthogonal_state_reducer(self):
        s0 = HarnessState(session_id="s1")
        s1, eff1 = reduce_state(s0, RuntimeEvent("e1", "USER_MESSAGE", "s1", {"text": "生成报告"}))
        assert s1.session_status == "BUSY" and eff1[0].kind == "start_run"

        s2, _ = reduce_state(s1, RuntimeEvent("e2", "ASYNC_TOOL_ACCEPTED", "s1", {"job_id": "job_1"}))
        s3, _ = reduce_state(s2, RuntimeEvent("e3", "RUN_COMPLETED", "s1"))
        # 核心正交状态：前台会话空闲可继续聊，本次 Run 已完成，业务 Task 等待后台作业，ToolJob 运行中
        assert s3.session_status == "IDLE"
        assert s3.run_status == "COMPLETED"
        assert s3.task_status == "WAITING_EXTERNAL"
        assert s3.job_status_map()["job_1"] == "RUNNING"

        # 幂等去重：重放 e3 无任何状态变化或副作用
        s3_dup, eff_dup = reduce_state(s3, RuntimeEvent("e3", "RUN_COMPLETED", "s1"))
        assert s3_dup == s3 and eff_dup == []

    def test_async_tool_non_blocking_foreground_chat(self, tmp_path):
        import threading

        started = threading.Event()
        release = threading.Event()

        llm = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="async_1",
                            name="generate_report",
                            arguments={"topic": "Agent Harness", "delay_sec": 0.0},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="报告任务已受理，正在后台生成，你可以继续聊天。"),
                LLMResponse(content="前台聊天完全不受阻塞，随时响应！"),
            ]
        )
        app = AgentApp(llm=llm, data_dir=tmp_path, enable_extended_tools=True)
        # 用事件屏障阻塞后台 Worker，确定性证明：在后台作业仍处于 RUNNING 时前台就能完成多轮对话
        orig_submit = app.async_executor.submit

        def _gated_submit(*, worker_fn, **kwargs):
            def _wrapped(args):
                started.set()
                release.wait(timeout=5.0)
                return worker_fn(args)

            return orig_submit(worker_fn=_wrapped, **kwargs)

        try:
            with patch.object(app.async_executor, "submit", side_effect=_gated_submit):
                r1 = app.chat("s_async", "帮我异步生成一份 Agent Harness 报告")
            assert r1.status == "completed"
            tool_out = json.loads(r1.steps[0].tool_results[0]["output"])
            assert tool_out["status"] == "accepted"
            job_id = tool_out["job_id"]

            # 确认后台作业已进入 RUNNING 且仍在屏障处挂起
            assert started.wait(timeout=2.0)
            running_job = app.job_store.get(job_id)
            assert running_job is not None and running_job.status == "RUNNING"

            # 后台仍在 RUNNING 期间，前台立刻完成新一轮对话！
            r2 = app.chat("s_async", "顺便打个招呼")
            assert r2.status == "completed"
            assert app.job_store.get(job_id).status == "RUNNING"

            # 放行屏障，等待作业落库 SUCCEEDED 并校验异步通知送达
            release.set()
            done_job = app.async_executor.wait_for(job_id, timeout=3.0)
            assert done_job is not None and done_job.status == "SUCCEEDED"
            assert "Agent Harness" in done_job.result_text
            assert done_job.origin_run_id == r1.run_id
            assert done_job.origin_tool_call_id == "async_1"
        finally:
            release.set()
            app.async_executor.shutdown(wait=True)

    def test_busy_session_steer_blocks_stale_task_version_write(self):
        """
        并发经典场景：
        1. 会话 s1 在 task_version=1 启动“查广州天气并记待办”；
        2. 运行中用户发来纠偏“改成厦门” -> task_version 升级为 2；
        3. 迟到的广州结果（task_version=1）到达 -> 被标记为 stale_archived，严禁触发写操作！
        """
        delivered_writes: list[dict] = []
        started_ev = [False]

        def _handle_msg(sid: str, text: str, ver: int) -> str:
            started_ev[0] = True
            time.sleep(0.08)
            return f"handled:{text}:v{ver}"

        def _handle_async(sid: str, payload: dict) -> str:
            delivered_writes.append(payload)
            return "delivered"

        router = EventRouter(on_user_message=_handle_msg, on_async_result=_handle_async)
        try:
            # 1. 异步投递广州天气请求（占用 s1 为 BUSY，task_version=1）
            router.send_user_message("s1", "查广州天气并记待办", event_id="u_gz", wait=False)
            time.sleep(0.02)

            # 2. 运行中用户改为厦门 -> 高优先级升级 task_version=2
            steer_out = router.steer_session("s1", "改成厦门", event_id="steer_xm")
            assert steer_out is not None and steer_out.task_version == 2

            # 3. 广州的旧版本异步结果（task_version=1）迟到到达 -> 必须被归档拦截，不触发写回调
            stale_out = router.deliver_tool_completed(
                "s1",
                job_id="job_gz",
                task_version=1,
                success=True,
                result_ref="weather:guangzhou",
                event_id="done_gz",
            )
            assert stale_out is not None and stale_out.disposition == "stale_archived"
            assert delivered_writes == []
            assert len(router.get_actor("s1").stale_evidence) == 1

            # 4. 重复投递同一 event_id -> 幂等去重
            dup_out = router.deliver_tool_completed(
                "s1",
                job_id="job_gz",
                task_version=1,
                event_id="done_gz",
            )
            assert dup_out is not None and dup_out.disposition == "deduplicated"

            # 5. 新版本（task_version=2）厦门结果到达 -> 正常放行
            fresh_out = router.deliver_tool_completed(
                "s1",
                job_id="job_xm",
                task_version=2,
                success=True,
                result_ref="weather:xiamen",
                event_id="done_xm",
            )
            assert fresh_out is not None and fresh_out.disposition == "delivered"
            assert len(delivered_writes) == 1 and delivered_writes[0]["job_id"] == "job_xm"
        finally:
            router.shutdown()


class TestDualProtocolContractParity:
    def test_anthropic_and_openai_normalize_to_identical_semantics(self):
        """离线契约测试：验证 Anthropic Messages 与 OpenAI Chat Completions 归一化语义完全一致。"""
        openai_raw = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "先查广州天气",
                        "tool_calls": [
                            {
                                "id": "call_001",
                                "type": "function",
                                "function": {
                                    "name": "weather",
                                    "arguments": '{"city": "广州"}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
        }
        anthropic_raw = {
            "stop_reason": "tool_use",
            "content": [
                {"type": "thinking", "thinking": "先查广州天气"},
                {"type": "tool_use", "id": "call_001", "name": "weather", "input": {"city": "广州"}},
            ],
            "usage": {"input_tokens": 80, "output_tokens": 20},
        }

        r_openai = OutputParser.parse_openai_response(openai_raw)
        r_anthropic = AnthropicAdapter.parse_anthropic_response(anthropic_raw)

        assert r_openai.thought == r_anthropic.thought == "先查广州天气"
        assert r_openai.finish_reason == r_anthropic.finish_reason == "tool_calls"
        assert r_openai.usage.to_dict() == r_anthropic.usage.to_dict()
        assert len(r_openai.tool_calls) == len(r_anthropic.tool_calls) == 1
        assert r_openai.tool_calls[0].id == r_anthropic.tool_calls[0].id == "call_001"
        assert r_openai.tool_calls[0].name == r_anthropic.tool_calls[0].name == "weather"
        assert r_openai.tool_calls[0].arguments == r_anthropic.tool_calls[0].arguments == {"city": "广州"}

        # 验证请求体构造：多条 tool 消息聚合进单条 user.content，且错误工具标出 is_error=True
        payload = AnthropicAdapter.build_anthropic_payload(
            model="claude-sonnet-4-20250514",
            messages=[
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "查天气"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_001",
                            "type": "function",
                            "function": {"name": "weather", "arguments": '{"city": "广州"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_001", "content": "[工具执行异常] 模拟错误"},
            ],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "description": "查天气",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                    },
                }
            ],
        )
        assert payload["system"] == "SYS"
        assert payload["tools"][0]["input_schema"]["type"] == "object"
        assert payload["messages"][1]["content"][0]["type"] == "tool_use"
        assert payload["messages"][1]["content"][0]["input"] == {"city": "广州"}
        assert payload["messages"][2]["role"] == "user"
        assert payload["messages"][2]["content"][0]["type"] == "tool_result"
        assert payload["messages"][2]["content"][0]["is_error"] is True
