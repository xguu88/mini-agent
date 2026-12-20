"""
Mini-Agent 离线十项验收基准实验脚本（纯标准库，零网络请求，100% 可复现）。

运行方式（在 mini-agent 根目录执行）：
    python benchmarks/run_benchmarks.py

输出：
- 控制台打印结构化 Markdown 实验结果汇总表
- 将完整机器可读 JSON 报告写入 `docs/benchmark_results.json`
- 自动生成带真实测量数据与测试边界声明的 `docs/evaluation.md`
"""

from __future__ import annotations

import io
import json
import platform
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.error import HTTPError

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mini_agent.app import AgentApp  # noqa: E402
from mini_agent.context.history import HistoryArchiveStore  # noqa: E402
from mini_agent.context.manager import estimate_messages_tokens  # noqa: E402
from mini_agent.llm.anthropic_client import AnthropicAdapter  # noqa: E402
from mini_agent.llm.mock_client import RuleBasedDemoLLM, ScriptedMockLLM  # noqa: E402
from mini_agent.llm.openai_client import OpenAICompatibleClient  # noqa: E402
from mini_agent.llm.parser import OutputParser  # noqa: E402
from mini_agent.observability.metrics import percentile  # noqa: E402
from mini_agent.runtime.event_router import EventRouter  # noqa: E402
from mini_agent.task.scheduler import DailyReviewScheduler, ScheduledTaskConfig  # noqa: E402
from mini_agent.types import LLMResponse, Message, TokenUsage, ToolCall  # noqa: E402


def _check_tool_pair_integrity(messages: list[dict[str, Any]]) -> bool:
    """严格校验发送给 LLM 的消息序列中，每条 tool 结果都与前一条 assistant.tool_calls 精确配对。"""
    expected: set[str] = set()
    for msg in messages:
        if msg["role"] == "assistant" and msg.get("tool_calls"):
            if expected:
                return False
            expected = {tc["id"] for tc in msg["tool_calls"]}
        elif msg["role"] == "tool":
            tid = msg.get("tool_call_id")
            if tid not in expected:
                return False
            expected.remove(tid)
        else:
            if expected:
                return False
    return not expected


def exp_01_200_turn_long_conversation() -> dict[str, Any]:
    """实验 1：200 轮连续对话，在 5/20/50/100/150 轮注入关键事实并在第 200 轮综合回查。"""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        def _responder(messages: list[dict[str, Any]], tools: Any) -> LLMResponse:
            last = messages[-1]
            # 如果刚执行完工具，直接总结回复
            if last["role"] == "tool":
                return LLMResponse(
                    content=f"已根据工具结果处理完成：{last['content'][:80]}",
                    usage=TokenUsage(prompt_tokens=150, completion_tokens=30, total_tokens=180),
                )
            text = str(last.get("content") or "")
            if "[当前用户输入]" in text:
                text = text.split("[当前用户输入]", 1)[-1].strip()

            if "第 50 轮创建待办" in text:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(id="t50_add", name="todo", arguments={"action": "add", "title": "迁移 SQLite WAL"})
                    ],
                    finish_reason="tool_calls",
                    usage=TokenUsage(120, 20, 140),
                )
            if "第 150 轮完成待办" in text:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(id="t150_done", name="todo", arguments={"action": "complete", "todo_id": 1})
                    ],
                    finish_reason="tool_calls",
                    usage=TokenUsage(120, 20, 140),
                )
            if "第 200 轮综合追问" in text:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(id="t200_h1", name="search_history", arguments={"query": "张工", "start_turn": 1, "end_turn": 10}),
                        ToolCall(id="t200_h2", name="search_history", arguments={"query": "/srv/kore_agent/v2", "start_turn": 15, "end_turn": 25}),
                        ToolCall(id="t200_todo", name="todo", arguments={"action": "list"}),
                        ToolCall(id="t200_mem", name="memory_search", arguments={"query": "喜欢"}),
                    ],
                    finish_reason="tool_calls",
                    usage=TokenUsage(200, 45, 245),
                )
            # 每 15 轮穿插一次计算器工具调用，检验压缩过程中的工具配对完整性
            if "校验计算" in text:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(id=f"calc_{len(messages)}", name="calculator", arguments={"expression": "12 * 8"})
                    ],
                    finish_reason="tool_calls",
                    usage=TokenUsage(110, 20, 130),
                )
            return LLMResponse(
                content=f"已记录本轮内容：{text[:40]}",
                usage=TokenUsage(100, 20, 120),
            )

        llm = ScriptedMockLLM([_responder] * 450)
        app = AgentApp(
            llm=llm,
            data_dir=Path(tmp),
            max_turns=250,
            max_messages_before_compact=16,
            max_context_tokens=4000,
            keep_recent_turns=4,
            enable_extended_tools=True,
        )

        # 构造 200 轮对话（按统一 estimate_tokens 口径记录压缩前累计消息量）
        pair_checks_total = 0
        pair_checks_ok = 0
        raw_total_tokens = 0
        from mini_agent.context.manager import estimate_tokens as _est_tok

        for turn in range(1, 201):
            if turn == 5:
                q = "请记住我叫张工，负责 Agent Runtime 架构。"
            elif turn == 20:
                q = "第 20 轮配置确认：项目部署路径是 /srv/kore_agent/v2。"
            elif turn == 50:
                q = "第 50 轮创建待办：迁移 SQLite WAL。"
            elif turn == 80:
                q = "我喜欢简洁的回复风格"
            elif turn == 100:
                q = "我喜欢详细的回复风格"
            elif turn == 150:
                q = "第 150 轮完成待办 #1"
            elif turn == 200:
                q = "第 200 轮综合追问：请核对用户名、项目路径、待办状态和最新偏好。"
            elif turn % 15 == 0:
                q = f"第 {turn} 轮校验计算：算一下 12 * 8 并记录进度。"
            else:
                q = f"第 {turn} 轮日常讨论：回顾模块 {turn % 5 + 1} 的接口边界与性能预算参数。"

            res = app.chat("sess_200", q)
            assert res.status == "completed"
            raw_total_tokens += _est_tok(q) + _est_tok(res.final_answer) + 12

        for call in llm.call_history:
            pair_checks_total += 1
            if _check_tool_pair_integrity(call["messages"]):
                pair_checks_ok += 1

        sess = app.session_manager.get_session("sess_200")
        assert sess is not None
        final_context_tokens = estimate_messages_tokens(sess.messages, summary=sess.summary)
        compression_ratio = round(1.0 - (final_context_tokens / max(1, raw_total_tokens)), 4)

        # 核查第 200 轮的 4 项关键事实召回（用户名、路径、待办完成态、最新偏好且旧偏好淘汰）
        turn200_results = app.tracer.get_last("sess_200").steps[0].tool_results
        hits = {
            "username_turn5": "张工" in turn200_results[0]["output"],
            "project_path_turn20": "/srv/kore_agent/v2" in turn200_results[1]["output"],
            "todo_completed_turn150": '"status": "completed"' in turn200_results[2]["output"],
            "preference_updated_turn100": (
                "详细" in turn200_results[3]["output"] and "简洁" not in turn200_results[3]["output"]
            ),
        }
        recall_rate = sum(hits.values()) / len(hits)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return {
            "name": "200 轮连续对话与压缩回查",
            "passed": recall_rate == 1.0 and pair_checks_ok == pair_checks_total,
            "metrics": {
                "turns": 200,
                "compaction_count": sess.compaction_count,
                "archived_messages": app.history_archive.count("sess_200"),
                "active_window_messages": len(sess.messages),
                "compression_ratio": f"{compression_ratio * 100:.1f}%",
                "fact_recall_rate": f"{recall_rate * 100:.1f}% ({sum(hits.values())}/{len(hits)})",
                "preference_update_accurate": hits["preference_updated_turn100"],
                "tool_pair_integrity": f"{pair_checks_ok}/{pair_checks_total} (100%)" if pair_checks_ok == pair_checks_total else f"{pair_checks_ok}/{pair_checks_total}",
                "elapsed_ms": round(elapsed_ms, 1),
            },
        }


def exp_02_ten_session_concurrency() -> dict[str, Any]:
    """实验 2：10 个独立 Session 多线程并发写入同一 SQLite 目录，校验 0 串台、0 丢失。"""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp)
        errors: list[str] = []

        def _worker(idx: int) -> None:
            sid = f"win_{idx:02d}"
            uid = f"user_{idx:02d}"
            llm = ScriptedMockLLM(
                [
                    LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id=f"c_{idx}",
                                name="todo",
                                arguments={"action": "add", "title": f"窗口{idx}专属任务"},
                            )
                        ],
                        finish_reason="tool_calls",
                    ),
                    LLMResponse(content=f"窗口{idx}已记下专属任务。"),
                    LLMResponse(content=f"窗口{idx}第二轮续聊完成。"),
                ]
            )
            try:
                app = AgentApp(llm=llm, data_dir=data_dir)
                r1 = app.chat(sid, f"记一个窗口{idx}专属待办", user_id=uid)
                r2 = app.chat(sid, f"窗口{idx}追问", user_id=uid)
                if r1.status != "completed" or r2.status != "completed":
                    errors.append(f"{sid}: status异常")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{sid}: {type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(10)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        # 重启全新实例校验持久化结果
        verify_app = AgentApp(llm=RuleBasedDemoLLM(), data_dir=data_dir)
        lost = 0
        crosstalk = 0
        for i in range(10):
            sid = f"win_{i:02d}"
            sess = verify_app.session_manager.get_session(sid)
            todos = verify_app.get_todos(sid)
            if sess is None or sess.turn_count != 2 or len(todos) != 1:
                lost += 1
            elif todos[0].title != f"窗口{i}专属任务":
                crosstalk += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000
        return {
            "name": "10 窗口多线程并发持久化",
            "passed": not errors and lost == 0 and crosstalk == 0,
            "metrics": {
                "concurrent_sessions": 10,
                "errors": len(errors),
                "lost_writes": lost,
                "crosstalk_count": crosstalk,
                "elapsed_ms": round(elapsed_ms, 1),
            },
        }


def exp_03_memory_conflict_and_forget() -> dict[str, Any]:
    """实验 3：Memory 偏好覆盖、疑问过滤与显式遗忘。"""
    with tempfile.TemporaryDirectory() as tmp:
        llm = ScriptedMockLLM([LLMResponse(content="ok")] * 5)
        app = AgentApp(llm=llm, data_dir=Path(tmp))
        app.chat("w", "我喜欢简洁")
        app.chat("w", "我喜欢详细")
        app.chat("w", "我叫什么名字？")
        after_update = app.memory_manager.list_memories(session_id="w")
        old_invalidated = len(after_update) == 1 and "详细" in after_update[0].content

        app.chat("w", "不要记住我喜欢详细")
        after_forget = app.memory_manager.list_memories(session_id="w")
        forgotten_clean = len(after_forget) == 0
        return {
            "name": "Memory 冲突更新与显式遗忘",
            "passed": old_invalidated and forgotten_clean,
            "metrics": {
                "entries_after_update_and_question": len(after_update),
                "old_preference_invalidated": old_invalidated,
                "entries_after_forget": len(after_forget),
            },
        }


def exp_04_tool_idempotency_and_crash_recovery() -> dict[str, Any]:
    """实验 4：写工具成功后进程崩溃恢复，校验副作用仅产生 1 次。"""
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp)
        crash_llm = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[ToolCall(id="idem_1", name="todo", arguments={"action": "add", "title": "发版检查"})],
                    finish_reason="tool_calls",
                ),
                RuntimeError("模拟崩溃"),
            ]
        )
        app1 = AgentApp(llm=crash_llm, data_dir=data_dir)
        s = app1.session_manager.get_or_create_session("s_idem")
        app1.runtime.run("添加发版检查待办", session=s)

        recover_llm = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[ToolCall(id="idem_1", name="todo", arguments={"action": "add", "title": "发版检查"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="恢复完成，未重复创建。"),
            ]
        )
        app2 = AgentApp(llm=recover_llm, data_dir=data_dir)
        res = app2.chat("s_idem", "添加发版检查待办")
        todo_count = len(app2.get_todos("s_idem"))
        return {
            "name": "写工具幂等与崩溃恢复",
            "passed": res.status == "completed" and todo_count == 1,
            "metrics": {
                "recovery_status": res.status,
                "side_effect_count": todo_count,
                "duplicate_writes": max(0, todo_count - 1),
            },
        }


def exp_05_async_tool_non_blocking() -> dict[str, Any]:
    """
    实验 5：异步后台耗时任务不阻塞前台继续对话。
    使用事件屏障使后台作业确定性保持在 RUNNING 状态，验证前台在作业未完成期间即可连续完成对话，
    同时如实记录冷启动受理耗时（不再依赖脆弱的绝对毫秒阈值掩盖并行事实）。
    """
    started = threading.Event()
    release = threading.Event()
    with tempfile.TemporaryDirectory() as tmp:
        llm = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="a1",
                            name="generate_report",
                            arguments={"topic": "Q4 复盘", "delay_sec": 0.0},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="已受理后台生成。"),
                LLMResponse(content="前台第 1 轮闲聊回复"),
                LLMResponse(content="前台第 2 轮闲聊回复"),
            ]
        )
        app = AgentApp(llm=llm, data_dir=Path(tmp), enable_extended_tools=True)
        orig_submit = app.async_executor.submit

        def _gated_submit(*, worker_fn, **kwargs):
            def _wrapped(args):
                started.set()
                release.wait(timeout=5.0)
                return worker_fn(args)

            return orig_submit(worker_fn=_wrapped, **kwargs)

        try:
            t0 = time.perf_counter()
            with patch.object(app.async_executor, "submit", side_effect=_gated_submit):
                r1 = app.chat("s_async", "生成 Q4 复盘报告")
            ack_ms = (time.perf_counter() - t0) * 1000
            job_id = json.loads(r1.steps[0].tool_results[0]["output"])["job_id"]

            worker_started = started.wait(timeout=2.0)
            fg_completed = 0
            still_running_during_fg = False
            for idx in range(1, 3):
                fg = app.chat("s_async", f"顺便聊点别的 {idx}")
                if fg.status == "completed":
                    fg_completed += 1
                j_mid = app.job_store.get(job_id)
                if j_mid is not None and j_mid.status == "RUNNING":
                    still_running_during_fg = True

            release.set()
            done = app.async_executor.wait_for(job_id, timeout=3.0)
            passed = (
                worker_started
                and still_running_during_fg
                and fg_completed == 2
                and done is not None
                and done.status == "SUCCEEDED"
            )
            return {
                "name": "异步工具非阻塞前台交互",
                "passed": passed,
                "metrics": {
                    "foreground_ack_ms": round(ack_ms, 1),
                    "job_running_during_fg_chat": still_running_during_fg,
                    "foreground_chats_completed": fg_completed,
                    "final_job_status": done.status if done else "MISSING",
                },
            }
        finally:
            release.set()
            app.async_executor.shutdown(wait=True)


def exp_06_busy_steer_stale_version_guard() -> dict[str, Any]:
    """实验 6：Busy 运行中修改任务目标，验证旧版本不再产生新写操作。"""
    writes: list[str] = []
    router = EventRouter(
        on_user_message=lambda sid, text, ver: (time.sleep(0.06), f"{text}@v{ver}")[1],
        on_async_result=lambda sid, payload: writes.append(payload["job_id"]),
    )
    try:
        router.send_user_message("s_busy", "查广州天气并记待办", event_id="m1", wait=False)
        time.sleep(0.015)
        steer = router.steer_session("s_busy", "改成厦门", event_id="st1")
        stale = router.deliver_tool_completed("s_busy", job_id="job_gz_v1", task_version=1, event_id="d1")
        fresh = router.deliver_tool_completed("s_busy", job_id="job_xm_v2", task_version=2, event_id="d2")
        passed = (
            steer is not None
            and steer.task_version == 2
            and stale is not None
            and stale.disposition == "stale_archived"
            and fresh is not None
            and fresh.disposition == "delivered"
            and writes == ["job_xm_v2"]
        )
        return {
            "name": "Busy 改目标与旧版本写操作拦截",
            "passed": passed,
            "metrics": {
                "bumped_version": steer.task_version if steer else 0,
                "stale_v1_disposition": stale.disposition if stale else "none",
                "fresh_v2_disposition": fresh.disposition if fresh else "none",
                "stale_writes_executed": 0 if "job_gz_v1" not in writes else 1,
            },
        }
    finally:
        router.shutdown()


def exp_07_daily_review_scheduler() -> dict[str, Any]:
    """实验 7：每天早 9 点昨日复盘（当地时区窗口 + 宕机补跑 + 业务日幂等）。"""
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "mini_agent.db"
        archive = HistoryArchiveStore(db_path=db)
        archive.append(
            session_id="work",
            user_id="u1",
            message=Message(role="user", content="昨日完成了异步任务队列原型", turn_id=1, created_at="2026-12-17T06:00:00+00:00"),
        )
        archive.append(
            session_id="work",
            user_id="u1",
            message=Message(role="user", content="今日早上消息不应进入昨日复盘", turn_id=2, created_at="2026-12-18T00:30:00+00:00"),
        )
        sched = DailyReviewScheduler(db_path=db, history_store=archive)
        sched.register_task(
            ScheduledTaskConfig(
                task_id="daily_u1",
                user_id="u1",
                cron_expr="0 9 * * *",
                timezone="Asia/Shanghai",
                authorized_sessions=["work"],
            )
        )
        r1 = sched.poll_and_run_due(now_utc=datetime(2026, 12, 18, 1, 20, tzinfo=timezone.utc))
        r2 = sched.poll_and_run_due(now_utc=datetime(2026, 12, 18, 1, 25, tzinfo=timezone.utc))
        notifs = sched.list_notifications("u1")
        passed = (
            len(r1) == 1
            and r1[0].status == "succeeded"
            and "异步任务队列原型" in r1[0].summary_text
            and "今日早上消息" not in r1[0].summary_text
            and len(r2) == 1
            and r2[0].status == "already_executed"
            and len(notifs) == 1
        )
        return {
            "name": "定时复盘时区窗口与宕机补跑幂等",
            "passed": passed,
            "metrics": {
                "catchup_0920_status": r1[0].status if r1 else "none",
                "retry_0925_status": r2[0].status if r2 else "none",
                "notifications_sent": len(notifs),
            },
        }


def exp_08_context_assembly_scaling() -> dict[str, Any]:
    """实验 8：不同输入长度本地 Context 组装与预算控制耗时对照（离线微基准）。"""
    latencies: dict[str, float] = {}
    budget_respected = True
    for label, turns in (("short_10t", 10), ("medium_50t", 50), ("long_150t", 150)):
        samples: list[float] = []
        llm = ScriptedMockLLM([LLMResponse(content="ok")] * (turns + 5))
        app = AgentApp(llm=llm, max_turns=200, max_messages_before_compact=20, max_context_tokens=4000, keep_recent_turns=4)
        for i in range(turns):
            t0 = time.perf_counter()
            app.chat(label, f"第 {i+1} 轮性能测试内容：" + ("测试上下文" * 10))
            samples.append((time.perf_counter() - t0) * 1000)
        latencies[f"{label}_p95_ms"] = percentile(samples, 0.95)
        sess = app.session_manager.get_session(label)
        assert sess is not None
        if estimate_messages_tokens(sess.messages, summary=sess.summary) > 4000:
            budget_respected = False

    return {
        "name": "不同会话规模 Context 组装 P95 耗时与预算",
        "passed": budget_respected,
        "metrics": {**latencies, "budget_4000_respected": budget_respected},
    }


def exp_09_model_fault_resilience() -> dict[str, Any]:
    """实验 9：模型异常容错（429/503 重试、401 快速失败、length 截断、空正文）。"""
    client = OpenAICompatibleClient(
        api_key="offline-key",
        base_url="https://example.invalid/v1",
        model="offline",
        retry_backoff_sec=0,
    )

    def _ok_bytes() -> io.BytesIO:
        return io.BytesIO(json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}).encode())

    retry_ok = True
    for code, expected_calls in ((429, 2), (503, 2), (401, 1)):
        err = HTTPError("https://example.invalid", code, "err", {}, io.BytesIO(b"{}"))
        with patch("urllib.request.urlopen", side_effect=[err, _ok_bytes()]) as mock_open:
            res = AgentApp(client).chat("s", "hi")
        if mock_open.call_count != expected_calls:
            retry_ok = False
        if (expected_calls == 2 and res.status != "completed") or (expected_calls == 1 and res.status != "error"):
            retry_ok = False

    trunc_app = AgentApp(ScriptedMockLLM([{"choices": [{"message": {"role": "assistant", "content": "半句"}, "finish_reason": "length"}]}]))
    trunc_res = trunc_app.chat("s", "记住我喜欢简答")
    empty_res = AgentApp(ScriptedMockLLM([{"choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}]}])).chat("s", "hi")

    passed = (
        retry_ok
        and trunc_res.status == "incomplete"
        and not trunc_app.memory_manager.list_memories()
        and empty_res.status == "error"
    )
    return {
        "name": "模型异常容错（429/503/401/截断/空正文）",
        "passed": passed,
        "metrics": {
            "http_retry_policy_ok": retry_ok,
            "length_status": trunc_res.status,
            "empty_status": empty_res.status,
            "memory_polluted_on_error": bool(trunc_app.memory_manager.list_memories()),
        },
    }


def exp_10_dual_protocol_parity() -> dict[str, Any]:
    """实验 10：Anthropic Messages 与 OpenAI Chat Completions 内部语义 100% 一致。"""
    oai = OutputParser.parse_openai_response(
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "查天气",
                        "tool_calls": [
                            {"id": "t1", "type": "function", "function": {"name": "weather", "arguments": '{"city":"厦门"}'}}
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65},
        }
    )
    ant = AnthropicAdapter.parse_anthropic_response(
        {
            "stop_reason": "tool_use",
            "content": [
                {"type": "thinking", "thinking": "查天气"},
                {"type": "tool_use", "id": "t1", "name": "weather", "input": {"city": "厦门"}},
            ],
            "usage": {"input_tokens": 50, "output_tokens": 15},
        }
    )
    parity = (
        oai.thought == ant.thought
        and oai.finish_reason == ant.finish_reason
        and oai.usage.to_dict() == ant.usage.to_dict()
        and oai.tool_calls[0].id == ant.tool_calls[0].id
        and oai.tool_calls[0].name == ant.tool_calls[0].name
        and oai.tool_calls[0].arguments == ant.tool_calls[0].arguments
        and oai.tool_calls[0].parse_error == ant.tool_calls[0].parse_error
    )
    return {
        "name": "双协议解析契约一致性（Anthropic vs OpenAI）",
        "passed": parity,
        "metrics": {"semantic_parity": "100%" if parity else "mismatch"},
    }


def render_markdown_report(results: list[dict[str, Any]]) -> str:
    passed_cnt = sum(1 for r in results if r["passed"])
    total_cnt = len(results)
    failed_items = [
        (idx, r) for idx, r in enumerate(results, 1) if not r["passed"]
    ]
    summary_headline = (
        f"## 总览：{passed_cnt}/{total_cnt} 项实验全部通过"
        if passed_cnt == total_cnt
        else f"## 总览：{passed_cnt}/{total_cnt} 项通过，{len(failed_items)} 项未通过"
    )
    lines = [
        "# Mini-Agent 离线验收实验报告",
        "",
        f"> **实测环境**：`{platform.system()} {platform.release()}` · `Python {platform.python_version()}`  ",
        "> **运行命令**：`python benchmarks/run_benchmarks.py`  ",
        "> **边界声明**：以下全部指标均由本地离线脚本真实跑出（使用 `ScriptedMockLLM` / `RuleBasedDemoLLM`、本地 SQLite WAL 与模拟 HTTP 响应，无真实公网推理服务调用，因此延迟仅反映本地 Harness 开销而非远端 LLM TTFT；Exp 01 4/4 为预设定向检索条件下的冷存回查命中率）。",
        "",
        summary_headline,
        "",
        "| 编号 | 实验名称 | 状态 | 实测核心指标 |",
        "|---|---|---|---|",
    ]
    for idx, r in enumerate(results, 1):
        status = "PASS" if r["passed"] else "FAIL"
        metric_str = "; ".join(f"`{k}={v}`" for k, v in r["metrics"].items())
        lines.append(f"| Exp {idx:02d} | {r['name']} | **{status}** | {metric_str} |")

    lines.append("")
    if failed_items:
        lines.append("## 未通过项目明细")
        lines.append("")
        for idx, r in failed_items:
            lines.append(f"- **Exp {idx:02d} ({r['name']})**：`{r['metrics']}`")
        lines.append("")

    # 严格基于当次真实指标动态生成结论，杜绝硬编码“全部通过 / 0 丢失”造成报告自相矛盾
    lines.append("## 实测结果摘要（基于当次 JSON 指标自动生成）")
    lines.append("")
    e1 = results[0]["metrics"]
    e2 = results[1]["metrics"]
    e4 = results[3]["metrics"]
    e5 = results[4]["metrics"]
    e6 = results[5]["metrics"]
    e7 = results[6]["metrics"]
    e10 = results[9]["metrics"]
    lines.extend(
        [
            f"1. **200 轮长对话压缩与预设条件回查（Exp 01 · {'PASS' if results[0]['passed'] else 'FAIL'}）**：累计压缩 `{e1['compaction_count']}` 次，原始冷存 `{e1['archived_messages']}` 条、活跃窗口 `{e1['active_window_messages']}` 条（同口径估算压缩率 `{e1['compression_ratio']}`），预设条件事实命中 `{e1['fact_recall_rate']}`，工具配对完整率 `{e1['tool_pair_integrity']}`。",
            f"2. **10 窗口冷启动并发持久化（Exp 02 · {'PASS' if results[1]['passed'] else 'FAIL'}）**：并发 `{e2['concurrent_sessions']}` 会话，`errors={e2['errors']}`、`lost_writes={e2['lost_writes']}`、`crosstalk_count={e2['crosstalk_count']}`。",
            f"3. **崩溃恢复幂等与异步非阻塞（Exp 04 & Exp 05）**：崩溃恢复副作用计数 `{e4['side_effect_count']}`（重复写入 `{e4['duplicate_writes']}`）；异步工具后台保持 `RUNNING` 期间前台完成 `{e5['foreground_chats_completed']}` 轮对话，受理耗时 `{e5['foreground_ack_ms']}ms`，最终作业状态 `{e5['final_job_status']}`。",
            f"4. **Busy 版本拦截、定时复盘与双协议契约（Exp 06 / 07 / 10）**：旧版本结果处置 `{e6['stale_v1_disposition']}`（脏写 `{e6['stale_writes_executed']}`）；定时复盘 09:20 补跑 `{e7['catchup_0920_status']}`、09:25 幂等 `{e7['retry_0925_status']}`、通知 `{e7['notifications_sent']}` 条；离线双协议契约一致率 `{e10['semantic_parity']}`。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    runners = [
        exp_01_200_turn_long_conversation,
        exp_02_ten_session_concurrency,
        exp_03_memory_conflict_and_forget,
        exp_04_tool_idempotency_and_crash_recovery,
        exp_05_async_tool_non_blocking,
        exp_06_busy_steer_stale_version_guard,
        exp_07_daily_review_scheduler,
        exp_08_context_assembly_scaling,
        exp_09_model_fault_resilience,
        exp_10_dual_protocol_parity,
    ]
    results = [fn() for fn in runners]

    docs_dir = _ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "benchmark_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md = render_markdown_report(results)
    (docs_dir / "evaluation.md").write_text(md, encoding="utf-8")
    print(md)
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
