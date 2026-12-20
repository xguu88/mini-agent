"""
Phase 2 集成与边界测试用例：
覆盖多窗口 Session 隔离与持久化、纯对话追问、带工具追问、最大轮次限制、
Context 自动压缩与协议完整性（不拆散 tool_call / tool_result）、旧工具输出精简、
Memory 召回时机与 KV Cache 友好放置，以及 Trace 日志落盘。
"""

from __future__ import annotations

import json

from mini_agent.app import AgentApp
from mini_agent.context.manager import ContextManager
from mini_agent.llm.base import LLMTimeoutError
from mini_agent.llm.mock_client import ScriptedMockLLM
from mini_agent.observability.tracer import ExecutionTracer
from mini_agent.types import LLMResponse, Message, SessionState, TokenUsage, ToolCall


# =============================================================================
# 1. 多窗口 Session 隔离、随时切换续聊 & 落盘持久化恢复
# =============================================================================


class TestMultiSessionIsolation:
    def test_two_windows_weather_and_weekly_report_fully_isolated(self, tmp_path):
        """
        完整复现笔试题核心场景：
        - 用户 A 窗口 1：查广州天气 + 记带伞待办
        - 用户 A 窗口 2：写周报 + 记交周报待办
        - 随时切回窗口 1 / 窗口 2 续聊，对话历史和待办列表完全互不干扰
        - 重启应用（新 AgentApp 实例加载同 data_dir）后状态完好恢复
        """
        llm = ScriptedMockLLM(
            [
                # --- 窗口 1 第 1 轮：查天气 -> 记待办 -> 回复 ---
                LLMResponse(
                    thought="先查广州天气",
                    tool_calls=[ToolCall(id="w1_c1", name="weather", arguments={"city": "广州"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    thought="有阵雨，添加带伞待办",
                    tool_calls=[
                        ToolCall(
                            id="w1_c2",
                            name="todo",
                            arguments={"action": "add", "title": "出门带伞", "priority": "high"},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="广州今天有阵雨，已帮你记下待办：出门带伞。"),
                # --- 窗口 2 第 1 轮：搜周报模板 -> 记周报待办 -> 回复 ---
                LLMResponse(
                    thought="先搜索研发周报模板",
                    tool_calls=[ToolCall(id="w2_c1", name="search", arguments={"query": "周报模板"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    thought="添加写周报待办",
                    tool_calls=[
                        ToolCall(
                            id="w2_c2",
                            name="todo",
                            arguments={"action": "add", "title": "周五18点前发研发周报"},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="已参考研发周报模板给出框架，并记下待办：周五18点前发研发周报。"),
                # --- 切回窗口 1 第 2 轮（纯对话追问） ---
                LLMResponse(content="刚才查到广州温度是 18~24°C，穿薄外套配雨伞最合适。"),
                # --- 切回窗口 2 第 2 轮（带工具追问：查看当前窗口待办） ---
                LLMResponse(
                    tool_calls=[ToolCall(id="w2_c3", name="todo", arguments={"action": "list"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="你当前周报窗口下只有 1 条待办：周五18点前发研发周报。"),
            ]
        )

        app = AgentApp(llm=llm, data_dir=tmp_path)

        r1 = app.chat("user_a:window_1", "帮我查广州天气并记个带伞待办", user_id="user_a", title="天气出行")
        r2 = app.chat("user_a:window_2", "帮我准备研发周报并记个待办", user_id="user_a", title="周报助手")
        r1_follow = app.chat("user_a:window_1", "那我今天穿什么衣服合适？", user_id="user_a")
        r2_follow = app.chat("user_a:window_2", "列出我这个窗口目前的待办", user_id="user_a")

        assert r1.status == "completed"
        assert r2.status == "completed"
        assert r1_follow.status == "completed"
        assert r2_follow.status == "completed"

        # 断言 1：窗口 1 第 2 轮发给 LLM 的上下文包含广州天气，但绝不包含“周报”
        win1_follow_msgs = llm.call_history[6]["messages"]
        win1_blob = json.dumps(win1_follow_msgs, ensure_ascii=False)
        assert "广州" in win1_blob
        assert "周报" not in win1_blob

        # 断言 2：窗口 2 第 2 轮查待办返回的 tool 结果仅含周报待办，绝不含“带伞”
        win2_after_tool_msgs = llm.call_history[8]["messages"]
        win2_blob = json.dumps(win2_after_tool_msgs, ensure_ascii=False)
        assert "研发周报" in win2_blob
        assert "带伞" not in win2_blob

        # 断言 3：持久化重启恢复测试
        reloaded_app = AgentApp(llm=ScriptedMockLLM([LLMResponse(content="重启后依然记得广州天气")]), data_dir=tmp_path)
        s1_reloaded = reloaded_app.session_manager.get_session("user_a:window_1")
        s2_reloaded = reloaded_app.session_manager.get_session("user_a:window_2")
        assert s1_reloaded is not None and s1_reloaded.turn_count == 2
        assert s2_reloaded is not None and s2_reloaded.turn_count == 2
        assert len(reloaded_app.get_todos("user_a:window_1")) == 1
        assert reloaded_app.get_todos("user_a:window_1")[0].title == "出门带伞"
        assert len(reloaded_app.get_todos("user_a:window_2")) == 1
        assert "周报" in reloaded_app.get_todos("user_a:window_2")[0].title


# =============================================================================
# 2. 追问场景测试（纯对话追问 + 带着工具的追问）
# =============================================================================


class TestFollowUpConversations:
    def test_pure_dialogue_followup_and_thought_not_leaked_to_next_turn(self):
        llm = ScriptedMockLLM(
            [
                LLMResponse(
                    thought="内部敏感思考链_不应塞回下一轮",
                    content="ReAct 是一种将推理与行动交替结合的 Agent 范式。",
                ),
                LLMResponse(content="和 Plan-and-Execute 相比，ReAct 更适合动态探索型任务。"),
            ]
        )
        app = AgentApp(llm=llm)
        app.chat("s_chat", "什么是 ReAct？")
        res = app.chat("s_chat", "那它和 Plan-and-Execute 比有什么区别？")

        assert res.status == "completed"
        second_turn_msgs = llm.call_history[1]["messages"]
        blob = json.dumps(second_turn_msgs, ensure_ascii=False)
        # 保留了第一轮问答内容
        assert "什么是 ReAct" in blob
        assert "推理与行动" in blob
        # 早期轮次的内部 thought 被剥离，避免污染上下文
        assert "内部敏感思考链_不应塞回下一轮" not in blob

    def test_tool_assisted_followup_preserves_previous_tool_context(self):
        llm = ScriptedMockLLM(
            [
                # Turn 1: 算单价总和
                LLMResponse(
                    tool_calls=[ToolCall(id="c1", name="calculator", arguments={"expression": "35 * 4"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="35 * 4 等于 140 元。"),
                # Turn 2: 带着工具追问（打八折并记账待办）
                LLMResponse(
                    tool_calls=[
                        ToolCall(id="c2", name="calculator", arguments={"expression": "140 * 0.8"}),
                        ToolCall(id="c3", name="todo", arguments={"action": "add", "title": "报销差旅费 112 元"}),
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="打八折后是 112 元，已为你记下报销待办。"),
            ]
        )
        app = AgentApp(llm=llm)
        app.chat("s_tool_follow", "帮我算一下 4 趟打车每趟 35 元一共多少钱")
        res2 = app.chat("s_tool_follow", "如果公司报销八折是多少？顺便帮我记个报销待办")

        assert res2.status == "completed"
        assert len(res2.steps) == 2
        assert "112" in res2.final_answer
        # 验证 Turn 2 发给 LLM 时仍然能看到 Turn 1 的 calculator 结果 140
        turn2_first_call = json.dumps(llm.call_history[2]["messages"], ensure_ascii=False)
        assert "140" in turn2_first_call
        assert len(app.get_todos("s_tool_follow")) == 1


# =============================================================================
# 3. Context 压缩、工具对完整性、微压缩与最大轮次限制
# =============================================================================


class TestContextManagementAndCompaction:
    def test_max_turns_limit_blocks_excess_turns(self):
        llm = ScriptedMockLLM([LLMResponse(content="ok1"), LLMResponse(content="ok2")])
        app = AgentApp(llm=llm, max_turns=2)

        assert app.chat("s_limit", "第 1 轮").status == "completed"
        assert app.chat("s_limit", "第 2 轮").status == "completed"
        r3 = app.chat("s_limit", "第 3 轮应该被拦住")
        assert r3.status == "max_turns_reached"
        assert "最大对话轮次" in r3.final_answer

    def test_compaction_preserves_tool_call_pairs_and_summary(self):
        """
        核心协议不变量验证：
        在多轮包含工具调用的对话触发自动压缩后：
        1. `session.summary` 非空且保留了被折叠的早期轮次信息；
        2. 保留下来的 `session.messages` 严格按完整轮次保留，不出现任何悬空 `tool` 消息
           或缺少对应 `tool` 返回的 `assistant(tool_calls)`！
        """
        responses = []
        for i in range(1, 7):
            responses.append(
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id=f"calc_{i}",
                            name="calculator",
                            arguments={"expression": f"{i} * 10"},
                        )
                    ],
                    finish_reason="tool_calls",
                )
            )
            responses.append(LLMResponse(content=f"第 {i} 轮计算结果是 {i * 10}。"))

        llm = ScriptedMockLLM(responses)
        # 设置较低的压缩阈值，确保在第 4~6 轮必然触发自动压缩（同时预留系统提示+4个工具Schema的基础预算）
        app = AgentApp(
            llm=llm,
            max_messages_before_compact=10,
            max_context_tokens=1800,
            keep_recent_turns=2,
            use_llm_summary=False,
        )

        compacted_any = False
        for i in range(1, 7):
            res = app.chat("s_compact", f"请帮我算第 {i} 轮：{i} 乘以 10 等于多少？")
            assert res.status == "completed"
            compacted_any = compacted_any or res.compacted

        assert compacted_any is True
        session = app.session_manager.get_session("s_compact")
        assert session is not None
        assert session.compaction_count >= 1
        assert session.summary.strip() != ""
        assert "第 1 轮" in session.summary or "10" in session.summary

        # 严格校验最终发给 LLM 的消息协议完整性：
        # 1) 每条 tool 消息必须紧跟在声明了该 tool_call_id 的 assistant 之后
        # 2) 不存在任何孤儿 tool 消息
        last_sent = llm.call_history[-1]["messages"]
        assert any("<conversation_summary>" in m["content"] for m in last_sent if m["role"] == "system")

        expected_tool_ids: set[str] = set()
        for msg in last_sent:
            if msg["role"] == "assistant" and msg.get("tool_calls"):
                assert not expected_tool_ids, "前一次 tool_calls 未配齐就出现了新 assistant"
                expected_tool_ids = {tc["id"] for tc in msg["tool_calls"]}
            elif msg["role"] == "tool":
                tid = msg["tool_call_id"]
                assert tid in expected_tool_ids, f"出现未配对的孤儿 tool 消息: {tid}"
                expected_tool_ids.remove(tid)
            else:
                assert not expected_tool_ids, f"在 tool_calls 配齐前出现了 {msg['role']} 消息"
        assert not expected_tool_ids

    def test_llm_summary_fallback_to_rule_summary_on_error(self):
        cm = ContextManager(
            max_messages_before_compact=4,
            keep_recent_turns=1,
            use_llm_summary=True,
        )
        session = SessionState(session_id="s_fb")
        session.messages = [
            Message(role="user", content="我计划周末去厦门出差", turn_id=1),
            Message(role="assistant", content="好的，厦门周末天气多云转晴。", turn_id=1),
            Message(role="user", content="顺便帮我算一下预算", turn_id=2),
            Message(role="assistant", content="预算约 2000 元。", turn_id=2),
            Message(role="user", content="最新一轮问题", turn_id=3),
            Message(role="assistant", content="最新一轮回答", turn_id=3),
        ]
        # 模拟摘要调用超时，应无缝降级为规则摘要而不抛错
        failing_llm = ScriptedMockLLM([LLMTimeoutError("摘要超时")])
        compacted = cm.maybe_compact(session, llm=failing_llm)
        assert compacted is True
        assert "厦门" in session.summary
        assert len(session.messages) == 2  # 保留最近 1 轮完整对话

    def test_old_tool_output_micro_compaction(self):
        """验证早于最近 2 轮的超大工具输出会被精简，而最近 2 轮保持原样。"""
        cm = ContextManager(old_tool_output_limit=80)
        long_output = "A" * 500
        recent_output = "B" * 500
        session = SessionState(
            session_id="s_micro",
            messages=[
                # Turn 1（较早，应被精简）
                Message(role="user", content="u1", turn_id=1),
                Message(role="assistant", tool_calls=[ToolCall(id="t1", name="search", arguments={"query": "x"})], turn_id=1),
                Message(role="tool", content=long_output, tool_call_id="t1", name="search", turn_id=1),
                Message(role="assistant", content="a1", turn_id=1),
                # Turn 2（最近第 2 轮，原样保留）
                Message(role="user", content="u2", turn_id=2),
                Message(role="assistant", content="a2", turn_id=2),
                # Turn 3（最新轮，原样保留）
                Message(role="user", content="u3", turn_id=3),
                Message(role="assistant", tool_calls=[ToolCall(id="t3", name="search", arguments={"query": "y"})], turn_id=3),
                Message(role="tool", content=recent_output, tool_call_id="t3", name="search", turn_id=3),
            ],
        )
        built = cm.build_llm_messages(session, system_prompt="SYS")
        tool_msgs = [m for m in built if m["role"] == "tool"]
        assert "历史工具输出已精简" in tool_msgs[0]["content"]
        assert tool_msgs[1]["content"] == recent_output


# =============================================================================
# 4. Memory 召回时机、作用域隔离与 KV Cache 友好放置测试
# =============================================================================


class TestMemoryRecallAndPlacement:
    def test_memory_recall_isolation_and_kv_cache_friendly_placement(self):
        llm = ScriptedMockLLM(
            [
                LLMResponse(content="好的，我会记住你的周报格式偏好。"),
                LLMResponse(content="已按 Markdown 表格格式为你生成周报。"),
                LLMResponse(content="这是窗口 2 的普通回复。"),
            ]
        )
        app = AgentApp(llm=llm, system_prompt="STATIC_SYSTEM_PROMPT")

        # 窗口 1 第 1 轮：用户声明偏好（自动写入 session 级记忆）
        app.chat("win_1", "请记住我写周报偏好使用 Markdown 表格格式", user_id="u1")

        # 窗口 1 第 2 轮：提到“周报”，应召回刚才的偏好记忆
        r_recall = app.chat("win_1", "帮我起草本周周报", user_id="u1")
        assert len(r_recall.recalled_memories) == 1
        assert "Markdown" in r_recall.recalled_memories[0]

        # 关键检查：静态 System Prompt（第 0 条）完全未被篡改（保护 KV Cache 前缀！）
        sent_msgs = llm.call_history[1]["messages"]
        assert sent_msgs[0] == {"role": "system", "content": "STATIC_SYSTEM_PROMPT"}
        # 召回记忆应放置在当前最新一条 user 消息处
        assert "<recalled_memory>" in sent_msgs[-1]["content"]
        assert "Markdown" in sent_msgs[-1]["content"]

        # 窗口 2：同用户但不同窗口，session 级记忆不应串台
        r_win2 = app.chat("win_2", "帮我写周报", user_id="u1")
        assert r_win2.recalled_memories == []

    def test_user_scope_memory_can_be_shared_across_sessions(self):
        llm = ScriptedMockLLM([LLMResponse(content="你好小明！")])
        app = AgentApp(llm=llm)
        app.memory_manager.add_memory(
            "用户叫小明，喜欢简洁直接的回答风格",
            user_id="u1",
            scope="user",
        )
        r = app.chat("brand_new_window", "小明风格打个招呼", user_id="u1")
        assert len(r.recalled_memories) == 1
        assert "小明" in r.recalled_memories[0]


# =============================================================================
# 5. Trace 可观测性与 JSONL 落盘测试
# =============================================================================


class TestObservabilityTrace:
    def test_trace_records_jsonl_and_formats_cleanly(self, tmp_path):
        llm = ScriptedMockLLM(
            [
                LLMResponse(
                    thought="计算 6 * 7",
                    tool_calls=[ToolCall(id="c1", name="calculator", arguments={"expression": "6 * 7"})],
                    finish_reason="tool_calls",
                    usage=TokenUsage(40, 15, 55),
                ),
                LLMResponse(
                    content="6 乘以 7 等于 42。",
                    usage=TokenUsage(60, 10, 70),
                ),
            ]
        )
        app = AgentApp(llm=llm, data_dir=tmp_path)
        res = app.chat("s_trace", "6 乘以 7 是多少？")

        trace_file = tmp_path / "traces.jsonl"
        assert trace_file.is_file()
        lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        logged = json.loads(lines[0])
        assert logged["run_id"] == res.run_id
        assert logged["session_id"] == "s_trace"
        assert logged["total_usage"]["total_tokens"] == 125
        assert logged["steps"][0]["tool_calls"][0]["name"] == "calculator"
        assert logged["steps"][0]["tool_results"][0]["success"] is True

        formatted = ExecutionTracer.format_run(res)
        assert "calculator" in formatted
        assert "completed" in formatted
