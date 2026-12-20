"""
Phase 3 健壮性与 Demo 端到端测试：
1. Step 1 LLM 失败时干净回滚（不残留悬空 user 消息、turn_count 不递增）
2. Step 2（已执行工具后）LLM 失败时补齐 assistant 错误说明（维持消息协议合法，不丢失工具记录）
3. `RuleBasedDemoLLM` 本地无 API Key 演示全流程（窗口 1 查天气记待办 + 窗口 2 写周报记待办 + 计算器）
"""

from __future__ import annotations

from mini_agent.app import AgentApp
from mini_agent.llm.base import LLMTimeoutError
from mini_agent.llm.mock_client import RuleBasedDemoLLM, ScriptedMockLLM
from mini_agent.types import LLMResponse, ToolCall


class TestMidTurnResilience:
    def test_step1_llm_failure_rolls_back_cleanly(self):
        llm = ScriptedMockLLM(
            [
                LLMTimeoutError("首次请求超时"),
                LLMResponse(content="重试后成功回复"),
            ]
        )
        app = AgentApp(llm=llm)

        r1 = app.chat("s_retry", "帮我总结今天新闻")
        assert r1.status == "error"
        sess = app.session_manager.get_session("s_retry")
        assert sess is not None
        # Step 1 失败已干净回滚，不残留孤立 user 消息，轮次计数归 0
        assert sess.turn_count == 0
        assert len(sess.messages) == 0

        # 用户再次发送不会出现两条连续 user 消息
        r2 = app.chat("s_retry", "帮我总结今天新闻")
        assert r2.status == "completed"
        assert sess.turn_count == 1
        assert [m.role for m in sess.messages] == ["user", "assistant"]

    def test_step2_llm_failure_after_tool_keeps_valid_message_sequence(self):
        llm = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(id="c1", name="todo", arguments={"action": "add", "title": "提交代码"})
                    ],
                    finish_reason="tool_calls",
                ),
                LLMTimeoutError("第 2 步总结超时"),
                LLMResponse(content="下一轮正常继续对话"),
            ]
        )
        app = AgentApp(llm=llm)

        r1 = app.chat("s_mid", "帮我记个提交代码的待办")
        assert r1.status == "error"
        sess = app.session_manager.get_session("s_mid")
        assert sess is not None
        # 副作用（todo）已经执行，历史消息序列必须以 assistant 结尾，保持协议合法
        assert [m.role for m in sess.messages] == ["user", "assistant", "tool", "assistant"]
        assert len(app.get_todos("s_mid")) == 1

        # 下一轮对话可以无缝接续
        r2 = app.chat("s_mid", "谢谢，还有别的吗？")
        assert r2.status == "completed"


class TestDemoEndToEnd:
    def test_demo_llm_multi_window_workflow(self, tmp_path):
        app = AgentApp(llm=RuleBasedDemoLLM(), data_dir=tmp_path)

        r1 = app.chat("window_1", "帮我查一下广州天气并记个待办", user_id="user_a")
        r2 = app.chat("window_2", "帮我写周报并记个待办", user_id="user_a")
        r3 = app.chat("window_1", "帮我算一下 (18 + 24) / 2", user_id="user_a")

        assert r1.status == "completed"
        assert "广州" in r1.final_answer
        assert r2.status == "completed"
        assert "周报" in r2.final_answer
        assert r3.status == "completed"
        assert "21" in r3.final_answer

        # 校验两个窗口待办完全隔离
        todos_w1 = app.get_todos("window_1")
        todos_w2 = app.get_todos("window_2")
        assert len(todos_w1) == 1 and "广州" in todos_w1[0].title and "雨伞" in todos_w1[0].title
        assert len(todos_w2) == 1 and "周报" in todos_w2[0].title

    def test_history_driven_followup_across_two_windows(self, tmp_path):
        """
        动态回调追问测试：
        窗口 1 算 35*4 (=140)，窗口 2 算 50*3 (=150)；
        切回窗口 1 追问“打八折后记成报销待办”得到 112；
        切回窗口 2 追问同一句得到 120；重启后两个窗口待办与数值各自隔离。
        """
        app = AgentApp(llm=RuleBasedDemoLLM(), data_dir=tmp_path)
        app.chat("win_a", "先算 35*4", user_id="u1")
        app.chat("win_b", "先算 50*3", user_id="u1")

        r_a = app.chat("win_a", "打八折后记成报销待办", user_id="u1")
        r_b = app.chat("win_b", "打八折后记成报销待办", user_id="u1")
        assert "112" in r_a.final_answer
        assert "120" in r_b.final_answer

        reloaded = AgentApp(llm=RuleBasedDemoLLM(), data_dir=tmp_path)
        assert "112" in reloaded.get_todos("win_a")[0].title
        assert "120" in reloaded.get_todos("win_b")[0].title

    def test_memory_supersede_and_forget(self, tmp_path):
        """验证偏好更新会覆盖旧值，明确遗忘会删除记录，疑问句绝不入库。"""
        llm = ScriptedMockLLM(
            [
                LLMResponse(content="收到1"),
                LLMResponse(content="收到2"),
                LLMResponse(content="已遗忘"),
                LLMResponse(content="不知道"),
            ]
        )
        app = AgentApp(llm=llm, data_dir=tmp_path)
        app.chat("w", "我喜欢简洁")
        app.chat("w", "我喜欢详细")
        mems = app.memory_manager.list_memories(session_id="w")
        assert len(mems) == 1 and "详细" in mems[0].content

        app.chat("w", "不要记住我喜欢详细")
        assert app.memory_manager.list_memories(session_id="w") == []

        app.chat("w", "我叫什么名字？")
        assert app.memory_manager.list_memories(session_id="w") == []
