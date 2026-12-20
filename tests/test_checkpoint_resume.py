"""
每轮 / 每步 Checkpoint 落盘与异常中断续跑专项测试。

覆盖核心场景：
1. 正常轮次自动记录 turn_start -> step_end -> turn_end(completed) 完整生命周期检查点；
2. Step 2 LLM 异常中断后跨实例重启 resume_session()：剥离临时报错、跳过已完成工具直接从 Step 2 收口，且冷存无重复；
3. 工具落盘后硬崩溃（未到 step_end）+ 重启后模型生成全新随机 tool_call_id：依赖稳定 op_key 仍 0 重复副作用；
4. Step 1 LLM 失败回滚后，通过 resume_session() 自动用原输入干净重跑；
5. max_steps_reached 步数耗尽中断后，通过 resume_session(extra_steps=...) 从下一步继续收口；
6. finish_reason="length" 截断中断后，通过 resume_session() 从被截断步重试并完成；
7. 跨用户越权续跑拦截（PermissionError）、无断点报错（ValueError）及新对话自然覆盖旧中断态。
"""

from __future__ import annotations

import pytest

from mini_agent.app import AgentApp
from mini_agent.llm.base import LLMTimeoutError
from mini_agent.llm.mock_client import ScriptedMockLLM
from mini_agent.types import LLMResponse, ToolCall


class TestCheckpointAndResume:
    def test_normal_turn_records_lifecycle_checkpoints_and_closes(self, tmp_path):
        llm = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[ToolCall(id="c1", name="calculator", arguments={"expression": "6 * 7"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="结果是 42。"),
            ]
        )
        app = AgentApp(llm=llm, data_dir=tmp_path)
        res = app.chat("s_ok", "算一下 6 * 7")
        assert res.status == "completed"
        assert app.can_resume("s_ok") is False

        turn_ckpts = app.list_checkpoints("s_ok", turn_only=True)
        phases = [c.phase for c in turn_ckpts]
        assert phases == ["turn_start", "step_end", "turn_end"]
        assert turn_ckpts[-1].status == "completed"
        assert turn_ckpts[-1].payload["turn_id"] == 1
        assert turn_ckpts[-1].payload["final_step"] == 2

    def test_resume_after_step2_llm_failure_skips_completed_tool_and_restores_clean_history(self, tmp_path):
        llm1 = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(id="c1", name="todo", arguments={"action": "add", "title": "提交发版单"})
                    ],
                    finish_reason="tool_calls",
                ),
                LLMTimeoutError("第 2 步总结超时"),
            ]
        )
        app1 = AgentApp(llm=llm1, data_dir=tmp_path)
        r1 = app1.chat("s_step2", "帮我加个提交发版单的待办", user_id="user_a")
        assert r1.status == "error"
        assert len(app1.get_todos("s_step2")) == 1
        assert app1.can_resume("s_step2") is True

        ckpt = app1.get_resumable_checkpoint("s_step2")
        assert ckpt is not None
        assert ckpt.phase == "turn_interrupted"
        assert ckpt.payload["next_step_index"] == 2
        assert ckpt.payload["rolled_back"] is False

        # 模拟进程重启：新建 AgentApp 挂载同一 SQLite 目录，从 Step 2 原地续跑
        llm2 = ScriptedMockLLM([LLMResponse(content="已帮你添加待办：提交发版单。")])
        app2 = AgentApp(llm=llm2, data_dir=tmp_path)
        assert app2.can_resume("s_step2") is True

        r2 = app2.resume_session("s_step2", user_id="user_a")
        assert r2.status == "completed"
        assert "提交发版单" in r2.final_answer
        # 仅调用了 1 次 LLM（直接从 Step 2 总结），且未重复执行 Step 1 的 todo.add
        assert len(llm2.call_history) == 1
        assert len(r2.steps) == 1 and r2.steps[0].step_index == 2
        assert len(app2.get_todos("s_step2")) == 1
        assert app2.can_resume("s_step2") is False

        # 校验最终会话消息序列干净，不含中断时的降级报错文案
        sess = app2.session_manager.get_session("s_step2", user_id="user_a")
        assert sess is not None
        assert sess.turn_count == 1
        assert [m.role for m in sess.messages] == ["user", "assistant", "tool", "assistant"]
        assert "总结时失败" not in sess.messages[-1].content

        # 校验冷存归档已同步替换为最终干净的 4 条消息，无重复记录
        archived = app2.history_archive.search_history(session_id="s_step2", start_turn=1, end_turn=1, top_k=20)
        assert [m.role for m in archived] == ["user", "assistant", "tool", "assistant"]

    def test_resume_after_hard_crash_with_new_random_tool_call_id_is_idempotent(self, tmp_path):
        """
        模拟真实大模型场景下的硬崩溃：
        1) todo.add 同事务落盘 todos + post_tool 检查点；
        2) 在尚未落盘 step_end 且未 save_session 时进程崩溃（用仅有 turn_start + post_tool 模拟）；
        3) 重启后真实模型对同一工具生成了全新随机 tool_call_id；
        4) resume_session() 命中稳定 op_key，直接复用历史结果，0 重复写入！
        """
        llm1 = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(id="call_old_111", name="todo", arguments={"action": "add", "title": "唯一写库任务"})
                    ],
                    finish_reason="tool_calls",
                ),
                RuntimeError("Step 2 崩溃"),
            ]
        )
        app1 = AgentApp(llm=llm1, data_dir=tmp_path)
        sess = app1.session_manager.get_or_create_session("s_hard", user_id="user_a")
        # 直接运行 runtime（不调用 save_session）并在执行完后手动裁剪掉 step_end 与 turn_interrupted
        # 以精确构造“todo.add 刚落盘完但 step_end 尚未落盘进程就被 kill”的极端现场
        app1.runtime.run("记个唯一写库任务", session=sess)
        assert len(app1.get_todos("s_hard")) == 1

        from mini_agent.storage import open_sqlite

        with open_sqlite(tmp_path / "mini_agent.db") as conn:
            with conn:
                conn.execute(
                    "DELETE FROM checkpoints WHERE session_id = ? AND phase IN ('step_end', 'turn_interrupted')",
                    ("s_hard",),
                )

        # 重启后仅剩 turn_start + post_tool；模型返回全新随机 call_id="call_brand_new_999"
        llm2 = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="call_brand_new_999",
                            name="todo",
                            arguments={"action": "add", "title": "唯一写库任务"},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="续跑完成，任务已确认存在。"),
            ]
        )
        app2 = AgentApp(llm=llm2, data_dir=tmp_path)
        ckpt = app2.get_resumable_checkpoint("s_hard")
        assert ckpt is not None and ckpt.phase == "turn_start"

        res = app2.resume_session("s_hard", user_id="user_a")
        assert res.status == "completed"
        # 即使 call_id 换了新随机值，稳定 op_key 依然命中幂等检查点，待办数量严格为 1！
        assert len(app2.get_todos("s_hard")) == 1
        assert app2.can_resume("s_hard") is False

    def test_resume_after_step1_rollback_reruns_saved_user_input(self, tmp_path):
        llm1 = ScriptedMockLLM([LLMTimeoutError("Step 1 首次连接超时")])
        app1 = AgentApp(llm=llm1, data_dir=tmp_path)
        r1 = app1.chat("s_step1", "解释什么是 WAL 模式", user_id="user_a")
        assert r1.status == "error"

        # Step 1 失败保持原有干净回滚语义
        sess = app1.session_manager.get_session("s_step1", user_id="user_a")
        assert sess is not None and sess.turn_count == 0 and len(sess.messages) == 0
        assert app1.can_resume("s_step1") is True

        # 重启后直接调 resume_session 即可自动用原输入重新跑完
        llm2 = ScriptedMockLLM([LLMResponse(content="WAL 是预写式日志，支持读写并发。")])
        app2 = AgentApp(llm=llm2, data_dir=tmp_path)
        r2 = app2.resume_session("s_step1", user_id="user_a")
        assert r2.status == "completed"
        assert "WAL" in r2.final_answer
        assert r2.turn_id == 1
        assert app2.can_resume("s_step1") is False

    def test_resume_after_max_steps_reached_continues_from_next_step(self, tmp_path):
        llm1 = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[ToolCall(id="w1", name="weather", arguments={"city": "广州"})],
                    finish_reason="tool_calls",
                ),
            ]
        )
        # 故意限制 max_steps=1，让第 1 步查完天气后触达步数上限中断
        app1 = AgentApp(llm=llm1, data_dir=tmp_path, max_steps=1)
        r1 = app1.chat("s_max", "查一下广州天气并告诉我", user_id="user_a")
        assert r1.status == "max_steps_reached"
        assert app1.can_resume("s_max") is True

        # 续跑时从 Step 2 继续，无需重查天气直接汇总答案
        llm2 = ScriptedMockLLM([LLMResponse(content="广州今天阵雨转阴，18~24°C，建议带伞。")])
        app2 = AgentApp(llm=llm2, data_dir=tmp_path, max_steps=1)
        r2 = app2.resume_session("s_max", user_id="user_a", extra_steps=2)
        assert r2.status == "completed"
        assert len(r2.steps) == 1 and r2.steps[0].step_index == 2
        assert "带伞" in r2.final_answer
        assert app2.can_resume("s_max") is False

    def test_resume_after_length_truncation_retries_truncated_step(self, tmp_path):
        llm1 = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[ToolCall(id="c1", name="calculator", arguments={"expression": "12 * 12"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="计算结果是 14...", finish_reason="length"),
            ]
        )
        app1 = AgentApp(llm=llm1, data_dir=tmp_path)
        r1 = app1.chat("s_len", "算 12 * 12", user_id="user_a")
        assert r1.status == "incomplete"
        assert app1.can_resume("s_len") is True

        llm2 = ScriptedMockLLM([LLMResponse(content="计算结果是 144。", finish_reason="stop")])
        app2 = AgentApp(llm=llm2, data_dir=tmp_path)
        r2 = app2.resume_session("s_len", user_id="user_a")
        assert r2.status == "completed"
        assert "144" in r2.final_answer
        assert len(r2.steps) == 1 and r2.steps[0].step_index == 2
        assert app2.can_resume("s_len") is False

    def test_resume_security_and_new_chat_supersedes_old_interrupt(self, tmp_path):
        llm = ScriptedMockLLM(
            [
                LLMTimeoutError("首次超时"),
                LLMResponse(content="新一轮正常回复"),
            ]
        )
        app = AgentApp(llm=llm, data_dir=tmp_path)
        app.chat("s_sec", "你好", user_id="user_a")
        assert app.can_resume("s_sec") is True

        # 跨用户越权续跑必须被拒绝
        with pytest.raises(PermissionError):
            app.resume_session("s_sec", user_id="user_b")

        # 如果用户选择直接发起新对话并正常完成，自动覆盖旧中断态，不再提示可续跑
        r_new = app.chat("s_sec", "重新问个问题", user_id="user_a")
        assert r_new.status == "completed"
        assert app.can_resume("s_sec") is False

        with pytest.raises(ValueError, match="没有可续跑"):
            app.resume_session("s_sec", user_id="user_a")
