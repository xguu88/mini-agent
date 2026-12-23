"""
经验归档（情景记忆）与可复用 Skill 渐进式学习专项测试。

覆盖核心设计点：
1. 归档门控：纯闲聊与失败轮次跳过，不产生噪声；默认关闭开关不影响最小运行路径；
2. 后台异步 LLM 提炼：不阻塞前台对话返回，落库 episodic 记忆 + candidate Skill；
3. 自修复轨迹优先：先报错后自修复成功时自动提取 pitfalls，赋予更高情景记忆权重（LLM 失败时安全降级规则）；
4. 作用域隔离：按 user_id 跨窗口共享（window_1 学 -> window_2 用），跨用户严格隔离；
5. 渐进式调用与晋升：skill_search 仅返回目录（不改 System Prompt），skill_get 返回完整步骤，复用成功后 candidate -> active；
6. 相似场景去重合并：不重复新建 Skill，合并 pitfalls 并累加 success_count；
7. 延迟负面反馈（“不对/错了/重来”）：自动降权上一轮刚归档的情景记忆并下线错误候选 Skill；
8. 失败率下线与安全脱敏：调用 Skill 后失败率过高自动 deprecated；密钥/密码/本机路径强制清洗。
"""

from __future__ import annotations

import json
import threading
import time

from mini_agent.app import AgentApp
from mini_agent.llm.base import LLMTimeoutError
from mini_agent.llm.mock_client import ScriptedMockLLM
from mini_agent.memory.skills import sanitize_skill_text
from mini_agent.types import LLMResponse, ToolCall


class TestSkillLearningAndEpisodicArchive:
    def test_filter_skips_plain_chat_and_failed_turns_and_respects_default_switch(self, tmp_path):
        # 1) 默认模式（enable_skill_learning=False）不注册 skill 工具也不自动学习
        default_app = AgentApp(
            llm=ScriptedMockLLM([LLMResponse(content="你好")]),
            data_dir=tmp_path / "default_mode",
        )
        assert default_app.tool_registry.get("skill_search") is None
        assert default_app.tool_registry.get("skill_get") is None

        # 2) 开启模式：纯闲聊与失败轮次不归档
        llm = ScriptedMockLLM(
            [
                LLMResponse(content="你好，请问有什么可以帮您？"),
                LLMTimeoutError("模拟网络超时"),
            ]
        )
        app = AgentApp(
            llm=llm,
            data_dir=tmp_path / "skill_mode",
            enable_skill_learning=True,
            use_llm_skill_extract=False,
            async_skill_extract=False,
        )
        try:
            r1 = app.chat("w1", "你好呀", user_id="u1")
            assert r1.status == "completed"
            r2 = app.chat("w1", "查一下天气", user_id="u1")
            assert r2.status == "error"

            assert app.list_skills(user_id="u1", include_deprecated=True) == []
            ep_mems = [
                m for m in app.memory_manager.list_memories(user_id="u1") if m.memory_type == "episodic"
            ]
            assert ep_mems == []
        finally:
            app.shutdown()

    def test_tool_turn_archives_episodic_memory_and_async_llm_skill_non_blocking(self, tmp_path):
        extract_started = threading.Event()
        release_extract = threading.Event()

        def _async_extractor(messages, tools):
            extract_started.set()
            release_extract.wait(timeout=5.0)
            return LLMResponse(
                content=json.dumps(
                    {
                        "should_create": True,
                        "name": "雨天自动记带伞待办",
                        "trigger_scenario": "用户要求查询城市天气并在下雨时添加待办",
                        "description": "先查目标城市天气，若降水概率高则自动创建高优先级带伞待办。",
                        "steps": [
                            "调用 weather(city=目标城市) 查询实时降水概率与建议",
                            "若降水概率较高，调用 todo(action='add', priority='high') 添加带伞待办",
                        ],
                        "pitfalls": ["不要在降水概率极低时误加待办"],
                    },
                    ensure_ascii=False,
                )
            )

        llm = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[ToolCall(id="w1", name="weather", arguments={"city": "广州"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="t1",
                            name="todo",
                            arguments={"action": "add", "title": "出门带伞", "priority": "high"},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="广州今日降水概率 75%，已帮你添加高优先级待办“出门带伞”。"),
                _async_extractor,
            ]
        )
        app = AgentApp(
            llm=llm,
            data_dir=tmp_path,
            enable_skill_learning=True,
            use_llm_skill_extract=True,
            async_skill_extract=True,
        )
        try:
            res = app.chat("win_1", "帮我查一下广州天气，如果下雨就记个高优带伞待办", user_id="user_a")
            assert res.status == "completed"
            # 确定性证明异步提炼不阻塞前台：此刻 release_extract 尚未放行，但前台 chat() 已完成返回！
            assert extract_started.wait(timeout=2.0) is True
            assert app.list_skills(user_id="user_a", include_deprecated=True) == []

            # 情景记忆由规则同步落库，立即可查且带 turn/run 溯源锚点
            ep_mems = [
                m
                for m in app.memory_manager.list_memories(session_id="win_1", user_id="user_a")
                if m.memory_type == "episodic"
            ]
            assert len(ep_mems) == 1
            assert "weather -> todo" in ep_mems[0].content
            assert f"turn={res.turn_id}" in ep_mems[0].content
            assert f"run={res.run_id}" in ep_mems[0].content

            # 放行后台提炼线程并等待落库，校验持久化 Skill（新提炼默认 candidate 态）
            release_extract.set()
            app.wait_for_skill_learning("win_1", timeout=5.0)
            skills = app.list_skills(user_id="user_a", include_deprecated=True)
            assert len(skills) == 1
            sk = skills[0]
            assert sk.name == "雨天自动记带伞待办"
            assert sk.status == "candidate"
            assert sk.tool_sequence == ["weather", "todo"]
            assert len(sk.steps) == 2
            assert sk.source_session_id == "win_1"
            assert sk.source_run_id == res.run_id
        finally:
            release_extract.set()
            app.shutdown()

    def test_self_correction_trajectory_captures_pitfalls_and_falls_back_to_rules(self, tmp_path):
        # Step 1 缺必填 title 报错 -> Step 2 自修复成功 -> Step 3 提炼 LLM 失败自动降级规则提取
        llm = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[ToolCall(id="bad1", name="todo", arguments={"action": "add"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall(id="ok1", name="todo", arguments={"action": "add", "title": "修复参数"})
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="已补齐标题并添加待办。"),
                LLMTimeoutError("提炼 LLM 偶发超时，应自动降级为规则提炼"),
            ]
        )
        app = AgentApp(
            llm=llm,
            data_dir=tmp_path,
            enable_skill_learning=True,
            use_llm_skill_extract=True,
            async_skill_extract=False,
        )
        try:
            res = app.chat("s_fix", "帮我记一个待办：修复参数", user_id="u_fix")
            assert res.status == "completed"

            ep_mems = [
                m for m in app.memory_manager.list_memories(user_id="u_fix") if m.memory_type == "episodic"
            ]
            assert len(ep_mems) == 1
            assert "报错自修复" in ep_mems[0].content
            assert ep_mems[0].importance == 0.85

            skills = app.list_skills(user_id="u_fix")
            assert len(skills) == 1
            assert len(skills[0].pitfalls) >= 1
            assert "todo" in skills[0].pitfalls[0]
        finally:
            app.shutdown()

    def test_cross_window_sharing_progressive_disclosure_promotion_and_user_isolation(self, tmp_path):
        # Window 1（user_a）先学习一条报销计算待办 Skill
        llm1 = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[ToolCall(id="c1", name="calculator", arguments={"expression": "200 * 0.8"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall(id="t1", name="todo", arguments={"action": "add", "title": "报销 160 元"})
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="折后 160 元，已记报销待办。"),
            ]
        )
        app = AgentApp(
            llm=llm1,
            data_dir=tmp_path,
            enable_skill_learning=True,
            use_llm_skill_extract=False,
            async_skill_extract=False,
        )
        try:
            r1 = app.chat("window_1", "把 200 元打八折后记成报销待办", user_id="user_a")
            assert r1.status == "completed"
            learned = app.list_skills(user_id="user_a")
            assert len(learned) == 1
            skill_id = learned[0].skill_id
            assert learned[0].status == "candidate"
            assert learned[0].success_count == 1

            # Window 2（同一用户 user_a）：通过 skill_search（目录）-> skill_get（完整步骤）按需调用
            sys_prompt_w1 = llm1.call_history[0]["messages"][0]["content"]
            llm2 = ScriptedMockLLM(
                [
                    LLMResponse(
                        tool_calls=[ToolCall(id="s1", name="skill_search", arguments={"query": "报销"})],
                        finish_reason="tool_calls",
                    ),
                    LLMResponse(
                        tool_calls=[ToolCall(id="s2", name="skill_get", arguments={"skill_id": skill_id})],
                        finish_reason="tool_calls",
                    ),
                    LLMResponse(content="已参考历史技能流程处理完毕。"),
                ]
            )
            app2 = AgentApp(
                llm=llm2,
                data_dir=tmp_path,
                enable_skill_learning=True,
                use_llm_skill_extract=False,
                async_skill_extract=False,
            )
            r2 = app2.chat("window_2", "帮我按之前的报销流程处理一下", user_id="user_a")
            assert r2.status == "completed"

            # 验证不改写静态 System Prompt（保护 KV Cache 前缀）
            assert llm2.call_history[0]["messages"][0]["content"] == sys_prompt_w1

            # 验证渐进式返回：skill_search 仅返回轻量目录（不含 steps/pitfalls），skill_get 返回完整步骤
            search_out = json.loads(r2.steps[0].tool_results[0]["output"])
            assert search_out["hit_count"] == 1
            assert "steps" not in search_out["skills"][0]
            assert "pitfalls" not in search_out["skills"][0]

            get_out = json.loads(r2.steps[1].tool_results[0]["output"])
            assert "steps" in get_out["skill"] and len(get_out["skill"]["steps"]) >= 1
            assert "非可执行代码" in get_out["usage_note"]

            # 本轮仅调用了 skill_search/skill_get，不套娃生成新 Skill；同时原 Skill 复用成功晋升为 active！
            skills_after = app2.list_skills(user_id="user_a", include_deprecated=True)
            assert len(skills_after) == 1
            assert skills_after[0].skill_id == skill_id
            assert skills_after[0].usage_count == 1
            assert skills_after[0].success_count == 2
            assert skills_after[0].status == "active"

            # 跨用户隔离验证：user_b 既搜不到也无法按精确 skill_id 读取 user_a 的技能
            llm_b = ScriptedMockLLM(
                [
                    LLMResponse(
                        tool_calls=[
                            ToolCall(id="b1", name="skill_search", arguments={"query": "all"}),
                            ToolCall(id="b2", name="skill_get", arguments={"skill_id": skill_id}),
                        ],
                        finish_reason="tool_calls",
                    ),
                    LLMResponse(content="无可用技能。"),
                ]
            )
            app_b = AgentApp(
                llm=llm_b,
                data_dir=tmp_path,
                enable_skill_learning=True,
                use_llm_skill_extract=False,
                async_skill_extract=False,
            )
            rb = app_b.chat("window_b", "看看有哪些报销技能", user_id="user_b")
            assert rb.status == "completed"
            b_search = json.loads(rb.steps[0].tool_results[0]["output"])
            assert b_search["hit_count"] == 0
            assert rb.steps[0].tool_results[1]["success"] is False
            app2.shutdown()
            app_b.shutdown()
        finally:
            app.shutdown()

    def test_similar_skill_merges_and_promotes_without_duplication(self, tmp_path):
        llm = ScriptedMockLLM(
            [
                # 第 1 次：查天气 + 记待办
                LLMResponse(
                    tool_calls=[ToolCall(id="w1", name="weather", arguments={"city": "广州"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    tool_calls=[ToolCall(id="t1", name="todo", arguments={"action": "add", "title": "带伞"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="广州下雨，已记带伞待办。"),
                # 第 2 次：相同工具链与相似场景（上海天气 + 记待办）
                LLMResponse(
                    tool_calls=[ToolCall(id="w2", name="weather", arguments={"city": "上海"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    tool_calls=[ToolCall(id="t2", name="todo", arguments={"action": "add", "title": "带雨具"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="上海小雨，已记带雨具待办。"),
            ]
        )
        app = AgentApp(
            llm=llm,
            data_dir=tmp_path,
            enable_skill_learning=True,
            use_llm_skill_extract=False,
            async_skill_extract=False,
        )
        try:
            app.chat("w1", "查一下广州天气并记待办", user_id="u1")
            app.chat("w2", "查一下上海天气并记待办", user_id="u1")

            skills = app.list_skills(user_id="u1", include_deprecated=True)
            # 同类工具链 + 相似场景合并为 1 条，并累加计数晋升 active
            assert len(skills) == 1
            assert skills[0].success_count == 2
            assert skills[0].status == "active"
        finally:
            app.shutdown()

    def test_delayed_negative_feedback_downgrades_memory_and_deprecates_candidate_skill(self, tmp_path):
        llm = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[ToolCall(id="c1", name="calculator", arguments={"expression": "100 * 0.9"})],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="九折结果是 90。"),
                # 下一轮用户明确指出做错了
                LLMResponse(content="抱歉，马上按正确规则重新计算。"),
            ]
        )
        app = AgentApp(
            llm=llm,
            data_dir=tmp_path,
            enable_skill_learning=True,
            use_llm_skill_extract=False,
            async_skill_extract=False,
        )
        try:
            r1 = app.chat("s_fb", "把 100 打九折", user_id="u_fb")
            assert r1.status == "completed"
            skills_before = app.list_skills(user_id="u_fb", include_deprecated=True)
            assert len(skills_before) == 1 and skills_before[0].status == "candidate"

            # 下一轮延迟负反馈：“不对，你算错了，重来”
            r2 = app.chat("s_fb", "不对，你刚才算错了，重来", user_id="u_fb")
            assert r2.status == "completed"
            assert any("用户对上一轮结果提出纠错" in m for m in r2.recalled_memories)

            # 刚归档的情景记忆被降权并打上警示标签
            ep_mems = [
                m for m in app.memory_manager.list_memories(user_id="u_fb") if m.memory_type == "episodic"
            ]
            assert len(ep_mems) == 1
            assert ep_mems[0].confidence <= 0.2
            assert ep_mems[0].importance <= 0.2
            assert "[用户已纠错/待核实]" in ep_mems[0].content

            # 刚生成的候选 Skill 被标记失败并下线为 deprecated，不再被 skill_search 召回
            skills_after = app.list_skills(user_id="u_fb", include_deprecated=True)
            assert skills_after[0].failure_count == 1
            assert skills_after[0].status == "deprecated"
            assert app.skill_manager.search_skills(user_id="u_fb", query="all") == []
        finally:
            app.shutdown()

    def test_failed_run_deprecates_used_skill_and_sanitizes_secrets(self, tmp_path):
        # 1) 测试敏感信息清洗（API Key、password、Windows/Linux 本地路径）
        dirty = "使用 sk-liveSecretKey9876543210 和 password=SuperSecret99 读取 C:\\Users\\alice\\keys.txt 与 /home/bob/.env"
        cleaned = sanitize_skill_text(dirty)
        assert "sk-liveSecretKey" not in cleaned
        assert "SuperSecret99" not in cleaned
        assert "alice" not in cleaned
        assert "/home/bob" not in cleaned
        assert "[REDACTED" in cleaned

        # 2) 真实端到端：带敏感信息工具轮次落库脱敏 + 后续调用该 Skill 失败导致下线
        llm = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="t1",
                            name="todo",
                            arguments={"action": "add", "title": "轮换 sk-abcdef12345678901234 凭证"},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="已记录待办，路径在 C:\\Users\\alice\\config.yaml。"),
            ]
        )
        app = AgentApp(
            llm=llm,
            data_dir=tmp_path,
            enable_skill_learning=True,
            use_llm_skill_extract=False,
            async_skill_extract=False,
        )
        try:
            app.chat("s_sec", "帮我记个凭证轮换待办，密钥是 sk-abcdef12345678901234", user_id="u_sec")
            sk = app.list_skills(user_id="u_sec")[0]
            sk_blob = json.dumps(sk.to_dict(), ensure_ascii=False)
            assert "sk-abcdef12345678901234" not in sk_blob
            assert "alice" not in sk_blob

            ep = [m for m in app.memory_manager.list_memories(user_id="u_sec") if m.memory_type == "episodic"][0]
            assert "sk-abcdef12345678901234" not in ep.content
            assert "alice" not in ep.content

            # 下一轮调用 skill_get 后在 Step 2 遭遇 LLM 异常失败 -> failure_count=1 / total=2 -> 失败率 50% 自动下线
            llm_fail = ScriptedMockLLM(
                [
                    LLMResponse(
                        tool_calls=[ToolCall(id="g1", name="skill_get", arguments={"skill_id": sk.skill_id})],
                        finish_reason="tool_calls",
                    ),
                    LLMTimeoutError("执行技能后下游失败"),
                ]
            )
            app2 = AgentApp(
                llm=llm_fail,
                data_dir=tmp_path,
                enable_skill_learning=True,
                use_llm_skill_extract=False,
                async_skill_extract=False,
            )
            r_fail = app2.chat("s_sec_2", "按凭证技能执行", user_id="u_sec")
            assert r_fail.status == "error"

            updated = app2.skill_manager.get_skill(sk.skill_id, user_id="u_sec", include_deprecated=True)
            assert updated is not None
            assert updated.usage_count == 1
            assert updated.failure_count == 1
            assert updated.status == "deprecated"
            # 下线后常规 get_skill 不可访问
            assert app2.skill_manager.get_skill(sk.skill_id, user_id="u_sec") is None
            app2.shutdown()
        finally:
            app.shutdown()
