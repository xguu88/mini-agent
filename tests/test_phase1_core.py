"""
Phase 1 核心单元测试：
覆盖 LLM 输出解析、工具注册与参数校验、内置 4 工具（含 todo 隔离与 AST 安全计算）、
以及核心 Agent Loop（直接回复、单步/多步工具调用、工具出错自修复、最大步数保护、异常处理）。
"""

from __future__ import annotations

import json

import pytest

from mini_agent.llm.base import LLMTimeoutError
from mini_agent.llm.mock_client import ScriptedMockLLM
from mini_agent.llm.openai_client import OpenAICompatibleClient
from mini_agent.llm.parser import OutputParser
from mini_agent.runtime.agent import AgentRuntime
from mini_agent.tools.base import ToolContext, ToolRegistry
from mini_agent.tools.builtin import (
    CalculatorTool,
    SearchTool,
    TodoStore,
    TodoTool,
    WeatherTool,
    create_default_tool_registry,
)
from mini_agent.types import LLMResponse, SessionState, TokenUsage, ToolCall


# =============================================================================
# 1. LLM 输出解析器测试
# =============================================================================


class TestOutputParser:
    def test_parse_native_tool_call_and_reasoning(self):
        raw = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "<think>先查广州天气</think>",
                        "reasoning_content": "用户关心出门是否带伞",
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
            "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
        }
        resp = OutputParser.parse_openai_response(raw)
        assert resp.has_tool_calls is True
        assert resp.thought == "用户关心出门是否带伞\n先查广州天气"
        assert resp.content == ""
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].name == "weather"
        assert resp.tool_calls[0].arguments == {"city": "广州"}
        assert resp.usage.total_tokens == 125

    def test_parse_malformed_tool_json_does_not_crash(self):
        raw = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_bad",
                                "type": "function",
                                "function": {
                                    "name": "calculator",
                                    "arguments": '{"expression": 1 + 2',  # 故意损坏的 JSON
                                },
                            }
                        ],
                    },
                }
            ]
        }
        resp = OutputParser.parse_openai_response(raw)
        assert resp.has_tool_calls is True
        assert resp.tool_calls[0].parse_error is not None
        assert "JSON 解析失败" in resp.tool_calls[0].parse_error

    def test_parse_text_react_fallback(self):
        raw = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": (
                            "<thought>我需要算一下 15 * 24</thought>\n"
                            '<tool_call>{"name": "calculator", "arguments": {"expression": "15 * 24"}}</tool_call>'
                        ),
                    },
                }
            ]
        }
        # 默认原生模式不执行正文中的 <tool_call>
        native_resp = OutputParser.parse_openai_response(raw)
        assert native_resp.has_tool_calls is False

        # 显式开启文本协议模式才解析顶层 <tool_call>
        resp = OutputParser.parse_openai_response(raw, allow_text_tool_calls=True)
        assert resp.thought == "我需要算一下 15 * 24"
        assert resp.has_tool_calls is True
        assert resp.tool_calls[0].name == "calculator"
        assert resp.tool_calls[0].arguments == {"expression": "15 * 24"}

    def test_parse_final_answer_strips_tags(self):
        raw = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "<think>内部推导</think><final_answer>最终答案是 42</final_answer>",
                    },
                }
            ]
        }
        resp = OutputParser.parse_openai_response(raw)
        assert resp.has_tool_calls is False
        assert resp.thought == "内部推导"
        assert resp.content == "最终答案是 42"


# =============================================================================
# 2. 工具注册表与 4 个内置工具测试
# =============================================================================


class TestToolsAndRegistry:
    def test_calculator_safe_eval_and_blocks_injection(self):
        calc = CalculatorTool()
        ctx = ToolContext(session_id="s1")

        ok = json.loads(calc.run({"expression": "(12 + 8) * sqrt(16) + 2**3"}, ctx))
        assert ok["result"] == 88

        # 验证注入攻击被 AST 白名单拦截
        with pytest.raises(ValueError):
            calc.run({"expression": "__import__('os').system('echo hacked')"}, ctx)

        # 验证超大指数 DoS 被拦截
        with pytest.raises(ValueError):
            calc.run({"expression": "9 ** 999999"}, ctx)

    def test_todo_crud_and_session_isolation(self, tmp_path):
        store = TodoStore(storage_path=tmp_path / "todos.json")
        tool = TodoTool(store=store)

        ctx_win1 = ToolContext(session_id="user_a:window_1")
        ctx_win2 = ToolContext(session_id="user_a:window_2")

        # 窗口 1 记天气待办
        res1 = json.loads(tool.run({"action": "add", "title": "广州下午有雨记得带伞", "priority": "high"}, ctx_win1))
        assert res1["item"]["id"] == 1

        # 窗口 2 记周报待办
        res2 = json.loads(tool.run({"action": "add", "title": "周五下班前提交研发周报"}, ctx_win2))
        assert res2["item"]["id"] == 1

        # 校验两窗口待办完全隔离
        list1 = json.loads(tool.run({"action": "list"}, ctx_win1))
        list2 = json.loads(tool.run({"action": "list"}, ctx_win2))
        assert list1["count"] == 1 and "带伞" in list1["items"][0]["title"]
        assert list2["count"] == 1 and "周报" in list2["items"][0]["title"]

        # 完成并验证持久化重新加载
        tool.run({"action": "complete", "todo_id": 1}, ctx_win1)
        reloaded_store = TodoStore(storage_path=tmp_path / "todos.json")
        assert reloaded_store.list_items("user_a:window_1")[0].status == "completed"
        assert reloaded_store.list_items("user_a:window_2")[0].status == "pending"

        # 删除待办
        tool.run({"action": "delete", "todo_id": 1}, ctx_win2)
        assert len(store.list_items("user_a:window_2")) == 0

    def test_weather_and_search_tools(self):
        ctx = ToolContext(session_id="s1")
        weather = WeatherTool()
        w = json.loads(weather.run({"city": "广州"}, ctx))
        assert w["city"] == "广州"
        assert "雨" in w["condition"]

        search = SearchTool()
        s = json.loads(search.run({"query": "KV Cache Context"}, ctx))
        assert s["hit_count"] >= 1
        assert "KV Cache" in s["results"][0]["title"]

    def test_registry_schema_validation_and_unknown_tool(self):
        registry = create_default_tool_registry()
        schemas = registry.get_openai_schemas()
        names = {item["function"]["name"] for item in schemas}
        assert {"todo", "calculator", "weather", "search"} == names

        # 缺少必填参数
        res_missing = registry.execute(ToolCall(id="c1", name="weather", arguments={}))
        assert res_missing.success is False
        assert "缺少必填参数" in res_missing.output

        # 非法枚举值
        res_enum = registry.execute(ToolCall(id="c2", name="todo", arguments={"action": "drop_all"}))
        assert res_enum.success is False
        assert "取值非法" in res_enum.output

        # 未知工具名
        res_unknown = registry.execute(ToolCall(id="c3", name="nonexistent_tool", arguments={}))
        assert res_unknown.success is False
        assert "未知工具" in res_unknown.output


# =============================================================================
# 3. 核心 Agent Loop 测试
# =============================================================================


class TestCoreAgentLoop:
    def test_direct_reply_without_tools(self):
        llm = ScriptedMockLLM(
            [
                LLMResponse(
                    thought="简单打招呼，无需工具",
                    content="你好！我是你的最小可用 Agent 助手。",
                    usage=TokenUsage(20, 15, 35),
                )
            ]
        )
        runtime = AgentRuntime(llm=llm, tool_registry=create_default_tool_registry())
        result = runtime.run("你好")

        assert result.status == "completed"
        assert "最小可用 Agent" in result.final_answer
        assert len(result.steps) == 1
        assert result.total_usage.total_tokens == 35

    def test_multi_step_tool_loop_weather_then_todo(self):
        """测试经典多步工具闭环：先查天气 -> 再记待办 -> 最后汇总回复用户。"""
        todo_store = TodoStore()
        registry = create_default_tool_registry(todo_store=todo_store)
        llm = ScriptedMockLLM(
            [
                # Step 1: 决定先查广州天气
                LLMResponse(
                    thought="先查广州天气情况",
                    tool_calls=[ToolCall(id="c1", name="weather", arguments={"city": "广州"})],
                    finish_reason="tool_calls",
                    usage=TokenUsage(50, 20, 70),
                ),
                # Step 2: 看到有阵雨，调用 todo 记录“带伞”
                LLMResponse(
                    thought="广州下午有阵雨，为用户添加带伞待办",
                    tool_calls=[
                        ToolCall(
                            id="c2",
                            name="todo",
                            arguments={"action": "add", "title": "下午出门带伞（广州有阵雨）", "priority": "high"},
                        )
                    ],
                    finish_reason="tool_calls",
                    usage=TokenUsage(90, 25, 115),
                ),
                # Step 3: 汇总最终答案
                LLMResponse(
                    thought="工具执行完毕，生成回复",
                    content="广州今天阵雨转阴（18~24°C），已为你添加高优先级待办：下午出门带伞。",
                    usage=TokenUsage(130, 30, 160),
                ),
            ]
        )

        session = SessionState(session_id="win_weather")
        runtime = AgentRuntime(llm=llm, tool_registry=registry)
        result = runtime.run("查一下广州今天天气，如果下雨就帮我记个带伞的待办", session=session)

        assert result.status == "completed"
        assert len(result.steps) == 3
        assert result.total_usage.total_tokens == 345
        assert "带伞" in result.final_answer
        # 验证待办确实持久化在对应 session 下
        todos = todo_store.list_items("win_weather")
        assert len(todos) == 1
        assert "带伞" in todos[0].title

    def test_tool_error_self_correction_loop(self):
        """测试当 LLM 第一次传错参数时，Runtime 把错误反馈给 LLM，LLM 第二次成功自修复。"""
        llm = ScriptedMockLLM(
            [
                # Step 1: 故意漏传 title 参数
                LLMResponse(
                    tool_calls=[ToolCall(id="c1", name="todo", arguments={"action": "add"})],
                    finish_reason="tool_calls",
                ),
                # Step 2: 看到 tool 报错后，补齐 title 重试
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="c2",
                            name="todo",
                            arguments={"action": "add", "title": "买咖啡"},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                # Step 3: 回复成功
                LLMResponse(content="已添加待办：买咖啡。"),
            ]
        )
        todo_store = TodoStore()
        runtime = AgentRuntime(llm=llm, tool_registry=create_default_tool_registry(todo_store))
        session = SessionState(session_id="s_fix")
        result = runtime.run("帮我记个买咖啡的待办", session=session)

        assert result.status == "completed"
        assert len(result.steps) == 3
        # 验证第二次调用 LLM 时，收到的 tool 消息中确实包含了第一次的报错信息
        second_call_msgs = llm.call_history[1]["messages"]
        assert any(m["role"] == "tool" and "title" in m["content"] for m in second_call_msgs)
        assert len(todo_store.list_items("s_fix")) == 1

    def test_max_steps_guard_prevents_infinite_loop(self):
        """测试模型持续死循环调工具时，max_steps 保护机制能及时中止并优雅降级。"""
        infinite_tool_resp = LLMResponse(
            tool_calls=[ToolCall(id="loop_call", name="calculator", arguments={"expression": "1+1"})],
            finish_reason="tool_calls",
        )
        llm = ScriptedMockLLM([infinite_tool_resp, infinite_tool_resp, infinite_tool_resp])
        runtime = AgentRuntime(
            llm=llm,
            tool_registry=create_default_tool_registry(),
            max_steps=3,
        )
        result = runtime.run("一直算 1+1")
        assert result.status == "max_steps_reached"
        assert len(result.steps) == 3
        assert "上限" in result.final_answer

    def test_llm_error_handled_gracefully(self):
        llm = ScriptedMockLLM([LLMTimeoutError("模拟上游超时")])
        runtime = AgentRuntime(llm=llm, tool_registry=create_default_tool_registry())
        result = runtime.run("你好")
        assert result.status == "error"
        assert "模拟上游超时" in result.final_answer
        assert result.error is not None

    def test_openai_client_rejects_missing_api_key(self, monkeypatch):
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with pytest.raises(Exception, match="API Key"):
            OpenAICompatibleClient()
