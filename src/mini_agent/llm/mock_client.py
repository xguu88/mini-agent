"""
Mock LLM 客户端：用于自动化单元测试与无 API Key 时的本地 Demo 演示。

包含两种 Mock 实现：
1. `ScriptedMockLLM`：按预定脚本（队列或回调函数）返回响应，同时完整记录每次收到的
   `messages` 和 `tools`，便于测试断言 Context 组装、压缩结果、记忆注入和自修复闭环。
2. `RuleBasedDemoLLM`：简单的规则驱动模拟大模型，方便评审在未配置 API Key 时直接用
   `--demo` 模式体验“查天气 + 记待办 + 计算器 + 多窗口切换”的完整工具循环。
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from mini_agent.llm.base import BaseLLMClient
from mini_agent.llm.parser import OutputParser
from mini_agent.types import LLMResponse, TokenUsage, ToolCall


class ScriptedMockLLM(BaseLLMClient):
    """
    可编程的测试用 Mock LLM。

    支持传入：
    - `LLMResponse` 实例
    - 原始 OpenAI JSON 字典（会自动经过 OutputParser，一并测试解析逻辑）
    - `Exception` 实例（用于测试异常捕获、降级和错误处理）
    - 动态回调函数 `Callable[[messages, tools], LLMResponse | dict]`
    """

    def __init__(self, responses: list[Any] | None = None):
        self._queue: list[Any] = list(responses or [])
        # 记录每次调用的入参快照，供单元测试检查 Prompt / Context / Tools 是否符合预期
        self.call_history: list[dict[str, Any]] = []

    def enqueue(self, *items: Any) -> None:
        self._queue.extend(items)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        # 深拷贝快照，避免外部后续修改影响断言
        self.call_history.append(
            {
                "messages": json.loads(json.dumps(messages, ensure_ascii=False)),
                "tools": json.loads(json.dumps(tools or [], ensure_ascii=False)),
                "temperature": temperature,
            }
        )
        if not self._queue:
            raise RuntimeError("ScriptedMockLLM 响应队列已耗尽，请检查测试脚本的步数设置。")

        nxt = self._queue.pop(0)
        if callable(nxt):
            nxt = nxt(messages, tools)
        if isinstance(nxt, Exception):
            raise nxt
        if isinstance(nxt, dict):
            return OutputParser.parse_openai_response(nxt)
        if isinstance(nxt, LLMResponse):
            return nxt
        raise TypeError(f"不支持的 Mock 响应类型: {type(nxt)}")


class RuleBasedDemoLLM(BaseLLMClient):
    """
    本地无 Key 演示用的规则模拟 LLM。
    仅用于 CLI `--demo` 体验完整 Agent Loop（查天气、算数学、折扣追问、搜资料、管待办），不替代真实大模型。
    """

    _CITIES = ("广州", "厦门", "北京", "上海", "深圳", "杭州", "成都")
    _DISCOUNT_MAP = {
        "一": 0.1,
        "二": 0.2,
        "两": 0.2,
        "三": 0.3,
        "四": 0.4,
        "五": 0.5,
        "六": 0.6,
        "七": 0.7,
        "八": 0.8,
        "九": 0.9,
        "1": 0.1,
        "2": 0.2,
        "3": 0.3,
        "4": 0.4,
        "5": 0.5,
        "6": 0.6,
        "7": 0.7,
        "8": 0.8,
        "9": 0.9,
    }

    @staticmethod
    def _find_last_calc_result(messages: list[dict[str, Any]]) -> float | int | None:
        """从当前会话历史中提取最近一次 calculator 工具的计算结果，用于省略式追问演示。"""
        for msg in reversed(messages):
            if msg.get("role") == "tool" and msg.get("name") == "calculator":
                try:
                    data = json.loads(msg.get("content") or "{}")
                    if "result" in data:
                        return data["result"]
                except json.JSONDecodeError:
                    continue
        return None

    def _extract_discount_factor(self, text: str) -> float | None:
        m = re.search(r"打([一二两三四五六七八九1-9](?:\.\d+)?)\s*折", text)
        if not m:
            return None
        token = m.group(1)
        if token in self._DISCOUNT_MAP:
            return self._DISCOUNT_MAP[token]
        try:
            val = float(token)
            return val / 10.0 if val > 1 else val
        except ValueError:
            return None

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        # 找出当前最新一条用户消息以及本轮已经产生过的 tool 结果
        last_user_idx = -1
        for idx in range(len(messages) - 1, -1, -1):
            if messages[idx]["role"] == "user":
                last_user_idx = idx
                break

        user_text = messages[last_user_idx]["content"] if last_user_idx >= 0 else ""
        if "[当前用户输入]" in user_text:
            user_text = user_text.split("[当前用户输入]", 1)[-1].strip()

        turn_tools = [m for m in messages[last_user_idx + 1 :] if m["role"] == "tool"]
        called_names = [m.get("name") for m in turn_tools]

        # 场景 1：查天气
        if "天气" in user_text and "weather" not in called_names:
            city = next((c for c in self._CITIES if c in user_text), "广州")
            return LLMResponse(
                thought=f"用户想查询{city}的天气，先调用 weather 工具获取实时天气信息。",
                tool_calls=[ToolCall(id="demo_weather_1", name="weather", arguments={"city": city})],
                finish_reason="tool_calls",
                usage=TokenUsage(prompt_tokens=120, completion_tokens=30, total_tokens=150),
            )

        # 场景 2：计算数学表达式（优先于记待办，以便支持“打八折后记成报销待办”）
        math_match = re.search(r"([0-9\.\+\-\*\/\(\)\s]{3,})", user_text)
        if math_match and any(op in math_match.group(1) for op in "+-*/") and "calculator" not in called_names:
            expr = math_match.group(1).strip()
            return LLMResponse(
                thought=f"检测到数学计算需求 `{expr}`，调用 calculator 工具确保计算准确。",
                tool_calls=[
                    ToolCall(id="demo_calc_1", name="calculator", arguments={"expression": expr})
                ],
                finish_reason="tool_calls",
                usage=TokenUsage(prompt_tokens=110, completion_tokens=25, total_tokens=135),
            )

        # 场景 2.5：省略式折扣追问（如“那打八折呢？” / “打八折后记成报销待办”）
        discount = self._extract_discount_factor(user_text)
        if discount is not None and "calculator" not in called_names:
            prev_val = self._find_last_calc_result(messages[:last_user_idx])
            if prev_val is not None:
                expr = f"{prev_val} * {discount}"
                return LLMResponse(
                    thought=f"结合上一轮计算结果 {prev_val} 进行折扣追问计算：{expr}。",
                    tool_calls=[
                        ToolCall(id="demo_calc_followup", name="calculator", arguments={"expression": expr})
                    ],
                    finish_reason="tool_calls",
                    usage=TokenUsage(prompt_tokens=130, completion_tokens=28, total_tokens=158),
                )

        # 场景 3：待办管理（增/查）
        if ("待办" in user_text or "todo" in user_text.lower()) and "todo" not in called_names:
            if any(k in user_text for k in ("查看", "列表", "有哪些", "列出", "list")):
                return LLMResponse(
                    thought="用户希望查看当前会话的待办列表，调用 todo(action='list')。",
                    tool_calls=[ToolCall(id="demo_todo_list", name="todo", arguments={"action": "list"})],
                    finish_reason="tool_calls",
                    usage=TokenUsage(prompt_tokens=130, completion_tokens=25, total_tokens=155),
                )
            title = user_text
            if "天气" in user_text and turn_tools:
                try:
                    w = json.loads(turn_tools[-1]["content"])
                    title = f"{w.get('city', '')}{w.get('condition', '')}：{w.get('advice', '注意天气变化')}"
                except json.JSONDecodeError:
                    title = "根据今日天气安排出行"
            elif "calculator" in called_names:
                calc_val = self._find_last_calc_result(turn_tools)
                title = f"报销待办（折后金额 {calc_val} 元）" if "报销" in user_text else f"跟进计算结果：{calc_val}"
            elif "周报" in user_text:
                title = "完成本周工作周报并发送团队"
            return LLMResponse(
                thought=f"用户需要记录待办事项，调用 todo 工具添加：{title}",
                tool_calls=[
                    ToolCall(
                        id="demo_todo_add",
                        name="todo",
                        arguments={"action": "add", "title": title},
                    )
                ],
                finish_reason="tool_calls",
                usage=TokenUsage(prompt_tokens=140, completion_tokens=35, total_tokens=175),
            )

        # 场景 4：搜索（排除“查一下天气”避免误触发搜索）
        if (
            any(k in user_text for k in ("搜索", "资料", "模板", "search"))
            or ("查一下" in user_text and "天气" not in user_text)
        ) and "search" not in called_names:
            return LLMResponse(
                thought="用户需要查询资料，调用 search 工具检索知识库。",
                tool_calls=[
                    ToolCall(id="demo_search_1", name="search", arguments={"query": user_text})
                ],
                finish_reason="tool_calls",
                usage=TokenUsage(prompt_tokens=110, completion_tokens=25, total_tokens=135),
            )

        # 汇总已执行的工具结果并输出最终答案
        if turn_tools:
            summary_lines = [f"- [{m.get('name')}]: {m['content']}" for m in turn_tools]
            extra = ""
            if "周报" in user_text:
                extra = (
                    "\n\n参考周报提纲：\n"
                    "1. 本周核心产出（可量化成果）\n"
                    "2. 关键风险与阻塞项\n"
                    "3. 下周 Top 3 优先级计划"
                )
            return LLMResponse(
                thought="所需工具均已执行完成，汇总结果回复用户。",
                content="已为你处理完成，工具执行结果如下：\n" + "\n".join(summary_lines) + extra,
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=180, completion_tokens=50, total_tokens=230),
            )

        # 默认纯对话回复
        return LLMResponse(
            thought="该问题无需调用工具，结合当前会话上下文直接回答。",
            content=f"（Demo 模式回复）收到你的消息：「{user_text}」。你可以试试让我查广州天气、记待办、算数学（如 35*4 后追问“那打八折呢？”）或搜索资料。",
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=90, completion_tokens=40, total_tokens=130),
        )
