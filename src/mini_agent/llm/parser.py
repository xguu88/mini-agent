"""
LLM 输出解析器（OutputParser）。

核心职责：从大模型原始响应中稳健提取三类核心信息：
1. 思考过程（thought）：兼容推理字段 `reasoning_content`、`<think>...</think>` 与 `<thought>...</thought>` 标签。
2. 工具调用（tool_calls）：优先解析原生 OpenAI Function Calling 的 `tool_calls`；
   若模型未走原生协议但在文本中输出 `<tool_call>{...}</tool_call>`（ReAct 文本协议），也可兜底解析。
3. 最终答案（content）：清洗掉思考/工具标签后保留给用户阅读的正文内容。

健壮性设计：
- 模型偶尔会生成格式损坏的 JSON 参数（例如漏引号或截断）。解析器不会直接抛出未捕获异常导致整个
  Agent 崩溃，而是把错误信息写入 `ToolCall.parse_error`，让 Runtime 把错误以 `role="tool"` 回传给模型，
  触发模型在下一步自行修复参数。
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from mini_agent.types import LLMResponse, TokenUsage, ToolCall

# 匹配常见的思考标签：<think>...</think> 或 <thought>...</thought>（支持跨行）
_THOUGHT_TAG_RE = re.compile(
    r"<(?:think|thought)>(.*?)</(?:think|thought)>",
    re.DOTALL | re.IGNORECASE,
)

# 匹配文本协议兜底的工具调用标签：<tool_call>{"name": "...", "arguments": {...}}</tool_call>
_TOOL_CALL_TAG_RE = re.compile(
    r"<tool_call>(.*?)</tool_call>",
    re.DOTALL | re.IGNORECASE,
)

# 匹配可选的最终答案标签：<final_answer>...</final_answer>
_FINAL_ANSWER_TAG_RE = re.compile(
    r"<final_answer>(.*?)</final_answer>",
    re.DOTALL | re.IGNORECASE,
)


# 匹配 Markdown 代码块（防止示例正文中的 `<tool_call>` 被误当成真实调用执行）
_FENCED_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)


class OutputParser:
    """将 OpenAI-compatible 原始响应字典解析为统一的 LLMResponse。"""

    @classmethod
    def parse_openai_response(
        cls,
        raw: dict[str, Any],
        *,
        allow_text_tool_calls: bool = False,
    ) -> LLMResponse:
        """
        解析标准 OpenAI Chat Completions JSON 响应。

        安全边界（为什么 `allow_text_tool_calls` 默认关闭？）：
        在原生 Function Calling 模式下，如果盲目扫描正文里的 `<tool_call>` 标签，
        当用户让模型“展示一个调用格式示例”时，模型写在 Markdown 代码块里的示例会被误执行！
        因此默认仅解析原生 `message.tool_calls`；仅在显式开启文本协议模式时才解析顶层
        `<tool_call>` 标签（且自动跳过 Markdown 代码块内的示例文本）。
        """
        # 校验响应必须包含非空 choices 数组，否则视为上游协议异常
        choices = raw.get("choices") or []
        if not choices:
            raise ValueError(f"LLM 响应缺少 choices 字段: {raw}")

        # 取首个候选分支的 message 对象与结束原因（stop / tool_calls / length 等）
        choice = choices[0]
        message = choice.get("message") or {}
        finish_reason = str(choice.get("finish_reason") or "stop")

        # 读取正文文本；若遇到多模态 block 列表则安全展平为纯字符串
        raw_content = message.get("content") or ""
        if not isinstance(raw_content, str):
            raw_content = cls._flatten_content_blocks(raw_content)

        # 1. 提取思考过程：优先取 DeepSeek/GLM/Qwen 等模型返回的 reasoning_content 字段
        thought_parts: list[str] = []
        reasoning_content = message.get("reasoning_content")
        if isinstance(reasoning_content, str) and reasoning_content.strip():
            thought_parts.append(reasoning_content.strip())

        # 同时剥离正文中内嵌的 <think> / <thought> 标签，避免内部思考泄露给终端用户
        inline_thoughts = [m.strip() for m in _THOUGHT_TAG_RE.findall(raw_content) if m.strip()]
        thought_parts.extend(inline_thoughts)
        cleaned_content = _THOUGHT_TAG_RE.sub("", raw_content).strip()

        # 2. 提取工具调用：默认仅解析原生 message.tool_calls，杜绝代码块示例误触发写操作
        tool_calls: list[ToolCall] = []
        raw_tool_calls = message.get("tool_calls") or []
        if raw_tool_calls:
            for item in raw_tool_calls:
                tool_calls.append(cls._parse_native_tool_call(item))
        elif allow_text_tool_calls:
            # 仅当显式启用文本协议模式时，解析 Markdown 代码块之外的顶层 <tool_call> 标签
            fallback_calls, cleaned_content = cls._extract_text_tool_calls(cleaned_content)
            tool_calls.extend(fallback_calls)

        # 3. 清洗最终答案：若存在 <final_answer> 标签则提取其中正文
        final_match = _FINAL_ANSWER_TAG_RE.search(cleaned_content)
        if final_match:
            cleaned_content = final_match.group(1).strip()

        # 4. 提取输入/输出/总 Token 消耗，供 Runtime 与 Tracer 汇总计费与预算分析
        usage_raw = raw.get("usage") or {}
        usage = TokenUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
            completion_tokens=int(usage_raw.get("completion_tokens") or 0),
            total_tokens=int(usage_raw.get("total_tokens") or 0),
        )

        # 合并多来源思考片段并封装为全系统统一的 LLMResponse
        thought = "\n".join(thought_parts).strip() or None
        return LLMResponse(
            content=cleaned_content,
            thought=thought,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            raw_response=raw,
        )

    @classmethod
    def _parse_native_tool_call(cls, item: dict[str, Any]) -> ToolCall:
        """解析原生 OpenAI tool_call 对象，对畸形 JSON 参数做容错处理。"""
        call_id = str(item.get("id") or f"call_{uuid.uuid4().hex[:10]}")
        func = item.get("function") or {}
        name = str(func.get("name") or "").strip()
        raw_args = func.get("arguments")

        if isinstance(raw_args, dict):
            return ToolCall(
                id=call_id,
                name=name,
                arguments=raw_args,
                raw_arguments=json.dumps(raw_args, ensure_ascii=False),
            )

        raw_str = "{}" if raw_args is None or raw_args == "" else str(raw_args)
        try:
            parsed = json.loads(raw_str)
            if not isinstance(parsed, dict):
                return ToolCall(
                    id=call_id,
                    name=name,
                    arguments={},
                    raw_arguments=raw_str,
                    parse_error=f"工具参数必须是 JSON 对象（dict），实际解析为 {type(parsed).__name__}",
                )
            return ToolCall(id=call_id, name=name, arguments=parsed, raw_arguments=raw_str)
        except json.JSONDecodeError as exc:
            # 不直接抛异常，保留错误信息交给 Agent Loop 回传给模型自修正
            return ToolCall(
                id=call_id,
                name=name,
                arguments={},
                raw_arguments=raw_str,
                parse_error=f"工具参数 JSON 解析失败: {exc.msg} (pos {exc.pos})",
            )

    @classmethod
    def _extract_text_tool_calls(cls, text: str) -> tuple[list[ToolCall], str]:
        """
        从纯文本中解析 `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`。

        适用场景：当接入不支持原生 tool_calls 的轻量模型，或测试纯文本 ReAct 提示词时。
        """
        calls: list[ToolCall] = []
        # 屏蔽 Markdown 代码块区间，防止代码块里的调用格式示例被误解析
        code_spans = [m.span() for m in _FENCED_CODE_BLOCK_RE.finditer(text)]
        matches = [
            m
            for m in _TOOL_CALL_TAG_RE.finditer(text)
            if not any(start <= m.start() and m.end() <= end for start, end in code_spans)
        ]
        if not matches:
            return calls, text

        for m in matches:
            block = m.group(1).strip()
            call_id = f"call_{uuid.uuid4().hex[:10]}"
            try:
                payload = json.loads(block)
                if not isinstance(payload, dict) or not payload.get("name"):
                    calls.append(
                        ToolCall(
                            id=call_id,
                            name="unknown",
                            arguments={},
                            raw_arguments=block,
                            parse_error="文本 <tool_call> 必须包含非空的 'name' 字段",
                        )
                    )
                    continue
                args = payload.get("arguments") or {}
                if not isinstance(args, dict):
                    calls.append(
                        ToolCall(
                            id=call_id,
                            name=str(payload["name"]),
                            arguments={},
                            raw_arguments=block,
                            parse_error="文本 <tool_call> 的 'arguments' 必须是 JSON 对象",
                        )
                    )
                    continue
                calls.append(
                    ToolCall(
                        id=call_id,
                        name=str(payload["name"]).strip(),
                        arguments=args,
                        raw_arguments=json.dumps(args, ensure_ascii=False),
                    )
                )
            except json.JSONDecodeError as exc:
                calls.append(
                    ToolCall(
                        id=call_id,
                        name="unknown",
                        arguments={},
                        raw_arguments=block,
                        parse_error=f"文本 <tool_call> JSON 解析失败: {exc.msg}",
                    )
                )

        remaining = _TOOL_CALL_TAG_RE.sub("", text).strip()
        return calls, remaining

    @staticmethod
    def _flatten_content_blocks(blocks: Any) -> str:
        if isinstance(blocks, list):
            parts = []
            for block in blocks:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text") or ""))
                elif isinstance(block, str):
                    parts.append(block)
            return "\n".join(parts)
        return str(blocks)
