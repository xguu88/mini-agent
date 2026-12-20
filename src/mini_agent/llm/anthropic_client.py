"""
Anthropic Messages API 协议适配器（呼应模块五 题 1：双协议兼容与离线契约测试）。

核心协议差异适配（Anthropic Messages vs OpenAI Chat Completions）：
1. 请求转换：
   - `system` 消息提取到顶层 `system` 字段（支持带 `cache_control` 断点）；
   - OpenAI `assistant.tool_calls` 转换为 `assistant.content` 中的 `{"type": "tool_use", "id", "name", "input": dict}`；
   - OpenAI 紧随其后的多条 `role="tool"` 聚合为单条 `role="user"` 中的连续
     `{"type": "tool_result", "tool_use_id", "content", "is_error"}` 内容块；
   - Tool Schema 中的 `parameters` 映射为 Anthropic 的 `input_schema`。
2. 响应归一化：
   - `thinking` 内容块 -> `LLMResponse.thought`；
   - `text` 内容块 -> `LLMResponse.content`；
   - `tool_use` 内容块（`input` 原生已是 dict，无需二次 JSON 字符串转义）-> `ToolCall`；
   - `stop_reason` 映射：`end_turn -> stop`、`tool_use -> tool_calls`、`max_tokens -> length`；
   - `usage` (`input_tokens` / `output_tokens`) -> 统一 `TokenUsage`。
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from mini_agent.llm.base import (
    BaseLLMClient,
    LLMAuthError,
    LLMError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from mini_agent.types import LLMResponse, TokenUsage, ToolCall


class AnthropicAdapter(BaseLLMClient):
    """纯标准库实现的 Anthropic Messages API 适配器，输出与 OpenAI 适配器完全一致的 LLMResponse。"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        timeout: float = 60.0,
        anthropic_version: str = "2023-06-01",
    ):
        self.api_key = (api_key or os.environ.get("ANTHROPIC_API_KEY") or "").strip()
        self.base_url = (
            base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com/v1"
        ).rstrip("/")
        self.model = (model or os.environ.get("ANTHROPIC_MODEL") or "claude-sonnet-4-20250514").strip()
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.anthropic_version = anthropic_version

        if not self.api_key:
            raise LLMAuthError("未检测到 ANTHROPIC_API_KEY，请通过环境变量注入。")

    @classmethod
    def build_anthropic_payload(
        cls,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        """将内部标准消息与工具 Schema 转换为 Anthropic Messages API 请求体。"""
        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []

        idx = 0
        while idx < len(messages):
            msg = messages[idx]
            role = msg.get("role")

            if role == "system":
                content = str(msg.get("content") or "").strip()
                if content:
                    system_parts.append(content)
                idx += 1
                continue

            if role == "assistant":
                blocks: list[dict[str, Any]] = []
                text = str(msg.get("content") or "").strip()
                if text:
                    blocks.append({"type": "text", "text": text})
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments", "{}")
                    try:
                        parsed_input = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except json.JSONDecodeError:
                        parsed_input = {"_raw": raw_args}
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.get("id", ""),
                            "name": fn.get("name", ""),
                            "input": parsed_input,
                        }
                    )
                converted.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
                idx += 1
                continue

            if role == "tool":
                # 连续多条 OpenAI role="tool" 必须合并为单条 Anthropic user 消息内的 tool_result 块列表
                tool_blocks: list[dict[str, Any]] = []
                while idx < len(messages) and messages[idx].get("role") == "tool":
                    tm = messages[idx]
                    out_text = str(tm.get("content") or "")
                    is_err = out_text.startswith("[工具") and ("失败" in out_text or "错误" in out_text or "异常" in out_text)
                    block: dict[str, Any] = {
                        "type": "tool_result",
                        "tool_use_id": str(tm.get("tool_call_id") or ""),
                        "content": out_text,
                    }
                    if is_err:
                        block["is_error"] = True
                    tool_blocks.append(block)
                    idx += 1
                converted.append({"role": "user", "content": tool_blocks})
                continue

            # 普通 user 消息
            converted.append({"role": "user", "content": str(msg.get("content") or "")})
            idx += 1

        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": converted,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        if tools:
            payload["tools"] = [
                {
                    "name": t["function"]["name"],
                    "description": t["function"].get("description", ""),
                    "input_schema": t["function"].get("parameters", {"type": "object", "properties": {}}),
                }
                for t in tools
                if t.get("type") == "function" and "function" in t
            ]
        return payload

    @classmethod
    def parse_anthropic_response(cls, raw: dict[str, Any]) -> LLMResponse:
        """将 Anthropic Messages API 响应 JSON 归一化为内部标准 `LLMResponse`。"""
        blocks = raw.get("content") or []
        thought_parts: list[str] = []
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for block in blocks:
            btype = block.get("type")
            if btype == "thinking":
                t = str(block.get("thinking") or "").strip()
                if t:
                    thought_parts.append(t)
            elif btype == "text":
                txt = str(block.get("text") or "").strip()
                if txt:
                    text_parts.append(txt)
            elif btype == "tool_use":
                call_id = str(block.get("id") or "")
                name = str(block.get("name") or "").strip()
                raw_input = block.get("input")
                if isinstance(raw_input, dict):
                    tool_calls.append(
                        ToolCall(
                            id=call_id,
                            name=name,
                            arguments=raw_input,
                            raw_arguments=json.dumps(raw_input, ensure_ascii=False),
                        )
                    )
                else:
                    tool_calls.append(
                        ToolCall(
                            id=call_id,
                            name=name,
                            arguments={},
                            raw_arguments=str(raw_input),
                            parse_error=f"Anthropic tool_use.input 期望 dict，实际为 {type(raw_input).__name__}",
                        )
                    )

        stop_reason = str(raw.get("stop_reason") or "end_turn")
        finish_map = {
            "end_turn": "stop",
            "stop_sequence": "stop",
            "tool_use": "tool_calls",
            "max_tokens": "length",
        }
        finish_reason = finish_map.get(stop_reason, stop_reason)

        usage_raw = raw.get("usage") or {}
        in_tok = int(usage_raw.get("input_tokens") or 0)
        out_tok = int(usage_raw.get("output_tokens") or 0)
        usage = TokenUsage(
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            total_tokens=in_tok + out_tok,
        )

        return LLMResponse(
            content="\n".join(text_parts).strip(),
            thought="\n".join(thought_parts).strip() or None,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            raw_response=raw,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        url = f"{self.base_url}/messages"
        payload = self.build_anthropic_payload(
            model=self.model,
            messages=messages,
            tools=tools,
            temperature=temperature,
            max_tokens=self.max_tokens,
        )
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": self.anthropic_version,
        }
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw_json = json.loads(resp.read().decode("utf-8"))
            return self.parse_anthropic_response(raw_json)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
            if exc.code in (401, 403):
                raise LLMAuthError(f"Anthropic 鉴权失败 (HTTP {exc.code}): {err_body}", status_code=exc.code) from exc
            if exc.code == 429:
                raise LLMRateLimitError(f"Anthropic 触发限流 (HTTP 429): {err_body}", status_code=429) from exc
            raise LLMError(
                f"Anthropic 请求失败 (HTTP {exc.code}): {err_body}",
                retryable=exc.code >= 500,
                status_code=exc.code,
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise LLMTimeoutError(f"Anthropic 网络/超时错误: {exc}") from exc
