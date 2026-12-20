"""
纯 Python 标准库实现的 OpenAI-compatible LLM 客户端。

设计亮点：
1. 零第三方依赖（仅用 `urllib.request` + `json`），兼容 OpenAI、DeepSeek、智谱 GLM、
   豆包、通义千问、OpenRouter 等所有 OpenAI-compatible 推理接口。
2. 安全第一：绝不在代码中硬编码 API Key，强制从环境变量（或本地 `.env` 文件）读取。
3. 工程化容错：内置指数退避重试（仅对网络抖动、超时、429 限流、5xx 服务端错误重试；
   对 400/401/403 等客户端错误快速失败并给出清晰提示）。
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mini_agent.llm.base import (
    BaseLLMClient,
    LLMAuthError,
    LLMError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from mini_agent.llm.parser import OutputParser
from mini_agent.observability.metrics import LatencyMetrics
from mini_agent.types import LLMResponse, TokenUsage, ToolCall


def load_dotenv_file(env_path: str | Path = ".env") -> None:
    """
    轻量 `.env` 加载器（零依赖替代 python-dotenv）。
    仅填充当前进程中尚未设置的环境变量，不覆盖外部显式注入的环境变量。
    """
    path = Path(env_path)
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


class OpenAICompatibleClient(BaseLLMClient):
    """通用 OpenAI-compatible Chat Completions HTTP 客户端。"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        retry_backoff_sec: float = 1.0,
    ):
        # 优先取显式入参，其次取 LLM_* 环境变量，同时兼容常见的 OPENAI_* 命名
        self.api_key = (
            api_key
            or os.environ.get("LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        self.base_url = (
            base_url
            or os.environ.get("LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.model = (
            model
            or os.environ.get("LLM_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or "gpt-4o-mini"
        ).strip()
        self.timeout = float(os.environ.get("LLM_TIMEOUT", timeout))
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec

        if not self.api_key or self.api_key == "your_api_key_here":
            raise LLMAuthError(
                "未检测到有效的 LLM API Key。请通过环境变量 LLM_API_KEY（或 OPENAI_API_KEY）"
                "或本地 .env 文件配置，切勿将密钥硬编码在代码中。"
            )

    @classmethod
    def from_env(cls, env_path: str | Path = ".env") -> OpenAICompatibleClient:
        """从 `.env` 与系统环境变量构建客户端实例。"""
        load_dotenv_file(env_path)
        return cls()

    def _completions_url(self) -> str:
        """
        规范化 Chat Completions 端点：
        兼容用户在 .env 中填写前缀（.../v1）或完整端点（.../v1/chat/completions）两种常见写法，
        避免重复拼接 `/chat/completions/chat/completions` 导致 404。
        """
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        *,
        session_id: str | None = None,
    ) -> LLMResponse:
        url = self._completions_url()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "mini-agent/0.1.0",
        }
        # 若网关（如 OpenCode Go）支持/要求会话路由与 Prompt Cache 粘性头，透传真实的稳定 session_id
        effective_sid = session_id or ("mini-agent-default" if "opencode.ai" in self.base_url else None)
        if effective_sid:
            headers["x-opencode-session"] = effective_sid

        last_error: LLMError | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw_text = resp.read().decode("utf-8")
                raw_json = json.loads(raw_text)
                return OutputParser.parse_openai_response(raw_json)
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
                last_error = self._classify_http_error(exc.code, err_body)
            except urllib.error.URLError as exc:
                last_error = LLMTimeoutError(f"网络请求失败: {exc.reason}")
            except TimeoutError:
                last_error = LLMTimeoutError(f"LLM 请求超时（>{self.timeout}s）")
            except json.JSONDecodeError as exc:
                last_error = LLMError(f"LLM 返回非合法 JSON: {exc}", retryable=False)

            # 仅对可重试错误执行指数退避重试
            if not last_error.retryable or attempt >= self.max_retries:
                raise last_error
            time.sleep(self.retry_backoff_sec * (2**attempt))

        assert last_error is not None
        raise last_error

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        *,
        session_id: str | None = None,
        on_token: Callable[[str], None] | None = None,
        on_ack: Callable[[str], None] | None = None,
    ) -> tuple[LLMResponse, LatencyMetrics]:
        """
        流式 SSE 请求接口（支持真实 TTFA / TTFT / TTFC 指标拆解，呼应模块一 题 1）。
        解析 OpenAI-compatible `stream=True` 的 `data: {...}` 分片，聚合文本与增量 tool_calls。
        """
        req_start = time.perf_counter()
        ttfa_ms: float | None = None
        ttft_ms: float | None = None

        if on_ack is not None:
            on_ack("正在请求模型...")
            ttfa_ms = (time.perf_counter() - req_start) * 1000

        url = self._completions_url()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "text/event-stream",
            "User-Agent": "mini-agent/0.1.0",
        }
        effective_sid = session_id or ("mini-agent-default" if "opencode.ai" in self.base_url else None)
        if effective_sid:
            headers["x-opencode-session"] = effective_sid
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")

        content_parts: list[str] = []
        thought_parts: list[str] = []
        tool_accum: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        saw_done = False
        usage = TokenUsage()

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        saw_done = True
                        break
                    chunk = json.loads(data_str)

                    if chunk.get("usage"):
                        u = chunk["usage"]
                        usage = TokenUsage(
                            prompt_tokens=int(u.get("prompt_tokens") or 0),
                            completion_tokens=int(u.get("completion_tokens") or 0),
                            total_tokens=int(u.get("total_tokens") or 0),
                        )

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = str(c0["finish_reason"])
                    delta = c0.get("delta") or {}

                    if delta.get("reasoning_content"):
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - req_start) * 1000
                        thought_parts.append(str(delta["reasoning_content"]))

                    if delta.get("content"):
                        tok = str(delta["content"])
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - req_start) * 1000
                        content_parts.append(tok)
                        if on_token is not None:
                            on_token(tok)

                    for tc_delta in delta.get("tool_calls") or []:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - req_start) * 1000
                        idx = int(tc_delta.get("index", 0))
                        slot = tool_accum.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if tc_delta.get("id"):
                            slot["id"] += str(tc_delta["id"])
                        fn = tc_delta.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            slot["arguments"] += str(fn["arguments"])
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
            raise self._classify_http_error(exc.code, err_body) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise LLMTimeoutError(f"流式请求网络/超时失败: {exc}") from exc

        ttfc_ms = (time.perf_counter() - req_start) * 1000

        # A15 修复：若连接提前 EOF（既无显式 finish_reason 又无 [DONE] 结束标志），
        # 绝不能误标为正常 stop，必须标为 incomplete 且禁止执行任何残缺工具调用！
        is_premature_eof = finish_reason is None and not saw_done
        effective_finish = "incomplete" if is_premature_eof else (finish_reason or "stop")
        effective_tool_calls = (
            []
            if is_premature_eof
            else [
                {
                    "id": slot["id"],
                    "type": "function",
                    "function": {"name": slot["name"], "arguments": slot["arguments"]},
                }
                for _, slot in sorted(tool_accum.items())
            ]
        )

        # 复用 OutputParser 组装统一 ToolCall 容错逻辑
        synthesized_raw: dict[str, Any] = {
            "choices": [
                {
                    "finish_reason": effective_finish,
                    "message": {
                        "role": "assistant",
                        "content": "".join(content_parts),
                        "reasoning_content": "".join(thought_parts) or None,
                        "tool_calls": effective_tool_calls,
                    },
                }
            ],
            "usage": usage.to_dict(),
        }
        parsed = OutputParser.parse_openai_response(synthesized_raw)
        metrics = LatencyMetrics(
            ttfa_ms=ttfa_ms,
            ttft_ms=ttft_ms,
            ttfc_ms=ttfc_ms,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
        )
        return parsed, metrics

    @staticmethod
    def _classify_http_error(status_code: int, body: str) -> LLMError:
        if status_code in (401, 403):
            return LLMAuthError(f"LLM 鉴权失败 (HTTP {status_code}): {body}", status_code=status_code)
        if status_code == 429:
            return LLMRateLimitError(f"LLM 触发限流 (HTTP 429): {body}", status_code=429)
        if status_code >= 500:
            return LLMError(
                f"LLM 服务端错误 (HTTP {status_code}): {body}",
                retryable=True,
                status_code=status_code,
            )
        return LLMError(
            f"LLM 请求参数错误 (HTTP {status_code}): {body}",
            retryable=False,
            status_code=status_code,
        )
