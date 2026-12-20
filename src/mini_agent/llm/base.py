"""
LLM 客户端抽象基类与异常体系。

设计目的：
- 将 Agent Runtime 与具体 LLM 厂商彻底解耦。
- 明确区分“可重试异常”（网络抖动、超时、429 限流、5xx 服务端错误）与
  “不可重试异常”（401 认证失败、400 请求格式错误），避免无效重试或直接崩溃。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from mini_agent.types import LLMResponse


class LLMError(Exception):
    """LLM 调用层通用异常基类。"""

    def __init__(self, message: str, *, retryable: bool = False, status_code: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


class LLMAuthError(LLMError):
    """API Key 缺失、无效或权限不足（不可重试）。"""

    def __init__(self, message: str, status_code: int | None = 401):
        super().__init__(message, retryable=False, status_code=status_code)


class LLMRateLimitError(LLMError):
    """触发服务端频率限制 429（可退避重试）。"""

    def __init__(self, message: str, status_code: int | None = 429):
        super().__init__(message, retryable=True, status_code=status_code)


class LLMTimeoutError(LLMError):
    """网络请求或模型响应超时（可退避重试）。"""

    def __init__(self, message: str):
        super().__init__(message, retryable=True, status_code=None)


class BaseLLMClient(ABC):
    """所有 LLM 客户端（真实 API / Mock 客户端）的统一接口。"""

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        """
        向大模型发送标准化消息列表与可用工具 Schema，返回解析后的 LLMResponse。

        参数:
            messages: OpenAI-compatible 格式的消息列表。
            tools: 由 ToolRegistry 导出的函数工具 Schema 列表。
            temperature: 采样温度（Agent 工具调用场景默认偏低，提高确定性）。
        """
