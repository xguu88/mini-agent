"""
工具抽象、JSON Schema 参数校验与工具注册表（ToolRegistry）。

核心设计考量：
1. 标准化 Schema：每个工具声明 `name`、`description`、`parameters`（标准 JSON Schema），
   通过 `to_openai_schema()` 统一暴露给 LLM，由 LLM 自主决策是否调用及如何传参。
2. 会话隔离上下文（ToolContext）：执行工具时透传 `session_id` / `user_id`，
   让有状态工具（如 `todo`）天然按窗口隔离，无需让模型手动猜 session_id。
3. 错误即观测（Error-as-Observation）：工具未注册、参数校验失败或执行抛异常时，
   绝不让整个 Agent 进程崩溃，而是返回清晰的错误提示作为 `role="tool"` 喂回给 LLM，
   让模型具备自我纠正能力（例如补齐缺失参数或换用正确工具）。
4. 输出长度防护：对超长工具输出执行“保留头尾 + 截断提示”，防止单次工具结果撑爆 Context。
"""

from __future__ import annotations

import json
import time
import urllib.error
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

from mini_agent.types import ToolCall, ToolResult


class TransientToolError(RuntimeError):
    """
    工具显式声明的可重试瞬态异常（如外部接口偶发超时、连接重置、上游 503）。
    仅对 `ToolSpec(retryable=True, side_effect=False)` 的只读/幂等同步工具触发原地退避重试。
    """


# 允许触发同步原地自动重试的瞬态异常白名单（确定性错误如 ValueError/KeyError 绝不原地重试）
_TRANSIENT_EXCEPTIONS = (
    TransientToolError,
    TimeoutError,
    ConnectionError,
    urllib.error.URLError,
)


@dataclass(frozen=True)
class ToolSpec:
    """工具运行时元数据声明（驱动同步瞬态重试边界与异步执行策略）。"""

    name: str
    execution_mode: Literal["sync", "async"] = "sync"
    timeout_sec: float = 30.0
    retryable: bool = False
    max_retries: int = 2
    retry_backoff_sec: float = 0.05
    side_effect: bool = False
    requires_confirmation: bool = False


@dataclass(frozen=True)
class ToolContext:
    """
    工具执行时透传的运行时上下文（由 Runtime 注入，不由 LLM 伪造）。
    除 `session_id` / `user_id` 外，透传来源标识与幂等操作键，支撑：
    - 异步作业完整溯源（origin_run_id / origin_tool_call_id / task_id / task_version）；
    - 本地写工具与 post_tool 检查点的同事务原子落盘（operation_key）。
    """

    session_id: str = "default"
    user_id: str = "default_user"
    run_id: str = ""
    tool_call_id: str = ""
    task_id: str = ""
    task_version: int = 1
    operation_key: str = ""


class BaseTool(ABC):
    """所有 Agent 工具的抽象基类。"""

    name: str = ""
    description: str = ""
    # 标准 JSON Schema（type: object, properties: {...}, required: [...]）
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    @abstractmethod
    def run(self, arguments: dict[str, Any], context: ToolContext) -> str:
        """执行具体工具逻辑，返回给 LLM 阅读的字符串结果。"""

    def to_openai_schema(self) -> dict[str, Any]:
        """导出为 OpenAI-compatible Function Calling 工具定义。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> list[str]:
    """
    轻量级 JSON Schema 参数校验器（零第三方依赖）。

    覆盖 Agent 工具调用最常见的 4 类模型幻觉错误：
    1. 漏传 `required` 必填参数
    2. 传入了 Schema 未声明的未知字段（仅当 additionalProperties 为 False 时校验）
    3. 字段类型错误（例如把 integer 传成 string，或把 boolean 当成 int）
    4. 字段取值不在 `enum` 允许集合中
    """
    errors: list[str] = []
    if not isinstance(arguments, dict):
        return ["arguments 必须是一个 JSON 对象（dict）"]

    properties = schema.get("properties") or {}
    required = schema.get("required") or []

    # 1. 检查必填参数
    for field_name in required:
        if field_name not in arguments or arguments[field_name] is None:
            errors.append(f"缺少必填参数 '{field_name}'")

    # 2. 检查未知参数（若 Schema 显式禁止额外字段）
    if schema.get("additionalProperties") is False:
        unknown_keys = [k for k in arguments if k not in properties]
        if unknown_keys:
            errors.append(f"包含未定义参数: {', '.join(unknown_keys)}")

    # 3. 检查字段类型与枚举值
    for key, value in arguments.items():
        if key not in properties or value is None:
            continue
        prop_schema = properties[key]
        expected_type = prop_schema.get("type")
        if expected_type and not _check_json_type(value, expected_type):
            errors.append(
                f"参数 '{key}' 类型错误：期望 {expected_type}，实际得到 {type(value).__name__}"
            )
            continue

        allowed_enum = prop_schema.get("enum")
        if allowed_enum is not None and value not in allowed_enum:
            errors.append(
                f"参数 '{key}' 取值非法：'{value}' 不在允许值 {allowed_enum} 中"
            )

    return errors


def _check_json_type(value: Any, expected: str) -> bool:
    """校验 Python 值是否匹配 JSON Schema 基础类型（注意 Python 中 bool 是 int 的子类）。"""
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


def truncate_tool_output(text: str, max_chars: int = 4000) -> str:
    """
    对超长工具输出执行头尾保留截断。
    保留头部（通常包含结构/摘要）与尾部（通常包含报错栈或最终汇总），避免信息丢失过重。
    """
    if len(text) <= max_chars:
        return text
    head_len = int(max_chars * 0.65)
    tail_len = max_chars - head_len
    omitted = len(text) - max_chars
    return (
        f"{text[:head_len]}\n\n"
        f"... [工具输出过长，已截断中间 {omitted} 字符以保护上下文窗口] ...\n\n"
        f"{text[-tail_len:]}"
    )


class ToolRegistry:
    """工具注册中心：统一管理工具注册、Schema 导出和安全调度执行。"""

    def __init__(self, max_output_chars: int = 4000):
        self._tools: dict[str, BaseTool] = {}
        self.max_output_chars = max_output_chars

    def register(self, tool: BaseTool) -> None:
        """注册一个工具实例；重名时显式报错防止静默覆盖。"""
        if not tool.name or not tool.name.strip():
            raise ValueError("工具名称不能为空")
        if tool.name in self._tools:
            raise ValueError(f"工具 '{tool.name}' 已注册，请勿重复注册")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    def get_openai_schemas(self) -> list[dict[str, Any]]:
        """返回全部已注册工具的 OpenAI Function Calling Schema 列表。"""
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def execute(self, tool_call: ToolCall, context: ToolContext | None = None) -> ToolResult:
        """
        安全执行一次 ToolCall：
        parse_error 检查 -> 查找工具 -> Schema 参数校验 -> 执行 -> 捕获异常 -> 长度防护。
        """
        ctx = context or ToolContext()
        start = time.perf_counter()

        # 1. 若 OutputParser 解析 JSON 参数时已报错，直接把错误反馈给 LLM
        if tool_call.parse_error:
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                success=False,
                output=f"[工具调用参数解析失败] {tool_call.parse_error}。请修正为合法 JSON 对象后重试。",
                duration_ms=(time.perf_counter() - start) * 1000,
                error=tool_call.parse_error,
            )

        # 2. 查找已注册工具
        tool = self._tools.get(tool_call.name)
        if tool is None:
            available = ", ".join(self.list_names()) or "无"
            err = f"未知工具 '{tool_call.name}'，当前可用工具: [{available}]"
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                success=False,
                output=f"[工具调用错误] {err}",
                duration_ms=(time.perf_counter() - start) * 1000,
                error=err,
            )

        # 3. 依据工具声明的 JSON Schema 校验参数
        validation_errors = validate_arguments(tool.parameters, tool_call.arguments)
        if validation_errors:
            err = "; ".join(validation_errors)
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                success=False,
                output=(
                    f"[工具参数校验失败] 工具 '{tool.name}' 参数不合法: {err}。\n"
                    f"参考 Schema: {json.dumps(tool.parameters, ensure_ascii=False)}"
                ),
                duration_ms=(time.perf_counter() - start) * 1000,
                error=err,
            )

        # 4. 执行工具（含基于 ToolSpec 的受控瞬态异常自动原地重试）
        #    安全边界（防重复副作用铁律）：
        #    - 仅当工具显式声明 `spec.retryable=True` 且 `spec.side_effect=False` 时才允许原地重试；
        #    - 即使写工具误配了 retryable=True，只要 side_effect=True 也坚决禁止盲目原地重试；
        #    - 仅对瞬态异常（TimeoutError / ConnectionError / URLError / TransientToolError）退避重试，
        #      对 ValueError / ZeroDivisionError 等确定性错误立即失败并交回 LLM 自我修正。
        spec = getattr(tool, "spec", None)
        can_retry_in_place = bool(
            spec is not None
            and getattr(spec, "execution_mode", "sync") == "sync"
            and getattr(spec, "retryable", False)
            and not getattr(spec, "side_effect", False)
        )
        max_retries = max(0, int(getattr(spec, "max_retries", 2))) if can_retry_in_place else 0
        backoff_sec = max(0.0, float(getattr(spec, "retry_backoff_sec", 0.05))) if can_retry_in_place else 0.0

        attempts = 0
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            attempts = attempt + 1
            try:
                raw_output = tool.run(tool_call.arguments, ctx)
                output_str = str(raw_output) if raw_output is not None else ""
                safe_output = truncate_tool_output(output_str, max_chars=self.max_output_chars)
                return ToolResult(
                    tool_call_id=tool_call.id,
                    tool_name=tool.name,
                    success=True,
                    output=safe_output,
                    duration_ms=(time.perf_counter() - start) * 1000,
                    attempts=attempts,
                )
            except Exception as exc:  # noqa: BLE001 - 工具沙箱边界必须捕获全部异常防止 Runtime 崩溃
                last_exc = exc
                is_transient = isinstance(exc, _TRANSIENT_EXCEPTIONS)
                # 仅当属于瞬态故障且尚有剩余重试额度时才退避重试
                if can_retry_in_place and is_transient and attempt < max_retries:
                    if backoff_sec > 0:
                        time.sleep(backoff_sec * (2**attempt))
                    continue
                break

        assert last_exc is not None
        err = f"{type(last_exc).__name__}: {last_exc}"
        retry_note = f"（已自动重试 {attempts - 1} 次仍失败）" if attempts > 1 else ""
        return ToolResult(
            tool_call_id=tool_call.id,
            tool_name=tool.name,
            success=False,
            output=f"[工具执行异常] 工具 '{tool.name}' 运行失败{retry_note}: {err}",
            duration_ms=(time.perf_counter() - start) * 1000,
            error=err,
            attempts=attempts,
        )
