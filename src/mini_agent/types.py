"""
Mini-Agent 核心数据模型定义。

设计原则（为什么要单独定义一套内部协议，而不是直接到处传裸 dict？）：
1. 强类型边界：将 LLM 厂商协议与 Agent 内部状态解耦，换模型或换接口只需改 Adapter。
2. 可序列化：所有核心数据结构均支持 `to_dict()` / `from_dict()`，方便 Session 持久化与 Trace 落盘。
3. 显式建模：区分 `thought`（思考过程）、`tool_calls`（工具调用意图）和 `content`（面向用户的内容），
   便于后续在 Context 管理时按需裁剪（例如跨轮次后剥离冗长思考，避免污染上下文）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

# 消息角色遵循工业界标准的四元协议：
# - system: 系统指令与稳定前缀（利于服务端 KV Cache 复用）
# - user: 用户输入（或系统注入的动态上下文提示）
# - assistant: 模型回复（可能包含文本、思考过程，以及一个或多个 tool_calls）
# - tool: 工具执行结果，必须通过 tool_call_id 与前一条 assistant 的 tool_calls 严格配对
Role = Literal["system", "user", "assistant", "tool"]


def utc_now_iso() -> str:
    """返回标准 UTC ISO-8601 时间戳，用于 Session 元数据与 Trace 记录。"""
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ToolCall:
    """表示 LLM 发起的单次工具调用请求。"""

    id: str  # 唯一调用 ID（用于将 tool 返回结果精确回填给 LLM）
    name: str  # 目标工具名称（必须已在 ToolRegistry 注册）
    arguments: dict[str, Any] = field(default_factory=dict)  # 解析后的结构化参数
    raw_arguments: str | None = None  # 原始参数字符串（当 JSON 解析失败时用于调试与错误反馈）
    parse_error: str | None = None  # 若模型吐出的 arguments 不是合法 JSON，记录错误信息供自修复

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "arguments": self.arguments,
            "raw_arguments": self.raw_arguments,
            "parse_error": self.parse_error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolCall:
        return cls(
            id=data["id"],
            name=data["name"],
            arguments=data.get("arguments", {}),
            raw_arguments=data.get("raw_arguments"),
            parse_error=data.get("parse_error"),
        )


@dataclass
class Message:
    """
    会话中的单条标准消息。

    关键设计点：
    - `thought` 与 `content` 分开存放：这样在序列化给 LLM 的历史消息时，可以选择不把早期轮次的
      内部思考过程重复塞回上下文，节省 Token 并降低“旧思路锚定”效应；同时在 Trace 和调试中完整保留。
    - `turn_id` 标记该消息属于哪一轮用户交互：在 Context 压缩（Compaction）时，
      可以按完整“轮次”切分，绝不会把 assistant(tool_calls) 和紧随其后的 tool(result) 拆散！
    """

    role: Role
    content: str = ""
    thought: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None  # 仅 role == "tool" 时有效
    name: str | None = None  # 仅 role == "tool" 时有效，记录工具名
    turn_id: int | None = None  # 所属对话轮次编号（从 1 开始）
    created_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_openai_dict(self, include_thought: bool = False) -> dict[str, Any]:
        """
        将内部 Message 转换为 OpenAI-compatible Chat Completions 协议格式。

        注意：OpenAI 协议对 tool_calls 与 tool 消息有严格配对校验：
        - assistant 携带 tool_calls 时，arguments 必须是 JSON 字符串。
        - 紧随其后的每条 tool 消息必须携带对应的 tool_call_id。
        """
        import json

        if self.role == "assistant":
            text = self.content
            if include_thought and self.thought:
                text = f"<thought>{self.thought}</thought>\n{text}".strip()
            payload: dict[str, Any] = {"role": "assistant", "content": text}
            if self.tool_calls:
                payload["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": (
                                tc.raw_arguments
                                if tc.raw_arguments is not None
                                else json.dumps(tc.arguments, ensure_ascii=False)
                            ),
                        },
                    }
                    for tc in self.tool_calls
                ]
                # 部分 OpenAI 兼容接口要求有 tool_calls 且无正文时 content 为 "" 或 None
                if not payload["content"]:
                    payload["content"] = ""
            return payload

        if self.role == "tool":
            payload = {
                "role": "tool",
                "tool_call_id": self.tool_call_id or "",
                "content": self.content,
            }
            if self.name:
                payload["name"] = self.name
            return payload

        return {"role": self.role, "content": self.content}

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "thought": self.thought,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "turn_id": self.turn_id,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        return cls(
            role=data["role"],
            content=data.get("content", ""),
            thought=data.get("thought"),
            tool_calls=[ToolCall.from_dict(tc) for tc in data.get("tool_calls", [])],
            tool_call_id=data.get("tool_call_id"),
            name=data.get("name"),
            turn_id=data.get("turn_id"),
            created_at=data.get("created_at", utc_now_iso()),
            metadata=data.get("metadata", {}),
        )


@dataclass
class TokenUsage:
    """记录单次 LLM 调用或整次 Agent Run 的 Token 消耗。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: TokenUsage) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class LLMResponse:
    """
    经过 OutputParser 标准化解析后的 LLM 响应。

    无论底层模型采用：
    1. 原生 Function Calling (`tool_calls`)
    2. 推理模型字段 (`reasoning_content`) 或 `<think>` 标签
    3. 纯文本 ReAct 协议 (`<thought>` / `<tool_call>` / 最终回答)
    最终都会被归一成这一个统一结构，让 Agent Loop 逻辑保持极简和清晰。
    """

    content: str = ""  # 可展示给用户的文本内容（若是最终回复，即为最终答案）
    thought: str | None = None  # 提取出的模型思考过程
    tool_calls: list[ToolCall] = field(default_factory=list)  # 提取出的工具调用列表
    finish_reason: str = "stop"  # stop / tool_calls / length 等
    usage: TokenUsage = field(default_factory=TokenUsage)
    raw_response: dict[str, Any] = field(default_factory=dict)

    @property
    def has_tool_calls(self) -> bool:
        """判断是否需要进入工具执行分支（Step 2 -> Step 3）。"""
        return len(self.tool_calls) > 0


@dataclass
class ToolResult:
    """单次工具执行的标准化返回值（含重试尝试次数便于 Trace 观测）。"""

    tool_call_id: str
    tool_name: str
    success: bool
    output: str  # 喂回给 LLM 的字符串观测结果（成功数据或可读的错误说明）
    duration_ms: float = 0.0
    error: str | None = None
    attempts: int = 1  # 实际执行次数（发生瞬态自动重试时 > 1）

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "success": self.success,
            "output": self.output,
            "duration_ms": round(self.duration_ms, 2),
            "error": self.error,
            "attempts": self.attempts,
        }


@dataclass
class StepTrace:
    """记录 Agent Loop 中单步（一次 LLM 思考 + 可选的多次工具调用）的完整轨迹。"""

    step_index: int
    llm_latency_ms: float
    thought: str | None = None
    assistant_content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "llm_latency_ms": round(self.llm_latency_ms, 2),
            "thought": self.thought,
            "assistant_content": self.assistant_content,
            "tool_calls": self.tool_calls,
            "tool_results": self.tool_results,
            "usage": self.usage.to_dict(),
            "error": self.error,
        }


@dataclass
class AgentRunResult:
    """单次用户输入触发的一次完整 Agent Run 的执行结果与可观测摘要。"""

    run_id: str
    session_id: str
    turn_id: int
    final_answer: str
    status: Literal["completed", "incomplete", "max_steps_reached", "max_turns_reached", "error"]
    steps: list[StepTrace] = field(default_factory=list)
    total_usage: TokenUsage = field(default_factory=TokenUsage)
    summary_usage: TokenUsage = field(default_factory=TokenUsage)  # Context 压缩摘要单独消耗的 Token
    compacted: bool = False  # 本轮运行前是否触发了 Context 压缩
    recalled_memories: list[str] = field(default_factory=list)  # 本轮召回的记忆条目
    duration_ms: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "final_answer": self.final_answer,
            "status": self.status,
            "steps": [s.to_dict() for s in self.steps],
            "total_usage": self.total_usage.to_dict(),
            "summary_usage": self.summary_usage.to_dict(),
            "compacted": self.compacted,
            "recalled_memories": self.recalled_memories,
            "duration_ms": round(self.duration_ms, 2),
            "error": self.error,
        }


@dataclass
class SessionState:
    """
    单个独立会话（窗口）的完整状态容器。

    设计说明：
    用户 A 同时打开窗口 1（查天气记待办）和窗口 2（写周报记待办）时，
    分别对应两个独立的 SessionState 实例（不同 session_id），彼此的对话历史、
    压缩摘要、轮次计数以及待办数据完全隔离，互不干扰。
    """

    session_id: str
    user_id: str = "default_user"
    title: str = ""
    messages: list[Message] = field(default_factory=list)
    summary: str = ""  # Context 压缩后保留的早期历史摘要
    turn_count: int = 0  # 已完成的对话轮次数（用于最大轮次限制）
    compaction_count: int = 0  # 累计压缩次数（用于观测与调试）
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "title": self.title,
            "messages": [m.to_dict() for m in self.messages],
            "summary": self.summary,
            "turn_count": self.turn_count,
            "compaction_count": self.compaction_count,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionState:
        return cls(
            session_id=data["session_id"],
            user_id=data.get("user_id", "default_user"),
            title=data.get("title", ""),
            messages=[Message.from_dict(m) for m in data.get("messages", [])],
            summary=data.get("summary", ""),
            turn_count=data.get("turn_count", 0),
            compaction_count=data.get("compaction_count", 0),
            created_at=data.get("created_at", utc_now_iso()),
            updated_at=data.get("updated_at", utc_now_iso()),
            metadata=data.get("metadata", {}),
        )
