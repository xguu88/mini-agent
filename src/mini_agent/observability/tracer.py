"""
可观测性与执行轨迹（Trace / Execution Log）模块。

设计改进：
1. 异常隔离：写日志文件失败（如磁盘权限不足、路径被占用）仅记录告警并保留内存轨迹，
   绝不中断主对话流程，更不影响 Session/Todo 业务数据落盘。
2. 隐私与脱敏开关：`include_debug_details=False`（默认）时，落盘 JSONL 仅保存工具名、
   状态、耗时、调用 ID、Token 统计与脱敏摘要，不把模型原始思考链或召回记忆原文直接写入外部日志；
   需要排查时可显式开启 `include_debug_details=True`。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from mini_agent.types import AgentRunResult, utc_now_iso

logger = logging.getLogger(__name__)


class ExecutionTracer:
    """记录每次 Agent Run 的全链路轨迹与工具执行详情。"""

    def __init__(
        self,
        log_file: str | Path | None = None,
        *,
        include_debug_details: bool = False,
    ):
        self._log_file = Path(log_file) if log_file else None
        self.include_debug_details = include_debug_details
        self._history: list[AgentRunResult] = []
        self.last_write_error: str | None = None

    def record_run(self, result: AgentRunResult) -> None:
        self._history.append(result)
        if not self._log_file:
            return
        try:
            self._log_file.parent.mkdir(parents=True, exist_ok=True)
            payload = self._serialize_for_log(result)
            with self._log_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.last_write_error = None
        except OSError as exc:
            # 日志写入属于旁路观测能力，IO 故障绝不能拖垮主业务流程
            self.last_write_error = f"{type(exc).__name__}: {exc}"
            logger.warning("写入 Trace 日志失败（已降级为仅内存保存）: %s", self.last_write_error)

    def _serialize_for_log(self, result: AgentRunResult) -> dict[str, Any]:
        if self.include_debug_details:
            return {"logged_at": utc_now_iso(), **result.to_dict()}

        sanitized_steps = []
        for s in result.steps:
            sanitized_steps.append(
                {
                    "step_index": s.step_index,
                    "llm_latency_ms": round(s.llm_latency_ms, 2),
                    "tool_calls": [
                        {"id": tc.get("id"), "name": tc.get("name")} for tc in s.tool_calls
                    ],
                    "tool_results": [
                        {
                            "tool_call_id": tr.get("tool_call_id"),
                            "tool_name": tr.get("tool_name"),
                            "success": tr.get("success"),
                            "duration_ms": tr.get("duration_ms"),
                        }
                        for tr in s.tool_results
                    ],
                    "usage": s.usage.to_dict(),
                    "error": s.error,
                }
            )
        return {
            "logged_at": utc_now_iso(),
            "run_id": result.run_id,
            "session_id": result.session_id,
            "turn_id": result.turn_id,
            "status": result.status,
            "steps": sanitized_steps,
            "total_usage": result.total_usage.to_dict(),
            "summary_usage": result.summary_usage.to_dict(),
            "compacted": result.compacted,
            "recalled_memory_count": len(result.recalled_memories),
            "duration_ms": round(result.duration_ms, 2),
            "error": result.error,
        }

    def get_history(self, session_id: str | None = None) -> list[AgentRunResult]:
        if session_id is None:
            return list(self._history)
        return [r for r in self._history if r.session_id == session_id]

    def get_last(self, session_id: str | None = None) -> AgentRunResult | None:
        items = self.get_history(session_id=session_id)
        return items[-1] if items else None

    @staticmethod
    def format_run(result: AgentRunResult) -> str:
        """将单次 AgentRunResult 渲染为人类易读的 Trace 摘要。"""
        lines = [
            f"=== Trace [{result.run_id}] | session={result.session_id} | turn={result.turn_id} ===",
            (
                f"状态: {result.status} | 总耗时: {result.duration_ms:.1f}ms | "
                f"步数: {len(result.steps)} | "
                f"Tokens(in/out/total): {result.total_usage.prompt_tokens}/"
                f"{result.total_usage.completion_tokens}/{result.total_usage.total_tokens} | "
                f"摘要Tokens: {result.summary_usage.total_tokens} | "
                f"压缩触发: {'是' if result.compacted else '否'}"
            ),
        ]
        if result.recalled_memories:
            lines.append(f"召回记忆({len(result.recalled_memories)}): {result.recalled_memories}")
        if result.error:
            lines.append(f"错误信息: {result.error}")

        for step in result.steps:
            lines.append(
                f"  [Step {step.step_index}] LLM={step.llm_latency_ms:.1f}ms "
                f"tokens={step.usage.total_tokens}"
            )
            if step.thought:
                lines.append(f"    Thought: {step.thought[:140]}")
            for tc, tr in zip(step.tool_calls, step.tool_results):
                status_tag = "OK" if tr["success"] else "FAIL"
                lines.append(
                    f"    Tool -> {tc['name']}({json.dumps(tc['arguments'], ensure_ascii=False)}) "
                    f"[{status_tag}, {tr['duration_ms']:.1f}ms] => {str(tr['output'])[:120]}"
                )
            if step.assistant_content and not step.tool_calls:
                lines.append(f"    Answer: {step.assistant_content[:140]}")
        return "\n".join(lines)
