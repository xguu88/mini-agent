"""
同步 / 异步工具元数据、后台 Worker 与异步完成事件回流（呼应模块四 题 1）。

核心工程细节：
1. `ToolSpec` 元数据标注工具的执行模式（`sync` / `async`）、超时、可重试性、副作用和是否需确认。
2. 协议严格配对原则：
   - 当 LLM 发起异步工具调用（例如 `generate_report`）时，工具执行器**立刻**返回一条与原
     `tool_call_id` 配对的结果：`{"status": "accepted", "job_id": "job_xxx"}`，让当前 Turn 立即收口，
     前台会话回到 IDLE 可继续正常聊天；
   - 后台 Worker 在线程池中异步完成耗时任务，将结果写入 SQLite `tool_jobs` 状态机
     (`PENDING -> RUNNING -> SUCCEEDED / FAILED / RETRY_WAIT / TIMED_OUT / CANCELLED`)，
     并通过回调发出独立的 `tool_completed` 事件（绝不向已配对的 `tool_call_id` 追加重复 `tool` 消息！）。
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from mini_agent.storage import open_sqlite
from mini_agent.tools.base import BaseTool, ToolContext, ToolSpec
from mini_agent.types import utc_now_iso


@dataclass
class ToolJob:
    """后台异步工具作业持久化状态。"""

    job_id: str
    session_id: str
    user_id: str
    origin_run_id: str
    origin_tool_call_id: str
    task_id: str
    task_version: int
    tool_name: str
    arguments: dict[str, Any]
    status: str = "PENDING"  # PENDING | RUNNING | SUCCEEDED | FAILED | RETRY_WAIT | TIMED_OUT | CANCELLED
    result_text: str = ""
    error: str = ""
    retry_count: int = 0
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "origin_run_id": self.origin_run_id,
            "origin_tool_call_id": self.origin_tool_call_id,
            "task_id": self.task_id,
            "task_version": self.task_version,
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "status": self.status,
            "result_text": self.result_text,
            "error": self.error,
            "retry_count": self.retry_count,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class ToolJobStore:
    """异步工具作业状态机持久化层（SQLite 或内存）。"""

    def __init__(self, db_path: str | Path | None = None):
        self._db_path = Path(db_path) if db_path else None
        self._jobs: dict[str, ToolJob] = {}
        if self._db_path:
            with open_sqlite(self._db_path):
                pass

    def save(self, job: ToolJob) -> None:
        job.updated_at = utc_now_iso()
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO tool_jobs
                        (job_id, session_id, user_id, origin_run_id, origin_tool_call_id,
                         task_id, task_version, tool_name, arguments_json, status,
                         result_text, error, retry_count, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(job_id) DO UPDATE SET
                            status=excluded.status,
                            result_text=excluded.result_text,
                            error=excluded.error,
                            retry_count=excluded.retry_count,
                            updated_at=excluded.updated_at
                        """,
                        (
                            job.job_id,
                            job.session_id,
                            job.user_id,
                            job.origin_run_id,
                            job.origin_tool_call_id,
                            job.task_id,
                            job.task_version,
                            job.tool_name,
                            json.dumps(job.arguments, ensure_ascii=False),
                            job.status,
                            job.result_text,
                            job.error,
                            job.retry_count,
                            job.created_at,
                            job.updated_at,
                        ),
                    )
            return
        self._jobs[job.job_id] = job

    def get(self, job_id: str) -> ToolJob | None:
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                row = conn.execute("SELECT * FROM tool_jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_job(row) if row else None
        return self._jobs.get(job_id)

    def list_for_session(self, session_id: str) -> list[ToolJob]:
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                rows = conn.execute(
                    "SELECT * FROM tool_jobs WHERE session_id = ? ORDER BY created_at ASC",
                    (session_id,),
                ).fetchall()
            return [self._row_to_job(r) for r in rows]
        return [j for j in self._jobs.values() if j.session_id == session_id]

    @staticmethod
    def _row_to_job(row: Any) -> ToolJob:
        return ToolJob(
            job_id=row["job_id"],
            session_id=row["session_id"],
            user_id=row["user_id"],
            origin_run_id=row["origin_run_id"],
            origin_tool_call_id=row["origin_tool_call_id"],
            task_id=row["task_id"],
            task_version=int(row["task_version"]),
            tool_name=row["tool_name"],
            arguments=json.loads(row["arguments_json"] or "{}"),
            status=row["status"],
            result_text=row["result_text"],
            error=row["error"],
            retry_count=int(row["retry_count"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


class AsyncToolExecutor:
    """
    基于标准库 `ThreadPoolExecutor` 的轻量异步工具执行器（零 Redis/Celery 依赖）。
    提交即刻返回 `accepted + job_id`，后台完成后通过 `on_complete(job)` 回调通知 EventRouter。
    """

    def __init__(
        self,
        job_store: ToolJobStore | None = None,
        *,
        max_workers: int = 4,
        on_complete: Callable[[ToolJob], None] | None = None,
    ):
        self.job_store = job_store or ToolJobStore()
        self.on_complete = on_complete
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="mini_agent_async")
        self._cancelled_jobs: set[str] = set()

    def submit(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        worker_fn: Callable[[dict[str, Any]], str],
        session_id: str,
        user_id: str = "default_user",
        origin_run_id: str = "",
        origin_tool_call_id: str = "",
        task_id: str = "",
        task_version: int = 1,
        max_retries: int = 0,
    ) -> ToolJob:
        """创建持久化 Job 并提交到后台线程池，立刻返回处于 PENDING 态的 Job。"""
        job = ToolJob(
            job_id=f"job_{uuid.uuid4().hex[:10]}",
            session_id=session_id,
            user_id=user_id,
            origin_run_id=origin_run_id,
            origin_tool_call_id=origin_tool_call_id,
            task_id=task_id,
            task_version=task_version,
            tool_name=tool_name,
            arguments=dict(arguments),
            status="PENDING",
        )
        self.job_store.save(job)
        self._pool.submit(self._run_worker, job.job_id, worker_fn, max_retries)
        return job

    def cancel(self, job_id: str) -> bool:
        self._cancelled_jobs.add(job_id)
        job = self.job_store.get(job_id)
        if job and job.status in ("PENDING", "RUNNING", "RETRY_WAIT"):
            job.status = "CANCELLED"
            self.job_store.save(job)
            return True
        return False

    def wait_for(self, job_id: str, timeout: float = 5.0) -> ToolJob | None:
        """测试辅助：轮询等待指定 Job 进入终态。"""
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            job = self.job_store.get(job_id)
            if job and job.status in ("SUCCEEDED", "FAILED", "TIMED_OUT", "CANCELLED"):
                return job
            time.sleep(0.01)
        return self.job_store.get(job_id)

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)

    def _run_worker(
        self,
        job_id: str,
        worker_fn: Callable[[dict[str, Any]], str],
        max_retries: int,
    ) -> None:
        """
        严格分离「业务执行」与「完成通知投递」（修复 A12）：
        - `worker_fn` 一旦执行成功并落库 `SUCCEEDED`，绝不再因通知回调抛异常而重跑业务或改写为 FAILED；
        - 通知投递单独重试并记录告警，保证业务副作用计数始终精确为 1。
        """
        job = self.job_store.get(job_id)
        if job is None:
            return

        finished_job: ToolJob | None = None
        for attempt in range(max_retries + 1):
            if job_id in self._cancelled_jobs:
                job.status = "CANCELLED"
                self.job_store.save(job)
                return

            job.status = "RUNNING"
            self.job_store.save(job)
            try:
                output = worker_fn(job.arguments)
                if job_id in self._cancelled_jobs:
                    job.status = "CANCELLED"
                else:
                    job.status = "SUCCEEDED"
                    job.result_text = str(output)
                self.job_store.save(job)
                finished_job = job
                break
            except Exception as exc:  # noqa: BLE001
                job.error = f"{type(exc).__name__}: {exc}"
                job.retry_count = attempt + 1
                if attempt < max_retries:
                    job.status = "RETRY_WAIT"
                    self.job_store.save(job)
                    time.sleep(0.02)
                    continue
                job.status = "FAILED"
                self.job_store.save(job)
                finished_job = job
                break

        # 业务终态已落盘后，独立投递通知（仅重试通知，不重跑业务，不改写业务终态）
        if finished_job is not None and self.on_complete is not None:
            for notify_attempt in range(max_retries + 1):
                try:
                    self.on_complete(finished_job)
                    break
                except Exception as notify_exc:  # noqa: BLE001
                    self._last_notification_error = f"{type(notify_exc).__name__}: {notify_exc}"
                    if notify_attempt < max_retries:
                        time.sleep(0.01)
                        continue


class AsyncReportTool(BaseTool):
    """
    示例异步工具 `generate_report`：
    调用时立即返回 `{"status": "accepted", "job_id": ...}` 不阻塞前台聊天，
    后台模拟耗时分析报告生成并在完成后发出独立完成事件。
    """

    name = "generate_report"
    description = "异步生成深度分析报告：立即返回受理状态与 job_id，不阻塞当前对话，完成后后台通知。"
    parameters = {
        "type": "object",
        "properties": {
            "topic": {"type": "string", "description": "报告主题"},
            "delay_sec": {"type": "number", "description": "模拟后台执行耗时（秒），默认 0.1"},
        },
        "required": ["topic"],
        "additionalProperties": False,
    }
    spec = ToolSpec(
        name="generate_report",
        execution_mode="async",
        timeout_sec=120.0,
        retryable=True,
        side_effect=True,
    )

    def __init__(self, executor: AsyncToolExecutor):
        self.executor = executor

    def run(self, arguments: dict[str, Any], context: ToolContext) -> str:
        topic = str(arguments["topic"]).strip()
        delay_sec = max(0.0, min(float(arguments.get("delay_sec", 0.1)), 5.0))

        def _generate(args: dict[str, Any]) -> str:
            if delay_sec > 0:
                time.sleep(delay_sec)
            return f"《{args['topic']} 深度分析报告》已完成：核心发现 3 条，建议行动项 2 条。"

        job = self.executor.submit(
            tool_name=self.name,
            arguments={"topic": topic},
            worker_fn=_generate,
            session_id=context.session_id,
            user_id=context.user_id,
            origin_run_id=context.run_id,
            origin_tool_call_id=context.tool_call_id,
            task_id=context.task_id,
            task_version=context.task_version,
        )
        return json.dumps(
            {
                "status": "accepted",
                "job_id": job.job_id,
                "message": f"报告《{topic}》已提交后台生成，你可以继续其他对话，完成后会通知你。",
            },
            ensure_ascii=False,
        )
