"""
Mini-Agent 应用层门面（AgentApp）。

将 Runtime、SessionManager、ContextManager、MemoryManager、ToolRegistry 和 ExecutionTracer
组装成一个开箱即用的多会话 Agent 服务：
- `app.chat(session_id, user_input)` 自动完成“加载/创建 Session -> 运行 Agent Loop -> 持久化保存 Session”
- 也可直接操作 `create_session` / `list_sessions` / `compact_session` / `get_todos` 等便捷方法。
"""

from __future__ import annotations

import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from mini_agent.context.history import HistoryArchiveStore
from mini_agent.context.manager import ContextManager
from mini_agent.llm.base import BaseLLMClient
from mini_agent.memory.manager import MemoryManager
from mini_agent.memory.skills import SkillEntry, SkillManager
from mini_agent.observability.tracer import ExecutionTracer
from mini_agent.runtime.agent import AgentRuntime, DEFAULT_SYSTEM_PROMPT
from mini_agent.session.manager import SessionManager, SessionStore
from mini_agent.storage import open_sqlite
from mini_agent.task.manager import CheckpointRecord, CheckpointStore, TaskManager
from mini_agent.tools.async_runner import AsyncReportTool, AsyncToolExecutor, ToolJob, ToolJobStore
from mini_agent.tools.base import ToolRegistry
from mini_agent.tools.builtin import TodoItem, TodoStore, create_default_tool_registry
from mini_agent.tools.extended import (
    GetMessageTool,
    MemoryGetTool,
    MemorySearchTool,
    SearchHistoryTool,
    SkillGetTool,
    SkillSearchTool,
)
from mini_agent.types import AgentRunResult, SessionState, utc_now_iso

# 同进程按 (存储命名空间, session_id) 维护细粒度会话锁：
# - 不同 session_id 之间完全并行无锁；
# - 同一 session_id 的并发 chat() 调用严格串行，避免竞态覆盖轮次与活跃窗口（A02）。
_SESSION_LOCK_GUARD = threading.Lock()
_SESSION_LOCKS: dict[tuple[str, str], threading.Lock] = {}


def _get_session_lock(namespace: str, session_id: str) -> threading.Lock:
    key = (namespace, session_id)
    with _SESSION_LOCK_GUARD:#全局锁保证给session加锁
        lock = _SESSION_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _SESSION_LOCKS[key] = lock
        return lock


class AgentApp:
    """多会话 Agent 应用入口，统一编排持久化、冷存归档、长程任务与运行周期。"""

    def __init__(
        self,
        llm: BaseLLMClient,
        *,
        data_dir: str | Path | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_steps: int = 8,
        max_turns: int = 50,
        max_context_tokens: int = 6000,
        max_messages_before_compact: int = 24,
        keep_recent_turns: int = 4,
        use_llm_summary: bool = False,
        temperature: float = 0.2,
        tool_registry: ToolRegistry | None = None,
        enable_extended_tools: bool = False,
        enable_llm_memory_extract: bool = False,
        enable_skill_learning: bool = False,
        use_llm_skill_extract: bool = True,
        async_skill_extract: bool = True,
    ):
        base_dir = Path(data_dir) if data_dir else None
        db_path = (base_dir / "mini_agent.db") if base_dir else None
        self._db_path = db_path
        self._lock_namespace = str(db_path.resolve()) if db_path else f"mem:{id(self)}"
        self.async_notifications: list[dict[str, Any]] = []
        self._notified_job_ids: set[str] = set()
        self._notify_lock = threading.Lock()

        # 1. 初始化各持久化存储：
        #    当提供 data_dir 时，全部核心状态统一使用标准库 SQLite（WAL 模式按行短事务），
        #    彻底杜绝多进程/多实例覆盖写丢失数据与中文 session_id 命名碰撞问题。
        #建表初始化
        self.todo_store = TodoStore(db_path=db_path)
        self.session_store = SessionStore(db_path=db_path)
        self.memory_manager = MemoryManager(
            db_path=db_path,
            enable_llm_memory_extract=enable_llm_memory_extract,
        )
        self.skill_manager = SkillManager(
            db_path=db_path,
            use_llm_extract=use_llm_skill_extract,
            async_extract=async_skill_extract,
        )
        self.enable_skill_learning = enable_skill_learning
        self.history_archive = HistoryArchiveStore(db_path=db_path)
        self.task_manager = TaskManager(db_path=db_path)
        self.checkpoint_store = CheckpointStore(db_path=db_path)
        self.job_store = ToolJobStore(db_path=db_path)
        self.session_manager = SessionManager(
            store=self.session_store,
            on_delete=self._on_session_deleted,
        )
        self.async_executor = AsyncToolExecutor(
            job_store=self.job_store,
            on_complete=self._on_async_job_completed,
        )
        self.tracer = ExecutionTracer(
            log_file=(base_dir / "traces.jsonl") if base_dir else None
        )

        # 2. 初始化工具与 Context 管理器
        self.tool_registry = (
            tool_registry
            if tool_registry is not None
            else create_default_tool_registry(todo_store=self.todo_store)
        )
        if enable_extended_tools:
            for extra_tool in (
                SearchHistoryTool(self.history_archive),
                GetMessageTool(self.history_archive),
                MemorySearchTool(self.memory_manager),
                MemoryGetTool(self.memory_manager),
                AsyncReportTool(self.async_executor),
            ):
                if self.tool_registry.get(extra_tool.name) is None:
                    self.tool_registry.register(extra_tool)
        if enable_skill_learning:
            for skill_tool in (
                SkillSearchTool(self.skill_manager),
                SkillGetTool(self.skill_manager),
            ):
                if self.tool_registry.get(skill_tool.name) is None:
                    self.tool_registry.register(skill_tool)

        self.context_manager = ContextManager(
            max_turns=max_turns,
            max_context_tokens=max_context_tokens,
            max_messages_before_compact=max_messages_before_compact,
            keep_recent_turns=keep_recent_turns,
            use_llm_summary=use_llm_summary,
        )

        # 3. 装配核心 AgentRuntime
        self.runtime = AgentRuntime(
            llm=llm,
            tool_registry=self.tool_registry,
            system_prompt=system_prompt,
            max_steps=max_steps,
            max_turns=max_turns,
            temperature=temperature,
            context_manager=self.context_manager,
            memory_manager=self.memory_manager,
            tracer=self.tracer,
            task_manager=self.task_manager,
            checkpoint_store=self.checkpoint_store,
            skill_manager=self.skill_manager if enable_skill_learning else None,
        )

    def create_session(
        self,
        *,
        user_id: str = "default_user",
        title: str = "",
        session_id: str | None = None,
    ) -> SessionState:
        return self.session_manager.create_session(
            user_id=user_id,
            title=title,
            session_id=session_id,
        )

    def chat(
        self,
        session_id: str,
        user_input: str,
        *,
        user_id: str = "default_user",
        title: str = "",
    ) -> AgentRunResult:
        """
        向指定会话窗口发送一条用户输入：
        对同一 `session_id` 串行加锁，确保并发调用按序产出 turn 1 / turn 2 且活跃窗口与归档严格一致；
        不同 `session_id` 互不阻塞。
        """
        # 获取 (存储命名空间, session_id) 专属互斥锁：同一窗口串行，不同窗口完全并行
        lock = _get_session_lock(self._lock_namespace, session_id)
        with lock:
            # 1. 从存储加载已有会话（或新建），同时强制校验 user_id 归属防止跨用户越权
            session = self.session_manager.get_or_create_session(
                session_id=session_id,
                user_id=user_id,
                title=title,
            )
            # 记录本轮开始前的轮次号，用于判断本次 run 是否成功产生了新轮次消息
            prev_turn = session.turn_count
            # 2. 进入核心 AgentRuntime 执行 Think -> Act -> Observe 主循环
            result = self.runtime.run(user_input=user_input, session=session)

            # 3. 将本轮新产生的原始消息无损追加到冷存表 messages_archive（独立于后续 Context 压缩）
            if session.turn_count > prev_turn:
                for msg in session.messages:
                    # 仅归档属于本轮的新消息，避免重复归档历史轮次
                    if msg.turn_id == session.turn_count:
                        self.history_archive.append(
                            session_id=session.session_id,
                            user_id=session.user_id,
                            message=msg,
                        )

            # 4. 将更新后的活跃会话状态（messages / summary / turn_count）持久化回 SQLite/内存
            self.session_manager.save_session(session)
            # 5. 返回包含最终答案、步骤轨迹、Token 统计与压缩标记的完整执行结果
            return result

    def get_resumable_checkpoint(self, session_id: str) -> CheckpointRecord | None:
        """查询指定会话是否存在可续跑的未闭环检查点（无则返回 None）。"""
        return self.checkpoint_store.get_latest_resumable(session_id)

    def can_resume(self, session_id: str) -> bool:
        """判断指定会话当前是否存在未完成的异常中断断点。"""
        return self.get_resumable_checkpoint(session_id) is not None

    def list_checkpoints(self, session_id: str, *, turn_only: bool = False) -> list[CheckpointRecord]:
        """查看指定会话的检查点列表（默认全部，turn_only=True 仅返回轮次/步骤级检查点）。"""
        if turn_only:
            return self.checkpoint_store.list_turn_checkpoints(session_id)
        return self.checkpoint_store.list_for_session(session_id)

    def resume_session(
        self,
        session_id: str,
        *,
        user_id: str = "default_user",
        extra_steps: int | None = None,
    ) -> AgentRunResult:
        """
        从指定会话最近一次未闭环 Checkpoint 续跑：
        - 强制校验 user_id 归属（防跨用户越权续跑）与同会话串行锁；
        - 自动还原断点干净快照、跳过已完成步骤继续执行，不重复触发已成功的写工具副作用；
        - 续跑结束后同步更新冷存归档（覆盖旧中断消息，避免重复）并持久化 Session。
        """
        lock = _get_session_lock(self._lock_namespace, session_id)
        with lock:
            session = self.session_manager.get_session(session_id, user_id=user_id)
            if session is None:
                raise ValueError(f"会话 '{session_id}' 不存在，无法续跑")

            ckpt = self.checkpoint_store.get_latest_resumable(session_id)
            if ckpt is None:
                raise ValueError(f"会话 '{session_id}' 当前没有可续跑的中断检查点")

            result = self.runtime.resume(
                session=session,
                checkpoint=ckpt,
                extra_steps=extra_steps,
            )

            if session.turn_count > 0:
                turn_msgs = [m for m in session.messages if m.turn_id == session.turn_count]
                if turn_msgs:
                    self.history_archive.replace_turn_messages(
                        session_id=session.session_id,
                        user_id=session.user_id,
                        turn_id=session.turn_count,
                        messages=turn_msgs,
                    )

            self.session_manager.save_session(session)
            return result

    def _on_session_deleted(self, session_id: str) -> None:
        """会话删除时清理内存模式下的全部附属数据（SQLite 模式已在 delete() 中同事务级联删除）。"""
        if self._db_path is None:
            self.todo_store.clear_session(session_id)
            self.memory_manager._entries = [
                e
                for e in self.memory_manager._entries
                if not (e.scope == "session" and e.session_id == session_id)
            ]
            self.history_archive._records = [
                r for r in self.history_archive._records if r.session_id != session_id
            ]
            self.task_manager._tasks = {
                tid: t for tid, t in self.task_manager._tasks.items() if t.session_id != session_id
            }
            self.checkpoint_store._records = [
                c for c in self.checkpoint_store._records if c.session_id != session_id
            ]
            self.job_store._jobs = {
                jid: j for jid, j in self.job_store._jobs.items() if j.session_id != session_id
            }

    def _on_async_job_completed(self, job: ToolJob) -> None:
        """
        异步作业完成通知接收器（带按 job_id 幂等去重，A11）：
        同时记录内存事件队列与持久化 notifications 表，供前台/轮询消费。
        """
        with self._notify_lock:
            if job.job_id in self._notified_job_ids:
                return
            self._notified_job_ids.add(job.job_id)

        notif = {
            "notification_id": f"notif_{uuid.uuid4().hex[:10]}",
            "job_id": job.job_id,
            "session_id": job.session_id,
            "user_id": job.user_id,
            "origin_run_id": job.origin_run_id,
            "origin_tool_call_id": job.origin_tool_call_id,
            "task_id": job.task_id,
            "task_version": job.task_version,
            "tool_name": job.tool_name,
            "status": job.status,
            "body": job.result_text if job.status == "SUCCEEDED" else job.error,
            "created_at": utc_now_iso(),
        }
        with self._notify_lock:#加锁
            self.async_notifications.append(notif)

        if self._db_path is not None:
            try:
                with open_sqlite(self._db_path) as conn:
                    with conn:
                        conn.execute(
                            """
                            INSERT INTO notifications
                            (notification_id, user_id, task_id, business_date, title, body, read, delivery_status, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, 0, 'delivered', ?)
                            """,
                            (
                                notif["notification_id"],
                                job.user_id,
                                job.task_id or job.tool_name,
                                job.job_id,  # 以 job_id 作为唯一去重键，防止重复投递
                                f"异步工具 {job.tool_name} ({job.status})",
                                notif["body"],
                                notif["created_at"],
                            ),
                        )
            except sqlite3.IntegrityError:
                pass

    def list_async_notifications(self, session_id: str | None = None) -> list[dict[str, Any]]:
        """获取已送达的异步工具完成通知列表。"""
        with self._notify_lock:
            items = list(self.async_notifications)
        if session_id is not None:
            items = [n for n in items if n["session_id"] == session_id]
        return items

    def compact_session(self, session_id: str) -> bool:
        """手动触发指定会话的 Context 压缩并持久化。"""
        session = self.session_manager.get_session(session_id)
        if session is None:
            return False
        changed = self.context_manager.force_compact(session, llm=self.runtime.llm)
        if changed:
            self.session_manager.save_session(session)
        return changed

    def get_todos(self, session_id: str) -> list[TodoItem]:
        """读取指定会话窗口的待办列表（便于 CLI 展示与测试验证）。"""
        return self.todo_store.list_items(session_id)

    def list_skills(
        self,
        *,
        user_id: str = "default_user",
        include_deprecated: bool = False,
    ) -> list[SkillEntry]:
        """读取指定用户已沉淀的可复用 Skill 列表（按 user_id 跨窗口共享）。"""
        return self.skill_manager.list_skills(
            user_id=user_id,
            include_deprecated=include_deprecated,
        )

    def wait_for_skill_learning(self, session_id: str | None = None, timeout: float = 5.0) -> None:
        """等待后台异步 Skill 提炼任务完成（便于测试断言或退出前落盘）。"""
        self.skill_manager.wait_for_pending(session_id=session_id, timeout=timeout)

    def shutdown(self, wait: bool = True) -> None:
        """优雅关闭内部异步线程池（异步工具执行器与后台 Skill 提炼器）。"""
        self.async_executor.shutdown(wait=wait)
        self.skill_manager.shutdown(wait=wait)
