"""
Per-Session Actor + 独立事件队列路由器（呼应模块四 题 2：Session Busy 并发与版本控制）。

核心架构原则：
1. **不同 Session 并发，同一 Session 严格串行**：每个 `session_id` 对应一个独占队列的 `SessionActor`，
   保证同一会话永远不会同时有两个 Agent Loop 并发改写 `session.messages`。
2. **乐观并发版本控制（`task_version`）**：
   - 当用户在工具执行途中发送修改指令（例如“改成厦门”），通过 `steer_session()` 立即递增 `task_version`；
   - 任何早先发出、携带旧 `task_version` 的异步工具完成结果（例如“广州天气”）返回时，
     `SessionActor` 检测到 `event.task_version < current_version`，立即归档为历史证据并**拒绝触发写副作用**！
3. **事件幂等去重**：同一 `(session_id, event_id)` 重复到达时安全丢弃，绝不重复触发写操作。
"""

from __future__ import annotations

import queue
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from mini_agent.runtime.state_machine import HarnessState, RuntimeEvent, reduce_state
from mini_agent.types import utc_now_iso


@dataclass
class RoutedOutcome:
    """记录 EventRouter 对每条事件的最终处置结果（便于测试与观测）。"""

    event_id: str
    event_type: str
    session_id: str
    disposition: str  # executed | deduplicated | stale_archived | steered | cancelled | delivered
    detail: Any = None
    task_version: int = 1
    timestamp: str = field(default_factory=utc_now_iso)


class SessionActor:
    """单个会话的串行事件处理器（独占 FIFO 队列 + 四层状态机 + 版本检查）。"""

    def __init__(
        self,
        session_id: str,
        *,
        on_user_message: Callable[[str, str, int], Any],
        on_async_result: Callable[[str, dict[str, Any]], Any] | None = None,
    ):
        self.session_id = session_id
        self._on_user_message = on_user_message
        self._on_async_result = on_async_result

        self._lock = threading.Lock()
        self.state = HarnessState(session_id=session_id)
        self._inbox: queue.Queue[tuple[RuntimeEvent, threading.Event, list[RoutedOutcome]]] = queue.Queue()
        self.outcomes: list[RoutedOutcome] = []
        self.stale_evidence: list[dict[str, Any]] = []
        self._stopped = False
        self._worker = threading.Thread(
            target=self._loop,
            name=f"actor_{session_id[:16]}",
            daemon=True,
        )
        self._worker.start()

    @property
    def current_task_version(self) -> int:
        with self._lock:
            return self.state.task_version

    def post(self, event: RuntimeEvent, *, wait: bool = True, timeout: float = 10.0) -> RoutedOutcome | None:
        """向本会话队列投递事件；`STEER_UPDATE` / `CANCEL_REQUESTED` 立即更新版本号与状态。"""
        # 高优先级控制信号（改目标 / 取消）旁路排队立即生效，不等前一个耗时请求结束才升级版本号
        if event.event_type in ("STEER_UPDATE", "CANCEL_REQUESTED"):
            with self._lock:
                # 幂等去重：相同 event_id 重复到达直接跳过
                if event.event_id in self.state.processed_event_ids:
                    out = RoutedOutcome(
                        event.event_id,
                        event.event_type,
                        self.session_id,
                        "deduplicated",
                        task_version=self.state.task_version,
                    )
                    self.outcomes.append(out)
                    return out
                # 调用纯函数状态机归约器：立即递增 task_version（使旧版本异步结果自动失效）
                self.state, _ = reduce_state(self.state, event)
                disp = "steered" if event.event_type == "STEER_UPDATE" else "cancelled"
                out = RoutedOutcome(
                    event.event_id,
                    event.event_type,
                    self.session_id,
                    disp,
                    detail=event.payload,
                    task_version=self.state.task_version,
                )
                self.outcomes.append(out)
                return out

        # 普通事件（用户消息 / 异步工具完成）进入该会话独占 FIFO 队列，由唯一 Actor 线程串行消费
        done = threading.Event()
        holder: list[RoutedOutcome] = []
        self._inbox.put((event, done, holder))
        # 若调用方需要同步等待结果则阻塞至事件处理完毕
        if wait:
            done.wait(timeout=timeout)
            return holder[0] if holder else None
        return None

    def stop(self) -> None:
        self._stopped = True
        self._inbox.put((RuntimeEvent("__stop__", "RUN_COMPLETED", self.session_id), threading.Event(), []))
        self._worker.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stopped:
            event, done, holder = self._inbox.get()
            if event.event_id == "__stop__":
                done.set()
                break
            try:
                outcome = self._handle_event(event)
                holder.append(outcome)
            finally:
                done.set()

    def _handle_event(self, event: RuntimeEvent) -> RoutedOutcome:
        # 阶段 1（短临界区持锁）：幂等检查 + 纯函数归约计算新状态与副作用列表 + 快照当前版本号
        with self._lock:
            if event.event_id in self.state.processed_event_ids:
                out = RoutedOutcome(
                    event.event_id,
                    event.event_type,
                    self.session_id,
                    "deduplicated",
                    task_version=self.state.task_version,
                )
                self.outcomes.append(out)
                return out

            self.state, effects = reduce_state(self.state, event)
            version_snapshot = self.state.task_version

        # 阶段 2（锁外执行耗时回调）：绝不在等待 LLM / 外部工具期间持有状态锁，保证 STEER/CANCEL 立即可响应
        result_detail: Any = None
        disposition = "executed"

        for eff in effects:
            if eff.kind == "start_run":
                # 启动一轮用户对话处理，完成后再短持锁提交 RUN_COMPLETED 或 RUN_FAILED 状态迁移
                text = str(eff.payload.get("text") or "")
                try:
                    result_detail = self._on_user_message(self.session_id, text, version_snapshot)
                    with self._lock:
                        self.state, _ = reduce_state(
                            self.state,
                            RuntimeEvent(
                                event_id=f"done_{event.event_id}",
                                event_type="RUN_COMPLETED",
                                session_id=self.session_id,
                            ),
                        )
                except Exception as exc:  # noqa: BLE001
                    result_detail = f"{type(exc).__name__}: {exc}"
                    with self._lock:
                        self.state, _ = reduce_state(
                            self.state,
                            RuntimeEvent(
                                event_id=f"fail_{event.event_id}",
                                event_type="RUN_FAILED",
                                session_id=self.session_id,
                            ),
                        )
            elif eff.kind == "archive_stale_result":
                # 版本过期或已取消的迟到异步结果：仅归档为历史证据，严禁触发写业务回调
                disposition = "stale_archived"
                with self._lock:
                    self.stale_evidence.append(
                        {
                            "event_id": event.event_id,
                            "payload": event.payload,
                            "event_task_version": event.task_version,
                            "current_task_version": version_snapshot,
                        }
                    )
                result_detail = eff.payload
            elif eff.kind in ("deliver_async_result", "buffer_for_safe_point"):
                # 版本匹配的合法异步结果：放行投递给下游通知或安全点处理器
                disposition = "delivered"
                if self._on_async_result is not None:
                    result_detail = self._on_async_result(self.session_id, event.payload)

        out = RoutedOutcome(
            event_id=event.event_id,
            event_type=event.event_type,
            session_id=self.session_id,
            disposition=disposition,
            detail=result_detail,
            task_version=self.current_task_version,
        )
        with self._lock:
            self.outcomes.append(out)
        return out


class EventRouter:
    """管理全部会话的 `SessionActor` 池：不同 Session 并发执行，同一 Session 串行有序。"""

    def __init__(
        self,
        *,
        on_user_message: Callable[[str, str, int], Any],
        on_async_result: Callable[[str, dict[str, Any]], Any] | None = None,
    ):
        self._on_user_message = on_user_message
        self._on_async_result = on_async_result
        self._lock = threading.Lock()
        self._actors: dict[str, SessionActor] = {}

    def get_actor(self, session_id: str) -> SessionActor:
        with self._lock:
            actor = self._actors.get(session_id)
            if actor is None:
                actor = SessionActor(
                    session_id,
                    on_user_message=self._on_user_message,
                    on_async_result=self._on_async_result,
                )
                self._actors[session_id] = actor
            return actor

    def send_user_message(
        self,
        session_id: str,
        text: str,
        *,
        event_id: str | None = None,
        wait: bool = True,
    ) -> RoutedOutcome | None:
        ev = RuntimeEvent(
            event_id=event_id or f"ev_{uuid.uuid4().hex[:10]}",
            event_type="USER_MESSAGE",
            session_id=session_id,
            payload={"text": text},
        )
        return self.get_actor(session_id).post(ev, wait=wait)

    def steer_session(
        self,
        session_id: str,
        update_text: str,
        *,
        event_id: str | None = None,
    ) -> RoutedOutcome | None:
        ev = RuntimeEvent(
            event_id=event_id or f"steer_{uuid.uuid4().hex[:10]}",
            event_type="STEER_UPDATE",
            session_id=session_id,
            payload={"text": update_text},
        )
        return self.get_actor(session_id).post(ev, wait=True)

    def cancel_session(self, session_id: str, reason: str = "user_cancelled") -> RoutedOutcome | None:
        ev = RuntimeEvent(
            event_id=f"cancel_{uuid.uuid4().hex[:10]}",
            event_type="CANCEL_REQUESTED",
            session_id=session_id,
            payload={"reason": reason},
        )
        return self.get_actor(session_id).post(ev, wait=True)

    def deliver_tool_completed(
        self,
        session_id: str,
        *,
        job_id: str,
        task_version: int,
        success: bool = True,
        result_ref: str = "",
        event_id: str | None = None,
        wait: bool = True,
    ) -> RoutedOutcome | None:
        ev = RuntimeEvent(
            event_id=event_id or f"jobdone_{job_id}",
            event_type="TOOL_COMPLETED",
            session_id=session_id,
            task_version=task_version,
            payload={"job_id": job_id, "success": success, "result_ref": result_ref},
        )
        return self.get_actor(session_id).post(ev, wait=wait)

    def shutdown(self) -> None:
        with self._lock:
            actors = list(self._actors.values())
        for actor in actors:
            actor.stop()
