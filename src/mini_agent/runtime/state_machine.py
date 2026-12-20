"""
分层状态机 + 纯函数事件归约器（呼应模块五 题 2：OpenHands 状态机优缺点与更优雅实现）。

设计理念：
OpenHands 等单层扁平状态机容易面临“状态枚举膨胀”和“无法同时表达会话空闲但后台任务仍在运行”的问题。
本模块将四个正交维度彻底拆分：
1. `SessionStatus`: 会话当前能否接收并启动新 Run（IDLE / BUSY）
2. `RunStatus`: 单次推理循环的生命周期（IDLE / RUNNING / COMPLETED / INCOMPLETE / CANCELLED / FAILED）
3. `TaskStatus`: 业务目标本身是否达成（CREATED / RUNNING / WAITING_EXTERNAL / COMPLETED / CANCELLED）
4. `ToolJobStatus`: 后台异步工具作业的执行态（PENDING / RUNNING / SUCCEEDED / FAILED / RETRY_WAIT / TIMED_OUT / CANCELLED）

典型合法组合示例：
用户发起耗时报告生成 -> Agent 立即回复“已受理” ->
`{session: IDLE, run: COMPLETED, task: WAITING_EXTERNAL, tool_job: RUNNING}`
会话可继续闲聊，后台作业独立推进，彼此正交不打架！

同时采用 **纯函数 Reducer** `(state, event) -> (new_state, effects)`：
状态计算与外部副作用（调 LLM、写数据库、发通知）彻底分离，支持 100% 确定性回放测试。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal

SessionStatus = Literal["IDLE", "BUSY"]
RunStatus = Literal["IDLE", "RUNNING", "COMPLETED", "INCOMPLETE", "CANCELLED", "FAILED"]
TaskStatus = Literal["CREATED", "RUNNING", "WAITING_EXTERNAL", "COMPLETED", "FAILED", "CANCELLED"]
ToolJobStatus = Literal[
    "PENDING", "RUNNING", "SUCCEEDED", "FAILED", "RETRY_WAIT", "TIMED_OUT", "CANCELLED"
]

EventType = Literal[
    "USER_MESSAGE",
    "STEER_UPDATE",
    "CANCEL_REQUESTED",
    "ASYNC_TOOL_ACCEPTED",
    "RUN_COMPLETED",
    "RUN_FAILED",
    "TOOL_COMPLETED",
]


class InvalidTransitionError(ValueError):
    """非法状态转换异常（确保无效状态迁移在测试与运行时尽早暴露）。"""


@dataclass(frozen=True)
class RuntimeEvent:
    """进入状态机的不可变事件。"""

    event_id: str
    event_type: EventType
    session_id: str
    payload: dict[str, Any] = field(default_factory=dict)
    task_version: int | None = None
    sequence: int = 0


@dataclass(frozen=True)
class Effect:
    """纯函数 Reducer 产出的声明式副作用指令（由外部执行器真正执行）。"""

    kind: str  # start_run | enqueue_message | cancel_run | archive_stale_result | notify_user | trigger_followup_run
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HarnessState:
    """四层正交状态快照（不可变值对象，方便回放与并发推理）。"""

    session_id: str
    session_status: SessionStatus = "IDLE"
    run_status: RunStatus = "IDLE"
    task_status: TaskStatus = "CREATED"
    task_version: int = 1
    active_run_id: str | None = None
    tool_jobs: tuple[tuple[str, ToolJobStatus], ...] = ()
    processed_event_ids: frozenset[str] = frozenset()
    queued_messages: tuple[str, ...] = ()

    def job_status_map(self) -> dict[str, ToolJobStatus]:
        return dict(self.tool_jobs)


def _with_job_status(
    jobs: tuple[tuple[str, ToolJobStatus], ...],
    job_id: str,
    status: ToolJobStatus,
) -> tuple[tuple[str, ToolJobStatus], ...]:
    mapping = dict(jobs)
    mapping[job_id] = status
    return tuple(sorted(mapping.items()))


def reduce_state(state: HarnessState, event: RuntimeEvent) -> tuple[HarnessState, list[Effect]]:
    """
    纯函数状态归约器：`(HarnessState, RuntimeEvent) -> (NewHarnessState, list[Effect])`。

    核心不变量：
    1. 相同 `event_id` 幂等去重，重复投递不产生二次状态变化或副作用；
    2. `BUSY` 状态下到达的新普通消息自动排队，绝不并发启动第二个 Run；
    3. `STEER_UPDATE` 递增 `task_version`，后续迟到的旧版本 `TOOL_COMPLETED` 仅归档证据、禁止写副作用；
    4. 异步工具已受理且本次 Run 完成后，可合法进入 `session=IDLE, run=COMPLETED, task=WAITING_EXTERNAL`。
    """
    if event.session_id != state.session_id:
        raise InvalidTransitionError(
            f"事件归属不匹配：state={state.session_id}, event={event.session_id}"
        )

    # 1. 事件级幂等去重
    if event.event_id in state.processed_event_ids:
        return state, []

    seen = state.processed_event_ids | {event.event_id}

    if event.event_type == "USER_MESSAGE":
        text = str(event.payload.get("text") or "")
        if state.session_status == "BUSY":
            # Busy 期间不并发开启第二个 Run，进入有序队列等待安全点消费
            new_state = replace(
                state,
                processed_event_ids=seen,
                queued_messages=state.queued_messages + (text,),
            )
            return new_state, [Effect("enqueue_message", {"text": text})]

        run_id = str(event.payload.get("run_id") or f"run_{event.event_id}")
        new_state = replace(
            state,
            session_status="BUSY",
            run_status="RUNNING",
            task_status="RUNNING",
            active_run_id=run_id,
            processed_event_ids=seen,
        )
        return new_state, [Effect("start_run", {"run_id": run_id, "text": text, "task_version": state.task_version})]

    if event.event_type == "STEER_UPDATE":
        # 用户在运行中修改目标/约束（如“改成厦门”）-> 递增乐观版本号使旧版本失效
        new_version = state.task_version + 1
        new_state = replace(
            state,
            task_version=new_version,
            processed_event_ids=seen,
        )
        return new_state, [
            Effect(
                "apply_steer",
                {
                    "text": str(event.payload.get("text") or ""),
                    "new_task_version": new_version,
                },
            )
        ]

    if event.event_type == "CANCEL_REQUESTED":
        new_state = replace(
            state,
            session_status="IDLE",
            run_status="CANCELLED" if state.session_status == "BUSY" else state.run_status,
            task_status="CANCELLED",
            task_version=state.task_version + 1,
            active_run_id=None,
            processed_event_ids=seen,
        )
        return new_state, [Effect("cancel_run", {"reason": event.payload.get("reason", "user_cancelled")})]

    if event.event_type == "ASYNC_TOOL_ACCEPTED":
        job_id = str(event.payload["job_id"])
        new_state = replace(
            state,
            task_status="WAITING_EXTERNAL",
            tool_jobs=_with_job_status(state.tool_jobs, job_id, "RUNNING"),
            processed_event_ids=seen,
        )
        return new_state, []

    if event.event_type == "RUN_COMPLETED":
        # S03 修复：取消后（run_status != RUNNING 或 active_run_id 不匹配）的迟到 RUN_COMPLETED
        # 绝不允许把 CANCELLED 改回 COMPLETED！
        event_run_id = event.payload.get("run_id")
        if (
            state.session_status != "BUSY"
            or state.run_status != "RUNNING"
            or (event_run_id is not None and event_run_id != state.active_run_id)
        ):
            return replace(state, processed_event_ids=seen), []

        # 如果仍有后台作业在跑，Task 保持 WAITING_EXTERNAL，但 Session 回到 IDLE 可继续聊天！
        has_running_jobs = any(st in ("PENDING", "RUNNING", "RETRY_WAIT") for _, st in state.tool_jobs)
        has_failed_jobs = any(st in ("FAILED", "TIMED_OUT") for _, st in state.tool_jobs)
        if has_running_jobs:
            next_task_status: TaskStatus = "WAITING_EXTERNAL"
        elif state.task_status == "CANCELLED":
            next_task_status = "CANCELLED"
        elif has_failed_jobs:
            next_task_status = "FAILED"
        else:
            next_task_status = "COMPLETED"

        # 如果队列里有排队消息，取出下一条自动拉起
        if state.queued_messages:
            next_msg = state.queued_messages[0]
            rest = state.queued_messages[1:]
            new_state = replace(
                state,
                session_status="BUSY",
                run_status="RUNNING",
                task_status="RUNNING",
                active_run_id=f"run_{event.event_id}",
                queued_messages=rest,
                processed_event_ids=seen,
            )
            return new_state, [Effect("start_run", {"text": next_msg, "task_version": state.task_version})]

        new_state = replace(
            state,
            session_status="IDLE",
            run_status="COMPLETED",
            task_status=next_task_status,
            active_run_id=None,
            processed_event_ids=seen,
        )
        return new_state, []

    if event.event_type == "RUN_FAILED":
        event_run_id = event.payload.get("run_id")
        if (
            state.session_status != "BUSY"
            or state.run_status != "RUNNING"
            or (event_run_id is not None and event_run_id != state.active_run_id)
        ):
            return replace(state, processed_event_ids=seen), []

        new_state = replace(
            state,
            session_status="IDLE",
            run_status="FAILED",
            active_run_id=None,
            processed_event_ids=seen,
        )
        return new_state, []

    if event.event_type == "TOOL_COMPLETED":
        job_id = str(event.payload["job_id"])
        succeeded = bool(event.payload.get("success", True))
        job_status: ToolJobStatus = "SUCCEEDED" if succeeded else "FAILED"
        updated_jobs = _with_job_status(state.tool_jobs, job_id, job_status)

        # 关键版本校验：若完成事件对应旧 task_version 或任务已取消，严禁触发写副作用！
        is_stale = (
            state.task_status == "CANCELLED"
            or (event.task_version is not None and event.task_version < state.task_version)
        )
        if is_stale:
            new_state = replace(
                state,
                tool_jobs=updated_jobs,
                processed_event_ids=seen,
            )
            return new_state, [
                Effect(
                    "archive_stale_result",
                    {
                        "job_id": job_id,
                        "event_task_version": event.task_version,
                        "current_task_version": state.task_version,
                    },
                )
            ]

        # S02 修复：根据全部必要子作业的聚合终态决定 TaskStatus——
        # 只要存在失败/超时作业且无在途作业，Task 必须进入 FAILED，不得误判为 COMPLETED！
        has_more_jobs = any(st in ("PENDING", "RUNNING", "RETRY_WAIT") for _, st in updated_jobs)
        has_failed_jobs = any(st in ("FAILED", "TIMED_OUT") for _, st in updated_jobs)
        if has_more_jobs:
            next_task_status = "WAITING_EXTERNAL"
        elif has_failed_jobs:
            next_task_status = "FAILED"
        elif state.session_status == "BUSY":
            next_task_status = "RUNNING"
        else:
            next_task_status = "COMPLETED"
        new_state = replace(
            state,
            task_status=next_task_status,
            tool_jobs=updated_jobs,
            processed_event_ids=seen,
        )
        effects = [
            Effect(
                "deliver_async_result" if state.session_status == "IDLE" else "buffer_for_safe_point",
                {
                    "job_id": job_id,
                    "success": succeeded,
                    "result_ref": event.payload.get("result_ref", ""),
                },
            )
        ]
        return new_state, effects

    raise InvalidTransitionError(f"不支持的事件类型: {event.event_type}")
