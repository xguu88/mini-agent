"""
长程任务状态持久化、乐观并发版本控制与 Checkpoint 恢复模块（呼应模块三 题 1 & 模块四 题 2）。

核心设计：
1. **Task 独立持久化**：将 `goal / constraints / acceptance_criteria / completed_steps /
   current_step / next_step / version` 独立落库（SQLite 或内存），不完全依赖易被压缩稀释的聊天历史。
2. **乐观并发版本控制（`version`）**：当用户在任务执行途中修改目标（例如从“查广州天气”改为“改成厦门”），
   Task `version` 自增；旧版本（`task_version=1`）在途工具返回后，在执行写副作用前通过版本号校验，
   发现版本过期则拒绝写入脏数据。
3. **工具前后 Checkpoint 与幂等防重**：在执行写工具前写 `pre_tool` 检查点，执行完成后写 `post_tool`
   检查点并绑定 `operation_key`；若进程在工具执行后、总结回复前崩溃，恢复时先查 `operation_key`
   是否已记录成功，避免重复创建待办等副作用。
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mini_agent.storage import open_sqlite
from mini_agent.types import utc_now_iso


class VersionConflictError(RuntimeError):
    """乐观并发控制检测到任务版本号已过期（用于阻止旧版本任务继续写副作用）。"""


@dataclass
class TaskState:
    """独立持久化的长程任务状态对象。"""

    task_id: str
    session_id: str
    user_id: str = "default_user"
    goal: str = ""
    constraints: list[str] = field(default_factory=list)
    acceptance_criteria: list[str] = field(default_factory=list)
    completed_steps: list[str] = field(default_factory=list)
    current_step: str = ""
    next_step: str = ""
    status: str = "running"  # created | running | waiting_external | completed | cancelled
    version: int = 1
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "goal": self.goal,
            "constraints": list(self.constraints),
            "acceptance_criteria": list(self.acceptance_criteria),
            "completed_steps": list(self.completed_steps),
            "current_step": self.current_step,
            "next_step": self.next_step,
            "status": self.status,
            "version": self.version,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def to_prompt_block(self) -> str:
        """导出为紧凑的 L2 Task State 锚点块，供 ContextManager 注入以防长程遗忘目标。"""
        payload = {
            "task_id": self.task_id,
            "goal": self.goal,
            "constraints": self.constraints,
            "acceptance_criteria": self.acceptance_criteria,
            "completed_steps": self.completed_steps,
            "current_step": self.current_step,
            "next_step": self.next_step,
            "status": self.status,
            "version": self.version,
        }
        return "<task_state>\n" + json.dumps(payload, ensure_ascii=False) + "\n</task_state>"


class TaskManager:
    """管理长程任务的持久化、乐观版本更新与完成条件验收。"""

    def __init__(self, db_path: str | Path | None = None):
        self._db_path = Path(db_path) if db_path else None
        self._tasks: dict[str, TaskState] = {}
        if self._db_path:
            with open_sqlite(self._db_path):
                pass

    def create_task(
        self,
        *,
        session_id: str,
        goal: str,
        user_id: str = "default_user",
        constraints: list[str] | None = None,
        acceptance_criteria: list[str] | None = None,
        current_step: str = "",
        next_step: str = "",
        task_id: str | None = None,
    ) -> TaskState:
        tid = task_id or f"task_{uuid.uuid4().hex[:8]}"
        task = TaskState(
            task_id=tid,
            session_id=session_id,
            user_id=user_id,
            goal=goal.strip(),
            constraints=list(constraints or []),
            acceptance_criteria=list(acceptance_criteria or []),
            current_step=current_step,
            next_step=next_step,
            status="running",
            version=1,
        )
        self._save(task)
        return task

    def get_task(self, task_id: str) -> TaskState | None:
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                row = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            return self._row_to_task(row) if row else None
        return self._tasks.get(task_id)

    def get_active_task(self, session_id: str) -> TaskState | None:
        """获取指定会话最近一个未终结（running / waiting_external）的活跃任务。"""
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                row = conn.execute(
                    """
                    SELECT * FROM tasks
                    WHERE session_id = ? AND status IN ('created', 'running', 'waiting_external')
                    ORDER BY updated_at DESC LIMIT 1
                    """,
                    (session_id,),
                ).fetchone()
            return self._row_to_task(row) if row else None

        active = [
            t
            for t in self._tasks.values()
            if t.session_id == session_id and t.status in ("created", "running", "waiting_external")
        ]
        active.sort(key=lambda t: t.updated_at, reverse=True)
        return active[0] if active else None

    def update_task(
        self,
        task_id: str,
        *,
        expected_version: int | None = None,
        goal: str | None = None,
        add_constraint: str | None = None,
        complete_step: str | None = None,
        current_step: str | None = None,
        next_step: str | None = None,
        status: str | None = None,
    ) -> TaskState:
        """
        基于乐观并发控制更新任务并递增 `version`。
        若提供 `expected_version` 且与存储中的当前版本不符，抛出 `VersionConflictError`。
        """
        task = self.get_task(task_id)
        if task is None:
            raise KeyError(f"任务 '{task_id}' 不存在")
        if expected_version is not None and task.version != expected_version:
            raise VersionConflictError(
                f"任务 '{task_id}' 版本冲突：期望 v{expected_version}，当前已变更为 v{task.version}"
            )

        if goal is not None:
            task.goal = goal.strip()
        if add_constraint is not None and add_constraint not in task.constraints:
            task.constraints.append(add_constraint)
        if complete_step is not None and complete_step not in task.completed_steps:
            task.completed_steps.append(complete_step)
        if current_step is not None:
            task.current_step = current_step
        if next_step is not None:
            task.next_step = next_step
        if status is not None:
            task.status = status

        task.version += 1
        task.updated_at = utc_now_iso()
        self._save(task, expected_version=expected_version)
        return task

    def verify_acceptance(
        self,
        task_id: str,
        satisfied_criteria: list[str],
    ) -> tuple[bool, list[str]]:
        """
        完成条件验证（Goal Verification）：
        对照任务的 `acceptance_criteria`，返回 `(是否全部满足, 尚未满足的条目列表)`。
        """
        task = self.get_task(task_id)
        if task is None:
            raise KeyError(f"任务 '{task_id}' 不存在")
        satisfied_set = {s.strip() for s in satisfied_criteria}
        missing = [c for c in task.acceptance_criteria if c.strip() not in satisfied_set]
        return len(missing) == 0, missing

    def _save(self, task: TaskState, expected_version: int | None = None) -> None:
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                with conn:
                    if expected_version is not None:
                        cur = conn.execute(
                            """
                            UPDATE tasks
                            SET goal=?, constraints_json=?, acceptance_criteria_json=?,
                                completed_steps_json=?, current_step=?, next_step=?,
                                status=?, version=?, updated_at=?
                            WHERE task_id=? AND version=?
                            """,
                            (
                                task.goal,
                                json.dumps(task.constraints, ensure_ascii=False),
                                json.dumps(task.acceptance_criteria, ensure_ascii=False),
                                json.dumps(task.completed_steps, ensure_ascii=False),
                                task.current_step,
                                task.next_step,
                                task.status,
                                task.version,
                                task.updated_at,
                                task.task_id,
                                expected_version,
                            ),
                        )
                        if cur.rowcount == 0:
                            raise VersionConflictError(
                                f"任务 '{task.task_id}' 并发写入冲突（expected v{expected_version}）"
                            )
                    else:
                        conn.execute(
                            """
                            INSERT INTO tasks
                            (task_id, session_id, user_id, goal, constraints_json,
                             acceptance_criteria_json, completed_steps_json, current_step,
                             next_step, status, version, created_at, updated_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(task_id) DO UPDATE SET
                                goal=excluded.goal,
                                constraints_json=excluded.constraints_json,
                                acceptance_criteria_json=excluded.acceptance_criteria_json,
                                completed_steps_json=excluded.completed_steps_json,
                                current_step=excluded.current_step,
                                next_step=excluded.next_step,
                                status=excluded.status,
                                version=excluded.version,
                                updated_at=excluded.updated_at
                            """,
                            (
                                task.task_id,
                                task.session_id,
                                task.user_id,
                                task.goal,
                                json.dumps(task.constraints, ensure_ascii=False),
                                json.dumps(task.acceptance_criteria, ensure_ascii=False),
                                json.dumps(task.completed_steps, ensure_ascii=False),
                                task.current_step,
                                task.next_step,
                                task.status,
                                task.version,
                                task.created_at,
                                task.updated_at,
                            ),
                        )
            return

        self._tasks[task.task_id] = task

    @staticmethod
    def _row_to_task(row: Any) -> TaskState:
        return TaskState(
            task_id=row["task_id"],
            session_id=row["session_id"],
            user_id=row["user_id"],
            goal=row["goal"],
            constraints=json.loads(row["constraints_json"] or "[]"),
            acceptance_criteria=json.loads(row["acceptance_criteria_json"] or "[]"),
            completed_steps=json.loads(row["completed_steps_json"] or "[]"),
            current_step=row["current_step"],
            next_step=row["next_step"],
            status=row["status"],
            version=int(row["version"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


@dataclass
class CheckpointRecord:
    """单条检查点记录。"""

    checkpoint_id: str
    session_id: str
    run_id: str
    task_id: str
    phase: str  # pre_tool | post_tool | post_compaction | run_end
    operation_key: str
    status: str  # pending | succeeded | failed | recorded
    payload: dict[str, Any]
    created_at: str = field(default_factory=utc_now_iso)


class CheckpointStore:
    """
    工具调用前后 & 压缩后的检查点存储，用于崩溃恢复与副作用幂等防重。

    关键用法：
    - 执行写工具前记录 `phase="pre_tool", operation_key=op_key, status="pending"`；
    - 执行成功后记录 `phase="post_tool", operation_key=op_key, status="succeeded", payload={"output": ...}`；
    - 进程崩溃后重试相同 `operation_key` 时，通过 `find_succeeded_operation()` 直接复用已落库结果，
      绝不重复执行写副作用（如重复创建待办）。
    """

    def __init__(self, db_path: str | Path | None = None):
        self._db_path = Path(db_path) if db_path else None
        self._records: list[CheckpointRecord] = []
        if self._db_path:
            with open_sqlite(self._db_path):
                pass

    def record(
        self,
        *,
        session_id: str,
        run_id: str,
        phase: str,
        payload: dict[str, Any],
        task_id: str = "",
        operation_key: str = "",
        status: str = "recorded",
    ) -> CheckpointRecord:
        rec = CheckpointRecord(
            checkpoint_id=f"ckpt_{uuid.uuid4().hex[:10]}",
            session_id=session_id,
            run_id=run_id,
            task_id=task_id,
            phase=phase,
            operation_key=operation_key,
            status=status,
            payload=payload,
        )
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO checkpoints
                        (checkpoint_id, session_id, run_id, task_id, phase, operation_key,
                         status, payload_json, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rec.checkpoint_id,
                            rec.session_id,
                            rec.run_id,
                            rec.task_id,
                            rec.phase,
                            rec.operation_key,
                            rec.status,
                            json.dumps(rec.payload, ensure_ascii=False),
                            rec.created_at,
                        ),
                    )
        else:
            self._records.append(rec)
        return rec

    def find_succeeded_operation(self, session_id: str, operation_key: str) -> CheckpointRecord | None:
        """幂等检查：查询同会话下该 `operation_key` 是否已成功执行过。"""
        if not operation_key:
            return None
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                row = conn.execute(
                    """
                    SELECT * FROM checkpoints
                    WHERE session_id = ? AND operation_key = ? AND phase = 'post_tool' AND status = 'succeeded'
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (session_id, operation_key),
                ).fetchone()
            return self._row_to_record(row) if row else None

        for rec in reversed(self._records):
            if (
                rec.session_id == session_id
                and rec.operation_key == operation_key
                and rec.phase == "post_tool"
                and rec.status == "succeeded"
            ):
                return rec
        return None

    # 轮次生命周期级检查点阶段集合（用于判定会话是否存在未闭环中断点）
    TURN_LIFECYCLE_PHASES = ("turn_start", "step_end", "turn_interrupted", "turn_end")

    def list_for_session(self, session_id: str) -> list[CheckpointRecord]:
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                rows = conn.execute(
                    "SELECT * FROM checkpoints WHERE session_id = ? ORDER BY rowid ASC",
                    (session_id,),
                ).fetchall()
            return [self._row_to_record(r) for r in rows]
        return [r for r in self._records if r.session_id == session_id]

    def list_turn_checkpoints(self, session_id: str) -> list[CheckpointRecord]:
        """按写入顺序返回指定会话的全部轮次/步骤级检查点（不含细粒度 pre_tool/post_tool）。"""
        if self._db_path:
            placeholders = ",".join("?" for _ in self.TURN_LIFECYCLE_PHASES)
            with open_sqlite(self._db_path) as conn:
                rows = conn.execute(
                    f"""
                    SELECT * FROM checkpoints
                    WHERE session_id = ? AND phase IN ({placeholders})
                    ORDER BY rowid ASC
                    """,
                    (session_id, *self.TURN_LIFECYCLE_PHASES),
                ).fetchall()
            return [self._row_to_record(r) for r in rows]
        return [
            r
            for r in self._records
            if r.session_id == session_id and r.phase in self.TURN_LIFECYCLE_PHASES
        ]

    def get_latest_resumable(self, session_id: str) -> CheckpointRecord | None:
        """
        返回指定会话最近一条可续跑断点：
        - 若最新一条轮次级检查点为 `turn_end` 且 `status == 'completed'`，说明上一轮已正常闭环，返回 None；
        - 若最新一条为 `turn_start` / `step_end` / `turn_interrupted`，说明该轮在断点处异常中断，返回该记录供续跑。
        """
        if self._db_path:
            placeholders = ",".join("?" for _ in self.TURN_LIFECYCLE_PHASES)
            with open_sqlite(self._db_path) as conn:
                row = conn.execute(
                    f"""
                    SELECT * FROM checkpoints
                    WHERE session_id = ? AND phase IN ({placeholders})
                    ORDER BY rowid DESC LIMIT 1
                    """,
                    (session_id, *self.TURN_LIFECYCLE_PHASES),
                ).fetchone()
            latest = self._row_to_record(row) if row else None
        else:
            turn_ckpts = self.list_turn_checkpoints(session_id)
            latest = turn_ckpts[-1] if turn_ckpts else None

        if latest is None:
            return None
        if latest.phase == "turn_end" and latest.status == "completed":
            return None
        return latest

    @staticmethod
    def _row_to_record(row: Any) -> CheckpointRecord:
        return CheckpointRecord(
            checkpoint_id=row["checkpoint_id"],
            session_id=row["session_id"],
            run_id=row["run_id"],
            task_id=row["task_id"],
            phase=row["phase"],
            operation_key=row["operation_key"],
            status=row["status"],
            payload=json.loads(row["payload_json"] or "{}"),
            created_at=row["created_at"],
        )
