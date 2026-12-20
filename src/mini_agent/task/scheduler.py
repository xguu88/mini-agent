"""
本地定时复盘调度器最小原型（呼应模块三 题 2：每天早上 9 点根据昨天聊天做复盘总结）。

核心工程细节：
1. **严格按用户当地时区计算昨日窗口**：`[昨日 00:00, 今日 00:00)`，而不是简单的“过去 24 小时”。
2. **业务日幂等执行**：SQLite `task_executions` 表通过 `UNIQUE(task_id, business_date)` 约束保证
   同一任务在同一业务日只生成一份正式复盘，且 `notifications` 同理防重复推送。
3. **故障补执行（Catch-up Recovery）**：若服务在 09:00 宕机、09:20 恢复，调度器扫描已到期且在允许
   补执行窗口（默认 6 小时）内尚未执行的任务，安全补跑一次且不重复。
4. **隐私授权隔离与分层汇总**：仅读取 `authorized_sessions` 授权范围内的会话；先按会话汇总，
   再生成用户昨日综合复盘（含已完成事项、关键结论、遗留问题、今日建议与来源会话引用）；
   若昨日无聊天记录，按配置返回无活动提示或跳过推送。
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any

from mini_agent.context.history import ArchivedMessage, HistoryArchiveStore
from mini_agent.llm.base import BaseLLMClient, LLMError
from mini_agent.storage import open_sqlite
from mini_agent.types import utc_now_iso

try:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment]
    ZoneInfoNotFoundError = KeyError  # type: ignore[misc,assignment]


# Windows 环境若未安装 tzdata 包时的常用时区兜底映射
_FALLBACK_TZ_OFFSETS: dict[str, int] = {
    "UTC": 0,
    "Asia/Shanghai": 8,
    "Asia/Hong_Kong": 8,
    "Asia/Taipei": 8,
    "Asia/Tokyo": 9,
    "America/New_York": -5,
    "America/Los_Angeles": -8,
    "Europe/London": 0,
}


def resolve_timezone(tz_name: str) -> tzinfo:
    """解析 IANA 时区名称；在无系统 tzdata 的 Windows 环境自动回退到内置偏移表。"""
    if ZoneInfo is not None:
        try:
            return ZoneInfo(tz_name)
        except Exception:  # noqa: BLE001
            pass
    hours = _FALLBACK_TZ_OFFSETS.get(tz_name, 8)
    return timezone(timedelta(hours=hours))


def compute_yesterday_window(now_utc: datetime, tz_name: str) -> tuple[str, str, str]:
    """
    计算用户当地时区的昨日窗口 `[昨日 00:00, 今日 00:00)`，并转换为标准 UTC ISO 时间字符串。

    返回:
        `(business_date, start_utc_iso, end_utc_iso)`
        其中 `business_date` 为昨日的本地日期字符串（如 `"2026-12-17"`）。
    """
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    local_tz = resolve_timezone(tz_name)
    now_local = now_utc.astimezone(local_tz)
    today_midnight_local = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
    yesterday_midnight_local = today_midnight_local - timedelta(days=1)

    business_date = yesterday_midnight_local.strftime("%Y-%m-%d")
    start_utc = yesterday_midnight_local.astimezone(timezone.utc).isoformat()
    end_utc = today_midnight_local.astimezone(timezone.utc).isoformat()
    return business_date, start_utc, end_utc


@dataclass
class ScheduledTaskConfig:
    task_id: str
    user_id: str
    cron_expr: str = "0 9 * * *"  # 支持 "M H * * *" 每日定时表达式
    timezone: str = "Asia/Shanghai"
    scope: str = "authorized_sessions"
    authorized_sessions: list[str] = field(default_factory=list)
    enabled: bool = True
    notify_on_empty: bool = False


@dataclass
class DailyReviewExecution:
    execution_id: str
    task_id: str
    business_date: str
    status: str  # succeeded | skipped_empty | already_executed | not_due
    summary_text: str = ""
    source_sessions: list[str] = field(default_factory=list)
    notification_created: bool = False


class DailyReviewScheduler:
    """基于 SQLite 的本地每日复盘调度器（零外部消息队列依赖）。"""

    def __init__(
        self,
        db_path: str | Path,
        history_store: HistoryArchiveStore,
        *,
        llm: BaseLLMClient | None = None,
        catchup_window_hours: int = 6,
    ):
        self._db_path = Path(db_path)
        self.history_store = history_store
        self.llm = llm
        self.catchup_window_hours = catchup_window_hours
        with open_sqlite(self._db_path):
            pass

    def register_task(self, config: ScheduledTaskConfig) -> None:
        with open_sqlite(self._db_path) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO scheduled_tasks
                    (task_id, user_id, cron_expr, timezone, scope, authorized_sessions_json,
                     enabled, notify_on_empty, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(task_id) DO UPDATE SET
                        cron_expr=excluded.cron_expr,
                        timezone=excluded.timezone,
                        scope=excluded.scope,
                        authorized_sessions_json=excluded.authorized_sessions_json,
                        enabled=excluded.enabled,
                        notify_on_empty=excluded.notify_on_empty
                    """,
                    (
                        config.task_id,
                        config.user_id,
                        config.cron_expr,
                        config.timezone,
                        config.scope,
                        json.dumps(config.authorized_sessions, ensure_ascii=False),
                        1 if config.enabled else 0,
                        1 if config.notify_on_empty else 0,
                        utc_now_iso(),
                    ),
                )

    def poll_and_run_due(
        self,
        now_utc: datetime | None = None,
        *,
        notify_on_empty: bool | None = None,
    ) -> list[DailyReviewExecution]:
        """
        扫描全部启用中的定时任务：
        - 保留每个任务持久化落库的 `notify_on_empty` 配置（仅当调用方显式传 bool 时覆盖，修复 A13）；
        - 若某业务日复盘已生成但此前通知投递未完成（`delivery_status='pending'`），
          自动执行补发而不重复生成复盘（修复 A14）。
        """
        now = now_utc or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)

        with open_sqlite(self._db_path) as conn:
            rows = conn.execute("SELECT * FROM scheduled_tasks WHERE enabled = 1").fetchall()

        results: list[DailyReviewExecution] = []
        for row in rows:
            persisted_notify = bool(row["notify_on_empty"])
            cfg = ScheduledTaskConfig(
                task_id=row["task_id"],
                user_id=row["user_id"],
                cron_expr=row["cron_expr"],
                timezone=row["timezone"],
                scope=row["scope"],
                authorized_sessions=json.loads(row["authorized_sessions_json"] or "[]"),
                enabled=bool(row["enabled"]),
                notify_on_empty=persisted_notify if notify_on_empty is None else notify_on_empty,
            )
            if not self._is_due_or_catchup(now, cfg.cron_expr, cfg.timezone):
                continue
            results.append(self.run_for_date(cfg, now_utc=now))
        return results

    def run_for_date(
        self,
        config: ScheduledTaskConfig,
        *,
        now_utc: datetime,
    ) -> DailyReviewExecution:
        """
        为指定任务执行昨日复盘（事务出站模式 Transactional Outbox，修复 A14）：
        - 复盘执行记录（`task_executions`）与待投递通知（`notifications`）在**同一 SQLite 事务**中原子写入；
        - 若该业务日已执行但通知尚未送达，补发通知而不重新跑复盘。
        """
        business_date, start_iso, end_iso = compute_yesterday_window(now_utc, config.timezone)

        # 1. 已执行过该业务日 -> 检查是否有漏发/待补发通知，绝不重复生成复盘
        if self._has_execution(config.task_id, business_date):
            redelivered = self._retry_pending_notification(config.user_id, config.task_id, business_date)
            return DailyReviewExecution(
                execution_id="",
                task_id=config.task_id,
                business_date=business_date,
                status="already_executed",
                notification_created=redelivered,
            )

        # 2. 按隐私授权范围读取昨日原始消息
        allowed_sessions = config.authorized_sessions if config.scope == "authorized_sessions" else None
        if config.scope == "authorized_sessions" and not config.authorized_sessions:
            records: list[ArchivedMessage] = []
        else:
            records = self.history_store.list_by_user_time_range(
                user_id=config.user_id,
                start_iso=start_iso,
                end_iso=end_iso,
                session_ids=allowed_sessions,
            )

        exec_id = f"exec_{uuid.uuid4().hex[:10]}"
        if not records:
            summary_text = f"{business_date} 无授权会话聊天活动。"
            inserted, notified = self._record_execution_and_notification_atomic(
                execution_id=exec_id,
                task_id=config.task_id,
                user_id=config.user_id,
                business_date=business_date,
                status="skipped_empty",
                summary_text=summary_text,
                source_sessions=[],
                should_notify=config.notify_on_empty,
                notif_title=f"{business_date} 每日复盘",
            )
            if not inserted:
                return DailyReviewExecution("", config.task_id, business_date, "already_executed")
            return DailyReviewExecution(
                execution_id=exec_id,
                task_id=config.task_id,
                business_date=business_date,
                status="skipped_empty",
                summary_text=summary_text,
                notification_created=notified,
            )

        # 3. 分层总结：先按 Session 归并，再生成用户昨日综合复盘
        by_session: dict[str, list[ArchivedMessage]] = {}
        for rec in records:
            by_session.setdefault(rec.session_id, []).append(rec)

        session_summaries: list[str] = []
        for sid, msgs in by_session.items():
            session_summaries.append(self._summarize_session(sid, msgs))

        final_review = self._synthesize_daily_review(business_date, session_summaries)
        source_sids = sorted(by_session.keys())

        inserted, notified = self._record_execution_and_notification_atomic(
            execution_id=exec_id,
            task_id=config.task_id,
            user_id=config.user_id,
            business_date=business_date,
            status="succeeded",
            summary_text=final_review,
            source_sessions=source_sids,
            should_notify=True,
            notif_title=f"{business_date} 每日聊天复盘",
        )
        if not inserted:
            return DailyReviewExecution("", config.task_id, business_date, "already_executed")

        return DailyReviewExecution(
            execution_id=exec_id,
            task_id=config.task_id,
            business_date=business_date,
            status="succeeded",
            summary_text=final_review,
            source_sessions=source_sids,
            notification_created=notified,
        )

    def list_notifications(self, user_id: str) -> list[dict[str, Any]]:
        with open_sqlite(self._db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM notifications WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def _is_due_or_catchup(self, now_utc: datetime, cron_expr: str, tz_name: str) -> bool:
        parts = cron_expr.strip().split()
        if len(parts) < 2:
            return False
        minute, hour = int(parts[0]), int(parts[1])
        local_tz = resolve_timezone(tz_name)
        now_local = now_utc.astimezone(local_tz)
        scheduled_today = now_local.replace(hour=hour, minute=minute, second=0, microsecond=0)
        catchup_deadline = scheduled_today + timedelta(hours=self.catchup_window_hours)
        return scheduled_today <= now_local <= catchup_deadline

    def _has_execution(self, task_id: str, business_date: str) -> bool:
        with open_sqlite(self._db_path) as conn:
            row = conn.execute(
                "SELECT 1 FROM task_executions WHERE task_id = ? AND business_date = ?",
                (task_id, business_date),
            ).fetchone()
        return row is not None

    def _record_execution_and_notification_atomic(
        self,
        *,
        execution_id: str,
        task_id: str,
        user_id: str,
        business_date: str,
        status: str,
        summary_text: str,
        source_sessions: list[str],
        should_notify: bool,
        notif_title: str,
    ) -> tuple[bool, bool]:
        """
        同事务原子落盘执行记录与通知出站表（Transactional Outbox）：
        若任一步失败则整体回滚，杜绝“复盘已标记成功但通知永久丢失”的半成功状态。
        """
        now = utc_now_iso()
        try:
            with open_sqlite(self._db_path) as conn:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO task_executions
                        (execution_id, task_id, business_date, status, summary_text, source_sessions_json, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            execution_id,
                            task_id,
                            business_date,
                            status,
                            summary_text,
                            json.dumps(source_sessions, ensure_ascii=False),
                            now,
                        ),
                    )
                    if should_notify:
                        conn.execute(
                            """
                            INSERT INTO notifications
                            (notification_id, user_id, task_id, business_date, title, body, read, delivery_status, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, 0, 'delivered', ?)
                            """,
                            (
                                f"notif_{uuid.uuid4().hex[:10]}",
                                user_id,
                                task_id,
                                business_date,
                                notif_title,
                                summary_text,
                                now,
                            ),
                        )
            return True, should_notify
        except sqlite3.IntegrityError:
            return False, False

    def _retry_pending_notification(self, user_id: str, task_id: str, business_date: str) -> bool:
        """若历史版本存在已成功执行但通知缺失或处于 pending 的记录，执行幂等补发。"""
        with open_sqlite(self._db_path) as conn:
            exec_row = conn.execute(
                "SELECT status, summary_text FROM task_executions WHERE task_id = ? AND business_date = ?",
                (task_id, business_date),
            ).fetchone()
            if exec_row is None or exec_row["status"] != "succeeded":
                return False
            notif_row = conn.execute(
                "SELECT notification_id, delivery_status FROM notifications WHERE user_id = ? AND task_id = ? AND business_date = ?",
                (user_id, task_id, business_date),
            ).fetchone()
            with conn:
                if notif_row is None:
                    conn.execute(
                        """
                        INSERT INTO notifications
                        (notification_id, user_id, task_id, business_date, title, body, read, delivery_status, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, 0, 'delivered', ?)
                        """,
                        (
                            f"notif_{uuid.uuid4().hex[:10]}",
                            user_id,
                            task_id,
                            business_date,
                            f"{business_date} 每日聊天复盘",
                            exec_row["summary_text"],
                            utc_now_iso(),
                        ),
                    )
                    return True
                if notif_row["delivery_status"] != "delivered":
                    conn.execute(
                        "UPDATE notifications SET delivery_status = 'delivered' WHERE notification_id = ?",
                        (notif_row["notification_id"],),
                    )
                    return True
        return False

    @staticmethod
    def _summarize_session(session_id: str, messages: list[ArchivedMessage]) -> str:
        user_items = [m.content.replace("\n", " ")[:80] for m in messages if m.role == "user"]
        tool_items = [f"{m.name}" for m in messages if m.role == "tool" and m.name]
        assistant_items = [
            m.content.replace("\n", " ")[:90]
            for m in messages
            if m.role == "assistant" and m.content.strip()
        ]
        return (
            f"[会话 {session_id}] 共 {len(messages)} 条记录 | "
            f"议题: {'；'.join(user_items[:3])} | "
            f"调用工具: {', '.join(sorted(set(tool_items))) or '无'} | "
            f"关键结论: {'；'.join(assistant_items[-2:])}"
        )

    def _synthesize_daily_review(self, business_date: str, session_summaries: list[str]) -> str:
        joined = "\n".join(f"- {s}" for s in session_summaries)
        if self.llm is not None:
            try:
                resp = self.llm.chat(
                    messages=[
                        {"role": "system", "content": "你是严谨的每日工作复盘助手，请输出结构化复盘。"},
                        {
                            "role": "user",
                            "content": (
                                f"请基于 {business_date} 的分会话摘要生成昨日复盘，"
                                f"包含：已完成事项、关键结论、遗留问题、今日建议，并保留会话引用：\n{joined}"
                            ),
                        },
                    ],
                    tools=None,
                    temperature=0.1,
                )
                if resp.content.strip():
                    return resp.content.strip()
            except (LLMError, Exception):  # noqa: BLE001
                pass

        return (
            f"【{business_date} 昨日聊天复盘】\n"
            f"参与复盘会话数：{len(session_summaries)}\n"
            f"分会话摘要与引用：\n{joined}\n"
            "今日建议：核对上述会话中的未完成待办并按优先级推进。"
        )
