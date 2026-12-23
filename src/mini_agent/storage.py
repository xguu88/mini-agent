"""
轻量级 SQLite 共享存储初始化工具（纯 Python 标准库 `sqlite3`）。

核心并发安全设计（针对全新库冷启动 10 线程并发锁竞争修复）：
1. 进程内按 `db_path` 维护一次性初始化锁（`_INIT_LOCK` + `_INITIALIZED_PATHS`）：
   - 仅首次访问某数据库文件时，在锁内执行 `PRAGMA journal_mode=WAL;` 与 DDL 建表/迁移；
   - 跨进程冷启动遇到 `database is locked / busy` 时做有界退避重试；
   - 后续普通读写连接仅设置 `PRAGMA busy_timeout=5000;`，不再重复争抢 WAL/DDL 排他写锁。
2. 所有连接通过 `@contextmanager` 在退出短事务后立即 `conn.close()` 释放 Windows 文件句柄。
"""

from __future__ import annotations

import random
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_INIT_LOCK = threading.Lock()
_INITIALIZED_PATHS: set[Path] = set()


def _init_database_once(path: Path) -> None:
    """确保指定 SQLite 文件完成 WAL 切换与全表初始化（进程内幂等 + 跨进程有界重试）。"""
    resolved = path.resolve()
    if resolved in _INITIALIZED_PATHS and resolved.is_file():
        return

    with _INIT_LOCK:
        if resolved in _INITIALIZED_PATHS and resolved.is_file():
            return
        resolved.parent.mkdir(parents=True, exist_ok=True)

        last_err: sqlite3.OperationalError | None = None
        for attempt in range(8):
            conn = sqlite3.connect(str(resolved), timeout=10.0)
            try:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA busy_timeout=10000;")
                conn.execute("PRAGMA journal_mode=WAL;")
                _ensure_schema(conn)
                _INITIALIZED_PATHS.add(resolved)
                return
            except sqlite3.OperationalError as exc:
                last_err = exc
                msg = str(exc).lower()
                if "locked" in msg or "busy" in msg:
                    time.sleep(0.02 * (2 ** min(attempt, 4)) + random.uniform(0.0, 0.02))
                    continue
                raise
            finally:
                conn.close()
        assert last_err is not None
        raise last_err


@contextmanager
def open_sqlite(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    """打开 Mini-Agent 共享 SQLite 数据库，退出上下文时确保关闭连接释放文件句柄。"""
    path = Path(db_path)
    _init_database_once(path)
    conn = sqlite3.connect(str(path), timeout=10.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=10000;")
        yield conn
    finally:
        conn.close()


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, col_def: str) -> None:
    """平滑向后兼容迁移：若旧库缺少新增列则自动 ALTER TABLE 补齐。"""
    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")


def _ensure_schema(conn: sqlite3.Connection) -> None:
    with conn:
        # 1. 会话状态表
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT NOT NULL,
                data_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        # 2. 会话隔离待办表
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS todos (
                session_id TEXT NOT NULL,
                todo_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                status TEXT NOT NULL,
                priority TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (session_id, todo_id)
            )
            """
        )

        # 3. 长期记忆表
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                scope TEXT NOT NULL,
                fact_key TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                memory_type TEXT NOT NULL DEFAULT 'semantic',
                importance REAL NOT NULL DEFAULT 0.6,
                confidence REAL NOT NULL DEFAULT 0.9
            )
            """
        )
        _ensure_column(conn, "memories", "memory_type", "TEXT NOT NULL DEFAULT 'semantic'")
        _ensure_column(conn, "memories", "importance", "REAL NOT NULL DEFAULT 0.6")
        _ensure_column(conn, "memories", "confidence", "REAL NOT NULL DEFAULT 0.9")

        # 4. 原始对话无损冷存储
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages_archive (
                message_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                turn_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                tool_calls_json TEXT NOT NULL DEFAULT '[]',
                tool_call_id TEXT,
                name TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_archive_session_turn
            ON messages_archive (session_id, turn_id)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_archive_user_time
            ON messages_archive (user_id, created_at)
            """
        )

        # 5. 长程任务独立持久化表
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                goal TEXT NOT NULL,
                constraints_json TEXT NOT NULL DEFAULT '[]',
                acceptance_criteria_json TEXT NOT NULL DEFAULT '[]',
                completed_steps_json TEXT NOT NULL DEFAULT '[]',
                current_step TEXT NOT NULL DEFAULT '',
                next_step TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'running',
                version INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        # 6. 检查点与操作幂等表（与本地写工具共享同一事务提交，杜绝双写窗口）
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS checkpoints (
                checkpoint_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                task_id TEXT NOT NULL DEFAULT '',
                phase TEXT NOT NULL,
                operation_key TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'recorded',
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_ckpt_op
            ON checkpoints (session_id, operation_key)
            """
        )

        # 7. 异步工具作业状态机表
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tool_jobs (
                job_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                origin_run_id TEXT NOT NULL,
                origin_tool_call_id TEXT NOT NULL,
                task_id TEXT NOT NULL DEFAULT '',
                task_version INTEGER NOT NULL DEFAULT 1,
                tool_name TEXT NOT NULL,
                arguments_json TEXT NOT NULL,
                status TEXT NOT NULL,
                result_text TEXT NOT NULL DEFAULT '',
                error TEXT NOT NULL DEFAULT '',
                retry_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        # 8. 定时复盘调度表（含逐任务 notify_on_empty 持久化）+ 业务日幂等执行表 + 通知出站表
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scheduled_tasks (
                task_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                cron_expr TEXT NOT NULL,
                timezone TEXT NOT NULL DEFAULT 'Asia/Shanghai',
                scope TEXT NOT NULL DEFAULT 'authorized_sessions',
                authorized_sessions_json TEXT NOT NULL DEFAULT '[]',
                enabled INTEGER NOT NULL DEFAULT 1,
                notify_on_empty INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )
        _ensure_column(conn, "scheduled_tasks", "notify_on_empty", "INTEGER NOT NULL DEFAULT 0")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS task_executions (
                execution_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                business_date TEXT NOT NULL,
                status TEXT NOT NULL,
                summary_text TEXT NOT NULL DEFAULT '',
                source_sessions_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                UNIQUE(task_id, business_date)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS notifications (
                notification_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                business_date TEXT NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                read INTEGER NOT NULL DEFAULT 0,
                delivery_status TEXT NOT NULL DEFAULT 'delivered',
                created_at TEXT NOT NULL,
                UNIQUE(user_id, task_id, business_date)
            )
            """
        )
        _ensure_column(conn, "notifications", "delivery_status", "TEXT NOT NULL DEFAULT 'delivered'")

        # 9. 可复用经验技能库（按 user_id 跨窗口共享，带 candidate / active / deprecated 生命周期）
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS skills (
                skill_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                trigger_scenario TEXT NOT NULL,
                description TEXT NOT NULL,
                steps_json TEXT NOT NULL DEFAULT '[]',
                pitfalls_json TEXT NOT NULL DEFAULT '[]',
                tool_sequence_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'candidate',
                success_count INTEGER NOT NULL DEFAULT 1,
                failure_count INTEGER NOT NULL DEFAULT 0,
                usage_count INTEGER NOT NULL DEFAULT 0,
                source_session_id TEXT NOT NULL DEFAULT '',
                source_run_id TEXT NOT NULL DEFAULT '',
                source_turn_id INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_skills_user_status
            ON skills (user_id, status)
            """
        )
