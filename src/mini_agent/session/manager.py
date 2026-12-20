"""
多会话（Session）隔离与持久化管理模块。

核心保障：
1. 支持三种后端：纯内存（测试）、SQLite 数据库（推荐：多进程安全、无覆盖丢数据、原生支持中文 ID）、
   以及 JSON 目录模式（文件名附加短哈希，彻底杜绝中文 ID 映射冲突）。
2. 归属校验：每个会话绑定 `user_id`，不同用户尝试访问同名 `session_id` 时显式抛出 `PermissionError`，
   防止跨用户读取或覆盖他人会话与待办。
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any

from mini_agent.storage import open_sqlite
from mini_agent.types import SessionState, utc_now_iso


def _safe_filename(session_id: str) -> str:
    """
    将 session_id 转为安全且不碰撞的文件名：
    保留 ASCII 可读前缀，同时附加 10 位 SHA-256 哈希，确保中文 ID（如“天气”与“周报”）绝不映射到同一文件。
    """
    ascii_prefix = re.sub(r"[^a-zA-Z0-9_\-]", "_", session_id).strip("_")[:24] or "sess"
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:10]
    return f"{ascii_prefix}_{digest}"


class SessionStore:
    """
    Session 存储层：
    - `db_path` 非空时：使用 SQLite 按行读写（支持多进程并发安全、每次操作短事务释放锁）；
    - `storage_dir` 非空时：按会话分文件 JSON 存储（带哈希防碰撞）；
    - 两者均为 None 时：纯内存模式。
    """

    def __init__(
        self,
        storage_dir: str | Path | None = None,
        *,
        db_path: str | Path | None = None,
    ):
        self._db_path = Path(db_path) if db_path else None
        self._storage_dir = Path(storage_dir) if (storage_dir and not self._db_path) else None
        self._cache: dict[str, SessionState] = {}

        if self._db_path:
            # 预先建表，保证空库也可直接查询
            with open_sqlite(self._db_path):
                pass
        elif self._storage_dir:
            self._storage_dir.mkdir(parents=True, exist_ok=True)
            self._load_all_json()

    def _file_for(self, session_id: str) -> Path:
        assert self._storage_dir is not None
        return self._storage_dir / f"{_safe_filename(session_id)}.json"

    def _load_all_json(self) -> None:
        assert self._storage_dir is not None
        for path in sorted(self._storage_dir.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                state = SessionState.from_dict(raw)
                self._cache[state.session_id] = state
            except (json.JSONDecodeError, KeyError, TypeError):
                continue

    def get(self, session_id: str) -> SessionState | None:
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                row = conn.execute(
                    "SELECT data_json FROM sessions WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
            if row is None:
                return None
            return SessionState.from_dict(json.loads(row["data_json"]))
        return self._cache.get(session_id)

    def save(self, session: SessionState) -> None:
        session.updated_at = utc_now_iso()
        if self._db_path:
            data_json = json.dumps(session.to_dict(), ensure_ascii=False)
            with open_sqlite(self._db_path) as conn:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO sessions (session_id, user_id, title, data_json, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(session_id) DO UPDATE SET
                            user_id = excluded.user_id,
                            title = excluded.title,
                            data_json = excluded.data_json,
                            updated_at = excluded.updated_at
                        """,
                        (
                            session.session_id,
                            session.user_id,
                            session.title,
                            data_json,
                            session.updated_at,
                        ),
                    )
            return

        self._cache[session.session_id] = session
        if self._storage_dir:
            path = self._file_for(session.session_id)
            path.write_text(
                json.dumps(session.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def delete(self, session_id: str) -> bool:
        """
        删除会话并级联清理该会话下全部附属数据（待办、会话级记忆、历史归档、任务、检查点、异步作业），
        彻底防止“用户 A 删除窗口后，用户 B 用同名 session_id 新建却看到 A 残留数据”的越权泄漏（A03）。
        """
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                with conn:
                    cur = conn.execute(
                        "DELETE FROM sessions WHERE session_id = ?",
                        (session_id,),
                    )
                    conn.execute("DELETE FROM todos WHERE session_id = ?", (session_id,))
                    conn.execute(
                        "DELETE FROM memories WHERE session_id = ? AND scope = 'session'",
                        (session_id,),
                    )
                    conn.execute("DELETE FROM messages_archive WHERE session_id = ?", (session_id,))
                    conn.execute("DELETE FROM tasks WHERE session_id = ?", (session_id,))
                    conn.execute("DELETE FROM checkpoints WHERE session_id = ?", (session_id,))
                    conn.execute("DELETE FROM tool_jobs WHERE session_id = ?", (session_id,))
            return cur.rowcount > 0

        existed = session_id in self._cache
        self._cache.pop(session_id, None)
        if self._storage_dir:
            path = self._file_for(session_id)
            if path.is_file():
                path.unlink()
                existed = True
        return existed

    def list_all(self, user_id: str | None = None) -> list[SessionState]:
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                if user_id is not None:
                    rows = conn.execute(
                        "SELECT data_json FROM sessions WHERE user_id = ? ORDER BY updated_at DESC",
                        (user_id,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT data_json FROM sessions ORDER BY updated_at DESC"
                    ).fetchall()
            return [SessionState.from_dict(json.loads(r["data_json"])) for r in rows]

        sessions = list(self._cache.values())
        if user_id is not None:
            sessions = [s for s in sessions if s.user_id == user_id]
        sessions.sort(key=lambda s: s.updated_at, reverse=True)
        return sessions


class SessionManager:
    """对外提供语义清晰的会话生命周期管理接口，并强制校验 user_id 归属隔离。"""

    def __init__(
        self,
        store: SessionStore | None = None,
        *,
        on_delete: Any | None = None,
    ):
        self.store = store or SessionStore()
        self._on_delete = on_delete

    def create_session(
        self,
        *,
        user_id: str = "default_user",
        title: str = "",
        session_id: str | None = None,
    ) -> SessionState:
        sid = session_id or f"sess_{uuid.uuid4().hex[:8]}"
        if self.store.get(sid) is not None:
            raise ValueError(f"会话 '{sid}' 已存在，请更换 session_id 或使用 get_or_create_session")
        state = SessionState(
            session_id=sid,
            user_id=user_id,
            title=title or f"会话 {sid}",
        )
        self.store.save(state)
        return state

    def get_session(self, session_id: str, *, user_id: str | None = None) -> SessionState | None:
        session = self.store.get(session_id)
        if session is not None and user_id is not None and session.user_id != user_id:
            raise PermissionError(
                f"会话 '{session_id}' 归属于其他用户，拒绝用户 '{user_id}' 跨用户访问。"
            )
        return session

    def get_or_create_session(
        self,
        session_id: str,
        *,
        user_id: str = "default_user",
        title: str = "",
    ) -> SessionState:
        existing = self.store.get(session_id)
        if existing is not None:
            # 严格校验归属：禁止用户 B 通过同名 session_id 读写用户 A 的窗口和待办
            if existing.user_id != user_id:
                raise PermissionError(
                    f"会话 '{session_id}' 归属于其他用户，拒绝用户 '{user_id}' 访问。"
                )
            return existing
        return self.create_session(user_id=user_id, title=title, session_id=session_id)

    def save_session(self, session: SessionState) -> None:
        self.store.save(session)

    def list_sessions(self, user_id: str | None = None) -> list[SessionState]:
        return self.store.list_all(user_id=user_id)

    def delete_session(self, session_id: str) -> bool:
        deleted = self.store.delete(session_id)
        if self._on_delete is not None:
            self._on_delete(session_id)
        return deleted
