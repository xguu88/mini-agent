"""
原始对话无损冷存储与历史检索模块（支撑 200 轮压缩后的按需回查 & 昨日复盘）。

核心理念：
- Context 压缩只改变“发给模型的短期工作窗口”，原始 Conversation 独立无损持久化在
  `messages_archive`（SQLite 或内存列表）中；
- 当第 200 轮用户追问“我第 17 轮给你的数据库名称是什么？”而摘要未保留该细节时，
  Agent 可主动调用 `search_history(query, start_turn, end_turn)` 和 `get_message(message_id)`
  从冷存精准捞回原文，实现“既省 Token 又不真丢信息”。
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mini_agent.storage import open_sqlite
from mini_agent.types import Message, utc_now_iso


@dataclass
class ArchivedMessage:
    """冷存中的单条带 ID 原始消息。"""

    message_id: str
    session_id: str
    user_id: str
    turn_id: int
    role: str
    content: str
    tool_calls: list[dict[str, Any]]
    tool_call_id: str | None
    name: str | None
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "turn_id": self.turn_id,
            "role": self.role,
            "content": self.content,
            "tool_calls": self.tool_calls,
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "created_at": self.created_at,
        }


def _tokenize(text: str) -> set[str]:
    lowered = text.lower()
    tokens = set(re.findall(r"[a-z0-9_./\-]{2,}", lowered))
    for run in re.findall(r"[\u4e00-\u9fff]+", lowered):
        if len(run) == 1:
            tokens.add(run)
        else:
            for i in range(len(run) - 1):
                tokens.add(run[i : i + 2])
    return tokens


class HistoryArchiveStore:
    """支持 SQLite 持久化与内存双模式的原始对话归档检索库。"""

    def __init__(self, db_path: str | Path | None = None):
        self._db_path = Path(db_path) if db_path else None
        self._records: list[ArchivedMessage] = []
        if self._db_path:
            with open_sqlite(self._db_path):
                pass

    def append(
        self,
        *,
        session_id: str,
        user_id: str,
        message: Message,
        message_id: str | None = None,
    ) -> ArchivedMessage:
        """将一条原始消息无损追加到冷存储。"""
        mid = message_id or f"msg_{uuid.uuid4().hex[:10]}"
        turn_id = int(message.turn_id or 0)
        tc_dicts = [tc.to_dict() for tc in message.tool_calls]
        rec = ArchivedMessage(
            message_id=mid,
            session_id=session_id,
            user_id=user_id,
            turn_id=turn_id,
            role=message.role,
            content=message.content,
            tool_calls=tc_dicts,
            tool_call_id=message.tool_call_id,
            name=message.name,
            created_at=message.created_at or utc_now_iso(),
        )
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                with conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO messages_archive
                        (message_id, session_id, user_id, turn_id, role, content,
                         tool_calls_json, tool_call_id, name, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rec.message_id,
                            rec.session_id,
                            rec.user_id,
                            rec.turn_id,
                            rec.role,
                            rec.content,
                            json.dumps(rec.tool_calls, ensure_ascii=False),
                            rec.tool_call_id,
                            rec.name,
                            rec.created_at,
                        ),
                    )
        else:
            self._records.append(rec)
        return rec

    def replace_turn_messages(
        self,
        *,
        session_id: str,
        user_id: str,
        turn_id: int,
        messages: list[Message],
    ) -> None:
        """原子替换指定会话某一轮的冷存消息（用于中断续跑完成后用干净终态覆盖旧中断记录，避免重复归档）。"""
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                with conn:
                    conn.execute(
                        "DELETE FROM messages_archive WHERE session_id = ? AND turn_id = ?",
                        (session_id, turn_id),
                    )
                    for msg in messages:
                        mid = f"msg_{uuid.uuid4().hex[:10]}"
                        tc_dicts = [tc.to_dict() for tc in msg.tool_calls]
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO messages_archive
                            (message_id, session_id, user_id, turn_id, role, content,
                             tool_calls_json, tool_call_id, name, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                mid,
                                session_id,
                                user_id,
                                int(msg.turn_id or turn_id),
                                msg.role,
                                msg.content,
                                json.dumps(tc_dicts, ensure_ascii=False),
                                msg.tool_call_id,
                                msg.name,
                                msg.created_at or utc_now_iso(),
                            ),
                        )
            return

        self._records = [
            r for r in self._records if not (r.session_id == session_id and r.turn_id == turn_id)
        ]
        for msg in messages:
            self.append(session_id=session_id, user_id=user_id, message=msg)

    def get_message(self, message_id: str, *, session_id: str | None = None) -> ArchivedMessage | None:
        """按精确 message_id 读取原文（强制可选 session_id 隔离校验）。"""
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                if session_id is not None:
                    row = conn.execute(
                        "SELECT * FROM messages_archive WHERE message_id = ? AND session_id = ?",
                        (message_id, session_id),
                    ).fetchone()
                else:
                    row = conn.execute(
                        "SELECT * FROM messages_archive WHERE message_id = ?",
                        (message_id,),
                    ).fetchone()
            return self._row_to_record(row) if row else None

        for rec in self._records:
            if rec.message_id == message_id and (session_id is None or rec.session_id == session_id):
                return rec
        return None

    def search_history(
        self,
        *,
        session_id: str,
        query: str = "",
        start_turn: int | None = None,
        end_turn: int | None = None,
        top_k: int = 5,
    ) -> list[ArchivedMessage]:
        """
        在指定会话的原始历史中按关键词与轮次区间检索：
        - 若指定 `query`，按词项重叠打分 + 子串精确命中加权排序；
        - 若未指定 `query` 仅指定轮次范围（如查第 15~20 轮），按轮次顺序返回原文。
        """
        candidates = self._load_session_records(session_id, start_turn=start_turn, end_turn=end_turn)
        cleaned_query = query.strip()
        if not cleaned_query:
            return candidates[:top_k]

        q_lower = cleaned_query.lower()
        q_tokens = _tokenize(cleaned_query)
        scored: list[tuple[float, int, ArchivedMessage]] = []
        for rec in candidates:
            haystack = rec.content.lower()
            if not haystack:
                continue
            score = 0.0
            if q_lower in haystack:
                score += 5.0
            r_tokens = _tokenize(rec.content)
            overlap = len(q_tokens & r_tokens)
            score += float(overlap)
            if score > 0:
                scored.append((score, rec.turn_id, rec))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [rec for _, _, rec in scored[:top_k]]

    def list_by_user_time_range(
        self,
        *,
        user_id: str,
        start_iso: str,
        end_iso: str,
        session_ids: list[str] | None = None,
    ) -> list[ArchivedMessage]:
        """按用户与左闭右开时间窗口 `[start_iso, end_iso)` 读取原始消息（供昨日复盘使用）。"""
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                rows = conn.execute(
                    """
                    SELECT * FROM messages_archive
                    WHERE user_id = ? AND created_at >= ? AND created_at < ?
                    ORDER BY session_id ASC, turn_id ASC, created_at ASC
                    """,
                    (user_id, start_iso, end_iso),
                ).fetchall()
            records = [self._row_to_record(r) for r in rows]
        else:
            records = [
                r
                for r in self._records
                if r.user_id == user_id and start_iso <= r.created_at < end_iso
            ]
            records.sort(key=lambda r: (r.session_id, r.turn_id, r.created_at))

        if session_ids is not None:
            allowed = set(session_ids)
            records = [r for r in records if r.session_id in allowed]
        return records

    def count(self, session_id: str | None = None) -> int:
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                if session_id is not None:
                    row = conn.execute(
                        "SELECT COUNT(*) AS cnt FROM messages_archive WHERE session_id = ?",
                        (session_id,),
                    ).fetchone()
                else:
                    row = conn.execute("SELECT COUNT(*) AS cnt FROM messages_archive").fetchone()
            return int(row["cnt"])
        if session_id is None:
            return len(self._records)
        return sum(1 for r in self._records if r.session_id == session_id)

    def _load_session_records(
        self,
        session_id: str,
        *,
        start_turn: int | None = None,
        end_turn: int | None = None,
    ) -> list[ArchivedMessage]:
        if self._db_path:
            clauses = ["session_id = ?"]
            params: list[Any] = [session_id]
            if start_turn is not None:
                clauses.append("turn_id >= ?")
                params.append(start_turn)
            if end_turn is not None:
                clauses.append("turn_id <= ?")
                params.append(end_turn)
            sql = (
                f"SELECT * FROM messages_archive WHERE {' AND '.join(clauses)} "
                "ORDER BY turn_id ASC, created_at ASC"
            )
            with open_sqlite(self._db_path) as conn:
                rows = conn.execute(sql, params).fetchall()
            return [self._row_to_record(r) for r in rows]

        out = [r for r in self._records if r.session_id == session_id]
        if start_turn is not None:
            out = [r for r in out if r.turn_id >= start_turn]
        if end_turn is not None:
            out = [r for r in out if r.turn_id <= end_turn]
        return out

    @staticmethod
    def _row_to_record(row: Any) -> ArchivedMessage:
        return ArchivedMessage(
            message_id=row["message_id"],
            session_id=row["session_id"],
            user_id=row["user_id"],
            turn_id=int(row["turn_id"]),
            role=row["role"],
            content=row["content"],
            tool_calls=json.loads(row["tool_calls_json"] or "[]"),
            tool_call_id=row["tool_call_id"],
            name=row["name"],
            created_at=row["created_at"],
        )
