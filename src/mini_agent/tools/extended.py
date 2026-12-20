"""
扩展主动检索工具集（呼应模块一 题 2 & 模块二 题 1 的两阶段按需回查设计）：
1. `search_history(query, start_turn, end_turn, top_k)`：从冷存原始对话按关键词/轮次区间回查；
2. `get_message(message_id)`：按精确 ID 拉取原始消息全文；
3. `memory_search(query, scope, top_k)`：Agent Loop 内部主动检索长期记忆；
4. `memory_get(memory_id)`：按精确 ID 拉取单条记忆元数据与内容。
"""

from __future__ import annotations

import json
from typing import Any

from mini_agent.context.history import HistoryArchiveStore
from mini_agent.memory.manager import MemoryManager
from mini_agent.tools.base import BaseTool, ToolContext


class SearchHistoryTool(BaseTool):
    name = "search_history"
    description = "在当前会话的无损原始历史消息中按关键词或轮次区间检索被压缩前的细节原文。"
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "要回查的关键词（如数据库名、订单号、文件路径）。"},
            "start_turn": {"type": "integer", "description": "可选，起始轮次号（含）。"},
            "end_turn": {"type": "integer", "description": "可选，结束轮次号（含）。"},
            "top_k": {"type": "integer", "description": "返回最大条数（1~10），默认 5。"},
        },
        "required": [],
        "additionalProperties": False,
    }

    def __init__(self, archive: HistoryArchiveStore):
        self.archive = archive

    def run(self, arguments: dict[str, Any], context: ToolContext) -> str:
        query = str(arguments.get("query") or "")
        start_turn = arguments.get("start_turn")
        end_turn = arguments.get("end_turn")
        top_k = max(1, min(int(arguments.get("top_k", 5)), 10))
        hits = self.archive.search_history(
            session_id=context.session_id,
            query=query,
            start_turn=int(start_turn) if start_turn is not None else None,
            end_turn=int(end_turn) if end_turn is not None else None,
            top_k=top_k,
        )
        return json.dumps(
            {
                "status": "ok",
                "session_id": context.session_id,
                "hit_count": len(hits),
                "matches": [
                    {
                        "message_id": h.message_id,
                        "turn_id": h.turn_id,
                        "role": h.role,
                        "content": h.content[:500],
                        "created_at": h.created_at,
                    }
                    for h in hits
                ],
            },
            ensure_ascii=False,
        )


class GetMessageTool(BaseTool):
    name = "get_message"
    description = "按 message_id 精确获取当前会话历史归档中的单条完整原始消息。"
    parameters = {
        "type": "object",
        "properties": {
            "message_id": {"type": "string", "description": "由 search_history 返回的消息 ID。"}
        },
        "required": ["message_id"],
        "additionalProperties": False,
    }

    def __init__(self, archive: HistoryArchiveStore):
        self.archive = archive

    def run(self, arguments: dict[str, Any], context: ToolContext) -> str:
        mid = str(arguments["message_id"]).strip()
        rec = self.archive.get_message(mid, session_id=context.session_id)
        if rec is None:
            raise ValueError(f"当前会话中未找到消息 '{mid}'")
        return json.dumps({"status": "ok", "message": rec.to_dict()}, ensure_ascii=False)


class MemorySearchTool(BaseTool):
    name = "memory_search"
    description = "在 Agent Loop 内部按需主动检索用户的长期事实、偏好或历史经验记忆。"
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "记忆检索关键词。"},
            "scope": {
                "type": "string",
                "enum": ["all", "session", "user"],
                "description": "检索作用域，默认 all（当前会话 + 用户级）。",
            },
            "top_k": {"type": "integer", "description": "返回条数上限（1~10），默认 3。"},
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(self, memory_manager: MemoryManager):
        self.memory_manager = memory_manager

    def run(self, arguments: dict[str, Any], context: ToolContext) -> str:
        query = str(arguments["query"]).strip()
        scope = str(arguments.get("scope") or "all")
        top_k = max(1, min(int(arguments.get("top_k", 3)), 10))
        scored = self.memory_manager.search_entries(
            session_id=context.session_id,
            user_id=context.user_id,
            query=query,
            scope_filter=scope,
            top_k=top_k,
        )
        return json.dumps(
            {
                "status": "ok",
                "hit_count": len(scored),
                "memories": [
                    {
                        "memory_id": entry.id,
                        "scope": entry.scope,
                        "fact_key": entry.fact_key,
                        "memory_type": entry.memory_type,
                        "score": round(score, 4),
                        "content": entry.content,
                        "created_at": entry.created_at,
                    }
                    for score, entry in scored
                ],
            },
            ensure_ascii=False,
        )


class MemoryGetTool(BaseTool):
    name = "memory_get"
    description = "按 memory_id 精确获取某条长期记忆的完整详情与时间戳。"
    parameters = {
        "type": "object",
        "properties": {
            "memory_id": {"type": "string", "description": "由 memory_search 返回的记忆 ID。"}
        },
        "required": ["memory_id"],
        "additionalProperties": False,
    }

    def __init__(self, memory_manager: MemoryManager):
        self.memory_manager = memory_manager

    def run(self, arguments: dict[str, Any], context: ToolContext) -> str:
        mid = str(arguments["memory_id"]).strip()
        entry = self.memory_manager.get_memory(
            mid,
            session_id=context.session_id,
            user_id=context.user_id,
        )
        if entry is None:
            raise ValueError(f"未找到可访问的记忆 '{mid}'")
        return json.dumps({"status": "ok", "memory": entry.to_dict()}, ensure_ascii=False)
