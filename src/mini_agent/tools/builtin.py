"""
内置工具集合（至少包含 3 个工具，其中 `todo` 为题目必做项）。

内置提供 4 个高质量工具：
1. `todo`（必做）：支持 add / list / complete / delete / update，严格按 `session_id` 隔离存储，
   并支持可选的 JSON 文件持久化，完美支撑多窗口独立记待办场景。
2. `calculator`：基于 Python `ast` 安全白名单的数学计算器，彻底杜绝 `eval()` 代码注入风险。
3. `weather`：城市天气查询工具（内置 Mock 天气数据，支持查温湿度、降水与出行建议）。
4. `search`：模拟知识库检索工具（支持中英文分词匹配与相关性打分排序）。
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mini_agent.storage import open_sqlite
from mini_agent.tools.base import BaseTool, ToolContext, ToolRegistry, ToolSpec
from mini_agent.types import utc_now_iso


# =============================================================================
# 1. Todo 工具（必做）+ 按 Session 隔离的存储层
# =============================================================================


@dataclass
class TodoItem:
    """单条待办事项数据结构。"""

    id: int
    title: str
    status: str = "pending"  # pending | completed
    priority: str = "medium"  # low | medium | high
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "status": self.status,
            "priority": self.priority,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TodoItem:
        return cls(
            id=int(data["id"]),
            title=str(data["title"]),
            status=str(data.get("status", "pending")),
            priority=str(data.get("priority", "medium")),
            created_at=str(data.get("created_at", utc_now_iso())),
            updated_at=str(data.get("updated_at", utc_now_iso())),
        )


class TodoStore:
    """
    按 `session_id` 严格隔离的待办存储。

    支持三种后端：
    - `db_path` 非空：使用 SQLite 按行读写（支持多进程同时打开两个 CLI 窗口安全并发写，绝不互相覆盖）；
    - `storage_path` 非空：JSON 文件存储（兼容已有单测）；
    - 均为 None：纯内存存储。
    """

    def __init__(
        self,
        storage_path: str | Path | None = None,
        *,
        db_path: str | Path | None = None,
    ):
        self._db_path = Path(db_path) if db_path else None
        self._storage_path = Path(storage_path) if (storage_path and not self._db_path) else None
        self._data: dict[str, list[TodoItem]] = {}

        if self._db_path:
            with open_sqlite(self._db_path):
                pass
        elif self._storage_path and self._storage_path.is_file():
            self._load_json()

    def _load_json(self) -> None:
        assert self._storage_path is not None
        raw = json.loads(self._storage_path.read_text(encoding="utf-8"))
        self._data = {
            sid: [TodoItem.from_dict(item) for item in items]
            for sid, items in raw.items()
        }

    def _save_json(self) -> None:
        if not self._storage_path:
            return
        self._storage_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = {
            sid: [item.to_dict() for item in items]
            for sid, items in self._data.items()
        }
        self._storage_path.write_text(
            json.dumps(serialized, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def list_items(self, session_id: str, status: str | None = None) -> list[TodoItem]:
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                if status and status != "all":
                    rows = conn.execute(
                        """
                        SELECT todo_id, title, status, priority, created_at, updated_at
                        FROM todos
                        WHERE session_id = ? AND status = ?
                        ORDER BY todo_id ASC
                        """,
                        (session_id, status),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT todo_id, title, status, priority, created_at, updated_at
                        FROM todos
                        WHERE session_id = ?
                        ORDER BY todo_id ASC
                        """,
                        (session_id,),
                    ).fetchall()
            return [
                TodoItem(
                    id=int(r["todo_id"]),
                    title=r["title"],
                    status=r["status"],
                    priority=r["priority"],
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                )
                for r in rows
            ]

        items = list(self._data.get(session_id, []))
        if status and status != "all":
            items = [i for i in items if i.status == status]
        return items

    def add_item(
        self,
        session_id: str,
        title: str,
        priority: str = "medium",
        *,
        operation_key: str = "",
        run_id: str = "",
        task_id: str = "",
    ) -> TodoItem:
        """
        新增待办事项；当在 SQLite 模式下传入 `operation_key` 时，在同一原子事务中：
        1. 先查 `checkpoints` 是否已有该 `operation_key` 的成功记录，命中则直接幂等返回已有待办；
        2. 否则同事务插入 `todos` 行并写入 `phase='post_tool', status='succeeded'` 检查点，
           彻底消除“待办已写但检查点未落盘前进程崩溃导致重放双写”的窗口（A05）。
        """
        now = utc_now_iso()
        if self._db_path:
            import uuid

            with open_sqlite(self._db_path) as conn:
                with conn:
                    if operation_key:
                        existing_ckpt = conn.execute(
                            """
                            SELECT payload_json FROM checkpoints
                            WHERE session_id = ? AND operation_key = ?
                              AND phase = 'post_tool' AND status = 'succeeded'
                            LIMIT 1
                            """,
                            (session_id, operation_key),
                        ).fetchone()
                        if existing_ckpt is not None:
                            payload = json.loads(existing_ckpt["payload_json"] or "{}")
                            if isinstance(payload.get("item"), dict):
                                return TodoItem.from_dict(payload["item"])

                    row = conn.execute(
                        "SELECT COALESCE(MAX(todo_id), 0) AS max_id FROM todos WHERE session_id = ?",
                        (session_id,),
                    ).fetchone()
                    next_id = int(row["max_id"]) + 1
                    item = TodoItem(
                        id=next_id,
                        title=title.strip(),
                        priority=priority,
                        created_at=now,
                        updated_at=now,
                    )
                    conn.execute(
                        """
                        INSERT INTO todos (session_id, todo_id, title, status, priority, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            session_id,
                            item.id,
                            item.title,
                            item.status,
                            item.priority,
                            item.created_at,
                            item.updated_at,
                        ),
                    )
                    if operation_key:
                        out_json = json.dumps(
                            {"status": "ok", "message": f"已添加待办 #{item.id}", "item": item.to_dict()},
                            ensure_ascii=False,
                        )
                        conn.execute(
                            """
                            INSERT INTO checkpoints
                            (checkpoint_id, session_id, run_id, task_id, phase, operation_key,
                             status, payload_json, created_at)
                            VALUES (?, ?, ?, ?, 'post_tool', ?, 'succeeded', ?, ?)
                            """,
                            (
                                f"ckpt_{uuid.uuid4().hex[:10]}",
                                session_id,
                                run_id,
                                task_id,
                                operation_key,
                                json.dumps(
                                    {
                                        "tool_name": "todo",
                                        "output": out_json,
                                        "item": item.to_dict(),
                                        "atomic": True,
                                    },
                                    ensure_ascii=False,
                                ),
                                now,
                            ),
                        )
            return item

        items = self._data.setdefault(session_id, [])
        next_id = max((i.id for i in items), default=0) + 1
        item = TodoItem(id=next_id, title=title.strip(), priority=priority, created_at=now, updated_at=now)
        items.append(item)
        self._save_json()
        return item

    def clear_session(self, session_id: str) -> None:
        """清理指定会话下的全部待办（用于内存模式会话删除级联清理）。"""
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                with conn:
                    conn.execute("DELETE FROM todos WHERE session_id = ?", (session_id,))
            return
        self._data.pop(session_id, None)
        self._save_json()

    def complete_item(self, session_id: str, todo_id: int) -> TodoItem | None:
        now = utc_now_iso()
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                with conn:
                    cur = conn.execute(
                        "UPDATE todos SET status = 'completed', updated_at = ? WHERE session_id = ? AND todo_id = ?",
                        (now, session_id, todo_id),
                    )
                    if cur.rowcount == 0:
                        return None
                    r = conn.execute(
                        "SELECT todo_id, title, status, priority, created_at, updated_at FROM todos WHERE session_id = ? AND todo_id = ?",
                        (session_id, todo_id),
                    ).fetchone()
            return TodoItem(
                id=int(r["todo_id"]),
                title=r["title"],
                status=r["status"],
                priority=r["priority"],
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )

        for item in self._data.get(session_id, []):
            if item.id == todo_id:
                item.status = "completed"
                item.updated_at = now
                self._save_json()
                return item
        return None

    def update_item(
        self,
        session_id: str,
        todo_id: int,
        title: str | None = None,
        priority: str | None = None,
    ) -> TodoItem | None:
        now = utc_now_iso()
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                with conn:
                    r = conn.execute(
                        "SELECT todo_id, title, status, priority, created_at, updated_at FROM todos WHERE session_id = ? AND todo_id = ?",
                        (session_id, todo_id),
                    ).fetchone()
                    if r is None:
                        return None
                    new_title = title.strip() if (title is not None and title.strip()) else r["title"]
                    new_priority = priority if priority is not None else r["priority"]
                    conn.execute(
                        "UPDATE todos SET title = ?, priority = ?, updated_at = ? WHERE session_id = ? AND todo_id = ?",
                        (new_title, new_priority, now, session_id, todo_id),
                    )
            return TodoItem(
                id=int(r["todo_id"]),
                title=new_title,
                status=r["status"],
                priority=new_priority,
                created_at=r["created_at"],
                updated_at=now,
            )

        for item in self._data.get(session_id, []):
            if item.id == todo_id:
                if title is not None and title.strip():
                    item.title = title.strip()
                if priority is not None:
                    item.priority = priority
                item.updated_at = now
                self._save_json()
                return item
        return None

    def delete_item(self, session_id: str, todo_id: int) -> bool:
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                with conn:
                    cur = conn.execute(
                        "DELETE FROM todos WHERE session_id = ? AND todo_id = ?",
                        (session_id, todo_id),
                    )
            return cur.rowcount > 0

        items = self._data.get(session_id, [])
        for idx, item in enumerate(items):
            if item.id == todo_id:
                items.pop(idx)
                self._save_json()
                return True
        return False


class TodoTool(BaseTool):
    """管理当前会话的待办事项（新增、查询、标记完成、更新、删除）。"""

    name = "todo"
    spec = ToolSpec(name="todo", execution_mode="sync", retryable=False, side_effect=True)
    description = (
        "管理当前对话窗口独立的可执行待办事项列表（Todo List）。"
        "支持 add（新增）、list（列出）、complete（标记完成）、update（修改）、delete（删除）。"
        "注意：仅用于具体待办任务，不要用于保存用户个人偏好、姓名或纯背景配置（系统记忆模块会自动处理）。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["add", "list", "complete", "update", "delete"],
                "description": "要执行的待办操作类型。",
            },
            "title": {
                "type": "string",
                "description": "待办内容标题（action 为 add 时必填，update 时可选）。",
            },
            "todo_id": {
                "type": "integer",
                "description": "待办事项 ID（action 为 complete / update / delete 时必填）。",
            },
            "priority": {
                "type": "string",
                "enum": ["low", "medium", "high"],
                "description": "优先级，默认为 medium。",
            },
            "status_filter": {
                "type": "string",
                "enum": ["all", "pending", "completed"],
                "description": "仅在 action=list 时生效，按状态过滤，默认 all。",
            },
            "cursor": {
                "type": "integer",
                "description": "仅在 action=list 时生效，分页起始偏移量，默认 0。",
            },
            "limit": {
                "type": "integer",
                "description": "仅在 action=list 时生效，每页最大返回条数（1~50），默认 15。",
            },
        },
        "required": ["action"],
        "additionalProperties": False,
    }

    # 单次 list 返回的 JSON 字符软上限，按完整条目边界分页，杜绝被外层截断破坏 JSON 结构
    _LIST_JSON_CHAR_BUDGET = 3200

    def __init__(self, store: TodoStore | None = None):
        self.store = store or TodoStore()

    def run(self, arguments: dict[str, Any], context: ToolContext) -> str:
        action = arguments["action"]
        sid = context.session_id

        if action == "add":
            title = (arguments.get("title") or "").strip()
            if not title:
                raise ValueError("新增待办（action='add'）时必须提供非空的 title")
            priority = arguments.get("priority", "medium")
            item = self.store.add_item(
                sid,
                title=title,
                priority=priority,
                operation_key=context.operation_key,
                run_id=context.run_id,
                task_id=context.task_id,
            )
            return json.dumps(
                {"status": "ok", "message": f"已添加待办 #{item.id}", "item": item.to_dict()},
                ensure_ascii=False,
            )

        if action == "list":
            status_filter = arguments.get("status_filter", "all")
            cursor = max(0, int(arguments.get("cursor", 0)))
            limit = max(1, min(int(arguments.get("limit", 15)), 50))
            all_items = self.store.list_items(sid, status=status_filter)
            total = len(all_items)

            # 按完整条目打包并实时检查 JSON 长度，确保返回始终是 100% 合法可解析的 JSON
            page_dicts: list[dict[str, Any]] = []
            used_chars = 220
            end_idx = min(total, cursor + limit)
            idx = cursor
            while idx < end_idx:
                d = all_items[idx].to_dict()
                if len(d["title"]) > 600:
                    d["title"] = d["title"][:600] + "...[标题过长已精简]"
                item_len = len(json.dumps(d, ensure_ascii=False)) + 2
                if page_dicts and used_chars + item_len > self._LIST_JSON_CHAR_BUDGET:
                    break
                page_dicts.append(d)
                used_chars += item_len
                idx += 1

            truncated = idx < total
            return json.dumps(
                {
                    "status": "ok",
                    "session_id": sid,
                    "total": total,
                    "count": len(page_dicts),
                    "items": page_dicts,
                    "next_cursor": idx if truncated else None,
                    "truncated": truncated,
                },
                ensure_ascii=False,
            )

        if action == "complete":
            todo_id = arguments.get("todo_id")
            if todo_id is None:
                raise ValueError("完成待办（action='complete'）时必须提供 todo_id")
            item = self.store.complete_item(sid, int(todo_id))
            if not item:
                raise ValueError(f"当前会话中未找到待办 #{todo_id}")
            return json.dumps(
                {"status": "ok", "message": f"已将待办 #{item.id} 标记为完成", "item": item.to_dict()},
                ensure_ascii=False,
            )

        if action == "update":
            todo_id = arguments.get("todo_id")
            if todo_id is None:
                raise ValueError("更新待办（action='update'）时必须提供 todo_id")
            item = self.store.update_item(
                sid,
                int(todo_id),
                title=arguments.get("title"),
                priority=arguments.get("priority"),
            )
            if not item:
                raise ValueError(f"当前会话中未找到待办 #{todo_id}")
            return json.dumps(
                {"status": "ok", "message": f"已更新待办 #{item.id}", "item": item.to_dict()},
                ensure_ascii=False,
            )

        if action == "delete":
            todo_id = arguments.get("todo_id")
            if todo_id is None:
                raise ValueError("删除待办（action='delete'）时必须提供 todo_id")
            deleted = self.store.delete_item(sid, int(todo_id))
            if not deleted:
                raise ValueError(f"当前会话中未找到待办 #{todo_id}")
            return json.dumps(
                {"status": "ok", "message": f"已删除待办 #{todo_id}"},
                ensure_ascii=False,
            )

        raise ValueError(f"不支持的 todo 操作: {action}")


# =============================================================================
# 2. Calculator 工具（基于 AST 安全白名单，严禁直接使用 eval）
# =============================================================================


class CalculatorTool(BaseTool):
    """
    安全数学计算器工具。

    为什么使用 `ast.parse` 白名单求值，而不是 Python 的 `eval()`？
    因为表达式内容来自 LLM 输出（本质上是不可信输入），直接使用 `eval()` 会导致严重的
    远程代码执行（RCE）漏洞（例如 `__import__('os').system(...)`）。
    通过 AST 遍历仅允许数字常量、基础算术运算符及有限数学函数，即可彻底杜绝注入风险。
    """

    name = "calculator"
    spec = ToolSpec(name="calculator", execution_mode="sync", retryable=False, side_effect=False)
    description = (
        "安全计算数学表达式，支持加减乘除(+ - * / // %)、幂运算(**)、括号及常用数学函数"
        "（sqrt, abs, round, min, max, pow, log, sin, cos）。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "要计算的数学表达式，例如 '(128 + 72) * 3.5 / 2' 或 'sqrt(144) + 2**8'。",
            }
        },
        "required": ["expression"],
        "additionalProperties": False,
    }

    _BIN_OPS: dict[type[ast.operator], Any] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }

    _UNARY_OPS: dict[type[ast.unaryop], Any] = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    _SAFE_FUNCS: dict[str, Any] = {
        "sqrt": math.sqrt,
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "pow": pow,
        "log": math.log,
        "log10": math.log10,
        "sin": math.sin,
        "cos": math.cos,
        "ceil": math.ceil,
        "floor": math.floor,
    }

    _SAFE_CONSTS: dict[str, float] = {
        "pi": math.pi,
        "e": math.e,
    }

    def run(self, arguments: dict[str, Any], context: ToolContext) -> str:
        expr = str(arguments["expression"]).strip()
        if not expr:
            raise ValueError("表达式不能为空")
        if len(expr) > 200:
            raise ValueError("表达式过长（上限 200 字符）")

        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"数学表达式语法错误: {exc.msg}") from exc

        result = self._eval_node(tree.body)
        # 若浮点数实际为整数（如 12.0），美化输出但仍保留精度
        if isinstance(result, float) and result.is_integer():
            display: int | float = int(result)
        elif isinstance(result, float):
            display = round(result, 10)
        else:
            display = result

        return json.dumps(
            {"expression": expr, "result": display},
            ensure_ascii=False,
        )

    def _eval_node(self, node: ast.AST) -> int | float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value

        if isinstance(node, ast.Name):
            if node.id in self._SAFE_CONSTS:
                return self._SAFE_CONSTS[node.id]
            raise ValueError(f"不允许的标识符: '{node.id}'")

        if isinstance(node, ast.UnaryOp) and type(node.op) in self._UNARY_OPS:
            return self._UNARY_OPS[type(node.op)](self._eval_node(node.operand))

        if isinstance(node, ast.BinOp) and type(node.op) in self._BIN_OPS:
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            # 防止恶意超大指数计算导致 CPU/内存耗尽（DoS）
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("指数绝对值不能超过 1000")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError("除数不能为 0")
            value = self._BIN_OPS[type(node.op)](left, right)
            return self._check_magnitude(value)

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            func_name = node.func.id
            if func_name not in self._SAFE_FUNCS:
                raise ValueError(f"不允许调用函数: '{func_name}'")
            if node.keywords:
                raise ValueError("不支持关键字参数调用")
            args = [self._eval_node(arg) for arg in node.args]
            # 统一限制 pow(base, exp) 函数调用的指数大小，与 ** 运算符保持一致
            if func_name == "pow" and len(args) >= 2 and abs(args[1]) > 1000:
                raise ValueError("pow() 指数绝对值不能超过 1000")
            return self._check_magnitude(self._SAFE_FUNCS[func_name](*args))

        raise ValueError(f"表达式包含不支持或不安全的语法节点: {type(node).__name__}")

    @staticmethod
    def _check_magnitude(value: int | float) -> int | float:
        """限制中间计算结果量级，防止超大整数/浮点溢出拖垮进程。"""
        if isinstance(value, int) and value.bit_length() > 4096:
            raise ValueError("计算结果超出安全数值上限")
        if isinstance(value, float) and (math.isinf(value) or math.isnan(value)):
            raise ValueError("计算结果无效（Inf/NaN）")
        return value


# =============================================================================
# 3. Weather 工具（Mock 天气查询，贴合笔试题“窗口 1 查天气记待办”场景）
# =============================================================================


class WeatherTool(BaseTool):
    """查询指定城市的天气信息（Mock 数据，支持自定义覆盖）。"""

    name = "weather"
    spec = ToolSpec(name="weather", execution_mode="sync", retryable=True, max_retries=2, side_effect=False)
    description = "查询指定城市的当前天气、温度、降水概率与出行建议。"
    parameters = {
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "城市名称，例如 '广州'、'厦门'、'北京'、'上海'。",
            },
            "date": {
                "type": "string",
                "description": "查询日期，例如 '今天'、'明天' 或 '2026-12-18'，默认为 '今天'。",
            },
        },
        "required": ["city"],
        "additionalProperties": False,
    }

    _MOCK_WEATHER: dict[str, dict[str, Any]] = {
        "广州": {
            "condition": "阵雨转阴",
            "temp_c": "18~24°C",
            "humidity": "78%",
            "rain_probability": "75%",
            "advice": "下午有阵雨，出门建议携带雨伞并穿薄外套。",
        },
        "厦门": {
            "condition": "多云转晴",
            "temp_c": "16~23°C",
            "humidity": "65%",
            "rain_probability": "15%",
            "advice": "海风较舒适，早晚微凉，适合户外活动。",
        },
        "北京": {
            "condition": "晴朗微风",
            "temp_c": "-2~7°C",
            "humidity": "32%",
            "rain_probability": "5%",
            "advice": "气温偏低且干燥，注意防寒保暖和补水。",
        },
        "上海": {
            "condition": "阴有小雨",
            "temp_c": "8~13°C",
            "humidity": "82%",
            "rain_probability": "65%",
            "advice": "湿冷有雨，建议携带雨具并做好防风保暖。",
        },
        "深圳": {
            "condition": "多云",
            "temp_c": "19~25°C",
            "humidity": "70%",
            "rain_probability": "20%",
            "advice": "体感温和，短袖配薄衬衫即可。",
        },
        "杭州": {
            "condition": "小雨转多云",
            "temp_c": "7~14°C",
            "humidity": "80%",
            "rain_probability": "55%",
            "advice": "早间可能有雨，通勤请备好雨具。",
        },
    }

    def __init__(self, extra_data: dict[str, dict[str, Any]] | None = None):
        self._weather_db = dict(self._MOCK_WEATHER)
        if extra_data:
            self._weather_db.update(extra_data)

    def run(self, arguments: dict[str, Any], context: ToolContext) -> str:
        city = str(arguments["city"]).strip().rstrip("市")
        date = str(arguments.get("date") or "今天").strip()
        info = self._weather_db.get(city)
        if not info:
            # 对未收录城市返回合理的兜底模拟数据，避免中断演示
            info = {
                "condition": "晴转多云",
                "temp_c": "15~22°C",
                "humidity": "55%",
                "rain_probability": "10%",
                "advice": "天气平稳，常规穿着即可。",
                "note": "该城市使用默认模拟天气数据",
            }
        return json.dumps(
            {"city": city, "date": date, **info},
            ensure_ascii=False,
        )


# =============================================================================
# 4. Search 工具（Mock 知识库检索）
# =============================================================================


class SearchTool(BaseTool):
    """本地 Mock 搜索引擎，用于检索文档片段与知识条目。"""

    name = "search"
    spec = ToolSpec(name="search", execution_mode="sync", retryable=True, max_retries=2, side_effect=False)
    description = (
        "搜索本地小规模知识库中的技术文档、办公模板或常见信息，返回按相关性排序的摘要结果。"
        "注意：单次查询传入 1 组核心关键词即可覆盖全部相关文档，禁止同一步并行发多条同义搜索，命中后直接总结回答。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索关键词或查询语句。",
            },
            "top_k": {
                "type": "integer",
                "description": "返回的最大结果条数（1~5），默认为 3。",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    _DEFAULT_DOCS: list[dict[str, str]] = [
        {
            "title": "Agent Harness 核心设计要点",
            "url": "mock://docs/agent-harness",
            "snippet": (
                "Agent Harness 的核心是稳定可控的 Think-Act-Observe 循环，包含工具 Schema 校验、"
                "多会话隔离、Context 窗口压缩（保持 tool_call 与 tool_result 成对完整）以及全链路 Trace。"
            ),
        },
        {
            "title": "Context Engineering 与 KV Cache 命中率优化",
            "url": "mock://docs/context-kv-cache",
            "snippet": (
                "保持 System Prompt 与工具定义前缀稳定可大幅提高推理端 KV Cache 复用率；"
                "动态召回的 Memory 应放置在历史后部或用户消息附近，而非频繁改写 System Prompt。"
            ),
        },
        {
            "title": "高效研发周报写作模板",
            "url": "mock://docs/weekly-report-template",
            "snippet": (
                "研发周报建议包含四个部分：1) 本周核心产出（量化结果）；2) 关键风险与阻塞项；"
                "3) 跨团队协作事项；4) 下周 Top 3 优先级计划。"
            ),
        },
        {
            "title": "省心购与光辰科技简介",
            "url": "mock://docs/company-info",
            "snippet": (
                "省心购（广州）与光辰（厦门）为同一家公司，专注于大模型与 AI Agent 工程落地。"
            ),
        },
        {
            "title": "Python AST 安全表达式求值实践",
            "url": "mock://docs/python-ast-safe-eval",
            "snippet": (
                "在 Agent 计算器工具中应使用 ast.parse 配合显式节点白名单替代 eval()，"
                "同时限制幂运算指数大小以防 DoS 攻击。"
            ),
        },
    ]

    def __init__(self, docs: list[dict[str, str]] | None = None):
        self._docs = list(docs) if docs is not None else list(self._DEFAULT_DOCS)

    def run(self, arguments: dict[str, Any], context: ToolContext) -> str:
        query = str(arguments["query"]).strip()
        if not query:
            raise ValueError("搜索 query 不能为空")
        top_k = int(arguments.get("top_k", 3))
        top_k = max(1, min(top_k, 5))

        # 提取英文词、数字与中文 2-gram / 单字进行轻量相关性打分
        tokens = self._tokenize(query)
        scored: list[tuple[int, dict[str, str]]] = []
        for doc in self._docs:
            haystack = f"{doc['title']} {doc['snippet']}".lower()
            score = sum(1 for tok in tokens if tok in haystack)
            if score > 0:
                scored.append((score, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = [doc for _, doc in scored[:top_k]]
        # 注（V1 实测经验）：不向小知识库暴露未命中文档的 other_available_titles，
        # 实测证明附带无关标题反而会诱发模型追查次要文档、使搜索次数从 3 次升至 4 次。
        payload: dict[str, Any] = {
            "query": query,
            "kb_total_docs": len(self._docs),
            "hit_count": len(results),
            "results": results,
            "message": (
                "知识库已检索完毕，未命中精确文档，无需重复换词搜索。"
                if not results
                else "知识库已检索完毕，已返回全部最相关文档，请直接基于上述结果总结回答，无需继续重复搜索。"
            ),
        }
        return json.dumps(payload, ensure_ascii=False)

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        lowered = text.lower()
        words = set(re.findall(r"[a-z0-9_]+", lowered))
        cjk_runs = re.findall(r"[\u4e00-\u9fff]+", lowered)
        for run in cjk_runs:
            if len(run) == 1:
                words.add(run)
            else:
                for i in range(len(run) - 1):
                    words.add(run[i : i + 2])
        return words


def create_default_tool_registry(
    todo_store: TodoStore | None = None,
    max_output_chars: int = 4000,
) -> ToolRegistry:
    """快捷工厂：注册默认 4 个内置工具（todo / calculator / weather / search）。"""
    registry = ToolRegistry(max_output_chars=max_output_chars)
    registry.register(TodoTool(store=todo_store))
    registry.register(CalculatorTool())
    registry.register(WeatherTool())
    registry.register(SearchTool())
    return registry
