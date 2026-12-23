"""
轻量级 Memory 管理模块（呼应 README 必答项：Memory 的召回时机与放置方式）。

核心设计原则：
1. 【作用域分层与多进程安全】
   - `session` 级记忆（默认）：仅在当前会话窗口内生效，绝不串台干扰其他窗口。
   - `user` 级记忆（显式写入）：跨窗口共享的长期稳定偏好。
   - 支持 SQLite 按行读写（`db_path`），彻底避免多进程同时启动后整表覆盖丢失另一窗口记忆的问题。
2. 【写入质量门控（先过滤、再覆盖、支持遗忘）】
   - 过滤疑问句（如“我叫什么名字？”）、引用句与无效短句，避免把用户的提问误当成事实存下来；
   - 识别明确遗忘指令（如“不要记住…”、“忘掉…”），删除对应旧记忆；
   - 对同类偏好键（`fact_key`，如 `pref:like` / `profile:name` / `profile:location`）执行新值覆盖旧值，
     避免“我喜欢简洁”和“我喜欢详细”同时残留造成自相矛盾。
3. 【召回时机与放置方式】
   - 召回时机：每轮新用户输入到达（Turn Start）时召回一次，轮内多步工具 Loop 保持稳定；
   - 放置方式：前置到当前轮次 `user` 消息的 `<recalled_memory>` 块，不改写静态 `system_prompt`。
"""

from __future__ import annotations

import json
import math
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from mini_agent.storage import open_sqlite
from mini_agent.types import SessionState, utc_now_iso

MemoryScope = Literal["session", "user"]
MemoryType = Literal["semantic", "episodic", "procedural", "profile"]


@dataclass
class MemoryEntry:
    """单条结构化记忆（含记忆分类、重要性与可信度，用于加权排序与慢衰减）。"""

    id: str
    content: str
    scope: MemoryScope = "session"
    session_id: str = ""
    user_id: str = "default_user"
    fact_key: str = ""  # 归一化事实键（例如 pref:like / profile:name），用于偏好更新时覆盖旧值
    memory_type: MemoryType = "semantic"
    importance: float = 0.6
    confidence: float = 0.9
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "scope": self.scope,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "fact_key": self.fact_key,
            "memory_type": self.memory_type,
            "importance": self.importance,
            "confidence": self.confidence,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryEntry:
        return cls(
            id=str(data["id"]),
            content=str(data["content"]),
            scope=data.get("scope", "session"),
            session_id=str(data.get("session_id", "")),
            user_id=str(data.get("user_id", "default_user")),
            fact_key=str(data.get("fact_key", "")),
            memory_type=data.get("memory_type", "semantic"),
            importance=float(data.get("importance", 0.6)),
            confidence=float(data.get("confidence", 0.9)),
            created_at=str(data.get("created_at", utc_now_iso())),
        )


# 疑问句判定：末尾问号或包含明确疑问词的句子绝不当作长期事实写入
_QUESTION_ENDINGS = ("?", "？")
_QUESTION_WORDS = (
    "什么",
    "哪",
    "吗",
    "呢",
    "多少",
    "怎么",
    "是否",
    "几",
    "who ",
    "what ",
    "where ",
    "when ",
    "why ",
    "how ",
)

# 遗忘/否定指令触发词
_FORGET_TRIGGERS = (
    "不要记住",
    "别记住",
    "别记",
    "忘掉",
    "忘记",
    "删除记忆",
    "forget ",
    "do not remember",
    "don't remember",
)

# 事实/偏好触发词 -> 归一化 fact_key（用于更新偏好时淘汰旧值）
_TRIGGER_TO_KEY: list[tuple[str, str]] = [
    ("我叫", "profile:name"),
    ("我的名字是", "profile:name"),
    ("my name is", "profile:name"),
    ("我住在", "profile:location"),
    ("我在", "profile:location"),
    ("我喜欢", "pref:like"),
    ("我偏好", "pref:like"),
    ("我习惯", "pref:habit"),
    ("i prefer", "pref:like"),
    ("以后请", "pref:instruction"),
    ("默认用", "pref:default"),
    ("请记住", "fact:explicit"),
    ("记住", "fact:explicit"),
    ("remember that", "fact:explicit"),
]


def _extract_tokens(text: str) -> set[str]:
    """提取英文词与中文 2-gram，用于零依赖的相关性召回打分。"""
    lowered = text.lower()
    tokens = set(re.findall(r"[a-z0-9_]{2,}", lowered))
    for run in re.findall(r"[\u4e00-\u9fff]+", lowered):
        if len(run) == 1:
            tokens.add(run)
        else:
            for idx in range(len(run) - 1):
                tokens.add(run[idx : idx + 2])
    return tokens


def _is_question(text: str) -> bool:
    stripped = text.strip().lower()
    if not stripped:
        return True
    if stripped.endswith(_QUESTION_ENDINGS):
        return True
    return any(qw in stripped for qw in _QUESTION_WORDS)


# 回复风格关键词（用于细粒度区分“回复风格偏好”与其他领域喜好，防止“我喜欢咖啡”覆盖“我喜欢简洁” A07）
_STYLE_HINTS = (
    "简洁",
    "详细",
    "简短",
    "长文",
    "风格",
    "格式",
    "表格",
    "分点",
    "markdown",
    "精简",
    "展开",
    "口语",
    "正式",
    "结论",
    "长篇大论",
    "三行",
)

# 动作词后缀：区分“我在负责/我在做项目”（归入 profile:project）与“我在广州”（归入 profile:location）
_PROJECT_ACTION_HINTS = ("我在负责", "我在做", "我在开发", "我在推进", "我在维护")


def _infer_fact_key(text: str) -> str | None:
    lowered = text.lower()
    # 优先识别“我在负责/我在做...”避免被“我在”误判为地理位置 profile:location（V2 实测发现并修复）
    if any(p in lowered for p in _PROJECT_ACTION_HINTS):
        return "profile:project"

    for trigger, key in _TRIGGER_TO_KEY:
        if trigger in lowered:
            # 若是“记住我喜欢简洁 / 请记住我写周报喜欢用极简分点风格”，先下钻具体子类
            if key == "fact:explicit":
                for sub_trigger, sub_key in _TRIGGER_TO_KEY:
                    if sub_key != "fact:explicit" and sub_trigger in lowered:
                        key = sub_key
                        break
                # 兜底（修复 BC-05）：即使“我”和“喜欢”之间隔了场景词，含风格词仍归类为 pref:response_style
                if key == "fact:explicit" and any(hint in lowered for hint in _STYLE_HINTS):
                    return "pref:response_style"

            # 细粒度偏好维度拆分（修复 A07 & V2）：回复/阅读风格归入 pref:response_style；
            # 其他领域喜好按主题隔离，不互相覆盖！
            if key in ("pref:like", "pref:habit"):
                if any(hint in lowered for hint in _STYLE_HINTS):
                    return "pref:response_style"
                if key == "pref:habit":
                    return key
                import hashlib

                body = re.sub(r"(?:请记住|记住|我喜欢|我偏好|i prefer)", "", lowered).strip()
                topic_sig = hashlib.sha256(body.encode("utf-8")).hexdigest()[:8]
                return f"pref:like:{topic_sig}"
            return key
    return None


class MemoryManager:
    """支持 SQLite 多进程安全存储、写入过滤、偏好覆盖与显式遗忘的轻量 Memory 管理器。"""

    def __init__(
        self,
        storage_path: str | Path | None = None,
        *,
        db_path: str | Path | None = None,
        top_k: int = 3,
        min_overlap: int = 1,
        enable_user_scope_recall: bool = True,
        enable_llm_memory_extract: bool = False,
    ):
        self._db_path = Path(db_path) if db_path else None
        self._storage_path = Path(storage_path) if (storage_path and not self._db_path) else None
        self.top_k = top_k
        self.min_overlap = min_overlap
        self.enable_user_scope_recall = enable_user_scope_recall
        # 可选语义级 Memory 抽取开关（V2）：默认关闭以保持零额外延迟/Token；
        # 开启后仅在规则未命中且输入为非疑问声明式语句时，才按需调用 LLM 抽取隐晦偏好/长期事实。
        self.enable_llm_memory_extract = enable_llm_memory_extract
        self._entries: list[MemoryEntry] = []

        if self._db_path:
            with open_sqlite(self._db_path):
                pass
        elif self._storage_path and self._storage_path.is_file():
            self._load_json()

    def _load_json(self) -> None:
        assert self._storage_path is not None
        raw = json.loads(self._storage_path.read_text(encoding="utf-8"))
        self._entries = [MemoryEntry.from_dict(item) for item in raw]

    def _save_json(self) -> None:
        if not self._storage_path:
            return
        self._storage_path.parent.mkdir(parents=True, exist_ok=True)
        self._storage_path.write_text(
            json.dumps([e.to_dict() for e in self._entries], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _all_entries(self) -> list[MemoryEntry]:
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                rows = conn.execute(
                    """
                    SELECT id, user_id, session_id, scope, fact_key, content, created_at,
                           memory_type, importance, confidence
                    FROM memories
                    ORDER BY created_at ASC
                    """
                ).fetchall()
            return [
                MemoryEntry(
                    id=r["id"],
                    user_id=r["user_id"],
                    session_id=r["session_id"],
                    scope=r["scope"],
                    fact_key=r["fact_key"],
                    content=r["content"],
                    memory_type=r["memory_type"],
                    importance=float(r["importance"]),
                    confidence=float(r["confidence"]),
                    created_at=r["created_at"],
                )
                for r in rows
            ]
        return list(self._entries)

    def add_memory(
        self,
        content: str,
        *,
        session_id: str = "",
        user_id: str = "default_user",
        scope: MemoryScope = "session",
        fact_key: str = "",
        memory_type: MemoryType | None = None,
        importance: float | None = None,
        confidence: float = 0.9,
    ) -> MemoryEntry:
        """
        显式写入一条记忆：
        - 若指定了非通用 `fact_key`（如 `pref:like` / `profile:name`），自动淘汰同作用域下的旧值，
          避免矛盾偏好同时被召回；
        - 否则按 content 精确去重。
        """
        cleaned = content.strip()
        resolved_key = fact_key or (_infer_fact_key(cleaned) or "")
        supersede = bool(resolved_key and resolved_key != "fact:explicit")
        inferred_type: MemoryType = memory_type or (
            "profile" if resolved_key.startswith(("profile:", "pref:")) else "semantic"
        )
        inferred_importance = (
            importance if importance is not None else (0.85 if inferred_type == "profile" else 0.65)
        )

        if self._db_path:
            entry = MemoryEntry(
                id=f"mem_{uuid.uuid4().hex[:8]}",
                content=cleaned,
                scope=scope,
                session_id=session_id,
                user_id=user_id,
                fact_key=resolved_key,
                memory_type=inferred_type,
                importance=inferred_importance,
                confidence=confidence,
            )
            with open_sqlite(self._db_path) as conn:
                with conn:
                    if supersede:
                        conn.execute(
                            """
                            DELETE FROM memories
                            WHERE user_id = ? AND scope = ? AND session_id = ? AND fact_key = ?
                            """,
                            (user_id, scope, session_id, resolved_key),
                        )
                    else:
                        existing = conn.execute(
                            """
                            SELECT id, user_id, session_id, scope, fact_key, content, created_at,
                                   memory_type, importance, confidence
                            FROM memories
                            WHERE user_id = ? AND scope = ? AND session_id = ? AND content = ?
                            """,
                            (user_id, scope, session_id, cleaned),
                        ).fetchone()
                        if existing is not None:
                            return MemoryEntry(**dict(existing))

                    conn.execute(
                        """
                        INSERT INTO memories
                        (id, user_id, session_id, scope, fact_key, content, created_at,
                         memory_type, importance, confidence)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            entry.id,
                            entry.user_id,
                            entry.session_id,
                            entry.scope,
                            entry.fact_key,
                            entry.content,
                            entry.created_at,
                            entry.memory_type,
                            entry.importance,
                            entry.confidence,
                        ),
                    )
            return entry

        # 内存 / JSON 模式
        if supersede:
            self._entries = [
                e
                for e in self._entries
                if not (
                    e.user_id == user_id
                    and e.scope == scope
                    and (scope == "user" or e.session_id == session_id)
                    and e.fact_key == resolved_key
                )
            ]
        else:
            for existing in self._entries:
                if (
                    existing.scope == scope
                    and existing.user_id == user_id
                    and (scope == "user" or existing.session_id == session_id)
                    and existing.content == cleaned
                ):
                    return existing

        entry = MemoryEntry(
            id=f"mem_{uuid.uuid4().hex[:8]}",
            content=cleaned,
            scope=scope,
            session_id=session_id,
            user_id=user_id,
            fact_key=resolved_key,
            memory_type=inferred_type,
            importance=inferred_importance,
            confidence=confidence,
        )
        self._entries.append(entry)
        self._save_json()
        return entry

    def delete_memory(self, memory_id: str, *, session_id: str | None = None, user_id: str | None = None) -> bool:
        """按精确 memory_id 删除单条记忆（校验归属，最安全推荐方式）。"""
        entry = self.get_memory(memory_id, session_id=session_id, user_id=user_id)
        if entry is None:
            return False
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                with conn:
                    cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            return cur.rowcount > 0
        self._entries = [e for e in self._entries if e.id != memory_id]
        self._save_json()
        return True

    def downgrade_memory(
        self,
        memory_id: str,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
        confidence: float = 0.2,
        importance: float = 0.2,
        tag: str = "[用户已纠错/待核实]",
    ) -> bool:
        """
        对单条记忆执行延迟负面反馈降权（例如下一轮用户指出“不对/错了/重来”）：
        显著降低其 confidence 与 importance 并添加警示前缀，避免错误经验被高优召回。
        """
        entry = self.get_memory(memory_id, session_id=session_id, user_id=user_id)
        if entry is None:
            return False

        new_content = entry.content if entry.content.startswith(tag) else f"{tag} {entry.content}"
        new_conf = max(0.0, min(1.0, float(confidence)))
        new_imp = max(0.0, min(1.0, float(importance)))

        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                with conn:
                    cur = conn.execute(
                        """
                        UPDATE memories
                        SET content = ?, confidence = ?, importance = ?
                        WHERE id = ?
                        """,
                        (new_content, new_conf, new_imp, memory_id),
                    )
            return cur.rowcount > 0

        for e in self._entries:
            if e.id == memory_id:
                e.content = new_content
                e.confidence = new_conf
                e.importance = new_imp
                self._save_json()
                return True
        return False

    def forget_matching(
        self,
        query: str,
        *,
        session_id: str,
        user_id: str,
        fact_key: str | None = None,
    ) -> int:
        """
        根据用户的遗忘指令精准删除当前会话下匹配的记忆（修复 A06）：
        1. 若指定 `fact_key`：精确按事实键删除；
        2. 否则从指令中剥离触发词得到目标陈述 `target_text`，若可推断出明确 `target_key`
           （例如 `pref:like:...` / `pref:response_style`），优先要求同维度或高重合度，
           绝不因单个实体词重叠（如“小林”）而把无关事实（如“我叫小林”）误删！
        """
        target_text = query.strip()
        for trig in _FORGET_TRIGGERS:
            target_text = re.sub(re.escape(trig), "", target_text, flags=re.IGNORECASE).strip()
        target_tokens = _extract_tokens(target_text)
        target_key = fact_key or _infer_fact_key(target_text)
        if not target_tokens and not target_key:
            return 0

        entries = self._all_entries()
        to_delete_ids: list[str] = []
        for e in entries:
            if e.user_id != user_id or e.scope != "session" or e.session_id != session_id:
                continue
            if fact_key is not None:
                if e.fact_key == fact_key:
                    to_delete_ids.append(e.id)
                continue
            # 精确子串命中（如“我喜欢小林的画” in “不要记住我喜欢小林的画”）
            if target_text and (target_text in e.content or e.content in target_text):
                to_delete_ids.append(e.id)
                continue
            # 若目标与候选均带明确且不同的事实键（如 profile:name vs pref:like:...），拒绝误删
            if target_key and e.fact_key and target_key != e.fact_key:
                continue
            e_tokens = _extract_tokens(e.content)
            overlap = len(e_tokens & target_tokens)
            # 要求高覆盖度（既覆盖候选核心词 >= 60%，也覆盖目标核心词 >= 60%）
            if (
                e_tokens
                and target_tokens
                and (overlap / len(e_tokens)) >= 0.6
                and (overlap / len(target_tokens)) >= 0.6
            ):
                to_delete_ids.append(e.id)

        if not to_delete_ids:
            return 0

        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                with conn:
                    placeholders = ",".join("?" for _ in to_delete_ids)
                    conn.execute(f"DELETE FROM memories WHERE id IN ({placeholders})", to_delete_ids)
            return len(to_delete_ids)

        id_set = set(to_delete_ids)
        self._entries = [e for e in self._entries if e.id not in id_set]
        self._save_json()
        return len(to_delete_ids)

    def process_turn_start(
        self,
        *,
        session_id: str,
        user_id: str,
        user_input: str,
    ) -> str | None:
        """
        轮次开始记忆预处理（修复 BC-06）：
        若本轮用户输入是显式遗忘指令（如“不要记住…”），在 `recall()` 之前**立刻**删除匹配记忆，
        并返回一条系统回执说明，避免刚要遗忘的记忆又被召回出来误导模型声称“无法删除”。
        """
        cleaned = user_input.strip()
        if any(trig in cleaned.lower() for trig in _FORGET_TRIGGERS):
            deleted = self.forget_matching(cleaned, session_id=session_id, user_id=user_id)
            if deleted > 0:
                return f"[系统记忆动作] 已按用户要求立即删除 {deleted} 条相关会话记忆。"
            return "[系统记忆动作] 已检查会话记忆库，未找到需要删除的残留条目。"
        return None

    def observe_turn(
        self,
        session: SessionState,
        user_input: str,
        final_answer: str,
        *,
        llm: Any | None = None,
    ) -> None:
        """
        轮次结束钩子（Turn End）：
        1. 若是遗忘指令（如“不要记住我喜欢简洁”），执行删除（与 Turn Start 幂等）；
        2. 若是疑问句（如“我叫什么名字？”），直接跳过不写入；
        3. 若命中规则事实/偏好信号，零成本按归一化 fact_key 写入（自动淘汰同键旧值）；
        4. 若规则未命中且开启了 `enable_llm_memory_extract=True` 且长度足够（>= 6 字），
           调用轻量语义抽取器识别隐晦长期偏好/角色事实，失败静默降级绝不影响主对话（V2）。
        """
        cleaned = user_input.strip()
        lowered = cleaned.lower()

        if any(trig in lowered for trig in _FORGET_TRIGGERS):
            self.forget_matching(cleaned, session_id=session.session_id, user_id=session.user_id)
            return

        if _is_question(cleaned):
            return

        fact_key = _infer_fact_key(cleaned)
        if fact_key is not None:
            self.add_memory(
                content=cleaned[:200],
                session_id=session.session_id,
                user_id=session.user_id,
                scope="session",
                fact_key=fact_key,
            )
            return

        if self.enable_llm_memory_extract and llm is not None and len(cleaned) >= 6:
            self._extract_with_llm(session=session, user_input=cleaned, llm=llm)

    def _extract_with_llm(self, *, session: SessionState, user_input: str, llm: Any) -> MemoryEntry | None:
        """
        基于结构化 JSON 的隐晦长期记忆语义抽取器（V2）：
        - 严格区分「长期稳定偏好/身份/项目职责」与「一次性闲聊/任务指令」；
        - 仅在模型明确返回 `should_store=true` 且提供合法摘要时落库；
        - 任何网络/解析异常均静默捕获，保证旁路抽取绝不拖垮主对话。
        """
        prompt = (
            "判断下面这条用户输入是否包含值得长期记住的【稳定个人偏好、输出风格要求、身份/岗位或长期项目背景】。\n"
            "注意：\n"
            "- 一次性天气/计算/待办操作指令、普通闲聊（如“今天天气不错”）、疑问句，一律返回 should_store=false。\n"
            "- 仅输出严格 JSON 对象，不要 Markdown 围栏，字段如下：\n"
            '{"should_store": true/false, "fact_key": "pref:response_style|profile:role|profile:project|pref:other", '
            '"memory_type": "profile|semantic", "summary": "精炼事实陈述（<=40字）"}\n\n'
            f"用户输入：{user_input}"
        )
        try:
            try:
                resp = llm.chat(
                    messages=[
                        {"role": "system", "content": "你是严谨的记忆过滤与结构化抽取器，只输出合法 JSON。"},
                        {"role": "user", "content": prompt},
                    ],
                    tools=None,
                    temperature=0.0,
                    session_id=f"{session.session_id}:mem_extract",
                )
            except TypeError:
                resp = llm.chat(
                    messages=[
                        {"role": "system", "content": "你是严谨的记忆过滤与结构化抽取器，只输出合法 JSON。"},
                        {"role": "user", "content": prompt},
                    ],
                    tools=None,
                    temperature=0.0,
                )
            raw = resp.content.strip()
            # 兼容模型偶尔包裹 ```json ... ``` 的情况
            fence = re.search(r"\{.*\}", raw, re.DOTALL)
            if not fence:
                return None
            data = json.loads(fence.group(0))
            if not isinstance(data, dict) or data.get("should_store") is not True:
                return None
            summary = str(data.get("summary") or "").strip()
            if not summary:
                return None
            fk = str(data.get("fact_key") or "").strip()
            allowed_keys = {"pref:response_style", "profile:role", "profile:project"}
            if fk not in allowed_keys:
                import hashlib

                fk = f"pref:semantic:{hashlib.sha256(summary.encode('utf-8')).hexdigest()[:8]}"
            mtype = "profile" if data.get("memory_type") == "profile" else "semantic"
            return self.add_memory(
                content=summary[:200],
                session_id=session.session_id,
                user_id=session.user_id,
                scope="session",
                fact_key=fk,
                memory_type=mtype,
            )
        except Exception:  # noqa: BLE001 - 旁路语义抽取失败绝不影响主流程
            return None

    def get_memory(
        self,
        memory_id: str,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> MemoryEntry | None:
        """按 memory_id 精确拉取记忆并校验用户与会话归属。"""
        for entry in self._all_entries():
            if entry.id != memory_id:
                continue
            if user_id is not None and entry.user_id != user_id:
                return None
            if session_id is not None and entry.scope == "session" and entry.session_id != session_id:
                return None
            return entry
        return None

    def search_entries(
        self,
        *,
        session_id: str,
        user_id: str,
        query: str,
        recent_user_messages: list[str] | None = None,
        active_task_goal: str = "",
        scope_filter: str = "all",
        top_k: int | None = None,
    ) -> list[tuple[float, MemoryEntry]]:
        """
        融合相关性、时间新鲜度、重要性与可信度的综合排序召回（呼应模块二 题 1）：
            S(m) = 0.50 * R(m) + 0.20 * T(m) + 0.20 * I(m) + 0.10 * C(m)
        - 当前 query 权重最高，近期用户消息与 active_task_goal 用于指代消解辅助扩展检索词；
        - 稳定长期画像/偏好（`profile`）采用更慢的时间衰减半衰期（180 天），情景/一般记忆为 30 天。
        """
        primary_tokens = _extract_tokens(query)
        aux_tokens: set[str] = set()
        for msg in (recent_user_messages or [])[-3:]:
            aux_tokens |= _extract_tokens(msg)
        if active_task_goal:
            aux_tokens |= _extract_tokens(active_task_goal)
        if not primary_tokens and not aux_tokens:
            return []

        now = datetime.now(timezone.utc)
        candidates: list[tuple[float, str, MemoryEntry]] = []
        for entry in self._all_entries():
            if entry.user_id != user_id:
                continue
            if scope_filter == "session" and entry.scope != "session":
                continue
            if scope_filter == "user" and entry.scope != "user":
                continue
            if entry.scope == "session" and entry.session_id != session_id:
                continue
            if entry.scope == "user" and not self.enable_user_scope_recall:
                continue

            entry_tokens = _extract_tokens(entry.content)
            primary_overlap = len(primary_tokens & entry_tokens)
            aux_overlap = len((aux_tokens - primary_tokens) & entry_tokens)
            if primary_overlap < self.min_overlap and aux_overlap < max(2, self.min_overlap):
                continue

            denom = max(1, len(primary_tokens) + 0.35 * len(aux_tokens - primary_tokens))
            relevance = min(1.0, (primary_overlap + 0.35 * aux_overlap) / denom)

            # 时间新鲜度 T(m)：稳定 profile 慢衰减，普通记忆正常衰减
            half_life_days = 180.0 if entry.memory_type == "profile" else 30.0
            try:
                created_dt = datetime.fromisoformat(entry.created_at)
                if created_dt.tzinfo is None:
                    created_dt = created_dt.replace(tzinfo=timezone.utc)
                age_days = max(0.0, (now - created_dt).total_seconds() / 86400.0)
            except ValueError:
                age_days = 0.0
            recency = math.exp(-math.log(2.0) * age_days / half_life_days)

            score = (
                0.50 * relevance
                + 0.20 * recency
                + 0.20 * max(0.0, min(1.0, entry.importance))
                + 0.10 * max(0.0, min(1.0, entry.confidence))
            )
            candidates.append((score, entry.created_at, entry))

        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        limit = top_k if top_k is not None else self.top_k
        return [(score, entry) for score, _, entry in candidates[:limit]]

    def recall(
        self,
        session_id: str,
        user_id: str,
        query: str,
        *,
        recent_user_messages: list[str] | None = None,
        active_task_goal: str = "",
    ) -> list[str]:
        """轮次开始钩子（Turn Start）：在允许作用域内按综合排序召回 Top-K 文本。"""
        ranked = self.search_entries(
            session_id=session_id,
            user_id=user_id,
            query=query,
            recent_user_messages=recent_user_messages,
            active_task_goal=active_task_goal,
        )
        return [entry.content for _, entry in ranked]

    def list_memories(
        self,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> list[MemoryEntry]:
        items = self._all_entries()
        if user_id is not None:
            items = [e for e in items if e.user_id == user_id]
        if session_id is not None:
            items = [e for e in items if e.session_id == session_id or e.scope == "user"]
        return items
