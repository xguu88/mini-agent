"""
经验归档与可复用 Skill 学习管理模块（筛选 -> 提炼 -> 渐进式按需调用 -> 反馈演进）。

核心设计原则：
1. 【先筛选，不盲目全存】：
   - 仅当本轮 `status == "completed"` 且调用过实际业务工具（排除仅查 `skill_search`/`skill_get` 的纯查询）时才触发归档；
   - 纯闲聊、报错/截断/超步轮次直接跳过，避免噪声与错误经验污染长期库；
   - 中途工具报错但最终自修复成功的轨迹价值最高，优先抽取避坑经验（`pitfalls`）并赋予更高初始权重。
2. 【双层沉淀（情景记忆 + 结构化 Skill）】：
   - 情景记忆（`memory_type="episodic"`）：零 LLM 成本由规则即刻生成摘要（任务、工具链、结论、来源 `turn_id`/`run_id`），写入 `MemoryManager`；
   - 结构化 Skill（`skills` 表，按 `user_id` 跨窗口共享）：优先在后台线程异步调 LLM 提炼（不增加前台延迟），失败或未启用 LLM 提炼时自动降级为纯规则提炼。
3. 【去重合并 + 候选晋升与失败下线生命周期】：
   - 新提炼 Skill 默认处于 `candidate` 态；若与已有 Skill 工具链及场景相近，则合并避坑点并累加 `success_count`；
   - 通过 `skill_get` 被后续轮次调用且成功收尾时累加 `success_count`，达阈值（默认 >= 2）晋升为 `active`；
   - 若调用后轮次失败，或下一轮收到用户明确否定反馈（“不对/错了/重来”），累加 `failure_count` 并将刚归档记忆降权，失败率过高时自动下线为 `deprecated`。
4. 【安全边界】：
   - Skill 仅作为模型参考的操作文本，严禁当作代码执行；
   - 按 `user_id` 严格隔离；
   - 落库前强制脱敏清洗 API Key、Bearer Token、密码字段与本机绝对路径。
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from mini_agent.memory.manager import MemoryEntry, MemoryManager, _extract_tokens
from mini_agent.storage import open_sqlite
from mini_agent.types import AgentRunResult, SessionState, utc_now_iso

SkillStatus = Literal["candidate", "active", "deprecated"]

# 仅调用了以下“查技能自身”元工具的轮次不应套娃再生成新技能
_META_SKILL_TOOLS = frozenset({"skill_search", "skill_get"})

# 下一轮用户明确否定/纠错信号（延迟负反馈门控）
_NEGATIVE_FEEDBACK_PATTERNS = (
    r"^\s*(?:不对|错了|不对劲|弄错了|搞错了|做错了|算错了|写错了|答错了|重来|重新来|重新做|不行|不是这样)",
    r"(?:你(?:刚才|刚刚|上一步|上面)?(?:做|算|写|弄|搞|答|处理)错了)",
    r"(?:结果(?:不对|错了|有误))",
    r"(?:^|\b)(?:that'?s\s+wrong|incorrect|wrong\s+answer|redo\s+this|try\s+again)(?:\b|$)",
)
_NEGATIVE_FEEDBACK_RE = [re.compile(p, re.IGNORECASE) for p in _NEGATIVE_FEEDBACK_PATTERNS]

# 敏感信息脱敏规则（防止密钥、Token、本机路径落入长期 Skill/情景记忆）
_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"sk-[a-zA-Z0-9_\-]{12,}"), "[REDACTED_KEY]"),
    (re.compile(r"Bearer\s+[a-zA-Z0-9_\-\.]{12,}", re.IGNORECASE), "Bearer [REDACTED_TOKEN]"),
    (
        re.compile(r"(?i)\b(api[_-]?key|access[_-]?token|secret|password|passwd)\s*[:=]\s*[^\s,;\"']+"),
        r"\1=[REDACTED]",
    ),
    (
        re.compile(r"[A-Za-z]:[\\/](?:[^\s,;\"'\\/。，；]+[\\/])+[^\s,;\"'\\/。，；]*"),
        "[REDACTED_PATH]",
    ),
    (re.compile(r"/(?:home|Users|root)/[^\s,;\"'。，；]+"), "[REDACTED_PATH]"),
]


def sanitize_skill_text(text: str) -> str:
    """清洗密钥、Token、口令与本机路径，防止敏感信息沉淀到 Skill 或情景记忆中。"""
    cleaned = text
    for pattern, repl in _SECRET_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned.strip()


def is_negative_feedback(user_input: str) -> bool:
    """识别用户针对上一轮结果的明确否定/纠错信号（过滤纯疑问句减少误伤）。"""
    text = user_input.strip()
    if not text:
        return False
    # 纯疑问句（如“这样不对吗？”）不算确定否定
    if text.endswith(("?", "？")) and any(q in text for q in ("吗", "呢", "是否", "为什么")):
        return False
    return any(pat.search(text) for pat in _NEGATIVE_FEEDBACK_RE)


@dataclass
class SkillEntry:
    """单条可复用结构化 Skill（按 user_id 共享，仅作参考文本，不可直接执行）。"""

    skill_id: str
    user_id: str
    name: str
    trigger_scenario: str
    description: str
    steps: list[str] = field(default_factory=list)
    pitfalls: list[str] = field(default_factory=list)
    tool_sequence: list[str] = field(default_factory=list)
    status: SkillStatus = "candidate"
    success_count: int = 1
    failure_count: int = 0
    usage_count: int = 0
    source_session_id: str = ""
    source_run_id: str = ""
    source_turn_id: int = 0
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    @property
    def success_rate(self) -> float:
        total = self.success_count + self.failure_count
        return round(self.success_count / total, 4) if total > 0 else 0.0

    def to_catalog_item(self) -> dict[str, Any]:
        """用于 `skill_search` 的轻量目录视图（不含冗长步骤，最小化 Token 占用）。"""
        return {
            "skill_id": self.skill_id,
            "name": self.name,
            "trigger_scenario": self.trigger_scenario,
            "description": self.description,
            "tool_sequence": list(self.tool_sequence),
            "status": self.status,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "success_rate": self.success_rate,
        }

    def to_dict(self) -> dict[str, Any]:
        """用于 `skill_get` 的完整详情视图。"""
        return {
            "skill_id": self.skill_id,
            "user_id": self.user_id,
            "name": self.name,
            "trigger_scenario": self.trigger_scenario,
            "description": self.description,
            "steps": list(self.steps),
            "pitfalls": list(self.pitfalls),
            "tool_sequence": list(self.tool_sequence),
            "status": self.status,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "usage_count": self.usage_count,
            "success_rate": self.success_rate,
            "source_session_id": self.source_session_id,
            "source_run_id": self.source_run_id,
            "source_turn_id": self.source_turn_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class SkillManager:
    """
    管理每轮工具轨迹的情景记忆归档、Skill 提炼/合并、生命周期演进与按需检索。

    - 支持 SQLite 持久化与纯内存双模式；
    - 支持后台线程异步 LLM 提炼（0 前台延迟），失败自动降级为纯规则提炼；
    - 按 `user_id` 跨窗口共享 Skill，严格防跨用户泄漏。
    """

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        use_llm_extract: bool = True,
        async_extract: bool = True,
        promote_threshold: int = 2,
        deprecate_failure_ratio: float = 0.5,
        max_workers: int = 2,
    ):
        self._db_path = Path(db_path) if db_path else None
        self.use_llm_extract = use_llm_extract
        self.async_extract = async_extract
        self.promote_threshold = max(2, int(promote_threshold))
        self.deprecate_failure_ratio = max(0.1, min(1.0, float(deprecate_failure_ratio)))

        self._lock = threading.Lock()
        self._skills: dict[str, SkillEntry] = {}
        # 记录每个 session 最近一轮归档出的 (episodic_memory_id, learned_skill_id, used_skill_ids)，供延迟负反馈使用
        self._last_turn_artifacts: dict[str, dict[str, Any]] = {}
        self._session_futures: dict[str, list[Future[Any]]] = {}
        self._pool = (
            ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="mini_agent_skill")
            if async_extract
            else None
        )

        if self._db_path:
            with open_sqlite(self._db_path):
                pass

    def shutdown(self, wait: bool = True) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=wait)

    def wait_for_pending(self, session_id: str | None = None, timeout: float = 5.0) -> None:
        """等待后台异步 Skill 提炼任务完成（便于测试断言或优雅停机）。"""
        with self._lock:
            if session_id is not None:
                futs = list(self._session_futures.get(session_id, []))
            else:
                futs = [f for items in self._session_futures.values() for f in items]
        for fut in futs:
            try:
                fut.result(timeout=timeout)
            except Exception:  # noqa: BLE001
                pass
        with self._lock:
            if session_id is not None:
                self._session_futures[session_id] = [
                    f for f in self._session_futures.get(session_id, []) if not f.done()
                ]
            else:
                for sid in list(self._session_futures.keys()):
                    self._session_futures[sid] = [f for f in self._session_futures[sid] if not f.done()]

    # =========================================================================
    # 1. 筛选与轮次钩子（Turn Start 延迟负反馈 / Turn End 归档与提炼）
    # =========================================================================

    @staticmethod
    def should_archive_turn(result: AgentRunResult) -> tuple[bool, bool]:
        """
        判断本轮轨迹是否值得归档为情景记忆与 Skill：
        返回 `(eligible, had_self_correction)`。
        """
        if result.status != "completed":
            return False, False

        business_tool_names: list[str] = []
        had_failure = False
        had_recovery = False
        for step in result.steps:
            for tr in step.tool_results:
                tname = str(tr.get("tool_name") or "")
                if tname and tname not in _META_SKILL_TOOLS:
                    business_tool_names.append(tname)
                    if tr.get("success") is False:
                        had_failure = True
                    elif had_failure and tr.get("success") is True:
                        had_recovery = True

        if not business_tool_names:
            return False, False
        return True, (had_failure and had_recovery)

    @staticmethod
    def extract_used_skill_ids(result: AgentRunResult) -> list[str]:
        """从本轮执行轨迹中提取模型通过 `skill_get` 实际读取过的全部 skill_id（去重保序）。"""
        used: list[str] = []
        seen: set[str] = set()
        for step in result.steps:
            for tc, tr in zip(step.tool_calls, step.tool_results):
                if tc.get("name") == "skill_get" and tr.get("success") is True:
                    sid = str((tc.get("arguments") or {}).get("skill_id") or "").strip()
                    if sid and sid not in seen:
                        seen.add(sid)
                        used.append(sid)
        return used

    def observe_turn_start(
        self,
        *,
        session_id: str,
        user_id: str,
        user_input: str,
        memory_manager: MemoryManager | None = None,
    ) -> str | None:
        """
        Turn Start 延迟反馈钩子：
        若用户在下一轮明确表示上一轮做错了（“不对/错了/重来”等），自动降权上一轮刚归档的情景记忆与 Skill，
        避免错误做法继续被召回复用。
        """
        if not is_negative_feedback(user_input):
            return None

        # 先短暂等待上一轮可能仍在后台跑的提炼任务落库，避免竞态漏降权
        self.wait_for_pending(session_id=session_id, timeout=2.0)

        with self._lock:
            artifact = self._last_turn_artifacts.pop(session_id, None)
        if not artifact:
            return None

        downgraded_parts: list[str] = []
        ep_mem_id = artifact.get("episodic_memory_id")
        if ep_mem_id and memory_manager is not None:
            if memory_manager.downgrade_memory(ep_mem_id, session_id=session_id, user_id=user_id):
                downgraded_parts.append("情景记忆已降权")

        affected_skills: list[str] = []
        learned_skill_id = artifact.get("learned_skill_id")
        if learned_skill_id:
            affected_skills.append(str(learned_skill_id))
        for sid in artifact.get("used_skill_ids") or []:
            if sid not in affected_skills:
                affected_skills.append(str(sid))

        if affected_skills:
            self.record_skill_usage_outcome(
                user_id=user_id,
                skill_ids=affected_skills,
                succeeded=False,
                from_negative_feedback=True,
            )
            downgraded_parts.append(f"相关经验技能({len(affected_skills)}条)已记录失败反馈")

        if downgraded_parts:
            return f"[系统经验反馈] 检测到用户对上一轮结果提出纠错：{'，'.join(downgraded_parts)}。"
        return None

    def observe_turn_end(
        self,
        *,
        session: SessionState,
        user_input: str,
        result: AgentRunResult,
        memory_manager: MemoryManager | None = None,
        llm: Any | None = None,
    ) -> dict[str, Any]:
        """
        Turn End 经验归档与 Skill 提炼钩子：
        1. 无论本轮是否新学技能，先结算本轮通过 `skill_get` 用过的已有 Skill 胜负；
        2. 仅当本轮 `completed` 且实际调用过业务工具时：
           - 同步零延迟写入 `memory_type="episodic"` 情景记忆；
           - 异步（或同步）提炼/合并结构化 Skill（`candidate` 起步）。
        """
        used_skill_ids = self.extract_used_skill_ids(result)
        if used_skill_ids:
            self.record_skill_usage_outcome(
                user_id=session.user_id,
                skill_ids=used_skill_ids,
                succeeded=(result.status == "completed"),
            )

        eligible, had_self_correction = self.should_archive_turn(result)
        if not eligible:
            # 本轮未产出新归档；若使用了已有 Skill 且正常结束，仍记录 used_skill_ids 供下一轮延迟纠错回溯
            if used_skill_ids and result.status == "completed":
                with self._lock:
                    self._last_turn_artifacts[session.session_id] = {
                        "episodic_memory_id": None,
                        "learned_skill_id": None,
                        "used_skill_ids": list(used_skill_ids),
                    }
            else:
                with self._lock:
                    self._last_turn_artifacts.pop(session.session_id, None)
            return {"archived": False, "episodic_memory_id": None, "skill_id": None}

        # 1) 零成本规则写入情景记忆（带溯源 turn_id / run_id，可随时用 search_history 捞原文）
        ep_entry = self._archive_episodic_memory(
            session=session,
            user_input=user_input,
            result=result,
            had_self_correction=had_self_correction,
            memory_manager=memory_manager,
        )
        ep_id = ep_entry.id if ep_entry is not None else None

        artifact_slot: dict[str, Any] = {
            "episodic_memory_id": ep_id,
            "learned_skill_id": None,
            "used_skill_ids": list(used_skill_ids),
        }
        with self._lock:
            self._last_turn_artifacts[session.session_id] = artifact_slot

        # 2) 提炼并合并结构化 Skill（开启 LLM 提炼且配置异步时放后台线程，0 前台阻塞）
        trace_snapshot = self._build_trace_snapshot(
            session=session,
            user_input=user_input,
            result=result,
            had_self_correction=had_self_correction,
        )

        def _extract_and_save() -> SkillEntry | None:
            entry = self._extract_and_upsert_skill(trace_snapshot=trace_snapshot, llm=llm)
            if entry is not None:
                with self._lock:
                    cur = self._last_turn_artifacts.get(session.session_id)
                    if cur is artifact_slot:
                        cur["learned_skill_id"] = entry.skill_id
            return entry

        if self.async_extract and self._pool is not None and self.use_llm_extract and llm is not None:
            fut = self._pool.submit(_extract_and_save)
            with self._lock:
                self._session_futures.setdefault(session.session_id, []).append(fut)
            return {"archived": True, "episodic_memory_id": ep_id, "skill_id": None, "async": True}

        skill_entry = _extract_and_save()
        return {
            "archived": True,
            "episodic_memory_id": ep_id,
            "skill_id": skill_entry.skill_id if skill_entry else None,
            "async": False,
        }

    # =========================================================================
    # 2. 情景记忆规则归档 + Skill 提炼（LLM 优先 / 规则降级）与去重合并
    # =========================================================================

    def _archive_episodic_memory(
        self,
        *,
        session: SessionState,
        user_input: str,
        result: AgentRunResult,
        had_self_correction: bool,
        memory_manager: MemoryManager | None,
    ) -> MemoryEntry | None:
        if memory_manager is None:
            return None

        tool_seq = self._extract_tool_sequence(result)
        clean_task = sanitize_skill_text(user_input).replace("\n", " ")[:70]
        clean_ans = sanitize_skill_text(result.final_answer).replace("\n", " ")[:90]
        fix_tag = "（含报错自修复）" if had_self_correction else ""
        content = (
            f"[历史任务经验{fix_tag}] 任务「{clean_task}」| "
            f"工具链: {' -> '.join(tool_seq)} | "
            f"结论: {clean_ans} | "
            f"[source: turn={result.turn_id}, run={result.run_id}]"
        )
        return memory_manager.add_memory(
            content=content,
            session_id=session.session_id,
            user_id=session.user_id,
            scope="session",
            fact_key=f"episodic:{session.session_id}:t{result.turn_id}",
            memory_type="episodic",
            importance=0.85 if had_self_correction else 0.70,
            confidence=0.90,
        )

    @staticmethod
    def _extract_tool_sequence(result: AgentRunResult) -> list[str]:
        seq: list[str] = []
        for step in result.steps:
            for tr in step.tool_results:
                name = str(tr.get("tool_name") or "").strip()
                if name and name not in _META_SKILL_TOOLS:
                    if not seq or seq[-1] != name:
                        seq.append(name)
        return seq

    def _build_trace_snapshot(
        self,
        *,
        session: SessionState,
        user_input: str,
        result: AgentRunResult,
        had_self_correction: bool,
    ) -> dict[str, Any]:
        step_summaries: list[dict[str, Any]] = []
        pitfalls_detected: list[str] = []
        for step in result.steps:
            for tc, tr in zip(step.tool_calls, step.tool_results):
                tname = str(tc.get("name") or "")
                if tname in _META_SKILL_TOOLS:
                    continue
                args_str = sanitize_skill_text(json.dumps(tc.get("arguments") or {}, ensure_ascii=False))
                out_str = sanitize_skill_text(str(tr.get("output") or ""))[:180]
                ok = bool(tr.get("success", False))
                step_summaries.append(
                    {
                        "step": step.step_index,
                        "tool": tname,
                        "arguments": args_str[:160],
                        "success": ok,
                        "output_preview": out_str,
                        "error": sanitize_skill_text(str(tr.get("error") or ""))[:140],
                    }
                )
                if not ok:
                    err_hint = sanitize_skill_text(str(tr.get("error") or out_str))[:120]
                    pitfalls_detected.append(f"调用 {tname} 时曾报错：{err_hint}，需按 Schema/错误信息修正参数后重试。")

        return {
            "user_id": session.user_id,
            "session_id": session.session_id,
            "run_id": result.run_id,
            "turn_id": result.turn_id,
            "user_input": sanitize_skill_text(user_input)[:200],
            "final_answer": sanitize_skill_text(result.final_answer)[:260],
            "tool_sequence": self._extract_tool_sequence(result),
            "steps": step_summaries,
            "pitfalls_detected": pitfalls_detected,
            "had_self_correction": had_self_correction,
        }

    def _extract_and_upsert_skill(
        self,
        *,
        trace_snapshot: dict[str, Any],
        llm: Any | None,
    ) -> SkillEntry | None:
        candidate_data: dict[str, Any] | None = None
        if self.use_llm_extract and llm is not None:
            candidate_data = self._extract_skill_with_llm(trace_snapshot, llm)

        if candidate_data is None:
            candidate_data = self._extract_skill_by_rules(trace_snapshot)
        elif candidate_data.get("should_create") is False:
            # LLM 明确判定该轮只是无复用价值的偶发单步噪声 -> 跳过不入 Skill 库
            return None

        name = sanitize_skill_text(str(candidate_data.get("name") or "")).strip()[:60]
        trigger = sanitize_skill_text(str(candidate_data.get("trigger_scenario") or "")).strip()[:120]
        desc = sanitize_skill_text(str(candidate_data.get("description") or "")).strip()[:160]
        steps = [
            sanitize_skill_text(str(s)).strip()[:180]
            for s in (candidate_data.get("steps") or [])
            if str(s).strip()
        ][:8]
        pitfalls = [
            sanitize_skill_text(str(p)).strip()[:180]
            for p in (candidate_data.get("pitfalls") or [])
            if str(p).strip()
        ][:6]
        # 兜底合并规则捕捉到的报错避坑点
        for p in trace_snapshot.get("pitfalls_detected") or []:
            if p not in pitfalls:
                pitfalls.append(p)

        if not name or not steps:
            return None

        return self._upsert_or_merge_skill(
            user_id=trace_snapshot["user_id"],
            name=name,
            trigger_scenario=trigger or name,
            description=desc or trigger or name,
            steps=steps,
            pitfalls=pitfalls,
            tool_sequence=list(trace_snapshot["tool_sequence"]),
            source_session_id=trace_snapshot["session_id"],
            source_run_id=trace_snapshot["run_id"],
            source_turn_id=int(trace_snapshot["turn_id"]),
        )

    def _extract_skill_with_llm(self, trace_snapshot: dict[str, Any], llm: Any) -> dict[str, Any] | None:
        """调用 LLM 从工具轨迹中提炼结构化 Skill；失败时返回 None 由调用方自动降级为规则提炼。"""
        prompt = (
            "请分析下面这轮已完成的 Agent 工具执行轨迹，判断它是否包含可复用的操作流程或避坑经验（Skill）。\n"
            "要求：\n"
            "1. 将具体人名/一次性数值抽象为通用步骤与参数模板；严禁包含密钥、密码或本地绝对路径。\n"
            "2. 仅输出严格 JSON 对象（不要 Markdown 围栏），格式如下：\n"
            '{"should_create": true, "name": "简洁技能名(<=20字)", "trigger_scenario": "适用触发场景", '
            '"description": "一句话说明技能用途", "steps": ["步骤1...", "步骤2..."], "pitfalls": ["避坑点1..."]}\n'
            '若确无任何复用价值，返回 {"should_create": false}。\n\n'
            f"轨迹摘要：\n{json.dumps(trace_snapshot, ensure_ascii=False)}"
        )
        try:
            messages = [
                {"role": "system", "content": "你是严谨的 Agent 经验提炼器，只输出合法 JSON 对象。"},
                {"role": "user", "content": prompt},
            ]
            try:
                resp = llm.chat(
                    messages=messages,
                    tools=None,
                    temperature=0.0,
                    session_id=f"{trace_snapshot['session_id']}:skill_extract",
                )
            except TypeError:
                resp = llm.chat(messages=messages, tools=None, temperature=0.0)
            raw = str(resp.content or "").strip()
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not match:
                return None
            data = json.loads(match.group(0))
            if not isinstance(data, dict):
                return None
            return data
        except Exception:  # noqa: BLE001 - 异步提炼失败静默降级为规则提炼，绝不中断主流程
            return None

    @staticmethod
    def _extract_skill_by_rules(trace_snapshot: dict[str, Any]) -> dict[str, Any]:
        """零成本纯规则提炼兜底：按工具链、参数键模板与报错避坑点组装结构化 Skill。"""
        tool_seq = trace_snapshot["tool_sequence"]
        seq_label = " -> ".join(tool_seq)
        user_q = trace_snapshot["user_input"][:50]
        steps: list[str] = []
        seen_step_keys: set[str] = set()
        for item in trace_snapshot["steps"]:
            if not item["success"]:
                continue
            tname = item["tool"]
            try:
                arg_keys = sorted(json.loads(item["arguments"]).keys())
            except Exception:  # noqa: BLE001
                arg_keys = []
            sig = f"{tname}:{','.join(arg_keys)}"
            if sig in seen_step_keys:
                continue
            seen_step_keys.add(sig)
            params_hint = f"（参数键: {', '.join(arg_keys)}）" if arg_keys else ""
            steps.append(f"调用 `{tname}` 工具{params_hint} 获取或更新所需状态。")
        if not steps:
            steps = [f"依次调用工具链 `{seq_label}` 完成任务并汇总结果。"]
        steps.append("基于工具返回的真实结果核验并向用户总结。")

        name = f"工具协作流程：{seq_label}"
        trigger = f"当用户请求类似「{user_q}」且需要 {seq_label} 协作处理时"
        desc = f"按 {seq_label} 顺序执行工具调用并在必要时自修复参数（来源自历史成功轨迹）。"
        return {
            "should_create": True,
            "name": name,
            "trigger_scenario": trigger,
            "description": desc,
            "steps": steps,
            "pitfalls": list(trace_snapshot.get("pitfalls_detected") or []),
        }

    def _upsert_or_merge_skill(
        self,
        *,
        user_id: str,
        name: str,
        trigger_scenario: str,
        description: str,
        steps: list[str],
        pitfalls: list[str],
        tool_sequence: list[str],
        source_session_id: str,
        source_run_id: str,
        source_turn_id: int,
    ) -> SkillEntry:
        """
        去重合并或新建 Skill：
        若该 user_id 下已存在工具链一致且触发场景相近的非下线 Skill，合并避坑点并累加 `success_count`；
        达到晋升阈值时自动从 `candidate` 升级为 `active`。
        """
        existing_list = self.list_skills(user_id=user_id, include_deprecated=False)
        new_tokens = _extract_tokens(f"{name} {trigger_scenario} {description}")

        matched: SkillEntry | None = None
        for cand in existing_list:
            if cand.tool_sequence != tool_sequence:
                continue
            cand_tokens = _extract_tokens(f"{cand.name} {cand.trigger_scenario} {cand.description}")
            union = cand_tokens | new_tokens
            jaccard = (len(cand_tokens & new_tokens) / len(union)) if union else 1.0
            if cand.name == name or jaccard >= 0.35:
                matched = cand
                break

        now = utc_now_iso()
        if matched is not None:
            merged_pitfalls = list(matched.pitfalls)
            for p in pitfalls:
                if p not in merged_pitfalls:
                    merged_pitfalls.append(p)
            matched.pitfalls = merged_pitfalls[:8]
            matched.success_count += 1
            if matched.status == "candidate" and self._should_promote(matched):
                matched.status = "active"
            matched.updated_at = now
            self._save_skill(matched)
            return matched

        entry = SkillEntry(
            skill_id=f"skill_{uuid.uuid4().hex[:8]}",
            user_id=user_id,
            name=name,
            trigger_scenario=trigger_scenario,
            description=description,
            steps=steps,
            pitfalls=pitfalls,
            tool_sequence=tool_sequence,
            status="candidate",
            success_count=1,
            failure_count=0,
            usage_count=0,
            source_session_id=source_session_id,
            source_run_id=source_run_id,
            source_turn_id=source_turn_id,
            created_at=now,
            updated_at=now,
        )
        self._save_skill(entry)
        return entry

    # =========================================================================
    # 3. 生命周期演进（成功晋升 active / 失败率高或负反馈下线 deprecated）
    # =========================================================================

    def _should_promote(self, skill: SkillEntry) -> bool:
        total = skill.success_count + skill.failure_count
        if skill.success_count < self.promote_threshold or total == 0:
            return False
        return (skill.failure_count / total) < self.deprecate_failure_ratio

    def _should_deprecate(self, skill: SkillEntry, *, from_negative_feedback: bool = False) -> bool:
        total = skill.success_count + skill.failure_count
        if total == 0:
            return False
        fail_ratio = skill.failure_count / total
        # 候选态刚学完就被用户直接纠错 -> 立即下线防止错误经验扩散
        if from_negative_feedback and skill.status == "candidate" and skill.failure_count >= 1:
            return True
        if total >= 2 and fail_ratio >= self.deprecate_failure_ratio:
            return True
        return False

    def record_skill_usage_outcome(
        self,
        *,
        user_id: str,
        skill_ids: list[str],
        succeeded: bool,
        from_negative_feedback: bool = False,
    ) -> list[SkillEntry]:
        """根据调用结果或延迟负反馈更新 Skill 计数，并自动执行晋升或下线状态迁移。"""
        updated: list[SkillEntry] = []
        for sid in skill_ids:
            skill = self.get_skill(sid, user_id=user_id, include_deprecated=True)
            if skill is None:
                continue
            if not from_negative_feedback:
                skill.usage_count += 1
            if succeeded:
                skill.success_count += 1
                if skill.status == "candidate" and self._should_promote(skill):
                    skill.status = "active"
            else:
                skill.failure_count += 1
                if self._should_deprecate(skill, from_negative_feedback=from_negative_feedback):
                    skill.status = "deprecated"
            skill.updated_at = utc_now_iso()
            self._save_skill(skill)
            updated.append(skill)
        return updated

    # =========================================================================
    # 4. 渐进式检索与持久化读写（严格按 user_id 隔离）
    # =========================================================================

    def search_skills(
        self,
        *,
        user_id: str,
        query: str = "",
        include_candidates: bool = True,
        top_k: int = 5,
    ) -> list[tuple[float, SkillEntry]]:
        """检索当前用户可用的 Skill 目录（自动过滤 deprecated，综合相关性、状态与成功率排序）。"""
        entries = self.list_skills(user_id=user_id, include_deprecated=False)
        if not include_candidates:
            entries = [e for e in entries if e.status == "active"]
        if not entries:
            return []

        cleaned = query.strip()
        if not cleaned or cleaned.lower() in ("*", "all", "全部", "列表"):
            ranked = sorted(
                entries,
                key=lambda e: (1 if e.status == "active" else 0, e.success_rate, e.success_count, e.updated_at),
                reverse=True,
            )
            return [(e.success_rate, e) for e in ranked[:top_k]]

        q_lower = cleaned.lower()
        q_tokens = _extract_tokens(cleaned)
        scored: list[tuple[float, str, SkillEntry]] = []
        for entry in entries:
            haystack = f"{entry.name} {entry.trigger_scenario} {entry.description} {' '.join(entry.tool_sequence)}"
            h_tokens = _extract_tokens(haystack)
            overlap = len(q_tokens & h_tokens)
            substring_hit = q_lower in haystack.lower()
            if overlap == 0 and not substring_hit:
                continue
            rel = min(1.0, (overlap / max(1, len(q_tokens))) + (0.35 if substring_hit else 0.0))
            status_boost = 1.0 if entry.status == "active" else 0.65
            score = 0.60 * rel + 0.25 * entry.success_rate + 0.15 * status_boost
            scored.append((score, entry.updated_at, entry))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [(score, entry) for score, _, entry in scored[:top_k]]

    def get_skill(
        self,
        skill_id: str,
        *,
        user_id: str,
        include_deprecated: bool = False,
    ) -> SkillEntry | None:
        """按 skill_id 与 user_id 精确拉取完整 Skill（跨用户严格拒绝返回 None）。"""
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                row = conn.execute(
                    "SELECT * FROM skills WHERE skill_id = ? AND user_id = ?",
                    (skill_id, user_id),
                ).fetchone()
            entry = self._row_to_skill(row) if row else None
        else:
            with self._lock:
                cand = self._skills.get(skill_id)
                entry = cand if (cand is not None and cand.user_id == user_id) else None

        if entry is None:
            return None
        if not include_deprecated and entry.status == "deprecated":
            return None
        return entry

    def list_skills(
        self,
        *,
        user_id: str,
        include_deprecated: bool = True,
    ) -> list[SkillEntry]:
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                if include_deprecated:
                    rows = conn.execute(
                        "SELECT * FROM skills WHERE user_id = ? ORDER BY updated_at DESC",
                        (user_id,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM skills WHERE user_id = ? AND status != 'deprecated' ORDER BY updated_at DESC",
                        (user_id,),
                    ).fetchall()
            return [self._row_to_skill(r) for r in rows]

        with self._lock:
            items = [s for s in self._skills.values() if s.user_id == user_id]
        if not include_deprecated:
            items = [s for s in items if s.status != "deprecated"]
        items.sort(key=lambda s: s.updated_at, reverse=True)
        return items

    def _save_skill(self, skill: SkillEntry) -> None:
        if self._db_path:
            with open_sqlite(self._db_path) as conn:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO skills
                        (skill_id, user_id, name, trigger_scenario, description,
                         steps_json, pitfalls_json, tool_sequence_json, status,
                         success_count, failure_count, usage_count,
                         source_session_id, source_run_id, source_turn_id, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(skill_id) DO UPDATE SET
                            name=excluded.name,
                            trigger_scenario=excluded.trigger_scenario,
                            description=excluded.description,
                            steps_json=excluded.steps_json,
                            pitfalls_json=excluded.pitfalls_json,
                            tool_sequence_json=excluded.tool_sequence_json,
                            status=excluded.status,
                            success_count=excluded.success_count,
                            failure_count=excluded.failure_count,
                            usage_count=excluded.usage_count,
                            updated_at=excluded.updated_at
                        """,
                        (
                            skill.skill_id,
                            skill.user_id,
                            skill.name,
                            skill.trigger_scenario,
                            skill.description,
                            json.dumps(skill.steps, ensure_ascii=False),
                            json.dumps(skill.pitfalls, ensure_ascii=False),
                            json.dumps(skill.tool_sequence, ensure_ascii=False),
                            skill.status,
                            skill.success_count,
                            skill.failure_count,
                            skill.usage_count,
                            skill.source_session_id,
                            skill.source_run_id,
                            skill.source_turn_id,
                            skill.created_at,
                            skill.updated_at,
                        ),
                    )
            return

        with self._lock:
            self._skills[skill.skill_id] = skill

    @staticmethod
    def _row_to_skill(row: Any) -> SkillEntry:
        return SkillEntry(
            skill_id=row["skill_id"],
            user_id=row["user_id"],
            name=row["name"],
            trigger_scenario=row["trigger_scenario"],
            description=row["description"],
            steps=json.loads(row["steps_json"] or "[]"),
            pitfalls=json.loads(row["pitfalls_json"] or "[]"),
            tool_sequence=json.loads(row["tool_sequence_json"] or "[]"),
            status=row["status"],
            success_count=int(row["success_count"]),
            failure_count=int(row["failure_count"]),
            usage_count=int(row["usage_count"]),
            source_session_id=row["source_session_id"],
            source_run_id=row["source_run_id"],
            source_turn_id=int(row["source_turn_id"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
