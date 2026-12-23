"""
核心 Agent Runtime（Think -> Act -> Observe 主循环）。

严格从零实现，不依赖任何第三方 Agent 框架，完整对应笔试题要求的四步循环：
  Step 1: 接收用户输入，写入当前 Session，并组装发送给 LLM 的上下文消息。
  Step 2: 调用 LLM，根据解析结果判断是“直接回复用户”还是“发起工具调用”。
  Step 3: 逐个校验并执行工具（注入当前 session_id 实现工具数据隔离），把结果封装为 role="tool"。
  Step 4: 将工具执行结果追加进上下文，决定继续下一轮 Loop 还是返回最终答案；
          若达到 `max_steps` 上限，执行优雅降级并向用户说明，防止死循环与 Token 失控。

注：当前 Phase 1 先完成清晰可扩展的主循环骨架，并预留 ContextManager / MemoryManager /
SessionManager / Tracer 的组合扩展点，方便 Phase 2 无缝接入。
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Protocol

from mini_agent.llm.base import BaseLLMClient, LLMError
from mini_agent.tools.base import ToolContext, ToolRegistry
from mini_agent.types import (
    AgentRunResult,
    Message,
    SessionState,
    StepTrace,
    TokenUsage,
)

DEFAULT_SYSTEM_PROMPT = """你是一个严谨、务实、乐于助人的 AI Agent。
你可以自主判断是否需要调用工具来回答用户问题或完成任务。

工作原则：
1. 仅在必要时调用工具；纯常识或简单对话可直接回复；已有足够工具结果时立即总结收敛，避免无意义重复检索。
2. 调用工具前仔细检查参数 Schema；若工具返回参数错误或执行报错，请根据错误信息修正后重试，或如实告知用户。
3. 严格区分「待办任务」与「记忆/偏好」：`todo` 工具**仅用于具体可执行的待办任务**；当用户说“请记住我的偏好/姓名/风格/背景配置”或“不要记住某项信息”时，系统内置记忆模块会自动处理，**绝不要把个人偏好或背景信息错存为 `todo` 待办**。
4. 当需要精确数学计算时，优先使用 `calculator` 工具避免心算误差。
5. 所有结论须基于真实工具返回结果，严禁编造未查询到的数据。
6. 遵循用户声明的输出风格偏好；若用户要求极简/简洁输出，直接交付核心内容，不要附带冗长客套话或额外使用建议。"""


class ContextManagerProtocol(Protocol):
    """ContextManager 协议接口（Phase 2 实现并注入，Phase 1 可走默认直通逻辑）。"""

    def check_turn_limit(self, session: SessionState) -> bool: ...
    def maybe_compact(self, session: SessionState, llm: BaseLLMClient) -> bool: ...
    def build_llm_messages(
        self,
        session: SessionState,
        system_prompt: str,
        recalled_memories: list[str] | None = None,
    ) -> list[dict[str, Any]]: ...


class MemoryManagerProtocol(Protocol):
    """MemoryManager 协议接口（Phase 2 实现并注入）。"""

    def recall(self, session_id: str, user_id: str, query: str) -> list[str]: ...
    def observe_turn(
        self,
        session: SessionState,
        user_input: str,
        final_answer: str,
    ) -> None: ...


class TracerProtocol(Protocol):
    """Tracer 协议接口（Phase 2 实现并注入）。"""

    def record_run(self, result: AgentRunResult) -> None: ...


class AgentRuntime:
    """
    最小可用 Agent Harness 运行时。

    设计亮点：
    - 组合优于继承：通过依赖注入把 LLM、ToolRegistry、ContextManager、MemoryManager、Tracer
      清晰解耦，每一层都能独立做单元测试。
    - 事务性消息落库：在单次 Run 中对 SessionState 的修改清晰可追踪；即使 LLM 报错，也不会把
      悬空未配对的 tool_call 污染到 Session 历史中。
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        tool_registry: ToolRegistry,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_steps: int = 8,
        max_turns: int = 50,
        temperature: float = 0.2,
        context_manager: ContextManagerProtocol | None = None,
        memory_manager: MemoryManagerProtocol | None = None,
        tracer: TracerProtocol | None = None,
        task_manager: Any | None = None,
        checkpoint_store: Any | None = None,
        skill_manager: Any | None = None,
    ):
        self.llm = llm
        self.tool_registry = tool_registry
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.max_turns = max_turns
        self.temperature = temperature
        self.context_manager = context_manager
        self.memory_manager = memory_manager
        self.tracer = tracer
        self.task_manager = task_manager
        self.checkpoint_store = checkpoint_store
        self.skill_manager = skill_manager

    def run(self, user_input: str, session: SessionState | None = None) -> AgentRunResult:
        """
        对单次用户输入执行完整的 Agent Loop。

        参数:
            user_input: 用户本次发送的文本。
            session: 当前会话状态；若不传则创建一次性临时 SessionState。
        """
        # 为本次执行分配全局唯一 run_id，便于 Trace 追踪与异步工具溯源
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        # 记录整次 Run 的起始高精度时间戳，用于计算总耗时 duration_ms
        run_start = time.perf_counter()
        # 若调用方未传入 session，则创建一个临时内存会话对象
        active_session = session if session is not None else SessionState(session_id="ephemeral")

        # 清洗用户输入首尾空白，空输入直接拦截不消耗 LLM 调用
        cleaned_input = user_input.strip()
        if not cleaned_input:
            result = AgentRunResult(
                run_id=run_id,
                session_id=active_session.session_id,
                turn_id=active_session.turn_count,
                final_answer="请输入有效的问题或指令。",
                status="error",
                error="empty_user_input",
                duration_ms=(time.perf_counter() - run_start) * 1000,
            )
            # 旁路记录异常轨迹（不抛 IO 错误）
            self._emit_trace(result)
            return result

        # 0. 最大轮次守卫：达到 max_turns 上限时直接拒绝，防止单会话无限膨胀
        if self._is_turn_limit_exceeded(active_session):
            result = AgentRunResult(
                run_id=run_id,
                session_id=active_session.session_id,
                turn_id=active_session.turn_count,
                final_answer=(
                    f"当前会话已达到最大对话轮次限制（{self.max_turns} 轮）。"
                    "请新建一个会话窗口继续交流。"
                ),
                status="max_turns_reached",
                error="max_turns_reached",
                duration_ms=(time.perf_counter() - run_start) * 1000,
            )
            self._emit_trace(result)
            return result

        # 0.5 单条用户输入超预算守卫：若单条输入 + 系统提示本身就超预算，直接提示用户拆分
        if (
            self.context_manager is not None
            and hasattr(self.context_manager, "is_single_input_over_budget")
            and self.context_manager.is_single_input_over_budget(cleaned_input, self.system_prompt)
        ):
            result = AgentRunResult(
                run_id=run_id,
                session_id=active_session.session_id,
                turn_id=active_session.turn_count,
                final_answer=(
                    "当前单条输入内容过长，已超出上下文 Token 预算上限。"
                    "请将内容拆分为更短的片段后分批发送。"
                ),
                status="error",
                error="input_exceeds_context_budget",
                duration_ms=(time.perf_counter() - run_start) * 1000,
            )
            self._emit_trace(result)
            return result

        # =====================================================================
        # Step 1: 接收用户输入 -> Turn Start 召回 Memory -> 触发必要的 Context 压缩
        # =====================================================================
        # 计算本轮即将分配的轮次编号（从 1 开始单调递增）
        next_turn_id = active_session.turn_count + 1

        # Memory & Skill 预处理 + 召回（Turn Start）：
        # 1) 先处理显式遗忘指令（BC-06）与上一轮延迟负面反馈（“不对/错了/重来”降权刚归档记忆与技能）；
        # 2) 再按相关性召回一次，轮内多步工具 Loop 保持稳定。
        recalled_memories: list[str] = []
        turn_start_notes: list[str] = []
        if self.skill_manager is not None and hasattr(self.skill_manager, "observe_turn_start"):
            skill_fb_note = self.skill_manager.observe_turn_start(
                session_id=active_session.session_id,
                user_id=active_session.user_id,
                user_input=cleaned_input,
                memory_manager=self.memory_manager,
            )
            if skill_fb_note:
                turn_start_notes.append(skill_fb_note)

        if self.memory_manager is not None:
            if hasattr(self.memory_manager, "process_turn_start"):
                mem_action_note = self.memory_manager.process_turn_start(
                    session_id=active_session.session_id,
                    user_id=active_session.user_id,
                    user_input=cleaned_input,
                )
                if mem_action_note:
                    turn_start_notes.append(mem_action_note)
            recalled_memories = self.memory_manager.recall(
                session_id=active_session.session_id,
                user_id=active_session.user_id,
                query=cleaned_input,
            )
        if turn_start_notes:
            recalled_memories = turn_start_notes + recalled_memories

        # 在塞入新消息前检查是否达到压缩阈值；若触发 LLM 摘要，把摘要 Token 单独计入 summary_usage
        compacted = False
        summary_usage = TokenUsage()
        if self.context_manager is not None:
            compacted = self.context_manager.maybe_compact(active_session, self.llm)
            last_su = getattr(self.context_manager, "last_summary_usage", None)
            if isinstance(last_su, TokenUsage):
                summary_usage.add(last_su)

        # 保存本轮修改前的消息长度与轮次快照（用于 Step 1 失败时干净回滚，不留孤立 user 消息）
        prev_msg_count = len(active_session.messages)
        prev_turn_count = active_session.turn_count
        # 封装并追加本轮用户输入消息，正式推进 session.turn_count
        user_msg = Message(role="user", content=cleaned_input, turn_id=next_turn_id)
        active_session.messages.append(user_msg)
        active_session.turn_count = next_turn_id

        # 落盘本轮起始检查点（turn_start）：即使随后在 Step 1 中途进程崩溃，也可从该断点续跑
        self._record_turn_checkpoint(
            session=active_session,
            run_id=run_id,
            phase="turn_start",
            status="in_progress",
            payload={
                "turn_id": next_turn_id,
                "user_input": cleaned_input,
                "next_step_index": 1,
                "recalled_memories": list(recalled_memories),
                "completed_tool_notes": [],
                "rolled_back": False,
                "session_snapshot": active_session.to_dict(),
            },
        )

        return self._execute_loop(
            run_id=run_id,
            run_start=run_start,
            active_session=active_session,
            cleaned_input=cleaned_input,
            next_turn_id=next_turn_id,
            prev_msg_count=prev_msg_count,
            prev_turn_count=prev_turn_count,
            recalled_memories=recalled_memories,
            compacted=compacted,
            summary_usage=summary_usage,
            start_step=1,
            end_step=self.max_steps,
            initial_completed_tool_notes=[],
        )

    def resume(
        self,
        session: SessionState,
        checkpoint: Any,
        *,
        extra_steps: int | None = None,
    ) -> AgentRunResult:
        """
        从指定未闭环 Checkpoint（turn_start / step_end / turn_interrupted）恢复并续跑本轮对话：
        - 若上次在 Step 1 失败已回滚（rolled_back=True）：自动以原 user_input 重新执行本轮；
        - 若上次已完成 Step 1..K（如 step_end 或 Step 2+ 失败/超步中断）：直接还原干净断点快照，
          跳过已完成步骤、从 next_step_index 原地继续执行，不重复触发已完成工具的副作用。
        """
        payload = getattr(checkpoint, "payload", None) or {}
        cleaned_input = str(payload.get("user_input") or "").strip()

        # 场景 A：Step 1 失败回滚型断点 -> 直接以原始输入重新跑本轮
        if payload.get("rolled_back") is True:
            if not cleaned_input:
                raise ValueError("检查点缺少 user_input，无法从回滚断点续跑")
            return self.run(user_input=cleaned_input, session=session)

        # 场景 B：还原断点时刻的干净 SessionState 快照（剔除降级报错文案，保留已完成工具对）
        snapshot = payload.get("session_snapshot")
        if isinstance(snapshot, dict):
            restored = SessionState.from_dict(snapshot)
            session.messages = restored.messages
            session.summary = restored.summary
            session.turn_count = restored.turn_count
            session.compaction_count = restored.compaction_count
            session.metadata = restored.metadata

        turn_id = int(payload.get("turn_id") or session.turn_count or 1)
        start_step = max(1, int(payload.get("next_step_index") or 1))
        recalled_memories = [str(x) for x in (payload.get("recalled_memories") or [])]
        completed_tool_notes = [str(x) for x in (payload.get("completed_tool_notes") or [])]

        # 计算续跑步数上界：若未超过默认 max_steps 且未指定 extra_steps，维持原上限；
        # 若是从 max_steps_reached 续跑或显式指定了 extra_steps，则从 start_step 起给予额外步数额度。
        if extra_steps is not None and extra_steps > 0:
            end_step = start_step + extra_steps - 1
        elif start_step > self.max_steps:
            end_step = start_step + self.max_steps - 1
        else:
            end_step = self.max_steps

        if start_step == 1 and session.messages and session.messages[-1].role == "user":
            prev_msg_count = len(session.messages) - 1
            prev_turn_count = max(0, session.turn_count - 1)
        else:
            prev_msg_count = len(session.messages)
            prev_turn_count = session.turn_count

        run_id = f"resume_{uuid.uuid4().hex[:10]}"
        run_start = time.perf_counter()
        return self._execute_loop(
            run_id=run_id,
            run_start=run_start,
            active_session=session,
            cleaned_input=cleaned_input,
            next_turn_id=turn_id,
            prev_msg_count=prev_msg_count,
            prev_turn_count=prev_turn_count,
            recalled_memories=recalled_memories,
            compacted=False,
            summary_usage=TokenUsage(),
            start_step=start_step,
            end_step=end_step,
            initial_completed_tool_notes=completed_tool_notes,
        )

    def _execute_loop(
        self,
        *,
        run_id: str,
        run_start: float,
        active_session: SessionState,
        cleaned_input: str,
        next_turn_id: int,
        prev_msg_count: int,
        prev_turn_count: int,
        recalled_memories: list[str],
        compacted: bool,
        summary_usage: TokenUsage,
        start_step: int,
        end_step: int,
        initial_completed_tool_notes: list[str],
    ) -> AgentRunResult:
        # 导出当前所有已注册工具的 OpenAI Function Calling Schema 列表
        tool_schemas = self.tool_registry.get_openai_schemas()

        # 初始化本轮步骤轨迹列表、总 Token 累加器（先计入摘要用量）与已完成工具名称记录
        steps: list[StepTrace] = []
        total_usage = TokenUsage()
        total_usage.add(summary_usage)
        completed_tool_notes: list[str] = list(initial_completed_tool_notes)

        # =====================================================================
        # Step 2 ~ Step 4: 核心 Think -> Act -> Observe 循环（受步数上限保护）
        # =====================================================================
        for step_idx in range(start_step, end_step + 1):
            # 1) 在调 LLM 决策前快照当前活跃任务的 (task_id, version)，供后续写工具防脏写校验（A04）
            step_task_id = ""
            step_task_version = 1
            if self.task_manager is not None:
                active_task = self.task_manager.get_active_task(active_session.session_id)
                if active_task is not None:
                    step_task_id = active_task.task_id
                    step_task_version = active_task.version

            # 2) 按 L1~L5 分层组装本次请求消息，并计入 tool_schemas 做发送前硬预算兜底
            llm_messages = self._build_messages(
                active_session,
                recalled_memories,
                tools=tool_schemas if tool_schemas else None,
            )

            # 3) Step 2：调用 LLM 客户端，由模型自主决策直接回复还是调用工具（透传稳定 session_id 利于服务端路由与缓存）
            llm_start = time.perf_counter()
            try:
                try:
                    response = self.llm.chat(
                        messages=llm_messages,
                        tools=tool_schemas if tool_schemas else None,
                        temperature=self.temperature,
                        session_id=active_session.session_id,
                    )
                except TypeError:
                    response = self.llm.chat(
                        messages=llm_messages,
                        tools=tool_schemas if tool_schemas else None,
                        temperature=self.temperature,
                    )
            except (LLMError, Exception) as exc:  # noqa: BLE001 - 兜底保护，保证异常优雅降级
                # 统一提取错误信息与面向用户的降级文案
                err_msg = str(exc) if isinstance(exc, LLMError) else f"{type(exc).__name__}: {exc}"
                reply_text = (
                    f"抱歉，调用大模型服务失败：{err_msg}"
                    if isinstance(exc, LLMError)
                    else f"抱歉，运行时发生未预期异常：{err_msg}"
                )
                # 记录失败步骤的耗时与错误原因
                step_trace = StepTrace(
                    step_index=step_idx,
                    llm_latency_ms=(time.perf_counter() - llm_start) * 1000,
                    error=err_msg,
                )
                steps.append(step_trace)

                if step_idx == 1:
                    # 第 1 步尚未执行任何副作用工具：直接回滚本轮 user 消息和轮次，方便用户干净重试或续跑
                    del active_session.messages[prev_msg_count:]
                    active_session.turn_count = prev_turn_count
                    self._record_turn_checkpoint(
                        session=active_session,
                        run_id=run_id,
                        task_id=step_task_id,
                        phase="turn_interrupted",
                        status="resumable",
                        payload={
                            "turn_id": next_turn_id,
                            "user_input": cleaned_input,
                            "next_step_index": 1,
                            "reason": err_msg,
                            "rolled_back": True,
                            "recalled_memories": list(recalled_memories),
                            "completed_tool_notes": list(completed_tool_notes),
                            "session_snapshot": active_session.to_dict(),
                        },
                    )
                else:
                    # 在追加临时降级报错消息前先保存干净可续跑快照，确保 resume() 可直接从 step_idx 原地续跑
                    clean_snapshot = active_session.to_dict()
                    self._record_turn_checkpoint(
                        session=active_session,
                        run_id=run_id,
                        task_id=step_task_id,
                        phase="turn_interrupted",
                        status="resumable",
                        payload={
                            "turn_id": next_turn_id,
                            "user_input": cleaned_input,
                            "next_step_index": step_idx,
                            "reason": err_msg,
                            "rolled_back": False,
                            "recalled_memories": list(recalled_memories),
                            "completed_tool_notes": list(completed_tool_notes),
                            "session_snapshot": clean_snapshot,
                        },
                    )
                    # 第 2+ 步已有工具执行过：明确提示已完成的操作，避免用户重复提交，并补齐 assistant 收尾消息
                    if completed_tool_notes:
                        done_summary = "、".join(completed_tool_notes)
                        reply_text = (
                            f"已完成工具操作（{done_summary}），但在后续生成总结时失败：{err_msg}。"
                            "无需重复执行写操作。"
                        )
                    active_session.messages.append(
                        Message(
                            role="assistant",
                            content=reply_text,
                            turn_id=next_turn_id,
                            metadata={"interrupted": True, "resumable": True},
                        )
                    )

                result = AgentRunResult(
                    run_id=run_id,
                    session_id=active_session.session_id,
                    turn_id=active_session.turn_count,
                    final_answer=reply_text,
                    status="error",
                    steps=steps,
                    total_usage=total_usage,
                    summary_usage=summary_usage,
                    compacted=compacted,
                    recalled_memories=recalled_memories,
                    duration_ms=(time.perf_counter() - run_start) * 1000,
                    error=err_msg,
                )
                self._notify_skill_turn_end(
                    session=active_session,
                    user_input=cleaned_input,
                    result=result,
                )
                self._emit_trace(result)
                return result

            # 统计本步 LLM 耗时并累加本步 Token 用量
            llm_latency_ms = (time.perf_counter() - llm_start) * 1000
            total_usage.add(response.usage)

            # -----------------------------------------------------------------
            # 安全检查 1：输出因达到长度上限被截断（finish_reason == "length"）
            # 严禁执行可能不完整的 tool_calls，也严禁将其标为 completed 或写入长期记忆！
            # -----------------------------------------------------------------
            if response.finish_reason == "length":
                clean_snapshot = active_session.to_dict()
                self._record_turn_checkpoint(
                    session=active_session,
                    run_id=run_id,
                    task_id=step_task_id,
                    phase="turn_interrupted",
                    status="resumable",
                    payload={
                        "turn_id": next_turn_id,
                        "user_input": cleaned_input,
                        "next_step_index": step_idx,
                        "reason": "output_truncated_length",
                        "rolled_back": False,
                        "recalled_memories": list(recalled_memories),
                        "completed_tool_notes": list(completed_tool_notes),
                        "session_snapshot": clean_snapshot,
                    },
                )
                partial = response.content.strip()
                incomplete_msg = (
                    f"{partial}\n\n[提示：模型输出因达到长度上限被截断，本次回复未完成，请让我继续或拆分问题。]"
                    if partial
                    else "[提示：模型输出因达到长度上限被截断，本次回复未完成。]"
                )
                active_session.messages.append(
                    Message(
                        role="assistant",
                        content=incomplete_msg,
                        thought=response.thought,
                        turn_id=next_turn_id,
                        metadata={"interrupted": True, "resumable": True},
                    )
                )
                steps.append(
                    StepTrace(
                        step_index=step_idx,
                        llm_latency_ms=llm_latency_ms,
                        thought=response.thought,
                        assistant_content=incomplete_msg,
                        usage=response.usage,
                        error="output_truncated_length",
                    )
                )
                result = AgentRunResult(
                    run_id=run_id,
                    session_id=active_session.session_id,
                    turn_id=next_turn_id,
                    final_answer=incomplete_msg,
                    status="incomplete",
                    steps=steps,
                    total_usage=total_usage,
                    summary_usage=summary_usage,
                    compacted=compacted,
                    recalled_memories=recalled_memories,
                    duration_ms=(time.perf_counter() - run_start) * 1000,
                    error="output_truncated_length",
                )
                self._notify_skill_turn_end(
                    session=active_session,
                    user_input=cleaned_input,
                    result=result,
                )
                self._emit_trace(result)
                return result

            # -----------------------------------------------------------------
            # 安全检查 2：既无工具调用又无有效正文（空回复）
            # 不得标记为 completed，也不写入长期记忆。
            # -----------------------------------------------------------------
            if not response.has_tool_calls and not response.content.strip():
                err_reply = "抱歉，大模型返回了空内容，本次回复未完成，请重试。"
                if step_idx == 1:
                    del active_session.messages[prev_msg_count:]
                    active_session.turn_count = prev_turn_count
                    self._record_turn_checkpoint(
                        session=active_session,
                        run_id=run_id,
                        task_id=step_task_id,
                        phase="turn_interrupted",
                        status="resumable",
                        payload={
                            "turn_id": next_turn_id,
                            "user_input": cleaned_input,
                            "next_step_index": 1,
                            "reason": "empty_llm_response",
                            "rolled_back": True,
                            "recalled_memories": list(recalled_memories),
                            "completed_tool_notes": list(completed_tool_notes),
                            "session_snapshot": active_session.to_dict(),
                        },
                    )
                else:
                    clean_snapshot = active_session.to_dict()
                    self._record_turn_checkpoint(
                        session=active_session,
                        run_id=run_id,
                        task_id=step_task_id,
                        phase="turn_interrupted",
                        status="resumable",
                        payload={
                            "turn_id": next_turn_id,
                            "user_input": cleaned_input,
                            "next_step_index": step_idx,
                            "reason": "empty_llm_response",
                            "rolled_back": False,
                            "recalled_memories": list(recalled_memories),
                            "completed_tool_notes": list(completed_tool_notes),
                            "session_snapshot": clean_snapshot,
                        },
                    )
                    active_session.messages.append(
                        Message(
                            role="assistant",
                            content=err_reply,
                            turn_id=next_turn_id,
                            metadata={"interrupted": True, "resumable": True},
                        )
                    )
                steps.append(
                    StepTrace(
                        step_index=step_idx,
                        llm_latency_ms=llm_latency_ms,
                        thought=response.thought,
                        usage=response.usage,
                        error="empty_llm_response",
                    )
                )
                result = AgentRunResult(
                    run_id=run_id,
                    session_id=active_session.session_id,
                    turn_id=active_session.turn_count,
                    final_answer=err_reply,
                    status="error",
                    steps=steps,
                    total_usage=total_usage,
                    summary_usage=summary_usage,
                    compacted=compacted,
                    recalled_memories=recalled_memories,
                    duration_ms=(time.perf_counter() - run_start) * 1000,
                    error="empty_llm_response",
                )
                self._notify_skill_turn_end(
                    session=active_session,
                    user_input=cleaned_input,
                    result=result,
                )
                self._emit_trace(result)
                return result

            # 分支 A：模型决定直接回复用户（无工具调用） -> 正常结束循环
            if not response.has_tool_calls:
                final_answer = response.content.strip()
                active_session.messages.append(
                    Message(
                        role="assistant",
                        content=final_answer,
                        thought=response.thought,
                        turn_id=next_turn_id,
                    )
                )
                steps.append(
                    StepTrace(
                        step_index=step_idx,
                        llm_latency_ms=llm_latency_ms,
                        thought=response.thought,
                        assistant_content=final_answer,
                        usage=response.usage,
                    )
                )
                # 仅在正常完成时触发记忆观察（透传 self.llm 供可选语义抽取模式按需使用）
                if self.memory_manager is not None:
                    try:
                        self.memory_manager.observe_turn(
                            active_session,
                            cleaned_input,
                            final_answer,
                            llm=self.llm,
                        )
                    except TypeError:
                        self.memory_manager.observe_turn(active_session, cleaned_input, final_answer)

                # 落盘本轮终结检查点（turn_end / completed），标志本轮正常闭环无需续跑
                self._record_turn_checkpoint(
                    session=active_session,
                    run_id=run_id,
                    task_id=step_task_id,
                    phase="turn_end",
                    status="completed",
                    payload={
                        "turn_id": next_turn_id,
                        "final_step": step_idx,
                        "compacted": compacted,
                    },
                )

                result = AgentRunResult(
                    run_id=run_id,
                    session_id=active_session.session_id,
                    turn_id=next_turn_id,
                    final_answer=final_answer,
                    status="completed",
                    steps=steps,
                    total_usage=total_usage,
                    summary_usage=summary_usage,
                    compacted=compacted,
                    recalled_memories=recalled_memories,
                    duration_ms=(time.perf_counter() - run_start) * 1000,
                )
                self._notify_skill_turn_end(
                    session=active_session,
                    user_input=cleaned_input,
                    result=result,
                )
                self._emit_trace(result)
                return result

            # -----------------------------------------------------------------
            # 安全检查 3：校验单批 tool_calls 中是否存在重复 call_id
            # 若存在重复 ID，为防止写操作（如 todo.add）被重复执行，整批拒绝并回传协议错误要求修正。
            # -----------------------------------------------------------------
            seen_ids: set[str] = set()
            dup_ids: list[str] = []
            unique_calls = []
            for tc in response.tool_calls:
                if tc.id in seen_ids:
                    dup_ids.append(tc.id)
                else:
                    seen_ids.add(tc.id)
                    unique_calls.append(tc)

            if dup_ids:
                active_session.messages.append(
                    Message(
                        role="assistant",
                        content=response.content,
                        thought=response.thought,
                        tool_calls=unique_calls,
                        turn_id=next_turn_id,
                    )
                )
                dup_str = ", ".join(sorted(set(dup_ids)))
                err_text = (
                    f"[工具调用协议错误] 单次响应包含重复的 tool_call_id ({dup_str})，"
                    "为防止重复执行副作用已拒绝本批调用，请为每个工具调用生成唯一 ID 后重试。"
                )
                tool_results_dicts = []
                for tc in unique_calls:
                    active_session.messages.append(
                        Message(
                            role="tool",
                            content=err_text,
                            tool_call_id=tc.id,
                            name=tc.name,
                            turn_id=next_turn_id,
                            metadata={"success": False, "error": "duplicate_tool_call_id"},
                        )
                    )
                    tool_results_dicts.append(
                        {
                            "tool_call_id": tc.id,
                            "tool_name": tc.name,
                            "success": False,
                            "output": err_text,
                            "duration_ms": 0.0,
                            "error": "duplicate_tool_call_id",
                        }
                    )
                steps.append(
                    StepTrace(
                        step_index=step_idx,
                        llm_latency_ms=llm_latency_ms,
                        thought=response.thought,
                        assistant_content=response.content,
                        tool_calls=[tc.to_dict() for tc in unique_calls],
                        tool_results=tool_results_dicts,
                        usage=response.usage,
                        error="duplicate_tool_call_id",
                    )
                )
                self._record_turn_checkpoint(
                    session=active_session,
                    run_id=run_id,
                    task_id=step_task_id,
                    phase="step_end",
                    status="in_progress",
                    payload={
                        "turn_id": next_turn_id,
                        "user_input": cleaned_input,
                        "completed_step": step_idx,
                        "next_step_index": step_idx + 1,
                        "recalled_memories": list(recalled_memories),
                        "completed_tool_notes": list(completed_tool_notes),
                        "rolled_back": False,
                        "session_snapshot": active_session.to_dict(),
                    },
                )
                continue

            # 将合法 Assistant 工具调用请求追加到 Session 历史中
            assistant_msg = Message(
                role="assistant",
                content=response.content,
                thought=response.thought,
                tool_calls=response.tool_calls,
                turn_id=next_turn_id,
            )
            active_session.messages.append(assistant_msg)

            # --- Step 3: 依次执行模型请求的全部工具调用（版本守卫 + 原子检查点幂等） ---
            import hashlib
            import json as _json
            from mini_agent.types import ToolResult

            tool_results_dicts = []
            for call_idx, tc in enumerate(response.tool_calls):
                # 计算规范化参数签名，生成不依赖随机 tool_call_id 的稳定幂等键：
                # 绑定 (turn_id, step_idx, call_idx, tool_name, args_sig)，确保即使真实大模型
                # 崩溃重放生成了全新随机 call_id，依然能精准命中已成功的 post_tool 检查点防重！
                args_sig = hashlib.sha256(
                    _json.dumps(tc.arguments, ensure_ascii=False, sort_keys=True).encode("utf-8")
                ).hexdigest()[:12]
                op_key = f"t{next_turn_id}:s{step_idx}:i{call_idx}:{tc.name}:{args_sig}"

                # 查询已注册工具元数据，判断是否属于有副作用的写操作（如 todo 增删改或 spec.side_effect=True）
                registered_tool = self.tool_registry.get(tc.name)
                tool_spec = getattr(registered_tool, "spec", None)
                is_side_effect = bool(getattr(tool_spec, "side_effect", False)) or (
                    tc.name == "todo"
                    and str(tc.arguments.get("action") or "") in ("add", "complete", "update", "delete")
                )

                # A04 版本守卫：执行写操作前重读最新任务状态，若已取消或版本变更则拦截旧写操作
                stale_guard_error: str | None = None
                if is_side_effect and self.task_manager is not None and step_task_id:
                    latest_task = self.task_manager.get_task(step_task_id)
                    if latest_task is None or latest_task.status == "cancelled":
                        stale_guard_error = (
                            f"[任务已取消] 任务 {step_task_id} 已被取消，禁止执行旧写操作 '{tc.name}'。"
                        )
                    elif latest_task.version != step_task_version:
                        stale_guard_error = (
                            f"[任务版本已变更] 决策基于 v{step_task_version}，但当前任务已更新至 "
                            f"v{latest_task.version}（最新目标：{latest_task.goal}），"
                            f"已拦截旧版本写操作 '{tc.name}'，请依据最新目标重新规划。"
                        )

                # 若版本守卫触发：把拦截原因包装为 role="tool" 观测结果回填，引导模型按最新目标重规划
                if stale_guard_error is not None:
                    tool_res = ToolResult(
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        success=False,
                        output=stale_guard_error,
                        duration_ms=0.0,
                        error="stale_task_version",
                    )
                    tool_results_dicts.append(tool_res.to_dict())
                    active_session.messages.append(
                        Message(
                            role="tool",
                            content=tool_res.output,
                            tool_call_id=tc.id,
                            name=tc.name,
                            turn_id=next_turn_id,
                            metadata={"success": False, "error": "stale_task_version"},
                        )
                    )
                    continue

                # 崩溃恢复幂等检查：若 SQLite checkpoints 已有该 op_key 的成功记录，直接复用输出跳过重执行
                reused_output: str | None = None
                if self.checkpoint_store is not None:
                    prev_ok = self.checkpoint_store.find_succeeded_operation(active_session.session_id, op_key)
                    if prev_ok is not None:
                        reused_output = str(prev_ok.payload.get("output") or "")
                    else:
                        # 工具调用前落盘 pre_tool 检查点，记录即将执行的意图与参数
                        self.checkpoint_store.record(
                            session_id=active_session.session_id,
                            run_id=run_id,
                            task_id=step_task_id,
                            phase="pre_tool",
                            operation_key=op_key,
                            status="pending",
                            payload={"tool_name": tc.name, "arguments": tc.arguments},
                        )

                if reused_output is not None:
                    # 命中幂等检查点：构造成功 ToolResult 复用历史输出，0 重复副作用
                    tool_res = ToolResult(
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        success=True,
                        output=reused_output,
                        duration_ms=0.0,
                    )
                else:
                    # 透传完整运行时上下文（归属、来源 Run/Call、任务版本、幂等键）供工具安全执行
                    call_ctx = ToolContext(
                        session_id=active_session.session_id,
                        user_id=active_session.user_id,
                        run_id=run_id,
                        tool_call_id=tc.id,
                        task_id=step_task_id,
                        task_version=step_task_version,
                        operation_key=op_key,
                    )
                    # 经由 ToolRegistry 统一执行（含参数校验、异常捕获与超长输出截断）
                    tool_res = self.tool_registry.execute(tc, context=call_ctx)
                    if self.checkpoint_store is not None:
                        # 若本地写工具（如 SQLite TodoStore.add_item）已在同事务原子写了 post_tool，避免重复记录
                        already_recorded = (
                            tool_res.success
                            and self.checkpoint_store.find_succeeded_operation(active_session.session_id, op_key)
                            is not None
                        )
                        if not already_recorded:
                            # 其他工具在此补记 post_tool 检查点（成功或失败均落盘审计）
                            self.checkpoint_store.record(
                                session_id=active_session.session_id,
                                run_id=run_id,
                                task_id=step_task_id,
                                phase="post_tool",
                                operation_key=op_key,
                                status="succeeded" if tool_res.success else "failed",
                                payload={
                                    "tool_name": tc.name,
                                    "output": tool_res.output,
                                    "error": tool_res.error,
                                },
                            )

                # 收集工具执行轨迹，并登记已成功工具名（供后续总结失败时向用户说明已完成项）
                tool_results_dicts.append(tool_res.to_dict())
                if tool_res.success:
                    completed_tool_notes.append(f"{tc.name}")

                # --- Step 4: 将工具观测结果按 tool_call_id 严格配对写回 Session，进入下一轮思考 ---
                tool_msg = Message(
                    role="tool",
                    content=tool_res.output,
                    tool_call_id=tc.id,
                    name=tc.name,
                    turn_id=next_turn_id,
                    metadata={"success": tool_res.success, "duration_ms": tool_res.duration_ms},
                )
                active_session.messages.append(tool_msg)

            steps.append(
                StepTrace(
                    step_index=step_idx,
                    llm_latency_ms=llm_latency_ms,
                    thought=response.thought,
                    assistant_content=response.content,
                    tool_calls=[tc.to_dict() for tc in response.tool_calls],
                    tool_results=tool_results_dicts,
                    usage=response.usage,
                )
            )
            # 每步工具回填完成后落盘 step_end 检查点，支撑后续任意步骤崩溃直接从 step_idx + 1 续跑
            self._record_turn_checkpoint(
                session=active_session,
                run_id=run_id,
                task_id=step_task_id,
                phase="step_end",
                status="in_progress",
                payload={
                    "turn_id": next_turn_id,
                    "user_input": cleaned_input,
                    "completed_step": step_idx,
                    "next_step_index": step_idx + 1,
                    "recalled_memories": list(recalled_memories),
                    "completed_tool_notes": list(completed_tool_notes),
                    "rolled_back": False,
                    "session_snapshot": active_session.to_dict(),
                },
            )
            # 继续进入下一次 Loop，让 LLM 基于最新工具观测结果决定继续调用还是总结回复

        # 超出最大步数仍未收敛 -> 先落盘可续跑检查点（next_step_index = end_step + 1），再补齐降级回复
        clean_snapshot = active_session.to_dict()
        self._record_turn_checkpoint(
            session=active_session,
            run_id=run_id,
            phase="turn_interrupted",
            status="resumable",
            payload={
                "turn_id": next_turn_id,
                "user_input": cleaned_input,
                "next_step_index": end_step + 1,
                "reason": "max_steps_reached",
                "rolled_back": False,
                "recalled_memories": list(recalled_memories),
                "completed_tool_notes": list(completed_tool_notes),
                "session_snapshot": clean_snapshot,
            },
        )
        fallback_answer = (
            f"已达到单轮最大推理/工具调用步数上限（{self.max_steps} 步），"
            "为避免死循环已自动停止。你可以补充更具体的指令后继续提问。"
        )
        active_session.messages.append(
            Message(
                role="assistant",
                content=fallback_answer,
                turn_id=next_turn_id,
                metadata={"interrupted": True, "resumable": True},
            )
        )
        result = AgentRunResult(
            run_id=run_id,
            session_id=active_session.session_id,
            turn_id=next_turn_id,
            final_answer=fallback_answer,
            status="max_steps_reached",
            steps=steps,
            total_usage=total_usage,
            summary_usage=summary_usage,
            compacted=compacted,
            recalled_memories=recalled_memories,
            duration_ms=(time.perf_counter() - run_start) * 1000,
            error="max_steps_reached",
        )
        self._notify_skill_turn_end(
            session=active_session,
            user_input=cleaned_input,
            result=result,
        )
        self._emit_trace(result)
        return result

    def _notify_skill_turn_end(
        self,
        *,
        session: SessionState,
        user_input: str,
        result: AgentRunResult,
    ) -> None:
        """旁路通知 SkillManager：结算已调用 Skill 的成败，并在满足筛选条件时归档情景记忆与提炼 Skill。"""
        if self.skill_manager is None or not hasattr(self.skill_manager, "observe_turn_end"):
            return
        try:
            self.skill_manager.observe_turn_end(
                session=session,
                user_input=user_input,
                result=result,
                memory_manager=self.memory_manager,
                llm=self.llm,
            )
        except Exception:  # noqa: BLE001 - 旁路经验学习失败绝不影响主对话返回
            pass

    def _record_turn_checkpoint(
        self,
        *,
        session: SessionState,
        run_id: str,
        phase: str,
        status: str,
        payload: dict[str, Any],
        task_id: str = "",
    ) -> None:
        if self.checkpoint_store is None:
            return
        self.checkpoint_store.record(
            session_id=session.session_id,
            run_id=run_id,
            task_id=task_id,
            phase=phase,
            operation_key=f"turn:{payload.get('turn_id', session.turn_count)}:{phase}",
            status=status,
            payload=payload,
        )

    def _is_turn_limit_exceeded(self, session: SessionState) -> bool:
        if self.context_manager is not None:
            return self.context_manager.check_turn_limit(session)
        return session.turn_count >= self.max_turns

    def _build_messages(
        self,
        session: SessionState,
        recalled_memories: list[str],
        tools: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """组装发给 LLM 的消息序列；若注入了 ContextManager / TaskManager 则统一组装 L1~L5。"""
        task_block = ""
        if self.task_manager is not None:
            active_task = self.task_manager.get_active_task(session.session_id)
            if active_task is not None:
                task_block = active_task.to_prompt_block()

        if self.context_manager is not None:
            try:
                return self.context_manager.build_llm_messages(
                    session=session,
                    system_prompt=self.system_prompt,
                    recalled_memories=recalled_memories,
                    task_state_block=task_block,
                    tools=tools,
                )
            except TypeError:
                return self.context_manager.build_llm_messages(
                    session=session,
                    system_prompt=self.system_prompt,
                    recalled_memories=recalled_memories,
                )

        # Phase 1 默认直通组装：静态 System Prompt + 全部历史消息（不含早期 thought）
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        for msg in session.messages:
            messages.append(msg.to_openai_dict(include_thought=False))
        return messages

    def _emit_trace(self, result: AgentRunResult) -> None:
        if self.tracer is not None:
            self.tracer.record_run(result)
