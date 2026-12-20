"""
Context 管理器与基础压缩引擎（Context Engineering）。

集中解决笔试题中最核心的三个工程问题：
1. 【哪些信息适合塞入 Context，哪些需要裁剪？】
   - 必入（且保持前缀稳定以复用 KV Cache）：
     a) 静态 `system_prompt`（第 0 条消息，永不动态篡改）。
     b) 压缩后的早期对话摘要 `session.summary`（仅在触发压缩时更新，其余轮次保持稳定）。
     c) 近期完整轮次的 `user` / `assistant(tool_calls)` / `tool(result)` / `assistant(final_answer)`。
     d) 本轮召回的 `<recalled_memory>`，**贴近当前最新一条 user 消息注入**，既不破坏前文
        KV Cache 前缀，又利用模型的近因注意力（Recency Bias）提升遵循率。
   - 不长期入 Context / 需要降噪的信息：
     a) 早期轮次的内部 `thought`（思考过程）：仅落盘进 Trace 与 Session，不在后续轮次重复塞给 LLM，
        防止 Token 浪费与“旧推理路径锚定”。
     b) 较早轮次中超长的原始工具输出：执行轻量级 Micro-compaction（保留摘要预览），
        同时保证最近 2 轮工具输出原样保留，确保“带着工具的追问”精准无损。

2. 【如何做安全的基础 Context 压缩（Compaction）？】
   - 触发阈值：消息条数超过 `max_messages_before_compact` 或估算 Token 超过 `max_context_tokens`。
   - **关键不变量（Turn-Boundary-Safe）**：按完整“用户轮次（Turn）”分组切分！
     永远不会从一对 `assistant(tool_calls)` 和 `tool(result)` 中间强行截断，
     否则主流 OpenAI / DeepSeek / GLM / Claude API 会直接报 HTTP 400 协议错误。
   - 压缩方式：保留最近 `keep_recent_turns` 个完整轮次原样不动，将更早的轮次折叠进
     `session.summary`（支持 LLM 增量摘要 + 确定性规则摘要兜底，保证不丢失关键事实和待办状态）。

3. 【最大轮次限制】
   - 通过 `max_turns` 硬上限防止单个 Session 无限膨胀。
"""

from __future__ import annotations

import json
from typing import Any

from mini_agent.llm.base import BaseLLMClient, LLMError
from mini_agent.types import Message, SessionState, TokenUsage


def estimate_tokens(text: str) -> int:
    """
    轻量级中英混合 Token 估算器（无需引入 tiktoken 重依赖）。
    经验近似：中文约 1 字符 ≈ 1.5 token，英文/ASCII 约 4 字符 ≈ 1 token。
    """
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    return max(1, int(ascii_chars / 4 + non_ascii_chars * 1.5))


def estimate_messages_tokens(messages: list[Message], summary: str = "") -> int:
    """估算当前 Session 历史消息 + 摘要的总 Token 数。"""
    total = estimate_tokens(summary)
    for msg in messages:
        # 每条消息额外加 6 token 的角色/结构开销估算
        total += 6 + estimate_tokens(msg.content)
        for tc in msg.tool_calls:
            args_str = tc.raw_arguments or json.dumps(tc.arguments, ensure_ascii=False)
            total += 8 + estimate_tokens(tc.name) + estimate_tokens(args_str)
    return total


def group_messages_by_turn(messages: list[Message]) -> list[list[Message]]:
    """
    将线性消息流按“完整用户轮次（Turn）”切分为原子组。

    每组以一条 `role == "user"` 开始，包含该轮内部所有的 `assistant(tool_calls)`、
    `tool(result)` 以及最终 `assistant(final_answer)`。
    按组保留或裁剪，可 100% 保证工具调用与工具结果成对完整，绝不破坏消息协议！
    """
    groups: list[list[Message]] = []
    for msg in messages:
        if msg.role == "user" or not groups:
            groups.append([msg])
        else:
            groups[-1].append(msg)
    return groups


class ContextManager:
    """负责最大轮次校验、Context 组装、旧工具输出精简与历史摘要压缩。"""

    def __init__(
        self,
        *,
        max_turns: int = 50,
        max_context_tokens: int = 6000,
        max_messages_before_compact: int = 24,
        keep_recent_turns: int = 4,
        old_tool_output_limit: int = 350,
        use_llm_summary: bool = False,
    ):
        self.max_turns = max_turns
        self.max_context_tokens = max_context_tokens
        self.max_messages_before_compact = max_messages_before_compact
        self.keep_recent_turns = max(1, keep_recent_turns)
        self.old_tool_output_limit = old_tool_output_limit
        self.use_llm_summary = use_llm_summary
        # 记录最近一次压缩摘要消耗的 LLM Token（供 Runtime 汇总至 total_usage）
        self.last_summary_usage: TokenUsage = TokenUsage()

    def is_single_input_over_budget(self, user_input: str, system_prompt: str) -> bool:
        """
        检查单条用户输入 + 静态系统提示词本身是否就已超出 `max_context_tokens` 请求预算。
        若单条输入自身就爆窗，直接提示用户拆分，避免发给上游 API 造成无意义超限失败。
        """
        needed = estimate_tokens(system_prompt) + estimate_tokens(user_input)
        return needed > self.max_context_tokens

    def check_turn_limit(self, session: SessionState) -> bool:
        """检查是否已达到单个 Session 的最大对话轮次上限。"""
        return session.turn_count >= self.max_turns

    def should_compact(self, session: SessionState) -> bool:
        """判断当前会话是否达到触发压缩的条件（且存在可折叠的早期轮次）。"""
        turn_groups = group_messages_by_turn(session.messages)
        if len(turn_groups) <= self.keep_recent_turns:
            return False
        if len(session.messages) > self.max_messages_before_compact:
            return True
        est_tokens = estimate_messages_tokens(session.messages, summary=session.summary)
        return est_tokens > self.max_context_tokens

    def maybe_compact(self, session: SessionState, llm: BaseLLMClient | None = None) -> bool:
        """若触发阈值则执行压缩，返回本轮是否发生了压缩。"""
        self.last_summary_usage = TokenUsage()
        if not self.should_compact(session):
            return False
        return self.force_compact(session, llm=llm)

    def force_compact(self, session: SessionState, llm: BaseLLMClient | None = None) -> bool:
        """
        执行一次按轮次边界对齐的 Context 压缩：
        - 保留最近 `keep_recent_turns` 个完整轮次；
        - 将更早的轮次增量合并进 `session.summary`。
        """
        self.last_summary_usage = TokenUsage()
        turn_groups = group_messages_by_turn(session.messages)
        if len(turn_groups) <= self.keep_recent_turns:
            return False

        to_compact_groups = turn_groups[: -self.keep_recent_turns]
        kept_groups = turn_groups[-self.keep_recent_turns :]

        to_compact_msgs = [m for grp in to_compact_groups for m in grp]
        new_summary = self._summarize(
            existing_summary=session.summary,
            messages_to_fold=to_compact_msgs,
            llm=llm,
        )

        session.summary = new_summary
        session.messages = [m for grp in kept_groups for m in grp]
        session.compaction_count += 1
        return True

    def build_llm_messages(
        self,
        session: SessionState,
        system_prompt: str,
        recalled_memories: list[str] | None = None,
        task_state_block: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """
        构建发送给 LLM 的五层上下文消息序列（L1~L5）：

        结构顺序：
        [L1] system: 静态 System Prompt（稳定前缀）
        [L2] system (可选): 当前任务目标/约束/进度锚点 <task_state>（独立持久化，防长程遗忘）
        [L3] system (可选): 历史压缩摘要 <conversation_summary>（仅压缩时更新）
        [L4] 近期完整轮次消息（较早轮次的超长 tool output 做头尾 Micro-compaction）
        [L5] 最新 user 消息处注入本轮召回的 <recalled_memory> + 当前用户输入
        """
        # L1：固定放置静态 System Prompt 作为第 0 条消息，不随单轮查询动态篡改
        result: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]

        # L2：若当前会话存在活跃长程任务，紧随静态系统提示注入结构化目标/约束/进度锚点
        if task_state_block.strip():
            result.append(
                {
                    "role": "system",
                    "content": (
                        "当前会话活跃任务状态（目标、约束与验收标准，推进每一步时须始终围绕此目标）：\n"
                        f"{task_state_block.strip()}"
                    ),
                }
            )

        # L3：若触发过历史压缩，将早期轮次的摘要放入 <conversation_summary> 块
        if session.summary.strip():
            result.append(
                {
                    "role": "system",
                    "content": (
                        "以下是本会话较早轮次的压缩摘要（供延续上下文参考，若与近期明确信息冲突，以近期为准）：\n"
                        f"<conversation_summary>\n{session.summary.strip()}\n</conversation_summary>"
                    ),
                }
            )

        # L4：将历史消息按完整用户轮次分组，确保工具调用与工具结果始终成对出现
        turn_groups = group_messages_by_turn(session.messages)
        total_groups = len(turn_groups)

        for grp_idx, group in enumerate(turn_groups):
            # 最近 2 轮工具结果保持原样（支持带工具的连续追问），更早轮次的超大工具输出做微压缩
            is_recent_for_tools = (total_groups - grp_idx) <= 2
            # 标记当前最新一轮，用于决定 L5 动态记忆的注入位置
            is_latest_group = grp_idx == total_groups - 1

            for msg in group:
                # 序列化为 OpenAI 协议字典，默认不把早期轮次的内部 thought 塞回上下文
                msg_dict = msg.to_openai_dict(include_thought=False)

                # Micro-compaction：对非最近 2 轮的超长 tool 输出执行头 65% + 尾 35% 精简
                if (
                    msg.role == "tool"
                    and not is_recent_for_tools
                    and len(msg_dict["content"]) > self.old_tool_output_limit
                ):
                    orig_len = len(msg_dict["content"])
                    head_len = int(self.old_tool_output_limit * 0.65)
                    tail_len = max(20, self.old_tool_output_limit - head_len)
                    msg_dict["content"] = (
                        f"{msg_dict['content'][:head_len]}\n"
                        f"... [历史工具输出已精简，原长 {orig_len} 字符] ...\n"
                        f"{msg_dict['content'][-tail_len:]}"
                    )

                # L5：将本轮 Turn Start 召回的记忆附着在最新一条 user 消息处，减少对前文前缀的修改
                if is_latest_group and msg.role == "user" and recalled_memories:
                    mem_lines = "\n".join(f"- {item}" for item in recalled_memories)
                    msg_dict["content"] = (
                        "<recalled_memory>\n"
                        "（系统自动召回的与当前问题相关的历史记忆，仅供参考）\n"
                        f"{mem_lines}\n"
                        "</recalled_memory>\n\n"
                        f"[当前用户输入]\n{msg_dict['content']}"
                    )

                result.append(msg_dict)

        # 发送前做最终硬预算兜底（统一计入消息正文、tool_calls 参数与 tools Schema 定义）
        return self._enforce_request_budget(result, tools=tools)

    @staticmethod
    def _estimate_request_tokens(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> int:
        """统一估算完整请求体 Token（正文 + tool_calls 参数 + 工具 Schema 定义，修复 A08）。"""
        total = 0
        for m in messages:
            total += estimate_tokens(str(m.get("content") or ""))
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                total += estimate_tokens(str(fn.get("name") or ""))
                total += estimate_tokens(str(fn.get("arguments") or ""))
        if tools:
            total += estimate_tokens(json.dumps(tools, ensure_ascii=False))
        return total

    def _enforce_request_budget(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """
        最终发送前完整预算兜底（修复 A08 / A09）：
        1. 估算完整请求（含消息正文、tool_calls 参数与 tools 定义）；
        2. 若超限，先按完整用户轮次移除最早的历史轮（绝不拆散 tool_call/tool_result，保留系统前缀与最新轮）；
        3. 若仍超限，对超长 tool / user / assistant 消息按比例头尾裁剪直至满足 `max_context_tokens`。
        """
        total = self._estimate_request_tokens(messages, tools)
        if total <= self.max_context_tokens:
            return messages

        # 阶段 1：分离头部 system 消息与对话轮次组，优先整轮淘汰最早的历史轮（解决多条短消息超预算 A09）
        sys_prefix: list[dict[str, Any]] = []
        idx = 0
        while idx < len(messages) and messages[idx].get("role") == "system":
            sys_prefix.append(messages[idx])
            idx += 1

        turn_groups: list[list[dict[str, Any]]] = []
        for m in messages[idx:]:
            if m.get("role") == "user" or not turn_groups:
                turn_groups.append([m])
            else:
                turn_groups[-1].append(m)

        while len(turn_groups) > 1 and total > self.max_context_tokens:
            turn_groups.pop(0)
            messages = sys_prefix + [m for grp in turn_groups for m in grp]
            total = self._estimate_request_tokens(messages, tools)

        # 若仍超限且存在非首条动态 system（如较长 summary），优先缩减其正文而非整条丢弃摘要标签
        if total > self.max_context_tokens and len(sys_prefix) > 1:
            for si in range(1, len(sys_prefix)):
                s_text = str(sys_prefix[si].get("content") or "")
                if len(s_text) > 180 and "<conversation_summary>" in s_text:
                    inner = s_text.split("<conversation_summary>", 1)[-1].split("</conversation_summary>", 1)[0].strip()
                    sys_prefix[si]["content"] = (
                        "<conversation_summary>\n"
                        f"{inner[-120:]}\n"
                        "</conversation_summary>"
                    )
            messages = sys_prefix + [m for grp in turn_groups for m in grp]
            total = self._estimate_request_tokens(messages, tools)

        # 阶段 2：若单轮内超大 tool 结果或长输入 + tools 仍超预算，按比例头尾裁剪
        for target_roles in (("tool",), ("user", "assistant")):
            while total > self.max_context_tokens:
                best_idx = -1
                best_tokens = 0
                for i, m in enumerate(messages):
                    if i == 0 or m.get("role") not in target_roles:
                        continue
                    t = estimate_tokens(str(m.get("content") or ""))
                    if t > best_tokens:
                        best_tokens = t
                        best_idx = i
                if best_idx < 0 or best_tokens <= 40:
                    break

                overflow = total - self.max_context_tokens
                target_tokens = max(30, best_tokens - overflow - 30)
                text = str(messages[best_idx].get("content") or "")
                ratio = target_tokens / max(1, best_tokens)
                keep_chars = max(30, int(len(text) * ratio * 0.85))
                head_len = int(keep_chars * 0.65)
                tail_len = max(10, keep_chars - head_len)
                messages[best_idx]["content"] = (
                    f"{text[:head_len]}\n...[超预算已截断]...\n{text[-tail_len:]}"
                )
                new_total = self._estimate_request_tokens(messages, tools)
                if new_total >= total:
                    break
                total = new_total
        return messages

    def _summarize(
        self,
        existing_summary: str,
        messages_to_fold: list[Message],
        llm: BaseLLMClient | None,
    ) -> str:
        """生成增量历史摘要：开启 `use_llm_summary` 时优先调用 LLM，失败时自动降级为规则摘要。"""
        transcript = self._format_transcript_for_summary(messages_to_fold)
        if self.use_llm_summary and llm is not None:
            prompt = (
                "请将下面的历史对话增量浓缩为简洁的结构化中文摘要（不超过 300 字），"
                "务必保留：1) 用户核心目标与偏好；2) 已执行的关键工具及结果；3) 未完成或待跟进事项。\n\n"
                f"【已有摘要】\n{existing_summary or '无'}\n\n"
                f"【新增待压缩对话】\n{transcript}"
            )
            try:
                resp = llm.chat(
                    messages=[
                        {"role": "system", "content": "你是一个精准提取对话关键状态的摘要助手。"},
                        {"role": "user", "content": prompt},
                    ],
                    tools=None,
                    temperature=0.0,
                )
                self.last_summary_usage.add(resp.usage)
                if resp.content.strip():
                    return resp.content.strip()
            except (LLMError, Exception):  # noqa: BLE001 - 摘要调用失败绝不能阻断主对话
                pass

        return self._rule_based_summary(existing_summary, messages_to_fold)

    @staticmethod
    def _format_transcript_for_summary(messages: list[Message]) -> str:
        lines: list[str] = []
        for msg in messages:
            if msg.role == "user":
                lines.append(f"用户: {msg.content[:160]}")
            elif msg.role == "assistant":
                if msg.tool_calls:
                    calls = ", ".join(f"{tc.name}({tc.arguments})" for tc in msg.tool_calls)
                    lines.append(f"助手调用工具: {calls[:160]}")
                elif msg.content:
                    lines.append(f"助手: {msg.content[:160]}")
            elif msg.role == "tool":
                lines.append(f"工具[{msg.name}]结果: {msg.content[:140]}")
        return "\n".join(lines)

    @classmethod
    def _rule_based_summary(cls, existing_summary: str, messages: list[Message]) -> str:
        """
        确定性规则摘要（零额外 LLM 成本、零幻觉风险）：
        按轮次提炼“用户诉求 + 调用工具 + 助手结论”，并与旧摘要合并、限制最大长度。
        """
        new_bullets: list[str] = []
        for group in group_messages_by_turn(messages):
            user_text = ""
            tools_used: list[str] = []
            final_reply = ""
            for msg in group:
                if msg.role == "user":
                    user_text = msg.content.replace("\n", " ")[:80]
                elif msg.role == "tool" and msg.name:
                    tools_used.append(f"{msg.name}:{msg.content.replace(chr(10), ' ')[:50]}")
                elif msg.role == "assistant" and msg.content and not msg.tool_calls:
                    final_reply = msg.content.replace("\n", " ")[:90]

            parts = []
            if user_text:
                parts.append(f"问「{user_text}」")
            if tools_used:
                parts.append(f"调工具[{'; '.join(tools_used[:2])}]")
            if final_reply:
                parts.append(f"答「{final_reply}」")
            if parts:
                new_bullets.append("- " + " -> ".join(parts))

        combined_lines: list[str] = []
        if existing_summary.strip():
            combined_lines.extend(existing_summary.strip().splitlines())
        combined_lines.extend(new_bullets)

        # 控制摘要总长度（保留最近 12 条摘要要点，防止摘要本身无限膨胀）
        if len(combined_lines) > 12:
            combined_lines = ["- （更早摘要要点已滚动淘汰，以近期状态为准）"] + combined_lines[-11:]
        return "\n".join(combined_lines)
