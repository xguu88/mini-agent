"""
交互式多会话命令行界面（CLI）。

支持两种启动方式：
1. 真实大模型模式（需在环境变量或 `.env` 中配置 `LLM_API_KEY`）：
   `python main.py`
2. 零 API Key 本地演示模式（使用内置 RuleBasedDemoLLM，便于快速体验完整工具循环与多窗口隔离）：
   `python main.py --demo`
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from mini_agent.app import AgentApp
from mini_agent.llm.base import BaseLLMClient, LLMAuthError
from mini_agent.llm.mock_client import RuleBasedDemoLLM
from mini_agent.llm.openai_client import OpenAICompatibleClient
from mini_agent.observability.tracer import ExecutionTracer

HELP_TEXT = """
可用命令：
  /new <session_id> [标题]   创建并切换到新的独立会话窗口
  /switch <session_id>       切换到指定会话窗口（不存在则自动创建）
  /sessions                  查看当前所有会话窗口及轮次/摘要状态
  /todos                     查看当前会话窗口下的待办事项列表
  /skills                    查看当前用户已沉淀的可复用经验技能（Skill）
  /trace                     查看当前会话最近一次运行的完整执行轨迹
  /checkpoints               查看当前会话的轮次检查点及是否可续跑
  /resume                    从当前会话最近未完成的检查点续跑
  /compact                   手动触发当前会话的 Context 历史压缩
  /help                      显示帮助信息
  /exit                      退出程序
""".strip()


def build_llm(demo: bool) -> BaseLLMClient:
    if demo:
        return RuleBasedDemoLLM()
    return OpenAICompatibleClient.from_env()


def run_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mini-Agent 交互式多会话 CLI")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="使用内置规则 Mock LLM 启动演示模式（无需配置 API Key）",
    )
    parser.add_argument(
        "--data-dir",
        default=".mini_agent_data",
        help="本地持久化目录（保存 sessions / todos / memories / traces），默认 .mini_agent_data",
    )
    parser.add_argument(
        "--session",
        default="window_1",
        help="初始进入的会话 ID，默认 window_1",
    )
    parser.add_argument(
        "--user",
        default="user_a",
        help="当前用户 ID，默认 user_a",
    )
    parser.add_argument(
        "--enable-skills",
        action="store_true",
        help="开启经验归档与 Skill 渐进式学习（注册 skill_search / skill_get）",
    )
    args = parser.parse_args(argv)

    try:
        llm = build_llm(demo=args.demo)
    except LLMAuthError as exc:
        print(f"[配置错误] {exc}", file=sys.stderr)
        print("提示：你也可以先使用 `python main.py --demo` 体验无 API Key 本地演示模式。", file=sys.stderr)
        return 1

    temperature = float(os.environ.get("LLM_TEMPERATURE", "0.2"))
    app = AgentApp(
        llm=llm,
        data_dir=Path(args.data_dir),
        use_llm_summary=not args.demo,
        temperature=temperature,
        enable_skill_learning=args.enable_skills,
        use_llm_skill_extract=not args.demo,
    )
    current_session = app.session_manager.get_or_create_session(
        args.session,
        user_id=args.user,
        title=args.session,
    )

    mode_label = "DEMO 模拟模式" if args.demo else f"真实 LLM 模式 ({getattr(llm, 'model', 'custom')})"
    print("=" * 64)
    print(f"Mini-Agent 已启动 | {mode_label}")
    print(f"当前用户: {args.user} | 当前窗口: {current_session.session_id} | 输入 /help 查看命令")
    print("=" * 64)

    while True:
        try:
            raw = input(f"\n[{current_session.session_id}] You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出 Mini-Agent。")
            return 0

        if not raw:
            continue

        if raw.startswith("/"):
            parts = raw.split(maxsplit=2)
            cmd = parts[0].lower()

            if cmd in ("/exit", "/quit"):
                print("再见！")
                return 0

            if cmd == "/help":
                print(HELP_TEXT)
                continue

            if cmd == "/new":
                if len(parts) < 2:
                    print("用法: /new <session_id> [标题]")
                    continue
                sid = parts[1]
                title = parts[2] if len(parts) >= 3 else sid
                try:
                    current_session = app.create_session(user_id=args.user, session_id=sid, title=title)
                    print(f"已创建并切换到新窗口: {current_session.session_id} ({current_session.title})")
                except ValueError as exc:
                    print(f"[提示] {exc}")
                continue

            if cmd == "/switch":
                if len(parts) < 2:
                    print("用法: /switch <session_id>")
                    continue
                sid = parts[1]
                current_session = app.session_manager.get_or_create_session(sid, user_id=args.user)
                print(
                    f"已切换到窗口: {current_session.session_id} "
                    f"(已聊 {current_session.turn_count} 轮，当前历史消息 {len(current_session.messages)} 条)"
                )
                continue

            if cmd == "/sessions":
                sessions = app.session_manager.list_sessions(user_id=args.user)
                if not sessions:
                    print("暂无会话。")
                    continue
                print("当前会话列表：")
                for s in sessions:
                    mark = "*" if s.session_id == current_session.session_id else " "
                    summary_tag = "含摘要" if s.summary else "无摘要"
                    todo_cnt = len(app.get_todos(s.session_id))
                    print(
                        f" {mark} {s.session_id:<16} | 轮次={s.turn_count:<3} | "
                        f"待办={todo_cnt:<2} | {summary_tag} | 标题={s.title}"
                    )
                continue

            if cmd == "/todos":
                todos = app.get_todos(current_session.session_id)
                if not todos:
                    print(f"窗口 [{current_session.session_id}] 当前没有待办事项。")
                    continue
                print(f"窗口 [{current_session.session_id}] 待办列表：")
                for item in todos:
                    box = "[x]" if item.status == "completed" else "[ ]"
                    print(f"  {box} #{item.id} ({item.priority}) {item.title}")
                continue

            if cmd == "/skills":
                skills = app.list_skills(user_id=args.user, include_deprecated=True)
                if not skills:
                    tip = "" if args.enable_skills else "（提示：启动时可加 --enable-skills 开启自动沉淀）"
                    print(f"用户 [{args.user}] 当前暂无已沉淀的 Skill。{tip}")
                    continue
                print(f"用户 [{args.user}] 经验技能库（共 {len(skills)} 条）：")
                for s in skills:
                    print(
                        f"  - [{s.skill_id}] ({s.status:<10} | ok={s.success_count}/fail={s.failure_count}) "
                        f"{s.name} | 工具={'->'.join(s.tool_sequence)}"
                    )
                continue

            if cmd == "/trace":
                last = app.tracer.get_last(session_id=current_session.session_id)
                if not last:
                    print("当前会话暂无执行轨迹。")
                else:
                    print(ExecutionTracer.format_run(last))
                continue

            if cmd == "/checkpoints":
                ckpts = app.list_checkpoints(current_session.session_id, turn_only=True)
                if not ckpts:
                    print("当前会话暂无轮次检查点。")
                    continue
                resumable = app.get_resumable_checkpoint(current_session.session_id)
                print(
                    f"窗口 [{current_session.session_id}] 检查点历史（共 {len(ckpts)} 条 | "
                    f"{'可续跑: ' + resumable.phase if resumable else '无未完成断点'}）："
                )
                for c in ckpts[-10:]:
                    turn_id = c.payload.get("turn_id", "-")
                    nxt = c.payload.get("next_step_index", c.payload.get("final_step", "-"))
                    reason = c.payload.get("reason", "")
                    extra = f" | reason={reason}" if reason else ""
                    print(
                        f"  - [{c.checkpoint_id}] turn={turn_id} | phase={c.phase:<16} | "
                        f"status={c.status:<11} | step={nxt}{extra}"
                    )
                continue

            if cmd == "/resume":
                try:
                    result = app.resume_session(
                        session_id=current_session.session_id,
                        user_id=args.user,
                    )
                except (ValueError, PermissionError) as exc:
                    print(f"[提示] {exc}")
                    continue
                refreshed = app.session_manager.get_session(current_session.session_id)
                if refreshed is not None:
                    current_session = refreshed
                print(f"\n[{current_session.session_id}] Agent (Resumed) > {result.final_answer}")
                print(
                    f"  (status={result.status} | steps={len(result.steps)} | "
                    f"tokens={result.total_usage.total_tokens} | {result.duration_ms:.0f}ms)"
                )
                continue

            if cmd == "/compact":
                changed = app.compact_session(current_session.session_id)
                if changed:
                    print(f"压缩完成！当前摘要：\n{current_session.summary}")
                else:
                    print("当前历史轮次较少，暂无需压缩。")
                continue

            print(f"未知命令: {cmd}，输入 /help 查看所有命令。")
            continue

        # 普通对话输入 -> 调用 AgentApp 执行完整 Agent Loop
        result = app.chat(
            session_id=current_session.session_id,
            user_input=raw,
            user_id=args.user,
        )
        # 刷新本地引用
        refreshed = app.session_manager.get_session(current_session.session_id)
        if refreshed is not None:
            current_session = refreshed

        print(f"\n[{current_session.session_id}] Agent > {result.final_answer}")
        print(
            f"  (status={result.status} | steps={len(result.steps)} | "
            f"tokens={result.total_usage.total_tokens} | {result.duration_ms:.0f}ms"
            f"{' | compacted' if result.compacted else ''})"
        )


if __name__ == "__main__":
    raise SystemExit(run_cli())
