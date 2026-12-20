"""
轻量级真实 LLM 连通性自检脚本（严禁输出或记录 API Key）。

运行方式（在 mini-agent 根目录执行）：
    python benchmarks/probe_llm.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mini_agent.llm.openai_client import OpenAICompatibleClient  # noqa: E402
from mini_agent.tools.builtin import create_default_tool_registry  # noqa: E402


def main() -> int:
    try:
        client = OpenAICompatibleClient.from_env(_ROOT / ".env")
    except Exception as exc:  # noqa: BLE001
        print(f"[CONFIG_ERROR] {type(exc).__name__}: {exc}")
        return 1

    print(f"Base URL : {client.base_url}")
    print(f"Model    : {client.model}")
    print(f"API Key  : configured (len={len(client.api_key)}, masked)")

    # 1. 基础纯文本响应测试
    t0 = time.perf_counter()
    try:
        r1 = client.chat(
            messages=[{"role": "user", "content": "请仅回复两个字：正常"}],
            tools=None,
            temperature=0.0,
            session_id="probe_live_session_01",
        )
        print(
            f"[TEXT_OK] latency={(time.perf_counter() - t0) * 1000:.0f}ms | "
            f"finish={r1.finish_reason} | tokens={r1.usage.total_tokens} | content={r1.content!r}"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[TEXT_FAIL] {type(exc).__name__}: {exc}")
        return 2

    # 2. 原生 Function Calling 工具调用测试
    tools = create_default_tool_registry().get_openai_schemas()
    t1 = time.perf_counter()
    try:
        r2 = client.chat(
            messages=[{"role": "user", "content": "请调用 calculator 工具计算 37 * 43"}],
            tools=tools,
            temperature=0.0,
            session_id="probe_live_session_02",
        )
        called = [(tc.name, tc.arguments) for tc in r2.tool_calls]
        print(
            f"[TOOL_OK] latency={(time.perf_counter() - t1) * 1000:.0f}ms | "
            f"finish={r2.finish_reason} | tokens={r2.usage.total_tokens} | tool_calls={called}"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[TOOL_FAIL] {type(exc).__name__}: {exc}")
        return 3

    # 3. 流式 SSE TTFA / TTFT / TTFC 测试
    try:
        r3, metrics = client.chat_stream(
            messages=[{"role": "user", "content": "用一句话介绍什么是 Agent Harness。"}],
            tools=None,
            temperature=0.1,
            session_id="probe_live_session_03",
            on_ack=lambda _: None,
        )
        print(
            f"[STREAM_OK] finish={r3.finish_reason} | metrics={metrics.to_dict()} | "
            f"preview={r3.content[:50]!r}"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[STREAM_FAIL] {type(exc).__name__}: {exc}")
        return 4

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
