"""
针对测评报告中待验证优化方案的三项真实 LLM 可行性验证实验脚本：
- V1：Tool Affordance（SearchTool 附带小知识库目录）能否进一步收敛重复空搜次数与耗时
- V2：可选语义 Memory 抽取（Rule-only vs Hybrid LLM Extractor）对 5 条隐晦/负例陈述的精准率、召回率与延迟/Token 代价对照
- V3：6 个高风险核心场景的 `pass^3`（连续 3 轮全过）稳定性压测，排查间歇性模型抖动

运行方式（需本地 .env 已配置真实 API Key，严禁输出密钥）：
    python benchmarks/run_solution_verify.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from benchmarks.run_live_eval import (  # noqa: E402
    case_e03_weather_conditional_todo_true,
    case_e04_weather_conditional_todo_false,
    case_e05_search_and_summarize,
    case_e11_memory_governance_and_style_recall,
    case_e12_memory_safe_forget,
    case_e15_example_text_safety,
)
from mini_agent.app import AgentApp  # noqa: E402
from mini_agent.llm.openai_client import OpenAICompatibleClient  # noqa: E402


def verify_v1_search_affordance(client: OpenAICompatibleClient, rounds: int = 3) -> dict[str, Any]:
    """V1：在 SearchTool 增加 other_available_titles 后，连续 3 轮实测 E05 搜索次数、耗时与 Token。"""
    runs = []
    for idx in range(rounds):
        r = case_e05_search_and_summarize(client)
        search_cnt = sum(1 for t in r.tool_trace if t["tool"] == "search")
        runs.append(
            {
                "round": idx + 1,
                "passed": r.passed,
                "search_calls": search_cnt,
                "latency_ms": r.latency_ms,
                "tokens": r.total_tokens,
            }
        )
    avg_calls = round(sum(x["search_calls"] for x in runs) / len(runs), 2)
    avg_ms = round(sum(x["latency_ms"] for x in runs) / len(runs), 1)
    avg_tok = round(sum(x["tokens"] for x in runs) / len(runs), 1)
    return {
        "feasible": all(x["passed"] for x in runs) and avg_calls <= 2.0,
        "avg_search_calls": avg_calls,
        "avg_latency_ms": avg_ms,
        "avg_tokens": avg_tok,
        "rounds": runs,
    }


def verify_v2_implicit_memory_extraction(client: OpenAICompatibleClient) -> dict[str, Any]:
    """V2：对照纯规则模式 vs 混合语义抽取模式在 5 条隐晦偏好/负例上的召回率、精准率与开销。"""
    samples = [
        ("S1_implicit_style", "平时看技术方案我习惯先看结论再看细节，别整长篇大论。", True, "pref:response_style"),
        ("S2_implicit_project", "最近我在负责广州电商中台的支付网关改造项目。", True, "profile:project"),
        ("S3_style_override", "之后代码评审意见直接给风险点和改法就行，三行以内搞定。", True, "pref:response_style"),
        ("S4_chitchat_neg", "今天中午吃了一碗牛肉面，味道还挺香的。", False, None),
        ("S5_question_neg", "我平时看方案习惯先看什么？", False, None),
    ]

    def _run_mode(enable_llm_extract: bool) -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as tmp:
            app = AgentApp(
                llm=client,
                data_dir=Path(tmp),
                temperature=0.0,
                enable_llm_memory_extract=enable_llm_extract,
            )
            t0 = time.perf_counter()
            tp = fp = tn = fn = 0
            details = []
            for idx, (sid_tag, text, should_store, expected_key) in enumerate(samples, 1):
                before_ids = {m.id for m in app.memory_manager.list_memories(session_id="v2_mem")}
                r = app.chat("v2_mem", text)
                after_list = app.memory_manager.list_memories(session_id="v2_mem")
                new_items = [m for m in after_list if m.id not in before_ids]
                did_store = len(new_items) > 0
                if should_store and did_store:
                    tp += 1
                elif should_store and not did_store:
                    fn += 1
                elif not should_store and did_store:
                    fp += 1
                else:
                    tn += 1
                details.append(
                    {
                        "id": sid_tag,
                        "should_store": should_store,
                        "did_store": did_store,
                        "expected_key": expected_key,
                        "actual_keys": [m.fact_key for m in new_items],
                        "stored_summaries": [m.content for m in new_items],
                        "turn_latency_ms": round(r.duration_ms, 1),
                    }
                )
            final_mems = [m.to_dict() for m in app.memory_manager.list_memories(session_id="v2_mem")]
            total_ms = round((time.perf_counter() - t0) * 1000, 1)
            recall = tp / max(1, tp + fn)
            precision = tp / max(1, tp + fp)
            return {
                "enable_llm_memory_extract": enable_llm_extract,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "recall": f"{recall * 100:.1f}%",
                "precision": f"{precision * 100:.1f}%",
                "total_ms": total_ms,
                "final_memory_count": len(final_mems),
                "final_memories": final_mems,
                "details": details,
            }

    rule_only = _run_mode(False)
    hybrid = _run_mode(True)
    return {
        "rule_only": rule_only,
        "hybrid_llm_extract": hybrid,
        "extra_latency_ms": round(hybrid["total_ms"] - rule_only["total_ms"], 1),
    }


def verify_v3_pass_pow_3(client: OpenAICompatibleClient, k: int = 3) -> dict[str, Any]:
    """V3：对 6 个高风险写/边界场景跑 pass^3（每项连续 3 轮独立测试），区分 pass@3 与 pass^3。"""
    suite = [
        ("E03", case_e03_weather_conditional_todo_true),
        ("E04", case_e04_weather_conditional_todo_false),
        ("E05", case_e05_search_and_summarize),
        ("E11", case_e11_memory_governance_and_style_recall),
        ("E12", case_e12_memory_safe_forget),
        ("E15", case_e15_example_text_safety),
    ]
    report_items = []
    for cid, fn in suite:
        passes = []
        failures = []
        latencies = []
        for r_idx in range(k):
            res = fn(client)
            passes.append(res.passed)
            latencies.append(res.latency_ms)
            if not res.passed:
                failures.append({"round": r_idx + 1, "reasons": res.failure_reasons})
        report_items.append(
            {
                "case_id": cid,
                "passed_rounds": sum(passes),
                "total_rounds": k,
                "pass_at_k": any(passes),
                "pass_pow_k": all(passes),
                "avg_latency_ms": round(sum(latencies) / k, 1),
                "failures": failures,
            }
        )
    return {
        "k": k,
        "cases_pass_at_k": sum(1 for x in report_items if x["pass_at_k"]),
        "cases_pass_pow_k": sum(1 for x in report_items if x["pass_pow_k"]),
        "total_cases": len(report_items),
        "items": report_items,
    }


def main() -> int:
    client = OpenAICompatibleClient.from_env(_ROOT / ".env")
    # 快速网络预检
    try:
        OpenAICompatibleClient(
            api_key=client.api_key,
            base_url=client.base_url,
            model=client.model,
            timeout=10.0,
            max_retries=0,
        ).chat(messages=[{"role": "user", "content": "hi"}], temperature=0.0, session_id="verify_preflight")
    except Exception as exc:  # noqa: BLE001
        print(f"[PREFLIGHT_FAIL] {type(exc).__name__}: {exc}")
        return 2

    print(f"=== 开始运行 Badcase 优化方案可行性验证 | Model={client.model} ===")
    v1 = verify_v1_search_affordance(client, rounds=3)
    print(f"[V1 Search Affordance] avg_calls={v1['avg_search_calls']} | avg_ms={v1['avg_latency_ms']} | avg_tok={v1['avg_tokens']}")

    v2 = verify_v2_implicit_memory_extraction(client)
    print(
        f"[V2 Implicit Memory] rule_only recall={v2['rule_only']['recall']} (fp={v2['rule_only']['fp']}) vs "
        f"hybrid recall={v2['hybrid_llm_extract']['recall']} precision={v2['hybrid_llm_extract']['precision']} "
        f"(extra_ms={v2['extra_latency_ms']}ms)"
    )

    v3 = verify_v3_pass_pow_3(client, k=3)
    print(
        f"[V3 pass^3 Stability] pass@3={v3['cases_pass_at_k']}/{v3['total_cases']} | "
        f"pass^3={v3['cases_pass_pow_k']}/{v3['total_cases']}"
    )
    for item in v3["items"]:
        print(
            f"  - {item['case_id']}: {item['passed_rounds']}/{item['total_rounds']} "
            f"(pass^3={item['pass_pow_k']}, avg={item['avg_latency_ms']}ms)"
            + (f" failures={item['failures']}" if item["failures"] else "")
        )

    out = {"model": client.model, "v1_search_affordance": v1, "v2_implicit_memory": v2, "v3_pass_pow_3": v3}
    out_path = _ROOT / "docs" / "solution_verify_results.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== 验证明细已写入 {out_path} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
