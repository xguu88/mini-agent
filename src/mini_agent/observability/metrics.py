"""
延迟指标与性能统计模块（严格区分 TTFA / TTFT / TTFC，呼应模块一 题 1）。

三项关键指标定义：
- TTFA (Time To First Ack): 系统向用户发出首次有效进度反馈的时间（如“正在解析文档”），
  改善体感，但不能混同为模型真实 TTFT；
- TTFT (Time To First Token): 推理模型吐出首个内容 Token 的真实时间；
- TTFC (Time To Final Completion): 整次 Run 生成完毕并返回最终答案的总耗时。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class LatencyMetrics:
    """单次请求的端到端延迟拆解。"""

    ttfa_ms: float | None = None  # 首次进度反馈延迟
    ttft_ms: float | None = None  # 模型首 Token 延迟
    ttfc_ms: float = 0.0  # 完整完成耗时
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ttfa_ms": round(self.ttfa_ms, 2) if self.ttfa_ms is not None else None,
            "ttft_ms": round(self.ttft_ms, 2) if self.ttft_ms is not None else None,
            "ttfc_ms": round(self.ttfc_ms, 2),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


def percentile(values: list[float], p: float) -> float:
    """计算百分位数（如 P50 / P95），零第三方依赖。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int((len(ordered) - 1) * p)))
    return round(ordered[idx], 2)
