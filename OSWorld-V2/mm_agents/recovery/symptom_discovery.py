from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List

from .artifact_graph import (
    build_dependency_graph,
    invert_dependency_graph,
)


# 这些不是 Task080 专用名字，而是常见的“最终结果页”语义提示。
_OUTPUT_SHEET_HINTS = {
    "summary": 5.0,
    "result": 4.5,
    "results": 4.5,
    "output": 4.5,
    "dashboard": 4.5,
    "overview": 4.0,
    "report": 4.0,
    "kpi": 4.0,
    "final": 4.0,
    "chart": 2.5,
}


def _sheet_semantic_score(sheet_name: str) -> float:
    name = sheet_name.lower().replace("_", " ").replace("-", " ")
    score = 0.0
    for token, weight in _OUTPUT_SHEET_HINTS.items():
        if token in name:
            score = max(score, weight)
    return score


def discover_spreadsheet_symptoms(
    wb,
    limit: int = 30,
    per_sheet_limit: int = 10,
) -> List[Dict[str, Any]]:
    """
    自动寻找可能代表“最终结果”的单元格。

    核心原则：
    1. 公式单元格优先；
    2. 越接近依赖图末端，越像最终输出；
    3. Summary / Result / Output 等结果页优先；
    4. 上游依赖越多，越可能是汇总结果；
    5. 不使用任何正确答案、Perfect workbook 或人工指定 C4/B7。
    """

    reverse = build_dependency_graph(wb)       # 当前单元格 -> 上游
    forward = invert_dependency_graph(reverse) # 当前单元格 -> 下游

    candidates: List[Dict[str, Any]] = []

    for target, upstream in reverse.items():
        if "!" not in target:
            continue

        sheet_name, coord = target.split("!", 1)

        try:
            cell = wb[sheet_name][coord]
        except Exception:
            continue

        value = cell.value
        if not (isinstance(value, str) and value.startswith("=")):
            continue

        upstream_count = len(upstream)
        downstream_count = len(forward.get(target, set()))

        # 没有下游依赖，说明它很可能已经是“最终输出”
        sink_bonus = 4.0 if downstream_count == 0 else 0.0

        # 下游越少，越接近依赖链末端
        near_sink_bonus = 2.0 / (1.0 + downstream_count)

        # 上游越多，越像汇总/聚合结果
        aggregation_bonus = math.log1p(upstream_count)

        # Sheet 名称只作为弱先验，不决定最终结果
        semantic_bonus = _sheet_semantic_score(sheet_name)

        score = (
            sink_bonus
            + near_sink_bonus
            + aggregation_bonus
            + semantic_bonus
        )

        candidates.append(
            {
                "artifact": target,
                "sheet": sheet_name,
                "cell": coord,
                "score": round(score, 4),
                "upstream_count": upstream_count,
                "downstream_count": downstream_count,
                "is_sink": downstream_count == 0,
                "formula": value,
            }
        )

    candidates.sort(
        key=lambda x: (
            -x["score"],
            x["downstream_count"],
            -x["upstream_count"],
            x["artifact"],
        )
    )

    # 避免一个大表霸占所有候选
    kept: List[Dict[str, Any]] = []
    per_sheet = defaultdict(int)

    for item in candidates:
        if per_sheet[item["sheet"]] >= per_sheet_limit:
            continue

        kept.append(item)
        per_sheet[item["sheet"]] += 1

        if len(kept) >= limit:
            break

    for rank, item in enumerate(kept, 1):
        item["rank"] = rank

    return kept
