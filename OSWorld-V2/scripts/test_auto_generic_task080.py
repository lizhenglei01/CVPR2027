from __future__ import annotations

import os
import sys
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mm_agents.recovery.artifact_graph import build_dependency_graph
from mm_agents.recovery.multi_symptom import trace_ancestors_multi
from mm_agents.recovery.semantic import rank_semantic_constraints
from mm_agents.recovery.symptom_discovery import discover_spreadsheet_symptoms
from mm_agents.recovery.constraint_mapper import discover_tabular_constraints
from mm_agents.recovery.task080 import _read_pdf_constraints


XLSX = ROOT / "agent_test_assets/task_080/FY26_GTM_Planning_Model_Broken.xlsx"
PDF = ROOT / "agent_test_assets/task_080/GTM_Operating_Model_Change_Memo.pdf"


def main():
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set")

    wb = load_workbook(XLSX, data_only=False)

    # 1. 自动找最终结果
    outputs = discover_spreadsheet_symptoms(
        wb,
        limit=10,
        per_sheet_limit=10,
    )
    symptoms = [x["artifact"] for x in outputs]

    print("===== 自动最终结果 =====")
    for x in outputs:
        print(x["rank"], x["artifact"])

    # 2. 自动反查
    reverse = build_dependency_graph(wb)
    trace = trace_ancestors_multi(reverse, symptoms)

    # 3. PDF读取语义事实
    roles = _read_pdf_constraints(
        PDF.read_bytes(),
        api_key=api_key,
        base_url="https://api.deepseek.com",
        model="deepseek-v4-flash-vision-exp",
    )

    # 4. 自动扫描整个Excel，不知道Role_Assumptions
    constraints = discover_tabular_constraints(
        wb,
        roles,
    )

    print()
    print("发现跨文档约束数 =", len(constraints))

    # 5. 只保留真正位于最终结果上游、且与PDF不一致的内容
    candidates = rank_semantic_constraints(
        wb,
        trace["distances"],
        constraints,
    )

    for x in candidates:
        x["support"] = trace["support"].get(x["artifact"], 0)

    candidates.sort(
        key=lambda x: (
            -x["discrepancy"],
            -x["support"],
            x["distance"],
            -x.get("mapping_score", 0),
            x["artifact"],
        )
    )

    print()
    print("===== 自动根因排名 =====")

    for i, x in enumerate(candidates[:20], 1):
        print(
            f"RANK {i:02d} "
            f"{x['artifact']} "
            f"actual={x['actual']} "
            f"expected={x['expected']} "
            f"support={x['support']} "
            f"distance={x['distance']} "
            f"map={x.get('mapping_score', 0):.3f}"
        )

    print()
    print(
        "ROOT PREDICTION =",
        candidates[0]["artifact"] if candidates else "NONE"
    )


if __name__ == "__main__":
    main()
