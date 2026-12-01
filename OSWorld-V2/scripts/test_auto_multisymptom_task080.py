from __future__ import annotations

import os
import sys
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mm_agents.recovery.artifact_graph import build_dependency_graph
from mm_agents.recovery.multi_symptom import trace_ancestors_multi
from mm_agents.recovery.semantic import rank_semantic_constraints
from mm_agents.recovery.symptom_discovery import discover_spreadsheet_symptoms
from mm_agents.recovery.task080 import _read_pdf_constraints


XLSX = ROOT / "agent_test_assets/task_080/FY26_GTM_Planning_Model_Broken.xlsx"
PDF = ROOT / "agent_test_assets/task_080/GTM_Operating_Model_Change_Memo.pdf"


def build_constraints(wb, roles):
    ws = wb["Role_Assumptions"]

    headers = {
        str(ws.cell(3, c).value).strip().casefold(): get_column_letter(c)
        for c in range(1, ws.max_column + 1)
        if ws.cell(3, c).value is not None
    }

    fields = {
        "annual_quota": headers.get("annual quota", "B"),
        "ramp": headers.get("ramp factor", "C"),
        "productivity": headers.get("productivity", "D"),
        "quota_carrying": headers.get("quota carrying?", "E"),
    }

    role_rows = {
        str(ws.cell(r, 1).value).strip().casefold(): r
        for r in range(4, ws.max_row + 1)
        if ws.cell(r, 1).value is not None
    }

    constraints = []

    for rule in roles:
        role = str(rule.get("role", "")).strip()
        row = role_rows.get(role.casefold())

        if row is None:
            continue

        for field, col in fields.items():
            expected = rule.get(field)

            if expected is None:
                continue

            constraints.append({
                "artifact": f"Role_Assumptions!{col}{row}",
                "expected": expected,
                "kind": "text" if field == "quota_carrying" else "numeric",
                "role": role,
                "field": field,
            })

    return constraints


def main():
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set")

    wb = load_workbook(XLSX, data_only=False)

    # 1. 自动发现最终结果，不知道B7
    outputs = discover_spreadsheet_symptoms(
        wb,
        limit=10,
        per_sheet_limit=10,
    )

    symptoms = [x["artifact"] for x in outputs]

    print("===== 自动最终结果候选 =====")
    for x in outputs:
        print(
            f"RANK {x['rank']:02d} "
            f"{x['artifact']} "
            f"score={x['score']}"
        )

    # 2. 多个最终结果一起往上游反查
    reverse = build_dependency_graph(wb)
    trace = trace_ancestors_multi(reverse, symptoms)

    print()
    print("联合上游节点数 =", len(trace["distances"]))

    # 3. PDF提取业务约束
    roles = _read_pdf_constraints(
        PDF.read_bytes(),
        api_key=api_key,
        base_url="https://api.deepseek.com",
        model="deepseek-v4-flash-vision-exp",
    )

    constraints = build_constraints(wb, roles)

    # 4. 只检查这些最终结果真正能追到的上游
    candidates = rank_semantic_constraints(
        wb,
        trace["distances"],
        constraints,
    )

    for x in candidates:
        artifact = x["artifact"]
        x["support"] = trace["support"].get(artifact, 0)

    candidates.sort(
        key=lambda x: (
            -x["discrepancy"],
            -x["support"],
            x["distance"],
            x["artifact"],
        )
    )

    print()
    print("===== 自动语义根因排名 =====")

    for i, x in enumerate(candidates[:20], 1):
        print(
            f"RANK {i:02d} "
            f"{x['artifact']} "
            f"actual={x['actual']} "
            f"expected={x['expected']} "
            f"support={x['support']} "
            f"distance={x['distance']}"
        )

    print()
    print(
        "ROOT PREDICTION =",
        candidates[0]["artifact"] if candidates else "NONE"
    )


if __name__ == "__main__":
    main()
