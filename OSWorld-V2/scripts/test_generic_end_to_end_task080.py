from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mm_agents.recovery.artifact_graph import build_dependency_graph
from mm_agents.recovery.multi_symptom import trace_ancestors_multi
from mm_agents.recovery.symptom_discovery import discover_spreadsheet_symptoms
from mm_agents.recovery.document_facts import extract_document_facts
from mm_agents.recovery.constraint_mapper import discover_tabular_constraints
from mm_agents.recovery.semantic import rank_semantic_constraints


XLSX = ROOT / "task080_value_faults/C4_value_only/fault.xlsx"
PDF = ROOT / "agent_test_assets/task_080/GTM_Operating_Model_Change_Memo.pdf"
CACHE = ROOT / "cache/task080_generic_document_facts.json"


def facts_to_rules(facts):
    """
    把通用的:
        entity + field + normalized_value
    合并成自动表格匹配器能使用的实体记录。

    不知道Role_Assumptions，不知道ramp/quota字段。
    """
    grouped = defaultdict(dict)

    for fact in facts:
        entity = str(fact.get("entity", "")).strip()
        field = str(fact.get("field", "")).strip()

        if not entity or not field:
            continue

        grouped[entity]["entity"] = entity

        value = fact.get(
            "normalized_value",
            fact.get("value"),
        )

        # 相同实体/字段保留第一次明确事实
        if field not in grouped[entity]:
            grouped[entity][field] = value

    return list(grouped.values())


def main():
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set")

    wb = load_workbook(XLSX, data_only=False)

    # 1. 自动发现最终结果，不知道Summary!B7
    outputs = discover_spreadsheet_symptoms(
        wb,
        limit=10,
        per_sheet_limit=10,
    )

    symptoms = [x["artifact"] for x in outputs]

    print("===== 自动最终结果 =====")
    for x in outputs:
        print(
            f"RANK {x['rank']:02d} "
            f"{x['artifact']}"
        )

    # 2. 自动联合反查依赖
    reverse = build_dependency_graph(wb)
    trace = trace_ancestors_multi(
        reverse,
        symptoms,
    )

    print()
    print("联合上游节点数 =", len(trace["distances"]))

    # 3. 通用PDF事实提取；缓存避免重复花API
    if CACHE.exists():
        facts = json.loads(
            CACHE.read_text(encoding="utf-8")
        )
        print("PDF FACTS = CACHE")
    else:
        facts = extract_document_facts(
            PDF.read_bytes(),
            api_key=api_key,
            base_url="https://api.deepseek.com",
            model="deepseek-v4-flash-vision-exp",
        )

        CACHE.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        CACHE.write_text(
            json.dumps(
                facts,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print("PDF FACTS = LIVE")

    print("PDF事实数 =", len(facts))

    # 4. 不知道Role_Assumptions，自动扫描整个workbook
    rules = facts_to_rules(facts)

    constraints = discover_tabular_constraints(
        wb,
        rules,
        role_key="entity",
    )

    print("自动映射约束数 =", len(constraints))

    # 5. 只检查真正位于最终结果上游的跨文档冲突
    candidates = rank_semantic_constraints(
        wb,
        trace["distances"],
        constraints,
    )

    for x in candidates:
        x["support"] = trace["support"].get(
            x["artifact"],
            0,
        )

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
    print("===== 完全通用根因排名 =====")

    for i, x in enumerate(candidates[:20], 1):
        print(
            f"RANK {i:02d} "
            f"{x['artifact']} "
            f"actual={x['actual']!r} "
            f"expected={x['expected']!r} "
            f"support={x['support']} "
            f"distance={x['distance']} "
            f"map={x.get('mapping_score', 0):.3f}"
        )

    print()
    print(
        "ROOT PREDICTION =",
        candidates[0]["artifact"]
        if candidates else "NONE",
    )


if __name__ == "__main__":
    main()
