"""Small deterministic tests for task-independent recovery components."""

from openpyxl import Workbook

from mm_agents.recovery.artifact_graph import build_dependency_graph, trace_ancestors
from mm_agents.recovery.semantic import rank_semantic_constraints


def main() -> None:
    wb = Workbook()
    source = wb.active
    source.title = "Source"
    source["A1"] = "approved"
    source["B1"] = 0.55
    derived = wb.create_sheet("Derived")
    derived["A1"] = "=Source!B1"
    symptom = wb.create_sheet("Summary")
    symptom["A1"] = "=Derived!A1"

    reverse = build_dependency_graph(wb)
    distances = trace_ancestors(reverse, "Summary!A1")
    assert distances["Source!B1"] == 2

    candidates = rank_semantic_constraints(
        wb,
        distances,
        [
            {"artifact": "Source!B1", "expected": 0.55},
            {"artifact": "Source!A1", "expected": "APPROVED", "kind": "text"},
        ],
    )
    assert candidates == []

    wb["Source"]["B1"] = 0.605
    candidates = rank_semantic_constraints(
        wb, distances, [{"artifact": "Source!B1", "expected": 0.55, "field": "ramp"}]
    )
    assert candidates[0]["artifact"] == "Source!B1"
    assert candidates[0]["actual"] == 0.605
    assert candidates[0]["field"] == "ramp"
    print("artifact recovery component tests: PASS")


if __name__ == "__main__":
    main()
