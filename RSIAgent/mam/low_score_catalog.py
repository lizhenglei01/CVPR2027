"""Build a conservative catalog of completed low-score task traces.

The catalog is post-hoc only: official scores select records, while the
classification is based on saved Actor/Verifier-visible evidence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_SELECTION = Path(
    "results/mam_comparisons/mam_t050_evolution_audit_20261012/selection.json"
)


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def completed_attempt(row: dict[str, Any]) -> dict[str, Any] | None:
    attempts = [a for a in row.get("attempts", []) if a.get("status") == "done"]
    if not attempts:
        return None
    # Prefer the run with the most verifier boundaries, then the highest score.
    ranked = []
    for attempt in attempts:
        run = Path(attempt["result"]).parent
        verifier_count = len(list(run.glob("**/verify2*.json")))
        ranked.append((verifier_count, float(attempt.get("score", 0)), attempt))
    return max(ranked, key=lambda item: (item[0], item[1]))[2]


def trace_facts(run: Path) -> dict[str, Any]:
    result = read_json(run / "result.json")
    inspections: list[str] = []
    for path in run.glob("**/verify2*.json"):
        report = read_json(path)
        verdict = report.get("verdict")
        if verdict:
            inspections.append(str(verdict).lower())
    return {
        "status": result.get("status"),
        "iters": result.get("iters"),
        "inspections": sorted(set(inspections)),
        "inspection_count": len(inspections),
        "result_path": str(run / "result.json"),
    }


# These are deliberately conservative labels from already audited evidence.
# Unknown tasks remain unclassified until their trace is reviewed.
AUDITED = {
    "task_010": ("关键字段或内容错误", "candidate", "Repeatedly inferred Receipts Provided=No; field-level reasoning gap."),
    "task_085": ("验证遗漏", "candidate", "PASS report retained a source-context caveat while asserting completion."),
    "task_089": ("验证遗漏", "candidate", "PASS report recorded a probe issue as corrected without independent artifact proof."),
    "task_097": ("目标理解错误", "candidate", "Verifier accepted an interpretation of replacement that may not establish the requested change."),
    "task_103": ("目标理解错误", "candidate", "PASS report chose a geometric interpretation while noting a drawing inconsistency."),
    "task_005": ("关键字段或内容错误", "candidate", "Historical analysis identified a delivery-set mismatch; requires artifact confirmation."),
    "task_049": ("环境或评分器问题", "needs_review", "Asset/evaluator version mismatch was previously identified; do not use as an evolution case yet."),
    "task_058": ("验证遗漏", "candidate", "Repeated verifier/observation mismatch; exact animation behavior remains unconfirmed."),
    "task_050": ("验证遗漏", "candidate", "Multiple WRONG/UNVERIFIED reports, but independent repair attempts are not yet cleanly separated."),
}


def classify(task: str, facts: dict[str, Any]) -> dict[str, str]:
    if task in AUDITED:
        category, status, basis = AUDITED[task]
        return {"category": category, "evidence_status": status, "basis": basis}
    if not facts["inspections"]:
        return {
            "category": "环境或评分器问题",
            "evidence_status": "needs_review",
            "basis": "No verifier boundary in the selected completed trace; inspect execution/termination first.",
        }
    return {
        "category": "待审计",
        "evidence_status": "not_observable_from_saved_trace",
        "basis": "Low score alone does not identify a visible cause; do not infer a failure category yet.",
    }


def build(selection_path: Path) -> dict[str, Any]:
    selection = read_json(selection_path)
    rows = []
    for row in selection.get("inventory", []):
        score = row.get("highest_official_score")
        if not row.get("eligible") or score is None:
            continue
        attempt = completed_attempt(row)
        if attempt is None:
            rows.append({
                "task": row["task"],
                "score": score,
                "trace_status": "no_completed_trace",
                "eligible_for_mam": False,
                "category": "环境或评分器问题",
                "evidence_status": "needs_review",
                "basis": "Only timeout/round-limit evidence is available.",
            })
            continue
        facts = trace_facts(Path(attempt["result"]).parent)
        label = classify(row["task"], facts)
        rows.append({
            "task": row["task"],
            "score": score,
            "selected_run": attempt["result"],
            "trace_status": facts["status"],
            "iters": facts["iters"],
            "inspections": facts["inspections"],
            "eligible_for_mam": label["evidence_status"] == "candidate",
            **label,
        })
    return {
        "title": "OSWorld-V2 low-score failure catalog",
        "threshold": 0.8,
        "selection_source": str(selection_path.resolve()),
        "policy_note": "Scores select records post-hoc only; they are not online evidence.",
        "category_definitions": {
            "目标理解错误": "The saved trace shows a plausible mismatch between the task wording and the chosen interpretation.",
            "关键字段或内容错误": "A visible field, content, or delivery value appears wrong or unsupported.",
            "格式/保存错误": "The visible artifact/package/save representation is the suspected failure surface.",
            "验证遗漏": "The trace contains a caveat, untested property, or verifier blind spot.",
            "环境或评分器问题": "Timeout, infrastructure, asset, or evaluator mismatch must be resolved before agent diagnosis.",
        },
        "records": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(build(args.selection), ensure_ascii=False, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
