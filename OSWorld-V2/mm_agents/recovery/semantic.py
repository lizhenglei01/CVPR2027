"""Generic semantic constraint checks over an artifact dependency subgraph."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List


def _equal(actual: Any, expected: Any, kind: str = "numeric") -> bool:
    if kind == "text":
        return str(actual).strip().casefold() == str(expected).strip().casefold()
    try:
        return abs(float(actual) - float(expected)) <= 1e-8
    except (TypeError, ValueError):
        return actual == expected


def _relative_discrepancy(actual: Any, expected: Any) -> float:
    try:
        return abs(float(actual) - float(expected)) / (abs(float(expected)) + 1e-12)
    except (TypeError, ValueError):
        return 1.0 if actual != expected else 0.0


def rank_semantic_constraints(
    workbook: Any,
    distances: Dict[str, int],
    constraints: Iterable[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Rank mismatching constrained artifacts reachable from a symptom.

    Each constraint must contain ``artifact`` and ``expected`` and may carry
    arbitrary metadata (for example role/field/source).  The workbook is only
    read.  Candidates are ranked by semantic discrepancy first, then shortest
    dependency distance, then artifact name for deterministic ties.
    """
    candidates: List[Dict[str, Any]] = []
    for constraint in constraints:
        artifact = str(constraint["artifact"])
        if artifact not in distances:
            continue
        sheet, cell = artifact.split("!", 1)
        actual = workbook[sheet][cell].value
        expected = constraint.get("expected")
        kind = str(constraint.get("kind", "numeric"))
        if _equal(actual, expected, kind):
            continue
        candidate = dict(constraint)
        candidate.update(
            {
                "sheet": sheet,
                "cell": cell,
                "actual": actual,
                "distance": distances[artifact],
                "discrepancy": _relative_discrepancy(actual, expected),
            }
        )
        candidates.append(candidate)
    candidates.sort(
        key=lambda item: (-item["discrepancy"], item["distance"], item["artifact"])
    )
    return candidates
