"""Formula-semantic anomaly detection and repair proposal generation."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Dict, List

from openpyxl.formula.translate import Translator
from openpyxl.utils import column_index_from_string
from openpyxl.utils.cell import get_column_letter, range_boundaries
from openpyxl import load_workbook

from .artifact_graph import (
    build_dependency_graph,
    invert_dependency_graph,
    trace_ancestors,
    trace_descendants,
)

REF_RE = re.compile(
    r"(?:(?:'([^']+)'|([A-Za-z0-9_ ]+))!)?"
    r"(\$?[A-Z]{1,3}\$?\d+)"
    r"(?::(\$?[A-Z]{1,3}\$?\d+))?"
)
RANGE_REF_RE = re.compile(
    r"(?:(?:'([^']+)'|([A-Za-z0-9_ ]+))!)?"
    r"(\$?[A-Z]{1,3}\$?\d+):(\$?[A-Z]{1,3}\$?\d+)"
)
CELL_RE = re.compile(r"(\$?)([A-Z]{1,3})(\$?)(\d+)")


def _normalize_ref(ref: str, row: int, col: int) -> str:
    match = CELL_RE.fullmatch(ref)
    if not match:
        return ref
    abs_col, letters, abs_row, row_text = match.groups()
    col_idx, row_idx = column_index_from_string(letters), int(row_text)
    col_part = f"CABS{col_idx}" if abs_col else f"C[{col_idx - col:+d}]"
    row_part = f"RABS{row_idx}" if abs_row else f"R[{row_idx - row:+d}]"
    return row_part + col_part


def formula_signature(cell: Any) -> str:
    formula = cell.value

    def replace(match: re.Match[str]) -> str:
        qsheet, psheet, start, end = match.groups()
        prefix = f"{qsheet or psheet}!" if (qsheet or psheet) else ""
        left = _normalize_ref(start, cell.row, cell.column)
        if end:
            left += ":" + _normalize_ref(end, cell.row, cell.column)
        return prefix + left

    return REF_RE.sub(replace, formula)


def _majority_formula(groups, target_signature: str):
    for cell, signature in groups:
        if signature == target_signature:
            return cell
    return None


def _range_consensus_anomalies(wb, forward):
    """Find small aggregation-range boundary drifts.

    Formula-template consensus misses a singleton such as Summary!B5 because
    that cell has no row/column peer with the same formula shape.  Repeated
    source ranges elsewhere in the workbook provide an independent structural
    signal.  This detector only proposes a repair when the same source sheet
    and columns have a stable boundary consensus and the drift is at most two
    rows.
    """
    occurrences = []
    counts = defaultdict(Counter)
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                formula = cell.value
                if not isinstance(formula, str) or not formula.startswith("="):
                    continue
                for match in RANGE_REF_RE.finditer(formula):
                    quoted, plain, start, end = match.groups()
                    source = (quoted or plain or "").strip()
                    if source not in wb.sheetnames:
                        continue
                    start_match = CELL_RE.fullmatch(start)
                    end_match = CELL_RE.fullmatch(end)
                    if not start_match or not end_match:
                        continue
                    start_col = start_match.group(2)
                    end_col = end_match.group(2)
                    start_row = int(start_match.group(4))
                    end_row = int(end_match.group(4))
                    key = (source, start_col, end_col)
                    boundary = (start_row, end_row)
                    counts[key][boundary] += 1
                    occurrences.append((ws, cell, formula, match, key, boundary))

    candidates = []
    for ws, cell, formula, match, key, actual in occurrences:
        boundary_counts = counts[key]
        normal, support = boundary_counts.most_common(1)[0]
        total = sum(boundary_counts.values())
        if actual == normal or support / total < 0.70:
            continue
        delta = abs(actual[0] - normal[0]) + abs(actual[1] - normal[1])
        if delta > 2:
            continue

        start_match = CELL_RE.fullmatch(match.group(3))
        end_match = CELL_RE.fullmatch(match.group(4))
        if not start_match or not end_match:
            continue
        start, end = match.group(3), match.group(4)
        start_abs_col = "$" if start.startswith("$") else ""
        end_abs_col = "$" if end.startswith("$") else ""
        start_abs_row = "$" if "$" in start[start.find(start_match.group(2)) + len(start_match.group(2)): ] else ""
        end_abs_row = "$" if "$" in end[end.find(end_match.group(2)) + len(end_match.group(2)): ] else ""
        # Preserve absolute markers and sheet quoting while changing only the
        # consensus row boundaries.
        expected_start = f"{start_abs_col}{start_match.group(2)}{start_abs_row}{normal[0]}"
        expected_end = f"{end_abs_col}{end_match.group(2)}{end_abs_row}{normal[1]}"
        expected_formula = formula[:match.start(3)] + expected_start + ":" + expected_end + formula[match.end(4):]
        artifact = f"{ws.title}!{cell.coordinate}"
        downstream = trace_descendants(forward, artifact)
        candidates.append({
            "artifact": artifact,
            "formula": formula,
            "expected_formula": expected_formula,
            "template_support": f"{support}/{total}",
            "template_ratio": support / total,
            "downstream": len(downstream),
            "score": (support / total) * (1.0 + __import__("math").log1p(len(downstream))),
            "signal": "range_consensus",
            "source_range": f"{key[0]}!{start}:{end}",
            "normal_boundary": normal,
        })
    return candidates


def rank_formula_anomalies(
    workbook_bytes: bytes, *, symptom: str | None = None
) -> List[Dict[str, Any]]:
    """Find outlier formulas in repeated row/column templates.

    The workbook is read only.  Candidate ranking uses only structural
    consensus and the number of downstream artifacts, never a perfect file or
    ground-truth metadata.
    """
    import io

    wb = load_workbook(io.BytesIO(workbook_bytes), data_only=False)
    reverse = build_dependency_graph(wb)
    forward = invert_dependency_graph(reverse)
    symptom_ancestors = None
    if symptom:
        symptom_ancestors = set(trace_ancestors(reverse, symptom))
        symptom_ancestors.add(symptom)
    groups = defaultdict(list)
    formulas = {}
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                if not isinstance(cell.value, str) or not cell.value.startswith("="):
                    continue
                artifact = f"{ws.title}!{cell.coordinate}"
                signature = formula_signature(cell)
                groups[(ws.title, cell.column)].append((cell, signature))
                formulas[artifact] = cell.value

    candidates = []
    for (sheet, column), items in groups.items():
        if len(items) < 4:
            continue
        counts = Counter(signature for _, signature in items)
        normal_signature, support = counts.most_common(1)[0]
        ratio = support / len(items)
        if ratio < 0.60:
            continue
        for cell, signature in items:
            if signature == normal_signature:
                continue
            artifact = f"{sheet}!{cell.coordinate}"
            if symptom_ancestors is not None and artifact not in symptom_ancestors:
                continue
            downstream = trace_descendants(forward, artifact)
            peer = _majority_formula(items, normal_signature)
            expected_formula = None
            if peer is not None:
                try:
                    expected_formula = Translator(
                        peer.value, origin=peer.coordinate
                    ).translate_formula(cell.coordinate)
                except Exception:
                    expected_formula = None
            candidates.append({
                "artifact": artifact,
                "formula": cell.value,
                "expected_formula": expected_formula,
                "template_support": f"{support}/{len(items)}",
                "template_ratio": ratio,
                "downstream": len(downstream),
                "score": ratio * (1.0 + __import__("math").log1p(len(downstream))),
                "signature": signature,
                "normal_signature": normal_signature,
            })
    range_candidates = _range_consensus_anomalies(wb, forward)
    if symptom_ancestors is not None:
        range_candidates = [
            item for item in range_candidates
            if item["artifact"] in symptom_ancestors
        ]
    candidates.extend(range_candidates)
    # A formula can produce both a template and a range signal.  Keep the
    # stronger proposal so downstream ranking remains deterministic.
    deduped = {}
    for candidate in candidates:
        artifact = candidate["artifact"]
        if artifact not in deduped or candidate["score"] > deduped[artifact]["score"]:
            deduped[artifact] = candidate
    candidates = list(deduped.values())
    candidates.sort(key=lambda item: (-item["score"], item["artifact"]))
    return candidates


def analyze_formula_artifact(
    workbook_bytes: bytes, *, symptom: str | None = None
) -> Dict[str, Any]:
    candidates = rank_formula_anomalies(workbook_bytes, symptom=symptom)
    return {
        "symptom": symptom,
        "candidates": candidates,
        "root_cause": candidates[0] if candidates else None,
        "runtime_oracle_used": False,
        "runtime_workbook_write": False,
    }
