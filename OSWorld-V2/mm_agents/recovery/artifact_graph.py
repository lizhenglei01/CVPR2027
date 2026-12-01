"""Generic spreadsheet artifact dependency graph construction.

The graph is deliberately independent of a task's semantic checker.  It
records target-cell -> exact upstream-cell edges, expanding ordinary ranges
and resolving the selected row of exact-match VLOOKUPs against the current
workbook.  Consumers can then trace an observed downstream symptom back to a
minimal upstream candidate set.
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from typing import Any, Dict, Iterable, Optional, Tuple

from openpyxl.utils.cell import get_column_letter, range_boundaries


VLOOKUP_RE = re.compile(
    r"VLOOKUP\(\s*"
    r"(?P<lookup>(?:(?:'[^']+'|[A-Za-z0-9_ ]+)!\s*)?\$?[A-Z]{1,3}\$?\d+)"
    r"\s*,\s*(?:(?:'(?P<qsheet>[^']+)'|(?P<sheet>[A-Za-z0-9_ ]+))!)"
    r"(?P<table>\$?[A-Z]{1,3}\$?\d+:\$?[A-Z]{1,3}\$?\d+)"
    r"\s*,\s*(?P<index>\d+)\s*,\s*(?:FALSE|0)\s*\)",
    re.IGNORECASE,
)
REF_RE = re.compile(
    r"(?:(?:'([^']+)'|([A-Za-z0-9_ ]+))!)?"
    r"(\$?[A-Z]{1,3}\$?\d+)"
    r"(?::(\$?[A-Z]{1,3}\$?\d+))?"
)


def _clean(value: str) -> str:
    return value.replace("$", "").strip()


def _parse_ref(token: str, current_sheet: str) -> Tuple[str, str]:
    token = token.strip()
    if "!" in token:
        sheet, coord = token.rsplit("!", 1)
        return sheet.strip("' "), _clean(coord)
    return current_sheet, _clean(token)


def _expand(sheet: str, start: str, end: Optional[str]) -> Iterable[str]:
    start = _clean(start)
    if not end:
        yield f"{sheet}!{start}"
        return
    min_col, min_row, max_col, max_row = range_boundaries(f"{start}:{_clean(end)}")
    for row in range(min_row, max_row + 1):
        for col in range(min_col, max_col + 1):
            yield f"{sheet}!{get_column_letter(col)}{row}"


def _same_value(left: Any, right: Any) -> bool:
    if isinstance(left, str) and isinstance(right, str):
        return left.strip().casefold() == right.strip().casefold()
    return left == right


def build_dependency_graph(wb) -> Dict[str, set[str]]:
    """Return target artifact -> exact upstream artifact edges."""
    reverse: Dict[str, set[str]] = defaultdict(set)
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                formula = cell.value
                if not isinstance(formula, str) or not formula.startswith("="):
                    continue
                target = f"{ws.title}!{cell.coordinate}"
                for match in VLOOKUP_RE.finditer(formula):
                    lookup_sheet, lookup_coord = _parse_ref(match.group("lookup"), ws.title)
                    reverse[target].add(f"{lookup_sheet}!{lookup_coord}")
                    lookup_value = wb[lookup_sheet][lookup_coord].value
                    table_sheet = (match.group("qsheet") or match.group("sheet")).strip()
                    first, r1, last, r2 = range_boundaries(_clean(match.group("table")))
                    result_col = first + int(match.group("index")) - 1
                    for row_num in range(r1, r2 + 1):
                        if _same_value(wb[table_sheet].cell(row_num, first).value, lookup_value):
                            reverse[target].add(
                                f"{table_sheet}!{get_column_letter(first)}{row_num}"
                            )
                            reverse[target].add(
                                f"{table_sheet}!{get_column_letter(result_col)}{row_num}"
                            )
                            break
                masked = VLOOKUP_RE.sub("", formula)
                for match in REF_RE.finditer(masked):
                    qsheet, psheet, start, end = match.groups()
                    source_sheet = (qsheet or psheet or ws.title).strip()
                    if source_sheet not in wb.sheetnames:
                        continue
                    for source in _expand(source_sheet, start, end):
                        if source != target:
                            reverse[target].add(source)
    return reverse


def trace_ancestors(reverse: Dict[str, set[str]], symptom: str) -> Dict[str, int]:
    """Return every upstream artifact and shortest reverse dependency distance."""
    distance = {symptom: 0}
    queue = deque([symptom])
    while queue:
        current = queue.popleft()
        for source in reverse.get(current, set()):
            if source not in distance:
                distance[source] = distance[current] + 1
                queue.append(source)
    return distance


def invert_dependency_graph(reverse: Dict[str, set[str]]) -> Dict[str, set[str]]:
    """Convert target->upstream edges into source->downstream edges."""
    forward: Dict[str, set[str]] = defaultdict(set)
    for target, sources in reverse.items():
        for source in sources:
            forward[source].add(target)
    return forward


def trace_descendants(forward: Dict[str, set[str]], artifact: str) -> set[str]:
    """Return all downstream artifacts reachable from ``artifact``."""
    seen: set[str] = set()
    queue = deque([artifact])
    while queue:
        current = queue.popleft()
        for target in forward.get(current, set()):
            if target not in seen:
                seen.add(target)
                queue.append(target)
    return seen
