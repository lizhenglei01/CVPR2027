from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List


def _norm(x: Any) -> str:
    if x is None:
        return ""
    s = str(x).strip().casefold()
    s = s.replace("_", " ")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _similarity(a: str, b: str) -> float:
    a = _norm(a)
    b = _norm(b)

    if not a or not b:
        return 0.0

    if a == b:
        return 1.0

    if a in b or b in a:
        return 0.92

    at = set(a.split())
    bt = set(b.split())

    token_score = 0.0
    if at and bt:
        token_score = len(at & bt) / len(at | bt)

    seq_score = SequenceMatcher(None, a, b).ratio()

    return max(token_score, seq_score)


def _field_text(field: str) -> str:
    # 不针对Task080 sheet，只把JSON字段转成人类可读文本
    return field.replace("_", " ")


def discover_tabular_constraints(
    wb,
    rules: Iterable[Dict[str, Any]],
    *,
    role_key: str = "role",
    header_search_rows: int = 6,
    role_threshold: float = 0.90,
    field_threshold: float = 0.70,
) -> List[Dict[str, Any]]:
    """
    自动在整个workbook中寻找：
      PDF role -> Excel 行
      PDF field -> Excel 列

    不指定sheet名、不指定C4、不指定Role_Assumptions。
    """

    constraints: List[Dict[str, Any]] = []

    for rule in rules:
        role = str(rule.get(role_key, "")).strip()
        if not role:
            continue

        fields = {
            k: v
            for k, v in rule.items()
            if k != role_key and v is not None
        }

        for ws in wb.worksheets:
            # 找role可能出现的单元格
            role_cells = []

            for row in ws.iter_rows():
                for cell in row:
                    if _similarity(cell.value, role) >= role_threshold:
                        role_cells.append(cell)

            for role_cell in role_cells:
                start_header = max(1, role_cell.row - header_search_rows)

                best_mapping = None

                # 在role上方几行寻找最像header的一行
                for header_row in range(start_header, role_cell.row):
                    mapped = {}
                    scores = {}

                    for field in fields:
                        target = _field_text(field)

                        best_col = None
                        best_score = 0.0

                        for col in range(1, ws.max_column + 1):
                            header = ws.cell(header_row, col).value
                            score = _similarity(header, target)

                            if score > best_score:
                                best_score = score
                                best_col = col

                        if best_col is not None and best_score >= field_threshold:
                            mapped[field] = best_col
                            scores[field] = best_score

                    if not mapped:
                        continue

                    candidate_score = (
                        len(mapped),
                        sum(scores.values()),
                    )

                    if best_mapping is None or candidate_score > best_mapping["score"]:
                        best_mapping = {
                            "header_row": header_row,
                            "mapped": mapped,
                            "scores": scores,
                            "score": candidate_score,
                        }

                if best_mapping is None:
                    continue

                for field, col in best_mapping["mapped"].items():
                    expected = fields[field]
                    cell = ws.cell(role_cell.row, col)

                    # 外部文档中的业务事实应映射到直接输入/持久值，
                    # 不能把派生公式单元格当作“语义事实冲突”的根因。
                    value = cell.value
                    if isinstance(value, str) and value.startswith("="):
                        continue

                    constraints.append({
                        "artifact": f"{ws.title}!{cell.coordinate}",
                        "expected": expected,
                        "kind": "text" if isinstance(expected, str) else "numeric",
                        "role": role,
                        "field": field,
                        "sheet": ws.title,
                        "header_row": best_mapping["header_row"],
                        "role_cell": role_cell.coordinate,
                        "mapping_score": best_mapping["scores"][field],
                    })

    # 去重
    dedup = {}

    for item in constraints:
        key = (
            item["artifact"],
            item["role"],
            item["field"],
        )

        if (
            key not in dedup
            or item["mapping_score"] > dedup[key]["mapping_score"]
        ):
            dedup[key] = item

    return list(dedup.values())
