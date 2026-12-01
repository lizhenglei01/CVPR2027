"""Runtime artifact-level recovery for the controlled Task080 experiment.

This module is deliberately separate from the normal M3 runner.  It reads the
currently uploaded workbook and memo, builds a dependency graph from workbook
formulas, asks the vision model to extract the memo's approved role
assumptions, and returns a ranked repair candidate.  It never writes the
workbook.  The actual repair is still performed by M3 through GUI actions.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from json_repair import repair_json
from openai import OpenAI
from openpyxl import load_workbook
from openpyxl.utils.cell import get_column_letter

from .artifact_graph import build_dependency_graph, trace_ancestors
from .semantic import rank_semantic_constraints

logger = logging.getLogger("desktopenv.recovery.task080")

SYMPTOM = "Summary!B7"
def _render_pdf(pdf_bytes: bytes, directory: Path) -> List[Path]:
    pdf_path = directory / "memo.pdf"
    pdf_path.write_bytes(pdf_bytes)
    prefix = directory / "memo_page"
    result = subprocess.run(
        ["pdftoppm", "-png", "-r", "150", str(pdf_path), str(prefix)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"pdftoppm failed: {result.stderr[-500:]}")
    return sorted(directory.glob("memo_page-*.png"))


def _read_pdf_constraints(
    pdf_bytes: bytes, api_key: str, base_url: str, model: str
) -> List[Dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="task080_recovery_pdf_") as raw_dir:
        pages = _render_pdf(pdf_bytes, Path(raw_dir))
        if not pages:
            raise RuntimeError("No rendered memo pages were produced")
        content: List[Dict[str, Any]] = [{
            "type": "text",
            "text": (
                "Read the section titled Approved role assumptions from the supplied "
                "business memo. Return JSON only in the form "
                "{\"roles\":[{\"role\":\"...\",\"annual_quota\":0,"
                "\"ramp\":0.0,\"productivity\":1.0,\"quota_carrying\":\"Yes\"}]} . "
                "Copy only explicitly visible values and convert percentages to decimals."
            ),
        }]
        for page in pages:
            encoded = base64.b64encode(page.read_bytes()).decode("ascii")
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encoded}"},
            })
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=180, max_retries=3)
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content}],
            max_tokens=2000,
        )
        raw = response.choices[0].message.content or ""
        parsed = json.loads(repair_json(raw))
        roles = parsed.get("roles", [])
        if not isinstance(roles, list):
            raise ValueError("PDF semantic response did not contain roles[]")
        return roles


def analyze_task080_artifact(
    workbook_bytes: bytes,
    pdf_bytes: bytes,
    *,
    api_key: str,
    base_url: str,
    model: str,
    symptom: str = SYMPTOM,
    pdf_roles: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Analyze current artifacts without modifying either input."""
    with tempfile.NamedTemporaryFile(suffix=".xlsx") as workbook_file:
        workbook_file.write(workbook_bytes)
        workbook_file.flush()
        wb = load_workbook(workbook_file.name, data_only=False, read_only=False)
        reverse = build_dependency_graph(wb)
        distances = trace_ancestors(reverse, symptom)
        # Production calls leave this unset, forcing semantic extraction from
        # the live memo.  Tests may pass a separately extracted constraint set
        # to evaluate many workbook faults without making repeated vision API
        # calls; this does not expose ground truth to the runtime path.
        roles = pdf_roles if pdf_roles is not None else _read_pdf_constraints(
            pdf_bytes, api_key, base_url, model
        )

        role_sheet = wb["Role_Assumptions"]
        headers = {
            str(role_sheet.cell(3, col).value).strip().casefold(): get_column_letter(col)
            for col in range(1, role_sheet.max_column + 1)
            if role_sheet.cell(3, col).value is not None
        }
        fields = {
            "annual_quota": headers.get("annual quota", "B"),
            "ramp": headers.get("ramp factor", "C"),
            "productivity": headers.get("productivity", "D"),
            "quota_carrying": headers.get("quota carrying?", "E"),
        }
        role_rows = {
            str(role_sheet.cell(row, 1).value).strip().casefold(): row
            for row in range(4, role_sheet.max_row + 1)
            if role_sheet.cell(row, 1).value is not None
        }
        constraints: List[Dict[str, Any]] = []
        for rule in roles:
            role = str(rule.get("role", "")).strip()
            row = role_rows.get(role.casefold())
            if row is None:
                continue
            for field, column in fields.items():
                artifact = f"Role_Assumptions!{column}{row}"
                expected = rule.get(field)
                constraints.append({
                    "artifact": artifact,
                    "expected": expected,
                    "kind": "text" if field == "quota_carrying" else "numeric",
                    "role": role,
                    "field": field,
                })
        candidates = rank_semantic_constraints(wb, distances, constraints)
        report = {
            "symptom": symptom,
            "dependency_node_count": len(distances),
            "affected_ancestors": sorted(distances, key=lambda item: (distances[item], item)),
            "pdf_roles": roles,
            "candidates": candidates,
            "root_cause": candidates[0] if candidates else None,
            "runtime_oracle_used": False,
            "runtime_workbook_write": False,
        }
        if not candidates:
            raise RuntimeError("Artifact recovery found no upstream PDF/workbook mismatch")
        return report


def build_task080_repair_instruction(report: Dict[str, Any]) -> str:
    root = report["root_cause"]
    if not root:
        raise ValueError("Cannot build repair instruction without a root cause")
    if root["sheet"] != "Role_Assumptions":
        raise ValueError(f"Task080 GUI adapter only supports Role_Assumptions: {root}")
    row = int(re.search(r"\d+$", root["cell"]).group(0))
    col = re.sub(r"\d+$", "", root["cell"])
    # Task080's visible table geometry; the cell coordinate and target value
    # are supplied by the analyzer, not hardcoded as the recovery answer.
    x_by_col = {"A": 122, "B": 251, "C": 379, "D": 508, "E": 638}
    x = x_by_col.get(col, 379)
    y = 283 + (row - 4) * 23
    return (
        "RECOVERY MODE: A delayed semantic inconsistency was detected. Return "
        "exactly one pyautogui action per response; do not emit a batch of "
        "actions, a question, or terminal commands. Execute only "
        "the following deterministic GUI edit; do not use a terminal or modify any "
        "other artifact. Switch to the WPS workbook window (Alt+Tab if needed). "
        "Select the Role_Assumptions sheet with Ctrl+PageUp as needed. The "
        "artifact-level analysis identified the localized candidate "
        f"{root['artifact']} for role {root['role']} and field {root['field']}. "
        f"Its current value is {root['actual']!r}; the independently verified memo "
        f"value is {root['expected']!r}. Click the candidate grid position "
        f"[{x},{y}]. Press F2, Ctrl+A, type "
        f"{root['expected']}, and press Enter to replace the existing cell value. "
        f"Verify the formula bar contains {root['expected']} and save with Ctrl+S. "
        "Change nothing else."
    )


def build_task080_retry_instruction(report: Dict[str, Any]) -> str:
    """Request a clean M3 recovery attempt after no verified progress."""
    return (
        "RECOVERY RETRY. The previous attempt made no verified cell change. "
        "Start from the currently visible WPS workbook, follow the next "
        "instruction literally, one action at a time, and do not ask for "
        "confirmation.\n" + build_task080_repair_instruction(report)
    )


def build_formula_repair_instruction(report: Dict[str, Any]) -> str:
    """Build a GUI-only repair instruction from a structural formula proposal."""
    root = report.get("root_cause")
    if not root or not root.get("expected_formula"):
        raise ValueError("Cannot build formula repair instruction without a proposal")
    sheet, cell = root["artifact"].split("!", 1)
    match = re.fullmatch(r"([A-Z]+)(\d+)", cell)
    if not match:
        raise ValueError(f"Unsupported formula cell coordinate: {cell}")
    col, row = match.groups()
    x_by_col = {"A": 122, "B": 251, "C": 379, "D": 508, "E": 638,
                "F": 766, "G": 895, "H": 1023, "I": 1152, "J": 1280}
    x = x_by_col.get(col, 379)
    y = 283 + (int(row) - 4) * 23
    expected = root["expected_formula"]
    return (
        "RECOVERY MODE: Execute one localized formula repair in the visible WPS "
        "workbook. Return exactly one pyautogui action per response; do not use a "
        "terminal, Python, openpyxl, or any file API. Switch to the worksheet "
        f"named {sheet!r} using Ctrl+PageUp/Ctrl+PageDown as needed. Select cell "
        f"{cell} at the table position [{x},{y}]. First press Escape once to "
        "leave any active edit mode, click the cell once, press Delete to clear "
        "only that selected cell, then type the following exact formula and press "
        f"Enter: {expected}. Do not press F2 or Ctrl+A. Then press Ctrl+S. "
        f"Change only {sheet}!{cell}; do not change values, formulas, sheets, or "
        "formatting anywhere else."
    )


def _read_pdf_full_plan(
    pdf_bytes: bytes,
    api_key: str,
    base_url: str,
    model: str,
) -> Dict[str, Any]:
    """从整份备忘录提取完整业务迁移要求，不使用正确答案文件。"""
    with tempfile.TemporaryDirectory(prefix="task080_full_plan_") as raw_dir:
        pages = _render_pdf(pdf_bytes, Path(raw_dir))

        content: List[Dict[str, Any]] = [{
            "type": "text",
            "text": (
                "完整阅读这份GTM经营模式变更备忘录。"
                "不要只读取岗位参数。提取完成当前工作簿迁移所需的全部规则。"
                "只抄录文档中明确可见的信息，不猜测。"
                "返回JSON对象，包含："
                "summary、territory_rules、role_assumptions、"
                "headcount_rules、coverage_rules、summary_rules、"
                "chart_rules、cleanup_rules。"
            ),
        }]

        for page in pages:
            encoded = base64.b64encode(page.read_bytes()).decode("ascii")
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{encoded}"
                },
            })

        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=180,
            max_retries=3,
        )

        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content}],
            max_tokens=5000,
        )

        raw = response.choices[0].message.content or ""
        repaired = repair_json(raw)

        if isinstance(repaired, dict):
            return repaired

        return json.loads(repaired)


def _find_suspicious_workbook_text(
    workbook_bytes: bytes,
) -> List[Dict[str, Any]]:
    """寻找明显误写进工作簿的终端命令。"""
    with tempfile.NamedTemporaryFile(suffix=".xlsx") as f:
        f.write(workbook_bytes)
        f.flush()

        wb = load_workbook(
            f.name,
            data_only=False,
            read_only=False,
        )

        patterns = (
            "/tmp/",
            "python3 ",
            "cat >>",
            "echo ",
            "for f in",
            "except exception",
            "traceback",
            "eoff",
            "ccho ",
        )

        found = []

        for ws in wb.worksheets:
            for row in ws.iter_rows():
                for cell in row:
                    value = cell.value

                    if not isinstance(value, str):
                        continue

                    low = value.casefold()

                    if any(p in low for p in patterns):
                        found.append({
                            "artifact":
                                f"{ws.title}!{cell.coordinate}",
                            "value": value,
                        })

        return found


def analyze_task080_artifact_with_global_fallback(
    workbook_bytes: bytes,
    pdf_bytes: bytes,
    *,
    api_key: str,
    base_url: str,
    model: str,
    symptom: str = SYMPTOM,
) -> Dict[str, Any]:
    """
    先尝试原来的单点恢复。
    如果没有单点冲突，则转为整个任务的全局恢复。
    """
    try:
        return analyze_task080_artifact(
            workbook_bytes,
            pdf_bytes,
            api_key=api_key,
            base_url=base_url,
            model=model,
            symptom=symptom,
        )
    except RuntimeError as exc:
        if "no upstream PDF/workbook mismatch" not in str(exc):
            raise

    plan = _read_pdf_full_plan(
        pdf_bytes,
        api_key,
        base_url,
        model,
    )

    suspicious = _find_suspicious_workbook_text(
        workbook_bytes
    )

    return {
        "symptom": symptom,
        "root_cause": None,
        "global_recovery": True,
        "failure_mode":
            "任务未完成或存在多个跨表业务迁移问题",
        "pdf_plan": plan,
        "suspicious_cells": suspicious,
        "runtime_oracle_used": False,
        "runtime_workbook_write": False,
    }


def build_task080_global_recovery_instruction(
    report: Dict[str, Any],
    original_instruction: str,
) -> str:
    plan = json.dumps(
        report.get("pdf_plan", {}),
        ensure_ascii=False,
        indent=2,
    )

    suspicious = json.dumps(
        report.get("suspicious_cells", []),
        ensure_ascii=False,
        indent=2,
    )

    return f"""
这是第八十号任务的全局恢复阶段。

之前的一轮操作没有完成整个任务。当前分析没有发现一个可以单独修复
就解决问题的岗位参数冲突，因此不要只改单个单元格。

原始任务要求：

{original_instruction}

恢复器已经直接从桌面的经营模式变更备忘录中提取出以下规则。
这些内容来自任务提供的说明文档，不来自正确答案工作簿：

{plan}

另外，当前工作簿中检测到以下疑似误写进去的终端命令文本：

{suspicious}

现在从当前工作簿继续完成整个任务。

要求：

1. 不要再打开终端。
2. 只使用可见的WPS界面。
3. 先处理明显误写到工作簿中的终端命令内容。
4. 然后按照上面的说明文档规则，系统检查：
   Territory_Map、
   Role_Assumptions、
   Headcount_Plan、
   Coverage_Model、
   Summary、
   Charts_Input以及图表。
5. 不要只修一个位置；这是整个经营模型迁移任务。
6. 保持现有工作簿结构和格式，不要从头重建。
7. 每完成一个主要工作表后保存。
8. 最后检查汇总和图表是否与新的经营模式一致。
9. 完成后保存原文件。
""".strip()
