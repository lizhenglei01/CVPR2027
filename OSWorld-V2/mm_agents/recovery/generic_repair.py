from __future__ import annotations

import re
from typing import Any, Dict, Tuple


CELL_RE = re.compile(r"^[A-Z]{1,3}[1-9][0-9]*$")


def split_artifact(artifact: str) -> Tuple[str, str]:
    if "!" not in artifact:
        raise ValueError(f"Invalid spreadsheet artifact: {artifact}")

    sheet, cell = artifact.rsplit("!", 1)
    sheet = sheet.strip().strip("'")
    cell = cell.strip().replace("$", "").upper()

    if not sheet:
        raise ValueError(f"Missing sheet name: {artifact}")

    if not CELL_RE.fullmatch(cell):
        raise ValueError(f"Unsupported cell coordinate: {cell}")

    return sheet, cell


def qualified_reference(sheet: str, cell: str) -> str:
    # 工作表名带空格/特殊字符时使用Excel/WPS标准引用形式
    escaped = sheet.replace("'", "''")
    return f"'{escaped}'!{cell}"


def build_generic_spreadsheet_repair_instruction(
    report: Dict[str, Any],
) -> str:
    """
    根据分析器返回的 sheet + cell + expected 自动生成GUI修复指令。

    不知道Task080；
    不知道Role_Assumptions；
    不使用固定屏幕坐标；
    不直接修改xlsx文件。
    """

    root = report.get("root_cause")
    if not root:
        raise ValueError("Cannot repair without root_cause")

    artifact = str(root["artifact"])
    sheet, cell = split_artifact(artifact)

    actual = root.get("actual")
    expected = root.get("expected")

    if expected is None:
        raise ValueError(
            f"Root cause has no expected value: {root}"
        )

    reference = qualified_reference(sheet, cell)

    return (
        "RECOVERY MODE: A localized spreadsheet inconsistency has been "
        "identified. Perform the repair only through the visible WPS GUI. "
        "Do not use Python, openpyxl, terminal commands, or file APIs. "
        "Return exactly one GUI action per response. "
        "\n\n"
        f"Target artifact: {artifact}\n"
        f"Current value: {actual!r}\n"
        f"Verified expected value: {expected!r}\n"
        "\n"
        "Navigate without relying on fixed pixel coordinates:\n"
        "1. Switch to the WPS spreadsheet window.\n"
        "2. Press Escape once to leave any active edit mode.\n"
        "3. Press Ctrl+G to open the Go To / Locate dialog.\n"
        f"4. Enter the full reference {reference!r} and press Enter.\n"
        f"5. Confirm that cell {cell} on worksheet {sheet!r} is selected.\n"
        "6. Edit only the selected cell. Replace its current value with "
        f"{expected!r} and press Enter.\n"
        "7. Save using Ctrl+S.\n"
        "\n"
        f"Do not modify any artifact other than {artifact}. "
        "If the full worksheet-qualified reference is not accepted by WPS, "
        f"select worksheet {sheet!r} by its visible name first, then use "
        f"Ctrl+G with reference {cell!r}. "
        "Do not guess a screen coordinate."
    )


def build_generic_spreadsheet_retry_instruction(
    report: Dict[str, Any],
) -> str:
    return (
        "RECOVERY RETRY: The previous localized GUI repair made no verified "
        "progress. Retry the same identified artifact from the current visible "
        "spreadsheet state. Do not use terminal commands or file APIs.\n\n"
        + build_generic_spreadsheet_repair_instruction(report)
    )
