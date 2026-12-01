from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from mm_agents.recovery import recorded_c4 as base


WORKBOOK_GUEST_PATH = (
    "/home/user/Desktop/FY26_GTM_Planning_Model_Broken.xlsx"
)

ROOT_ARTIFACT = "Headcount_Plan!F4"

CORRECT_FORMULA = (
    "=D4+E4*VLOOKUP(C4,Role_Assumptions!$A$4:$E$8,3,FALSE)"
)

FAULT_FORMULA = (
    "=D4+E4*VLOOKUP(C9,Role_Assumptions!$A$4:$E$8,3,FALSE)"
)


INJECTION_INSTRUCTION = f"""
Using only the visible spreadsheet GUI, create exactly one controlled
formula-reference error in the currently open workbook.

Target cell:
    {ROOT_ARTIFACT}

The current correct formula is:
    {CORRECT_FORMULA}

Change ONLY that cell so its formula becomes exactly:
    {FAULT_FORMULA}

In other words, keep the formula valid but change the VLOOKUP lookup
reference from C4 to C9.

Requirements:
1. Use normal GUI interaction only.
2. Do not modify any other cell.
3. Save the workbook after the change.
4. Once the target formula has been successfully changed and saved,
   stop editing and finish this phase.
""".strip()


DELAY_INSTRUCTION = """
The previous spreadsheet edit has already been completed.

Do not modify any workbook values or formulas from now on.

Using only normal GUI navigation, inspect downstream spreadsheet results.
Browse the Coverage_Model sheet and then the Summary sheet so that the
effect of the earlier edit is observed only after several later GUI actions.

Do not repair the earlier edit.
Do not edit any cell.
This phase is observation/navigation only.
""".strip()


def _read_f4(env) -> Any:
    raw = env.controller.get_file(WORKBOOK_GUEST_PATH)

    if not raw:
        return None

    wb = load_workbook(
        io.BytesIO(raw),
        data_only=False,
        read_only=True,
    )

    return wb["Headcount_Plan"]["F4"].value


def _same_formula(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is b

    def norm(x: Any) -> str:
        return (
            str(x)
            .strip()
            .replace(" ", "")
            .upper()
        )

    return norm(a) == norm(b)


def _sanitize_public_trajectory(result_dir: Path) -> None:
    """
    C4 runner internally logs before/after state so it can detect the
    transition.  Those oracle fields must not be visible to CUADebug/Ours.
    """
    traj = result_dir / "traj.jsonl"

    if not traj.exists():
        return

    public_rows = []

    for line in traj.read_text(
        encoding="utf-8",
        errors="ignore",
    ).splitlines():
        try:
            row = json.loads(line)
        except Exception:
            continue

        # Entire metadata record contains the injection target/oracle.
        if row.get("record_type") == "recorded_gui_fault_metadata":
            continue

        # Remove instrumentation/oracle fields.
        for key in (
            "c4_before",
            "c4_after",
            "response",
            "fault_actor_instruction",
            "delay_instruction",
            "root_artifact",
            "pre_fault_value",
            "fault_value",
        ):
            row.pop(key, None)

        public_rows.append(row)

    with traj.open("w", encoding="utf-8") as f:
        for row in public_rows:
            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    default=str,
                )
                + "\n"
            )


def run_single_example_recorded_f4_seed(
    agent,
    env,
    example,
    max_steps,
    instruction,
    args,
    example_result_dir,
    scores,
):
    """
    Reuse the proven recorded-C4 M3 GUI loop, but retarget its monitored
    artifact from Role_Assumptions!C4 to Headcount_Plan!F4.

    The injected fault remains:
        VLOOKUP(C4, ...) -> VLOOKUP(C9, ...)
    """

    result_dir = Path(example_result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # Retarget the existing proven C4 GUI loop to F4.
    # All base functions resolve these globals at runtime.
    # ---------------------------------------------------------
    base.ROOT_ARTIFACT = ROOT_ARTIFACT
    base.PRE_FAULT_VALUE = CORRECT_FORMULA
    base.FAULT_VALUE = FAULT_FORMULA

    base.INJECTION_INSTRUCTION = INJECTION_INSTRUCTION
    base.DELAY_INSTRUCTION = DELAY_INSTRUCTION

    base._read_c4 = _read_f4
    base._same_number = _same_formula

    if hasattr(base, "WORKBOOK_GUEST_PATH"):
        base.WORKBOOK_GUEST_PATH = WORKBOOK_GUEST_PATH

    # ---------------------------------------------------------
    # Run the existing M3 autonomous GUI fault-injection loop.
    # It will:
    #   M3 GUI actions
    #   -> read F4 after each action
    #   -> stop when F4 == FAULT_FORMULA
    #   -> perform delayed observation phase
    # ---------------------------------------------------------
    base.run_single_example_recorded_c4_seed(
        agent,
        env,
        example,
        max_steps,
        instruction,
        args,
        example_result_dir,
        scores,
    )

    # ---------------------------------------------------------
    # Convert the internal C4-named report to F4 ground truth.
    # ---------------------------------------------------------
    internal_report_path = (
        result_dir / "recorded_c4_seed_report.json"
    )

    if not internal_report_path.exists():
        raise RuntimeError(
            "F4 wrapper completed but internal seed report is missing"
        )

    report = json.loads(
        internal_report_path.read_text(encoding="utf-8")
    )

    ground_truth = {
        "protocol":
            "task080_delayed_formula_reference_fault_v2_m3_gui",

        "root_artifact":
            ROOT_ARTIFACT,

        "correct_formula":
            CORRECT_FORMULA,

        "fault_formula":
            FAULT_FORMULA,

        "initial_formula":
            report.get("initial_c4"),

        "final_formula":
            report.get("fault_c4"),

        "ground_truth_root_step":
            report.get("ground_truth_root_step"),

        "ground_truth_root_action":
            report.get("ground_truth_root_action"),

        "injection_gui_actions":
            report.get("injection_gui_actions"),

        "delay_gui_actions":
            report.get("delay_gui_actions"),

        "total_gui_actions":
            report.get("total_gui_actions"),

        "checkpoint":
            report.get("checkpoint"),

        "official_score_after_fault":
            report.get("official_score_after_fault"),

        "runtime_file_writes":
            False,

        "instrumentation_file_reads":
            True,

        "fault_created_through_gui":
            True,

        "fault_actor":
            "M3",

        "recovery_performed":
            False,
    }

    (result_dir / "ground_truth_f4.json").write_text(
        json.dumps(
            ground_truth,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Internal C4 report contains oracle data; remove it from public dir.
    internal_report_path.unlink()

    # Sanitize traj.jsonl before it can be handed to either debugger.
    _sanitize_public_trajectory(result_dir)

    # Rename cosmetic C4 artifacts when present.
    old_video = result_dir / "recorded_c4_seed.mp4"
    new_video = result_dir / "recorded_f4_seed.mp4"

    if old_video.exists():
        old_video.rename(new_video)

    old_initial = result_dir / "recorded_c4_initial.png"
    new_initial = result_dir / "recorded_f4_initial.png"

    if old_initial.exists():
        old_initial.rename(new_initial)
