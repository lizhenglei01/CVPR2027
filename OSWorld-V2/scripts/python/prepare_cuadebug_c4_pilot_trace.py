"""Prepare a v3 recorded-C4 GUI trace for the official AgentDebugX importer.

The deterministic v3 runner intentionally writes a compact experiment log
(``index``/``screenshot``).  AgentDebugX's OSWorld adapter consumes the
canonical ``step_num``/``screenshot_file`` form, so this script only performs
an on-disk trace-format conversion.  It never opens or edits the workbook.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


TASK_INSTRUCTION = (
    'Open "FY26_GTM_Planning_Model_Broken.xlsx" in WPS Spreadsheets. '
    'Use the supplied operating-model memo to repair the workbook, preserving '
    'its structure, formulas, formatting, and charts, then save it in place.'
)


def prepare(source: Path, destination: Path) -> dict:
    source = source.resolve()
    destination = destination.resolve()
    if not (source / "traj.jsonl").is_file():
        raise FileNotFoundError(source / "traj.jsonl")
    destination.mkdir(parents=True, exist_ok=True)

    raw_entries = []
    with (source / "traj.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            entry = json.loads(line)
            if "action" in entry:
                raw_entries.append(entry)
    if not raw_entries:
        raise ValueError("source trajectory has no GUI actions")

    normalized = []
    for step_num, entry in enumerate(raw_entries, start=1):
        src_image = source / entry["screenshot"]
        if not src_image.is_file():
            raise FileNotFoundError(src_image)
        screenshot_file = f"step_{step_num:02d}.png"
        shutil.copy2(src_image, destination / screenshot_file)
        normalized.append(
            {
                "step_num": step_num,
                "action": entry["action"],
                "response": (
                    "Deterministic recorded GUI seed action."
                    if entry.get("phase") == "recorded_c4_fault"
                    else "Shared GUI setup action."
                ),
                "reward": entry.get("reward", 0),
                "done": False,
                "info": entry.get("info", {}),
                "screenshot_file": screenshot_file,
            }
        )

    # AgentDebugX requires a terminal failure signal for GUI RCA.  This is a
    # diagnosis-only observation: it reuses the real post-seed screenshot and
    # adds no GUI action or workbook mutation.  The sidecar makes that fact
    # explicit for the audit.
    terminal_step = len(normalized) + 1
    final_image = destination / normalized[-1]["screenshot_file"]
    normalized.append(
        {
            "step_num": terminal_step,
            "action": "",
            "response": "The late downstream Summary/Charts verification is inconsistent with the approved role assumptions in the memo.",
            "reward": 0,
            "done": True,
            "info": {
                "error": "Late semantic verification failed: a role-assumption-derived Summary/Charts artifact is inconsistent with the approved memo.",
                "synthetic_observation": True,
            },
            "screenshot_file": final_image.name,
        }
    )

    with (destination / "traj.jsonl").open("w", encoding="utf-8") as handle:
        for entry in normalized:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # AgentDebugX's OSWorld adapter reads task metadata from the directory only
    # for legacy traces; retain a portable sidecar for reproducibility.
    metadata = {
        "source_trace": str(source),
        "task_id": "080",
        "instruction": TASK_INSTRUCTION,
        "source_action_count": len(raw_entries),
        "diagnosis_action_count": len(raw_entries),
        "terminal_step": terminal_step,
        "terminal_step_is_synthetic_observation": True,
        "runtime_file_writes": False,
        "source_report": str(source / "report.json"),
    }
    (destination / "pilot_trace_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    metadata = prepare(args.source, args.destination)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
