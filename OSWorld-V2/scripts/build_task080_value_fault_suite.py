import json
from pathlib import Path
from openpyxl import load_workbook

ROOT = Path.home() / "OSWorld-V2"
SRC = ROOT / "cache/osworld_v2_assets/task_080/FY26_GTM_Planning_Model_Perfect_v2.xlsx"
OUT = ROOT / "task080_value_fault_suite"

OUT.mkdir(parents=True, exist_ok=True)

TARGETS = [
    ("B4", "Enterprise annual quota"),
    ("C4", "Enterprise ramp"),
    ("B5", "Mid-Market annual quota"),
    ("C5", "Mid-Market ramp"),
    ("B6", "SMB annual quota"),
    ("C6", "SMB ramp"),
    ("B7", "Customer Success annual quota"),
    ("C7", "Customer Success ramp"),
]

for coord, desc in TARGETS:
    wb = load_workbook(SRC, data_only=False)
    ws = wb["Role_Assumptions"]

    original = ws[coord].value

    # 保持数值看起来合理，统一扰动+10%
    faulty = original * 1.10
    ws[coord] = faulty

    case = OUT / f"{coord}_value_only"
    case.mkdir(parents=True, exist_ok=True)

    wb.save(case / "fault.xlsx")

    gt = {
        "id": f"{coord}_value_only",
        "description": desc,
        "root_cause_artifact": f"Role_Assumptions!{coord}",
        "original_value": original,
        "faulty_value": faulty,
        "formula_changed": False,
    }

    (case / "ground_truth.json").write_text(
        json.dumps(gt, indent=2, ensure_ascii=False)
    )

    print(
        f"{coord}: {original} -> {faulty} "
        f"| {desc}"
    )

print()
print("VALUE FAULT SUITE =", len(TARGETS))
print("OUTPUT =", OUT)
