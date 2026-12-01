import json
from pathlib import Path
from openpyxl import load_workbook

ROOT = Path.home() / "OSWorld-V2"
SRC = ROOT / "cache/osworld_v2_assets/task_080/FY26_GTM_Planning_Model_Perfect_v2.xlsx"
OUT = ROOT / "task080_fault_cases/F4_C9/FY26_GTM_Planning_Model_F4_C9.xlsx"
META = ROOT / "task080_fault_cases/F4_C9/ground_truth.json"

OUT.parent.mkdir(parents=True, exist_ok=True)

wb = load_workbook(SRC)
ws = wb["Headcount_Plan"]

original = ws["F4"].value
faulty = original.replace("C4", "C9", 1)
ws["F4"] = faulty
wb.save(OUT)

gt = {
    "fault_id": "task080_F4_C9",
    "root_cause_artifact": "Headcount_Plan!F4",
    "original_formula": original,
    "faulty_formula": faulty,
    "semantic_error": "Enterprise effective headcount incorrectly looks up Mid-Market role assumptions",
    "expected_value": 9.1,
    "faulty_value": 9.4,
    "affected_artifacts": [
        "Headcount_Plan!F4",
        "Coverage_Model!G4",
        "Coverage_Model!H4",
        "Coverage_Model!J4",
        "Summary!B5",
        "Summary!B7",
        "Charts_Input!C4",
        "Charts_Input!G4"
    ]
}

META.write_text(json.dumps(gt, indent=2, ensure_ascii=False))

print("FAULT FILE =", OUT)
print("GROUND TRUTH =", META)
print("ORIGINAL =", original)
print("FAULTY   =", faulty)
