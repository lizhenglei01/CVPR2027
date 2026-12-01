from mm_agents.recovery.generic_repair import (
    build_generic_spreadsheet_repair_instruction,
)

report = {
    "root_cause": {
        "artifact": "Role_Assumptions!C4",
        "actual": 0.605,
        "expected": 0.55,
    }
}

print(build_generic_spreadsheet_repair_instruction(report))
