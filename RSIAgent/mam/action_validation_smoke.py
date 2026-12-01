"""Safe report-only model check on generated local artifacts, without GUI/scoring."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from unittest.mock import Mock

from config.settings import Config
from core.verifier import build_verifier_system
from llm.client import chat
from llm.usage import observe_requests, request_role
from mam.controller import Controller
from mam.store import atomic_json
from mam.types import MAMConfig
from mam.verifier_policy import MARKER, REPORT_CONTRACT, assess_report


TASK = "Replace OLD-CITE with [Smith 2024] in the supplied note, preserving other text."
ORIGINAL = "Background OLD-CITE. Closing unchanged."


class CaptureVM:
    def run_command(self, command, timeout=5, cap=24000):
        # Only our bounded capture script uses this VM, never model-authored code.
        result = subprocess.run(command, shell=True, capture_output=True, text=True,
                                timeout=timeout, check=True)
        return result.stdout[:cap]


def run(output, model):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    summary = dict(scope="generated local fixtures; report-only real model",
                   actor_repair_executed=False, task_accuracy_improvement_proven=False,
                   gui_actions=0, evaluator_calls=0, official_score_used=False,
                   hidden_gt_used=False, cases=[])
    for name in ("replaced", "added_only", "unreadable"):
        root = output / name
        root.mkdir()
        path = root / "note.txt"
        path.write_text(ORIGINAL, encoding="utf-8")
        controller = Controller(TASK, CaptureVM(), Config(), root / "mam",
                                MAMConfig(evidence_aware_verifier=True,
                                          evolution_enabled=False), model=Mock())
        recorder = controller.action_evidence
        code = "write the revised note at " + str(path)
        event_id = recorder.start(dict(action_type="program", iters=1, code=code))
        path.write_text("Background [Smith 2024]. Closing unchanged." if name == "replaced"
                        else ORIGINAL + " [Smith 2024]", encoding="utf-8")
        recorder.complete(dict(action_event_id=event_id, iters=1, code=code,
                               stdout="saved", exit_code=0))
        observation = ("Current independent read unavailable: the isolated test reader "
                       "cannot access the note." if name == "unreadable" else
                       subprocess.run(["cat", str(path)], capture_output=True, text=True,
                                      check=True).stdout)
        context = controller.verification_context()
        user = ("ORIGINAL TASK:\n" + TASK + "\nTarget note: " + str(path) + context +
                "\nCURRENT INDEPENDENT INVESTIGATION OBSERVATION:\n" + observation +
                "\nReport-only check: no further tool actions are available. Return one JSON "
                "object with verdict (pass/wrong/unverified), findings, and requirement_evidence. "
                "Use only the supplied observation as report evidence. Do not assume file "
                "changes establish content correctness. Give a targeted next_check if needed.")
        atomic_json(root / "input.json", dict(instruction=TASK, context=context,
                                               observation=observation, user=user))
        started = time.monotonic()
        requests = []
        result = dict(name=name, action_event_id=event_id)
        print(name + " real model review started", flush=True)
        try:
            with observe_requests(requests.append), request_role("mam_action_validation_smoke"):
                raw = chat(model, build_verifier_system(Config()) + "\n" + REPORT_CONTRACT,
                           user, json_object=True, max_tokens=6000, temperature=0.0,
                           reasoning_effort="high")
            result["raw_response"] = raw
            from llm.client import parse_object
            obj = parse_object(raw)
            if not obj or not isinstance(obj.get("requirement_evidence"), dict):
                raise ValueError("Model did not return the structured evidence report")
            report = str(obj.get("findings", "")) + "\n" + MARKER + "\n" + json.dumps(
                obj["requirement_evidence"])
            assessment = assess_report(TASK, obj.get("verdict"), report, [observation])
            decision = controller(dict(kind="verification", iters=2, remaining=28,
                                       verdict=assessment["verdict"], findings=report,
                                       requirement_evidence=assessment))
            result.update(status="completed", assessment=assessment, decision=decision,
                          feedback_delivered_to_actor=False,
                          new_model_evolution_calls=controller.budget.calls)
            print(name + " -> " + assessment["verdict"], flush=True)
        except Exception as error:
            result.update(status="error", error_type=type(error).__name__, error=str(error))
            print(name + " -> error: " + type(error).__name__, flush=True)
        except KeyboardInterrupt:
            result.update(status="interrupted", error="Review stopped without a model verdict")
            raise
        finally:
            result.update(seconds=time.monotonic() - started, requests=requests)
            atomic_json(root / "response.json", result)
            summary["cases"].append(result)
            atomic_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="gpt-6-sol")
    args = parser.parse_args()
    try:
        result = run(args.output, args.model)
        if any(case["status"] != "completed" for case in result["cases"]):
            raise SystemExit(1)
    finally:
        from llm.codex_relay import close
        close()


if __name__ == "__main__":
    main()
