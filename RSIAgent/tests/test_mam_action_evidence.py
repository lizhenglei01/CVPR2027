import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from env.vm import Trace
from mam.action_evidence import ActionEvidenceRecorder, _content_changes, candidate_paths
from mam.controller import Controller
from config.settings import Config
from mam.types import MAMConfig


class FakeEvidenceVM:
    def __init__(self):
        self.files = {"/home/user/report.docx": b"before"}

    def run_command(self, command, timeout=20, cap=12000):
        facts = {}
        for index, path in enumerate(("/home/user/report.docx",)):
            data = self.files.get(path)
            if data is not None:
                facts[path] = dict(exists=True, bytes=len(data), mtime=1700000000,
                                   sha256=hashlib.sha256(data).hexdigest(),
                                   capture_status="captured")
        return "MAM_FILE_FACTS=" + json.dumps(facts)


class TextEvidenceVM(FakeEvidenceVM):
    def __init__(self):
        self.files = {"/home/user/notes.txt": b"old reference\n"}

    def run_command(self, command, timeout=20, cap=12000):
        facts = {}
        for path, data in self.files.items():
            facts[path] = dict(
                exists=True,
                bytes=len(data),
                mtime=1700000000,
                sha256=hashlib.sha256(data).hexdigest(),
                capture_status="captured",
                content_preview=data.decode("utf-8"),
                content_preview_truncated=False,
                content_capture_status="captured",
            )
        return "MAM_FILE_FACTS=" + json.dumps(facts)

class LocalEvidenceVM:
    def run_command(self, command, timeout=20, cap=12000):
        result = subprocess.run(command, shell=True, capture_output=True,
                                text=True, timeout=timeout, check=True)
        return result.stdout[:cap]


class ActionEvidenceTests(unittest.TestCase):
    def test_candidate_paths_are_bounded_to_task_artifacts(self):
        self.assertEqual(
            candidate_paths("write /home/user/report.docx and /usr/bin/python"),
            ["/home/user/report.docx"],
        )

    def test_candidate_paths_resolve_path_home_aliases(self):
        code = """
from pathlib import Path
project = Path.home() / 'Documents/survey-paper'
tex = project / 'main.tex'
bib = project / 'references.bib'
tex.write_text('updated')
bib.write_text('updated')
"""
        self.assertEqual(candidate_paths(code), [
            "/home/user/Documents/survey-paper/main.tex",
            "/home/user/Documents/survey-paper/references.bib",
        ])

    def test_candidate_paths_resolve_t097_pathlib_forms(self):
        first_edit = """
import pathlib
home=pathlib.Path.home();project=home/'Documents/survey-paper'
main=project/'main.tex';bib=project/'references.bib'
main.write_text('updated');bib.write_text('updated')
"""
        second_edit = """
from pathlib import Path
p=Path('/home/user/Documents/survey-paper');f=p/'main.tex'
f.write_text('updated again')
"""
        self.assertEqual(candidate_paths(first_edit), [
            "/home/user/Documents/survey-paper/main.tex",
            "/home/user/Documents/survey-paper/references.bib",
        ])
        self.assertEqual(candidate_paths(second_edit), [
            "/home/user/Documents/survey-paper/main.tex",
        ])

    def test_dynamic_path_edit_captures_before_and_after_content(self):
        code = """
import pathlib
home=pathlib.Path.home();project=home/'Documents/survey-paper'
main=project/'main.tex'
main.write_text('new reference')
"""
        target = "/home/user/Documents/survey-paper/main.tex"
        with tempfile.TemporaryDirectory() as directory:
            vm = TextEvidenceVM()
            vm.files = {target: b"old reference\n"}
            recorder = ActionEvidenceRecorder(Path(directory), vm)
            action_id = recorder.start({
                "action_type": "program", "iters": 8, "code": code,
            })
            self.assertEqual(recorder.pending[action_id]["candidate_paths"], [target])
            self.assertEqual(recorder.pending[action_id]["before"][target]["content_preview"],
                             "old reference\n")
            vm.files[target] = b"new reference\n"
            recorder.complete({
                "action_event_id": action_id, "action_type": "program",
                "iters": 8, "code": code, "exit_code": 0,
            })
            row = json.loads((Path(directory) / "action_evidence.jsonl")
                             .read_text().splitlines()[-1])
            self.assertNotEqual(row["before"][target]["sha256"], row["after"][target]["sha256"])
            self.assertIn("-old reference", row["content_changes"][0]["unified_diff"])
            self.assertIn("+new reference", row["content_changes"][0]["unified_diff"])

    def test_real_text_capture_includes_edits_after_first_four_kilobytes(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "notes.txt"
            target.write_text("prefix\n" + "x" * 6000 + "\nold reference\n")
            code = (f"from pathlib import Path\n"
                    f"p=Path({directory!r});f=p/'notes.txt'\n"
                    "f.write_text('new reference')\n")
            recorder = ActionEvidenceRecorder(Path(directory) / "mam", LocalEvidenceVM())
            action_id = recorder.start({
                "action_type": "program", "iters": 1, "code": code,
            })
            target.write_text("prefix\n" + "x" * 6000 + "\nnew reference\n")
            recorder.complete({
                "action_event_id": action_id, "action_type": "program",
                "iters": 1, "code": code, "exit_code": 0,
            })
            row = json.loads(recorder.path.read_text().splitlines()[-1])
            self.assertIn("old reference", row["before"][str(target)]["content_preview"])
            self.assertIn("new reference", row["after"][str(target)]["content_preview"])
            self.assertIn("-old reference", row["content_changes"][0]["unified_diff"])
            self.assertIn("+new reference", row["content_changes"][0]["unified_diff"])
            context = recorder.verification_context()
            self.assertIn(action_id, context)
            self.assertIn(str(target), context)
            self.assertIn("-old reference", context)
            self.assertIn("+new reference", context)
            self.assertIn(row["before"][str(target)]["sha256"], context)
            self.assertLess(len(context), 15000)

    def test_equal_truncated_previews_do_not_override_changed_hash(self):
        path = "/home/user/long.txt"
        changes = _content_changes(
            {path: {"exists": True, "content_preview": "same",
                    "content_preview_truncated": True, "sha256": "old"}},
            {path: {"exists": True, "content_preview": "same",
                    "content_preview_truncated": True, "sha256": "new"}},
        )
        self.assertEqual(changes[0]["status"], "changed")
        self.assertIn("outside", changes[0]["reason"])

    def test_equal_previews_without_hash_do_not_claim_unchanged(self):
        path = "/home/user/long.txt"
        changes = _content_changes(
            {path: {"exists": True, "content_preview": "same",
                    "content_preview_truncated": True}},
            {path: {"exists": True, "content_preview": "same",
                    "content_preview_truncated": True}},
        )
        self.assertEqual(changes[0]["status"], "not_captured")

    def test_program_has_before_after_hashes_and_unique_id(self):
        with tempfile.TemporaryDirectory() as directory:
            vm = FakeEvidenceVM()
            recorder = ActionEvidenceRecorder(Path(directory), vm)
            action_id = recorder.start({
                "action_type": "program", "iters": 3,
                "code": "save('/home/user/report.docx')",
                "timestamp": 1.0,
            })
            self.assertEqual(action_id, "A1")
            vm.files["/home/user/report.docx"] = b"after"
            recorder.complete({
                "action_event_id": action_id, "action_type": "program", "iters": 3,
                "code": "save('/home/user/report.docx')", "stdout": "saved",
                "exit_code": 0, "timed_out": False, "infra_fail": False,
                "timestamp": 2.0,
            })
            rows = [json.loads(line) for line in
                    (Path(directory) / "action_evidence.jsonl").read_text().splitlines()]
            self.assertEqual([row["phase"] for row in rows], ["start", "complete"])
            self.assertEqual(rows[1]["action_event_id"], "A1")
            self.assertNotEqual(rows[1]["before"]["/home/user/report.docx"]["sha256"],
                                rows[1]["after"]["/home/user/report.docx"]["sha256"])
            self.assertEqual(rows[1]["exit_code"], 0)

    def test_program_records_bounded_text_diff(self):
        with tempfile.TemporaryDirectory() as directory:
            vm = TextEvidenceVM()
            recorder = ActionEvidenceRecorder(Path(directory), vm)
            action_id = recorder.start({
                "action_type": "program", "iters": 5,
                "code": "write('/home/user/notes.txt')",
            })
            vm.files["/home/user/notes.txt"] = b"new reference\n"
            recorder.complete({
                "action_event_id": action_id, "action_type": "program", "iters": 5,
                "code": "write('/home/user/notes.txt')", "exit_code": 0,
            })
            rows = [json.loads(line) for line in
                    (Path(directory) / "action_evidence.jsonl").read_text().splitlines()]
            change = rows[-1]["content_changes"][0]
            self.assertEqual(change["status"], "changed")
            self.assertIn("-old reference", change["unified_diff"])
            self.assertIn("+new reference", change["unified_diff"])

    def test_look_records_attached_image_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = ActionEvidenceRecorder(Path(directory), FakeEvidenceVM())
            action_id = recorder.start({"action_type": "look", "iters": 4,
                                        "path": "/home/user/report.docx",
                                        "question": "Inspect the saved document."})
            recorder.complete({"action_event_id": action_id, "action_type": "look",
                               "iters": 4, "stdout": "rendered", "exit_code": 0,
                               "image_paths": [str(Path(directory) / "observations/a.png")]})
            rows = [json.loads(line) for line in
                    (Path(directory) / "action_evidence.jsonl").read_text().splitlines()]
            self.assertEqual(rows[-1]["image_paths"],
                             [str(Path(directory) / "observations/a.png")])

    def test_capture_failure_does_not_block_controller_event(self):
        with tempfile.TemporaryDirectory() as directory:
            controller = Controller("Inspect the document", FakeEvidenceVM(), Config(),
                                    Path(directory) / "mam", MAMConfig())
            with patch.object(controller.action_evidence, "start",
                              side_effect=RuntimeError("guest unavailable")):
                decision = controller({"kind": "action_started", "action_type": "program",
                                       "iters": 1, "code": "echo safe"})
            self.assertEqual(decision["action"], "CONTINUE")
            events = [json.loads(line) for line in
                      (Path(directory) / "mam" / "events.jsonl").read_text().splitlines()]
            self.assertTrue(any(event["kind"] == "action_evidence_capture_error"
                                for event in events))


if __name__ == "__main__":
    unittest.main()
