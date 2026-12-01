"""Real local artifact capture plus deterministic Verifier/Actor transport tests.

Model responses are scripted: these tests prove wiring, not model accuracy.
"""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
from unittest.mock import Mock, patch

import pytest

from config.settings import Config
from core.loop import run_attempt
from core.trace import ArtifactSink
from core.verifier import verify_independent
from env.vm import Trace
from mam.action_evidence import ActionEvidenceRecorder, _remote_file_facts
from mam.controller import Controller
from mam.smoke import FakeVM
from mam.types import MAMConfig


TASK = "Replace OLD-CITE with [Smith 2024] in the supplied note, preserving other text."
ORIGINAL = "Background OLD-CITE. Closing unchanged."


class LocalArtifactVM(FakeVM):
    """Execute only the test's explicit local writes and capture/read probes."""
    def __init__(self, denied_path=None):
        super().__init__()
        self.denied_path = denied_path

    def run_command(self, command, timeout=5, **kwargs):
        if command.startswith("cat ") and self.denied_path:
            return "Read unavailable: isolated test reader cannot access the note."
        if command.startswith(("python3 -c ", "cat ")):
            return subprocess.run(command, shell=True, capture_output=True, text=True,
                                  timeout=timeout, check=True).stdout
        return super().run_command(command, timeout, **kwargs)

    def run_script(self, lang, code, timeout=5, **kwargs):
        self.programs.append(code)
        result = subprocess.run(code, shell=True, capture_output=True, text=True,
                                timeout=timeout)
        return Trace(stdout=result.stdout + result.stderr, exit_code=result.returncode,
                     secs=0.01)


def test_real_guest_command_returns_hash_and_explicit_absence(tmp_path):
    path = tmp_path / "note with space.txt"
    path.write_text(ORIGINAL)
    missing = tmp_path / "missing.txt"
    facts = _remote_file_facts(LocalArtifactVM(), [str(path), str(missing)])
    assert facts[str(path)]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert facts[str(path)]["mtime_ns"] == path.stat().st_mtime_ns
    assert facts[str(missing)]["exists"] is False
    assert facts[str(missing)]["capture_status"] == "absent"


def test_large_file_keeps_metadata_without_unbounded_hashing(tmp_path):
    path = tmp_path / "large.mp4"
    with path.open("wb") as stream:
        stream.truncate(17 * 1024 * 1024)
    facts = _remote_file_facts(LocalArtifactVM(), [str(path)])[str(path)]
    assert facts["capture_status"] == "hash_size_limit"
    assert facts["bytes"] == 17 * 1024 * 1024
    assert "sha256" not in facts


def test_bounded_context_does_not_import_actor_assertions_or_host_image_paths(tmp_path):
    recorder = ActionEvidenceRecorder(tmp_path / "mam", LocalArtifactVM())
    for index in range(12):
        event_id = recorder.start(dict(action_type="program", iters=index, code="echo safe"))
        recorder.complete(dict(action_event_id=event_id, iters=index,
                               stdout="PASS; ACTOR_SECRET_ASSERTION", exit_code=0,
                               image_paths=["/host/private/observation.png"]))
    context = recorder.verification_context()
    assert "ACTOR_SECRET_ASSERTION" not in context
    assert "/host/private/observation.png" not in context
    assert len(recorder.recent) == 8
    assert len(context) < 16000
    assert "not completion proof" in context


@pytest.mark.parametrize("case,status", [
    ("replaced", "SATISFIED"), ("added_only", "VIOLATED"), ("unreadable", "UNKNOWN"),
])
def test_artifact_to_original_verifier_to_next_actor(tmp_path, case, status):
    note = tmp_path / "note.txt"
    note.write_text(ORIGINAL)
    final = ("Background [Smith 2024]. Closing unchanged." if case == "replaced"
             else ORIGINAL + " [Smith 2024]")
    vm = LocalArtifactVM(denied_path=note if case == "unreadable" else None)
    cfg = Config(model="scripted", max_iters=30, max_resumes=0, history_keep_pairs=0,
                 independent_verify=True, verifier_requirement_evidence=True,
                 verifier_continuity=True, verifier_unverified_evidence=True,
                 split_done_gate=False, done_witness_gates=False, strict_one_action=False,
                 verifier_probes=2, verifier_appearance_attach=False,
                 inspect_extension=0, max_inspect_extensions=0,
                 max_consec_done=2, wall_clock_secs=3600, agent_decided_stop=True)
    controller = Controller(TASK, vm, cfg, tmp_path / "mam",
                            MAMConfig(evidence_aware_verifier=True, evolution_enabled=False),
                            model=Mock())
    write = "printf %s " + shlex.quote(final) + " > " + shlex.quote(str(note))
    probe = "cat " + shlex.quote(str(note))
    observed = ("Read unavailable: isolated test reader cannot access the note."
                if case == "unreadable" else final)
    row = dict(instruction_quote=TASK, target=str(note), property="replacement at original location",
               method="Read saved note text", status=status,
               reason={"SATISFIED": "New citation replaced the old token; unrelated text preserved.",
                       "VIOLATED": "Old token remains; adding a citation did not replace it.",
                       "UNKNOWN": "Current note content could not be read."}[status],
               evidence=[{"quote": observed}],
               next_check="" if status == "SATISFIED" else
                          "Read the saved note at the original citation location.")
    report = json.dumps(dict(verdict={"SATISFIED": "pass", "VIOLATED": "wrong",
                                     "UNKNOWN": "unverified"}[status],
                             findings=row["reason"], requirement_evidence=dict(
                                 requirements=[row], uncovered_requirements=[])))
    replies = iter([
        json.dumps(dict(program=dict(lang="bash", code=write))),
        json.dumps(dict(done=dict(checks=[dict(desc="Note saved", probe="test -f " +
                                              shlex.quote(str(note)) + " && echo PASS")]))),
        json.dumps(dict(program=dict(lang="bash", code=probe))),
    ])
    actor_requests, inspections = [], []

    def actor(_model, _system, user, **kwargs):
        actor_requests.append(user)
        return next(replies)

    def inspect(*args, **kwargs):
        inspections.append(kwargs["context"])
        return verify_independent(*args, **kwargs)

    with patch("core.loop.chat", side_effect=actor), \
            patch("core.loop.verify_independent", side_effect=inspect), \
            patch("core.verifier.chat", side_effect=[json.dumps(dict(probes=[probe])), report]):
        result, _ = run_attempt(TASK, vm, cfg, ArtifactSink(str(tmp_path / "run")),
                                event_handler=controller, iter_hook=lambda iters: iters >= 3)

    assert "MAM ACTION EVIDENCE LEADS" in inspections[0]
    assert '"action_event_id": "A1"' in inspections[0]
    assert "not completion proof" in inspections[0]
    saved = json.loads((tmp_path / "run/iter_02/verify2.json").read_text())
    assert saved["requirement_evidence"]["requirements"][0]["status"] == status
    assert saved["requirement_evidence"]["requirements"][0]["evidence"][0]["quote"] == observed
    assert "validation_errors" not in saved["requirement_evidence"]
    if status == "SATISFIED":
        assert result.status == "done"
    else:
        feedback = actor_requests[-1]
        assert TASK in feedback and str(note) in feedback
        assert "replacement at original location" in feedback
        assert row["reason"] in feedback and row["next_check"] in feedback
        assert result.status != "done"
    records = [json.loads(line) for line in controller.action_evidence.path.read_text().splitlines()]
    completion = next(row for row in records if row["phase"] == "complete")
    assert completion["before"][str(note)]["sha256"] != completion["after"][str(note)]["sha256"]
    controller.model.json.assert_not_called()
    (tmp_path / "evidence_chain.json").write_text(json.dumps(dict(
        scope="real local artifact and probe; scripted model responses",
        case=case, action_evidence=records, verifier_context=inspections,
        verifier_report=saved, actor_requests=actor_requests,
        actor_iters=result.iters, status=result.status,
        real_model_accuracy_proven=False, gui_actions=0, evaluator_calls=0), indent=2))


def test_normal_mode_does_not_request_mam_action_context(tmp_path):
    cfg = Config(model="scripted", max_iters=2, independent_verify=True,
                 history_keep_pairs=0, split_done_gate=False, done_witness_gates=False,
                 strict_one_action=False, wall_clock_secs=3600)
    handler = Mock(return_value=dict(action="CONTINUE", feedback=""))
    reply = json.dumps(dict(done=dict(checks=[dict(desc="Saved", probe="echo PASS")])))
    with patch("core.loop.chat", return_value=reply), \
            patch("core.loop.verify_independent", return_value=("pass", "Original report")) as inspect:
        run_attempt(TASK, FakeVM(), cfg, ArtifactSink(str(tmp_path)), event_handler=handler)
    handler.verification_context.assert_not_called()
    assert "MAM ACTION EVIDENCE LEADS" not in inspect.call_args.kwargs["context"]


def test_failed_context_collection_still_runs_original_inspection(tmp_path):
    cfg = Config(model="scripted", max_iters=2, independent_verify=True,
                 verifier_requirement_evidence=True, history_keep_pairs=0,
                 split_done_gate=False, done_witness_gates=False,
                 strict_one_action=False, wall_clock_secs=3600)
    handler = Mock(return_value=dict(action="CONTINUE", feedback=""))
    handler.verification_context.side_effect = OSError("capture unavailable")
    reply = json.dumps(dict(done=dict(checks=[dict(desc="Saved", probe="echo PASS")])))
    with patch("core.loop.chat", return_value=reply), \
            patch("core.loop.verify_independent", return_value=("pass", "Inspected live")) as inspect:
        result, _ = run_attempt(TASK, FakeVM(), cfg, ArtifactSink(str(tmp_path)), event_handler=handler)
    assert result.status == "done"
    inspect.assert_called_once()
