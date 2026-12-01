#!/usr/bin/env python3
"""Score two frozen, single-content-change T093 trials without a GUI Actor."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mam.counterfactual_learning import append_jsonl, make_trial_sample

TRIAL = ROOT / "runtime_runs/counterfactual_learning_real_log_pilot_20261023/t093_development_probe_20261023"
PPT = "Physics_Force_Motion_Energy_Quiz.pptx"
PDF = "Physics_Force_Motion_Energy_Quiz.pdf"
UBZ = "Physics_Force_Motion_Energy_Annotated.ubz"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def scorer_module():
    path = ROOT / "tools/run_t093_remaining_format_offline.py"
    spec = importlib.util.spec_from_file_location("t093_offline_scorer", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.RUN = TRIAL / "scoring"
    return module


def guest_copy(source: dict, label: str) -> Path:
    desktop = TRIAL / "scoring" / label / "guestfs/home/user/Desktop"
    desktop.mkdir(parents=True, exist_ok=False)
    (desktop.parent / "Documents").mkdir()
    for name in (PPT, PDF, UBZ):
        shutil.copy2(source[name]["path"], desktop / name)
    return desktop


def change_title(desktop: Path) -> None:
    path = desktop / UBZ
    source = path.with_suffix(".source.ubz")
    path.rename(source)
    old = b"<dc:title>Physics Quiz - Answer Reveal</dc:title>"
    new = b"<dc:title>Basic Physics Concepts: Force, Motion and Energy Quiz with Answer Reveals</dc:title>"
    count = 0
    with ZipFile(source) as archive, ZipFile(path, "w") as output:
        for item in archive.infolist():
            data = archive.read(item.filename)
            if item.filename == "metadata.rdf":
                count = data.count(old)
                data = data.replace(old, new)
            output.writestr(item, data)
    source.unlink()
    if count != 1:
        raise ValueError(f"Expected one title, found {count}")
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        assert new in archive.read("metadata.rdf")


def change_option(desktop: Path) -> None:
    path = desktop / PPT
    source = path.with_suffix(".source.pptx")
    path.rename(source)
    old = "A  A push or pull that can change motion"
    new = "A: A push or pull that can change motion"
    count = 0
    with ZipFile(source) as archive, ZipFile(path, "w") as output:
        for item in archive.infolist():
            data = archive.read(item.filename)
            if item.filename == "ppt/slides/slide2.xml":
                node = ET.fromstring(data)
                for text in node.findall(f".//{{{A}}}t"):
                    if text.text == old:
                        text.text = new
                        count += 1
                data = ET.tostring(node, encoding="utf-8", xml_declaration=True)
            output.writestr(item, data)
    source.unlink()
    if count != 1:
        raise ValueError(f"Expected one option, found {count}")
    (desktop / PDF).unlink()
    process = subprocess.run([
        "libreoffice", "-env:UserInstallation=" + str((TRIAL / "lo_profile").resolve().as_uri()),
        "--headless", "--convert-to", "pdf", "--outdir", str(desktop), str(path),
    ], capture_output=True, text=True, timeout=120)
    if process.returncode or not (desktop / PDF).exists():
        raise RuntimeError(process.stdout + process.stderr)
    # The UBZ contains the exported PDF; keep that embedded source aligned with
    # the one changed option. The answer overlays and all other pages stay as is.
    ubz = desktop / UBZ
    old_ubz = ubz.with_suffix(".source.ubz")
    ubz.rename(old_ubz)
    embedded = 0
    with ZipFile(old_ubz) as archive, ZipFile(ubz, "w") as output:
        for item in archive.infolist():
            data = archive.read(item.filename)
            if item.filename.endswith(".pdf"):
                data = (desktop / PDF).read_bytes()
                embedded += 1
            output.writestr(item, data)
    old_ubz.unlink()
    if embedded != 1:
        raise ValueError(f"Expected one embedded PDF, found {embedded}")
    with ZipFile(ubz) as archive:
        assert archive.testzip() is None
        assert sum(name.endswith(".pdf") for name in archive.namelist()) == 1


def main() -> None:
    plan_path = TRIAL / "frozen_direct_trial_plan.json"
    plan = json.loads(plan_path.read_text())
    queue_path = TRIAL / "parallel_experts/parallel_experts/queue.json"
    if sha(queue_path) != plan["queue_sha256"]:
        raise RuntimeError("Frozen candidate queue changed")
    for file in plan["source_files"].values():
        if sha(Path(file["path"])) != file["sha256"]:
            raise RuntimeError("Frozen source changed")
    if (TRIAL / "direct_trial_results.json").exists():
        raise FileExistsError("Trials already recorded")
    by_id = {item["id"]: item for item in json.loads(queue_path.read_text())}
    evaluator = scorer_module()
    baseline_desktop = guest_copy(plan["source_files"], "baseline")
    baseline = evaluator.local_evaluate(baseline_desktop.parent, "baseline")
    if abs(baseline - plan["score_baseline_reproduced_previously"]) > 1e-9:
        raise RuntimeError(f"Baseline mismatch: {baseline}")
    results, samples = [], []
    for kind, frozen in zip(("option", "title"), plan["candidates"]):
        desktop = guest_copy(plan["source_files"], kind)
        (change_option if kind == "option" else change_title)(desktop)
        after = evaluator.local_evaluate(desktop.parent, kind)
        candidate = by_id[frozen["id"]]
        sample = make_trial_sample(
            task_id="T093", run_id="t093_single_content_edits_20261023",
            candidate=candidate,
            trial={"trial_id": f"t093_{kind}_single_content_change",
                   "candidate_id": candidate["id"], "candidate_count": 1,
                   "validation_performed": True, "intervention_applied": True,
                   "score_before": baseline, "score_after_trial": after},
            checkpoint_id=plan["source_files"][PPT]["sha256"] + ":" + plan["source_files"][UBZ]["sha256"],
            evaluator_id="OSWorld-V2.Task093.evaluate",
            evaluator_kind="official_task_evaluator", execution_mode="host_direct_edit")
        if (sample["causal_contrast"] != frozen["frozen_causal_contrast"]
                or sample["causal_model_features"] != frozen["frozen_model_features"]):
            raise RuntimeError("Pre-trial causal data changed")
        samples.append(sample)
        results.append({"kind": kind, "candidate_id": candidate["id"],
                        "before": baseline, "after": after, "delta": after - baseline,
                        "artifacts": {name: sha(desktop / name) for name in (PPT, PDF, UBZ)}})
    write(TRIAL / "direct_trial_results.json", {"plan_sha256": sha(plan_path), "results": results})
    append_jsonl(TRIAL / "direct_trial_samples.jsonl", samples)
    print(json.dumps({"baseline": baseline, "results": results}, ensure_ascii=False))


if __name__ == "__main__":
    main()
