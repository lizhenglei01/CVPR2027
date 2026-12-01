#!/usr/bin/env python3
"""Run two frozen, isolated T057 figure edits against the unchanged evaluator."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import fitz
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/mnt/docker_disk/tmp/data/OSWorld-V2")

from desktop_env.evaluators import getters
from evaluation_examples.task_class import task_057
from mam.counterfactual_learning import append_jsonl, make_trial_sample

TRIAL = ROOT / "runtime_runs/counterfactual_learning_real_log_pilot_20261023/t057_development_probe_20261023"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(source: str, before: str, after: str) -> str:
    if source.count(before) != 1:
        raise ValueError(f"Expected one occurrence of {before!r}; got {source.count(before)}")
    return source.replace(before, after)


def edit_generator(source: str, kind: str) -> str:
    if kind == "overview":
        changes = [
            ('"① AGENTNET Collection"', '"① Task Configuration"'),
            ('"Cross-OS trajectories"', '"VM snapshot ID"'),
            ('"22.6K human workflows"', '"Evaluation function"'),
            ('"Windows, macOS, Ubuntu"', '"Initial environment state"'),
            ('"Annotation tooling"', '"Task instruction (NL)"'),
            ('"② Reflective Synthesis"', '"② Agent Interaction Loop"'),
            ('"L3 → L2 → L1 reasoning"', '"Max-step termination"'),
            ('"Trajectory compression"', '"Live desktop VM"'),
            ('"Action discretization"', '"Mouse & keyboard actions"'),
            ('"History encoding"', '"Screenshot / A11y tree"'),
            ('"③ Train & Evaluate"', '"③ Automated Evaluation"'),
            ('"OpenCUA model training"', '"Result aggregation"'),
            ('"OSWorld-Verified"', '"Hybrid weighted score"'),
            ('"Grounding & offline suites"', '"Model-based (LLM) scoring"'),
            ('"Reproducible protocols"', '"Rule-based checks"'),
            ('"OpenCUA Foundation Pipeline"', '"OSWorld Evaluation Pipeline"'),
        ]
    elif kind == "results":
        changes = [
            ('models  = ["OpenCUA-72B", "Claude 4 Sonnet", "Qwen3-VL", "OpenCUA-32B",\n'
             '               "OpenAI CUA", "UI-TARS-72B-DPO", "OpenCUA-7B"]',
             'models  = ["LLaVA-NEXT", "InternVL-2", "Qwen-VL", "Gemini-1.5",\n'
             '               "Claude-3.5", "GPT-4o", "Human Expert"]'),
            ('scores  = [45.0, 41.5, 38.1, 34.8, 31.4, 27.1, 26.6]',
             'scores  = [3.1, 5.3, 7.8, 9.2, 10.7, 12.4, 82.3]'),
            ('ax.set_xlim(0, 55)', 'ax.set_xlim(0, 100)'),
            ('"OSWorld-Verified: 100 Steps"', '"Model Performance on OSWorld"'),
            ('"Failure Themes"', '"Failure Mode Distribution"'),
        ]
    else:
        raise ValueError(kind)
    for before, after in changes:
        source = replace_once(source, before, after)
    return source


def score(project: Path, pdf: Path, original_cache: Path) -> float:
    old_vm = task_057._get_vm_file_or_empty
    old_cloud = getters.get_cloud_file
    try:
        task_057._get_vm_file_or_empty = lambda env, options: str(
            project if options["dest"] == "task057_project.zip" else pdf)
        getters.get_cloud_file = lambda env, options: str(original_cache / options["dest"])
        with tempfile.TemporaryDirectory(prefix="t057_eval_") as temp:
            from types import SimpleNamespace
            return task_057.Task057().evaluate(SimpleNamespace(cache_dir=temp))
    finally:
        task_057._get_vm_file_or_empty = old_vm
        getters.get_cloud_file = old_cloud


def make_artifacts(kind: str, project: Path, pdf: Path, output: Path) -> tuple[Path, Path, dict]:
    output.mkdir(parents=True, exist_ok=True)
    image_name = "fig_overview.png" if kind == "overview" else "fig_results.png"
    with zipfile.ZipFile(project) as source_zip:
        old_image = Image.open(source_zip.open(image_name))
        old_size = old_image.size
        generator = edit_generator(source_zip.read("generate_figures.py").decode(), kind)
        with tempfile.TemporaryDirectory(prefix="t057_figure_") as temp:
            script = Path(temp) / "generate_figures.py"
            script.write_text(generator)
            spec = importlib.util.spec_from_file_location(f"t057_{kind}_generator", script)
            assert spec and spec.loader
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            image_path = Path(temp) / image_name
            getattr(module, f"make_fig_{kind}")(str(image_path))
            with Image.open(image_path) as image:
                if image.size != old_size:
                    image.resize(old_size, Image.Resampling.LANCZOS).save(image_path)
            image_bytes = image_path.read_bytes()
        target_zip = output / f"{kind}_project.zip"
        with zipfile.ZipFile(target_zip, "w") as result_zip:
            for member in source_zip.infolist():
                data = (generator.encode() if member.filename == "generate_figures.py"
                        else image_bytes if member.filename == image_name
                        else source_zip.read(member.filename))
                result_zip.writestr(member, data)
    target_pdf = output / f"{kind}_report.pdf"
    with fitz.open(pdf) as document:
        xref = 11 if kind == "overview" else 48
        images = document[1].get_images(full=True)
        if not any(image[0] == xref and tuple(image[2:4]) == old_size for image in images):
            raise ValueError(f"Expected {kind} image xref and size not found")
        document[1].replace_image(xref, stream=image_bytes)
        document.save(target_pdf)
    return target_zip, target_pdf, {
        "image_name": image_name, "image_size": old_size,
        "project_sha256": sha(target_zip), "pdf_sha256": sha(target_pdf),
        "generator_updated": True, "pdf_image_xref": xref,
    }


def main() -> None:
    plan_path = TRIAL / "frozen_direct_trial_plan.json"
    plan = json.loads(plan_path.read_text())
    project = Path(plan["source_project_zip"])
    pdf = Path(plan["source_pdf"])
    if sha(project) != plan["source_project_sha256"] or sha(pdf) != plan["source_pdf_sha256"]:
        raise RuntimeError("Frozen project or PDF changed")
    qpath = TRIAL / "parallel_experts/parallel_experts/queue.json"
    if sha(qpath) != plan["candidate_queue_sha256"]:
        raise RuntimeError("Candidate queue changed")
    baseline = score(project, pdf, project.parent)
    if abs(baseline - plan["baseline_score_previously_replayed"]) > 1e-9:
        raise RuntimeError(f"Baseline changed: {baseline}")
    by_id = {candidate["id"]: candidate for candidate in json.loads(qpath.read_text())}
    results, samples = [], []
    for kind, frozen in zip(("overview", "results"), plan["candidates"]):
        candidate = by_id[frozen["id"]]
        target_zip, target_pdf, actual = make_artifacts(
            kind, project, pdf, TRIAL / "artifacts" / kind)
        after = score(target_zip, target_pdf, project.parent)
        sample = make_trial_sample(
            task_id="T057", run_id="t057_direct_counterfactuals_20261023",
            candidate=candidate,
            trial={"trial_id": f"replace_{kind}_figure_from_visible_source",
                   "candidate_id": candidate["id"], "candidate_count": 1,
                   "validation_performed": True, "intervention_applied": True,
                   "score_before": baseline, "score_after_trial": after},
            checkpoint_id=plan["source_project_sha256"] + ":" + plan["source_pdf_sha256"],
            evaluator_id="OSWorld-V2.Task057.evaluate",
            evaluator_kind="official_task_evaluator", execution_mode="host_direct_edit")
        if (sample["causal_contrast"] != frozen["frozen_causal_contrast"]
                or sample["causal_model_features"] != frozen["frozen_model_features"]):
            raise RuntimeError("Candidate causal packet changed after scoring")
        samples.append(sample)
        results.append({"candidate_id": candidate["id"], "kind": kind,
                        "score_before": baseline, "score_after": after,
                        "score_delta": after - baseline,
                        "project": str(target_zip.resolve()),
                        "pdf": str(target_pdf.resolve()), "actual_change": actual})
    (TRIAL / "direct_trial_results.json").write_text(json.dumps({
        "plan_sha256": sha(plan_path), "results": results}, ensure_ascii=False, indent=2) + "\n")
    added = append_jsonl(TRIAL / "direct_trial_samples.jsonl", samples)
    print(json.dumps({"baseline": baseline, "samples_added": added,
                      "results": [{"kind": r["kind"], "score_after": r["score_after"],
                                   "delta": r["score_delta"]} for r in results]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
