#!/usr/bin/env python3
"""Score frozen T004 presentation edits without running the GUI Actor.

The plan is written before this script sees any trial score. The task's
unchanged evaluator is loaded from the OSWorld-V2 checkout; get_cloud_file is
redirected only to the archived original input needed by its locked-slide gate.
"""

from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch

from pptx import Presentation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mam.counterfactual_learning import append_jsonl, make_trial_sample


ROOT = Path(__file__).resolve().parents[1]
TRIAL_DIR = ROOT / "runtime_runs/counterfactual_learning_real_log_pilot_20261023/t004_direct_counterfactuals_20261023"
OSWORLD = Path("/mnt/docker_disk/tmp/data/OSWorld-V2")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_shape(slide, text: str):
    found = [s for s in slide.shapes if s.has_text_frame and text in s.text_frame.text]
    if len(found) != 1:
        raise ValueError(f"Expected one shape containing {text!r}, got {len(found)}")
    return found[0]


def apply_edit(prs, kind: str) -> dict:
    """Execute only one predeclared intervention and describe the actual diff."""
    if kind == "remove_added_citations":
        removed = []
        for slide_no in (18, 20, 21, 22, 23, 24):
            slide = prs.slides[slide_no - 1]
            target = [s for s in slide.shapes if s.name == "Meta-CoT Citation"
                      and s.text_frame.text == "Meta Chain-of-Thought (2024)"]
            if len(target) != 1:
                raise ValueError(f"Expected synthetic citation on slide {slide_no}")
            element = target[0]._element
            element.getparent().remove(element)
            removed.append(slide_no)
        ref = text_shape(prs.slides[18], "Chain-of-Thought Prompting Elicits")
        old = ref.text_frame.paragraphs[0].runs[0].text
        suffix = "; Meta Chain-of-Thought (2024)"
        if not old.endswith(suffix):
            raise ValueError("Synthetic slide-19 suffix not found")
        ref.text_frame.paragraphs[0].runs[0].text = old[:-len(suffix)]
        return {"removed_footer_slides": removed, "removed_slide19_suffix": suffix}

    if kind == "divider_title_geometry":
        reference = text_shape(prs.slides[1], "AI agent introduction")
        targets = [s for s in prs.slides[17].shapes if s.name == "Meta-CoT Title"]
        if len(targets) != 1:
            raise ValueError("Expected one slide-18 title")
        target = targets[0]
        before = [target.left, target.top, target.width, target.height]
        target.left, target.top, target.width, target.height = (
            reference.left, reference.top, reference.width, reference.height)
        return {"slide": 18, "before": before,
                "after": [target.left, target.top, target.width, target.height]}

    if kind == "body_text_width":
        reference = text_shape(prs.slides[16], "Scaling agent data through")
        changed = []
        for slide_no in range(19, 25):
            slide = prs.slides[slide_no - 1]
            target = [s for s in slide.shapes if s.has_text_frame and not s.is_placeholder
                      and s.width == 8390520]
            if len(target) != 1:
                raise ValueError(f"Expected one new body box on slide {slide_no}")
            before = target[0].width
            target[0].width = reference.width
            changed.append({"slide": slide_no, "before": before, "after": target[0].width})
        return {"body_widths": changed}

    if kind == "title_alignment_like_slide17":
        references = [s for s in prs.slides[16].shapes if s.has_text_frame
                      and s.text_frame.text == "Scaling agent data"]
        if len(references) != 1:
            raise ValueError("Expected one slide-17 title")
        reference = references[0]
        reference_alignment = reference.text_frame.paragraphs[0].alignment
        changed = []
        for slide_no in range(19, 25):
            titles = [s for s in prs.slides[slide_no - 1].shapes
                      if s.is_placeholder and s.placeholder_format.idx == 0]
            if len(titles) != 1:
                raise ValueError(f"Expected one title on slide {slide_no}")
            para = titles[0].text_frame.paragraphs[0]
            before = str(para.alignment)
            para.alignment = reference_alignment
            changed.append({"slide": slide_no, "before": before,
                            "after": str(para.alignment)})
        return {"title_alignments": changed}

    if kind == "separate_existing_references":
        ref = text_shape(prs.slides[18], "Chain-of-Thought Prompting Elicits")
        frame = ref.text_frame
        first = frame.paragraphs[0]
        if len(first.runs) != 1:
            raise ValueError("Expected one combined reference run")
        original_run = first.runs[0]
        original_text = original_run.text
        parts = original_text.split("; ")
        if len(parts) != 3 or parts[-1] != "Meta Chain-of-Thought (2024)":
            raise ValueError("Expected two original references and one synthetic suffix")
        original_rpr = deepcopy(original_run._r.rPr)
        original_run.text = parts[0]
        second = frame.paragraphs[1] if len(frame.paragraphs) > 1 else frame.add_paragraph()
        second.alignment = first.alignment
        run = second.add_run()
        run.text = parts[1]
        if original_rpr is not None:
            run._r.insert(0, original_rpr)
        return {"slide": 19, "before": original_text,
                "after": [first.text, second.text]}

    raise ValueError(f"Unknown frozen intervention: {kind}")


def score(task, path: Path, original: Path) -> tuple[float, str]:
    out = io.StringIO()
    with patch("evaluation_examples.task_class.task_004.get_cloud_file",
               return_value=str(original)), redirect_stdout(out):
        value = task._evaluate_pptx(None, str(path))
    return value, out.getvalue()


def main() -> None:
    plan_path = TRIAL_DIR / "frozen_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    source = Path(plan["source_path"])
    original = Path(plan["original_path"])
    if sha256(source) != plan["source_sha256"] or sha256(original) != plan["original_sha256"]:
        raise RuntimeError("Frozen source or original changed")
    if sha256(Path(plan["queue_path"])) != plan["queue_sha256"]:
        raise RuntimeError("Frozen candidate queue changed")
    if str(OSWORLD) not in sys.path:
        sys.path.insert(0, str(OSWORLD))
    from evaluation_examples.task_class.task_004 import Task004

    task = Task004()
    baseline, baseline_details = score(task, source, original)
    if baseline != plan["baseline_score_previously_replayed"]:
        raise RuntimeError(f"Baseline changed: {baseline}")

    outputs = TRIAL_DIR / "artifacts"
    outputs.mkdir(exist_ok=True)
    queue = json.loads(Path(plan["queue_path"]).read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in queue}
    results = []
    samples = []
    for item in plan["candidates"]:
        kind = item["kind"]
        candidate = by_id[item["candidate_id"]]
        prs = Presentation(str(source))
        actual_change = apply_edit(prs, kind)
        artifact = outputs / f"{kind}.pptx"
        prs.save(str(artifact))
        after, evaluator_details = score(task, artifact, original)
        trial = {"trial_id": kind, "candidate_id": candidate["id"],
                 "candidate_count": 1, "validation_performed": True,
                 "intervention_applied": sha256(artifact) != sha256(source),
                 "score_before": baseline, "score_after_trial": after}
        sample = make_trial_sample(
            task_id="T004", run_id="t004_direct_counterfactuals_20261023",
            candidate=candidate, trial=trial, checkpoint_id=plan["source_sha256"],
            evaluator_id="OSWorld-V2.Task004._evaluate_pptx",
            evaluator_kind="official_task_evaluator", execution_mode="host_direct_edit")
        if sample["causal_contrast"] != item["frozen_causal_contrast"]:
            raise RuntimeError(f"Frozen causal contrast changed for {kind}")
        if sample["causal_model_features"] != item["frozen_model_features"]:
            raise RuntimeError(f"Frozen model features changed for {kind}")
        samples.append(sample)
        results.append({"kind": kind, "candidate_id": candidate["id"],
                        "baseline_score": baseline, "score_after": after,
                        "delta": round(after - baseline, 4),
                        "artifact": str(artifact.resolve()),
                        "artifact_sha256": sha256(artifact),
                        "actual_change": actual_change,
                        "evaluator_stdout": evaluator_details.strip()})
    report = {"plan_path": str(plan_path.resolve()),
              "plan_sha256": sha256(plan_path), "source_sha256": sha256(source),
              "baseline_score": baseline,
              "baseline_evaluator_stdout": baseline_details.strip(),
              "results": results}
    (TRIAL_DIR / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    added = append_jsonl(TRIAL_DIR / "samples.jsonl", samples)
    print(json.dumps({"baseline": baseline, "samples_added": added,
                      "results": [{"kind": x["kind"], "score": x["score_after"],
                                   "delta": x["delta"]} for x in results]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
