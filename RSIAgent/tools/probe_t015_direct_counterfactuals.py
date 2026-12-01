#!/usr/bin/env python3
"""Score two frozen T015 Word-document edits, without an Actor or GUI VM."""

from __future__ import annotations

import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

from docx import Document
from docx.oxml.ns import qn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mam.counterfactual_learning import append_jsonl, make_trial_sample

ROOT = Path(__file__).resolve().parents[1]
TRIAL_DIR = ROOT / "runtime_runs/counterfactual_learning_real_log_pilot_20261023/t015_unseen_probe_20261023"
sys.path.insert(0, "/mnt/docker_disk/tmp/data/OSWorld-V2")
from desktop_env.evaluators import metrics


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(path: Path, expected: Path) -> float:
    return metrics.score_young_modulus_report(
        str(path), str(expected),
        docx_files_options={"ignore_blanks": True, "fuzzy_match": True,
                            "content_only": False},
        docx_tables_options={},
    )


def replace_once(text: str, before: str, after: str) -> str:
    if text.count(before) != 1:
        raise ValueError(f"Expected exactly one {before!r} in {text!r}")
    return text.replace(before, after)


def set_paragraph_text_preserving_style(paragraph, replacements: list[tuple[str, str]]) -> None:
    # The archived explanatory paragraphs use one run; do not flatten other runs.
    runs = paragraph.runs
    if len(runs) != 1:
        raise ValueError("Expected a single explanatory run")
    text = runs[0].text
    for before, after in replacements:
        text = replace_once(text, before, after)
    runs[0].text = text


def edit_raw_third_reading(doc: Document) -> dict:
    """Change only the fit input and dependent slope/E/plot; keep table rounding."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    forces = [0.0, 4.895, 9.790, 14.685, 19.580, 24.475, 29.370, 34.265]
    b_raw = [0.0, 1.69, 3.41, 4.935, 6.51, 8.05, 9.60, 11.06]
    if doc.tables[1].cell(4, 2).text != "4.94":
        raise ValueError("The displayed third reading changed")
    slope = round(sum(x * y for x, y in zip(forces, b_raw)) /
                  sum(x * x for x in forces), 6)
    L, D, arm, diameter_m = .9923, 1.5527, .0710, .000301
    modulus = round(8 * D * L / (3.14 * diameter_m ** 2 * arm * (slope * .01)) / 1e11, 4)
    if doc.tables[3].cell(0, 1).text != "0.327798" or doc.tables[4].cell(0, 1).text != "1.8616":
        raise ValueError("Archived slope/E values changed")
    doc.tables[3].cell(0, 1).text = f"{slope:.6f}"
    doc.tables[4].cell(0, 1).text = f"{modulus:.4f}"
    for para in doc.paragraphs:
        if "The third reading, 4.935 cm" in para.text:
            set_paragraph_text_preserving_style(para, [
                ("rounds to 4.94 cm as requested before fitting",
                 "rounds to 4.94 cm in the table; the fit uses the recorded 4.935 cm")])
        if "Least-squares method (zero intercept" in para.text:
            set_paragraph_text_preserving_style(para, [
                ("0.327798 cm/N", f"{slope:.6f} cm/N"),
                ("0.00327798 m/N", f"{slope * .01:.8f} m/N"),
                ("1.8616 × 10¹¹", f"{modulus:.4f} × 10¹¹")])

    # Recreate the archived scientific plot with the same axes, size and styling.
    fig, ax = plt.subplots(figsize=(12.55, 7.03), dpi=100)
    ax.scatter(forces, b_raw, color="#1f5a97", s=210, zorder=3,
               label="Recorded data (third reading at source precision)")
    ax.plot([0, 36], [0, slope * 36], color="#d45b2a", linewidth=3.2,
            label=f"Origin-constrained fit: b = {slope:.6f} F")
    ax.set(title="Young’s modulus: b versus F", xlabel="Applied force F (N)",
           ylabel="Optical-lever scale change b (cm)", xlim=(0, 36), ylim=(0, 12))
    ax.grid(True, alpha=.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    image = BytesIO()
    fig.savefig(image, format="png")
    plt.close(fig)
    blip = doc.inline_shapes[0]._inline.xpath(".//a:blip")[0]
    part = doc.part.related_parts[blip.get(qn("r:embed"))]
    if str(part.partname) != "/word/media/image1.png":
        raise ValueError("Unexpected embedded plot")
    part._blob = image.getvalue()
    return {"fit_input": {"before": 4.94, "after": 4.935},
            "displayed_table_value_unchanged": "4.94", "slope_after": slope,
            "E_1e11_after": modulus, "plot_replaced": True}


def edit_section_order(doc: Document) -> dict:
    body = doc.element.body
    elements = list(body)
    paragraphs = [p.text for p in doc.paragraphs]
    expected = ("Purpose and apparatus", "Data processing and interpretation")
    if any(sum(x == heading for x in paragraphs) != 1 for heading in expected):
        raise ValueError("Expected each introductory heading exactly once")
    from docx.text.paragraph import Paragraph
    start = next(i for i, el in enumerate(elements)
                 if el.tag.endswith("}p") and Paragraph(el, doc).text == expected[0])
    end = next(i for i, el in enumerate(elements)
               if el.tag.endswith("}p") and Paragraph(el, doc).text.startswith("Graphical method:"))
    target = next(i for i, el in enumerate(elements)
                  if el.tag.endswith("}p") and Paragraph(el, doc).text == "Measurement Records")
    if not target < start <= end:
        raise ValueError("Archived introduction is not after the result tables")
    moving = elements[start:end + 1]
    for el in moving:
        body.remove(el)
    for offset, el in enumerate(moving):
        body.insert(target + offset, el)
    return {"moved_existing_body_elements": len(moving),
            "inserted_before": "Measurement Records",
            "text_and_table_values_changed": False}


def main() -> None:
    plan_path = TRIAL_DIR / "frozen_direct_trial_plan.json"
    plan = json.loads(plan_path.read_text())
    source = Path(plan["source_path"])
    expected = Path(plan["expected_path_evaluator_only"])
    queue_path = Path(plan["queue_path"])
    if any((sha(source) != plan["source_sha256"],
            sha(expected) != plan["expected_sha256"],
            sha(queue_path) != plan["queue_sha256"])):
        raise RuntimeError("Frozen source, evaluator reference, or queue changed")
    baseline = score(source, expected)
    if abs(baseline - plan["baseline_score_previously_replayed"]) > 1e-9:
        raise RuntimeError(f"Baseline changed: {baseline}")
    by_id = {c["id"]: c for c in json.loads(queue_path.read_text())}
    artifacts = TRIAL_DIR / "artifacts"
    artifacts.mkdir(exist_ok=True)
    results, samples = [], []
    for item in plan["candidates"]:
        doc = Document(source)
        kind = item["kind"]
        actual = (edit_raw_third_reading(doc) if kind == "use_raw_third_reading_in_fit"
                  else edit_section_order(doc) if kind == "move_intro_sections_before_results"
                  else None)
        if actual is None:
            raise ValueError(f"Unknown frozen intervention {kind}")
        artifact = artifacts / f"{kind}.docx"
        doc.save(artifact)
        after = score(artifact, expected)
        candidate = by_id[item["candidate_id"]]
        sample = make_trial_sample(
            task_id="T015", run_id="t015_direct_counterfactuals_20261023",
            candidate=candidate,
            trial={"trial_id": kind, "candidate_id": candidate["id"],
                   "candidate_count": 1, "validation_performed": True,
                   "intervention_applied": sha(artifact) != sha(source),
                   "score_before": baseline, "score_after_trial": after},
            checkpoint_id=plan["source_sha256"],
            evaluator_id="OSWorld-V2.metrics.score_young_modulus_report",
            evaluator_kind="official_task_evaluator", execution_mode="host_direct_edit")
        if sample["causal_contrast"] != item["frozen_causal_contrast"] or \
           sample["causal_model_features"] != item["frozen_model_features"]:
            raise RuntimeError("Pretrial causal features changed")
        samples.append(sample)
        results.append({"kind": kind, "candidate_id": candidate["id"],
                        "baseline_score": baseline, "score_after": after,
                        "delta": after - baseline, "artifact": str(artifact.resolve()),
                        "artifact_sha256": sha(artifact), "actual_change": actual})
    (TRIAL_DIR / "direct_trial_results.json").write_text(
        json.dumps({"plan_sha256": sha(plan_path), "results": results},
                   ensure_ascii=False, indent=2) + "\n")
    added = append_jsonl(TRIAL_DIR / "direct_trial_samples.jsonl", samples)
    print(json.dumps({"baseline": baseline, "samples_added": added,
                      "results": [{k: r[k] for k in ("kind", "score_after", "delta")}
                                  for r in results]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
