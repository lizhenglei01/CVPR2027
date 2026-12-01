#!/usr/bin/env python3
"""Flatten the recorded T076 continuation into one truthful iteration sequence.

This script only copies already-recorded files. It does not invoke an agent,
change the artifact, or rerun the evaluator.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/task_076/seed0_t076_object_dimension_online_20261026"
ATTRIBUTION = RUN / "reused_ranked_attribution.json"
REPAIR = RUN / "post_score/repair_001"


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, value) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iteration_number(path: Path) -> int:
    return int(path.name.rsplit("_", 1)[1])


def main() -> None:
    original_turns = sorted(
        (path for path in RUN.glob("iter_*") if iteration_number(path) <= 28),
        key=iteration_number,
    )
    continuation_turns = sorted(REPAIR.glob("iter_*"), key=iteration_number)
    if [iteration_number(path) for path in original_turns] != list(range(1, 29)):
        raise RuntimeError("Expected the original iter_01 through iter_28")
    if [iteration_number(path) for path in continuation_turns] != list(range(1, 7)):
        raise RuntimeError("Expected six recorded continuation Actor turns")
    if not ATTRIBUTION.exists():
        raise FileNotFoundError(ATTRIBUTION)
    for number in range(29, 36):
        if (RUN / f"iter_{number:02d}").exists():
            raise FileExistsError(f"Refusing to overwrite iter_{number:02d}")

    result_path = RUN / "result.json"
    transcript_path = RUN / "transcript.json"
    shutil.copy2(result_path, RUN / "runtime_result_before_flattening.json")
    shutil.copy2(transcript_path, RUN / "original_transcript_before_continuation.json")

    attribution = read_json(ATTRIBUTION)
    selected = attribution.get("ranked_queue", [None])[0]
    attribution_turn = RUN / "iter_29"
    attribution_turn.mkdir()
    shutil.copy2(ATTRIBUTION, attribution_turn / "attribution.json")
    (attribution_turn / "turn.txt").write_text(
        "MAM attribution selected the first ranked candidate for the recorded "
        "T076 continuation. No model call was rerun during flattening.\n"
    )
    write_json(
        attribution_turn / "trace_meta.json",
        {
            "phase": "attribution",
            "actor_turn": False,
            "attribution_reexecuted": False,
            "selected_candidate_rank": 1,
            "selected_candidate_id": selected.get("id") if selected else None,
        },
    )
    write_json(
        attribution_turn / "continuation_origin.json",
        {
            "iter": 29,
            "phase": "attribution",
            "source": "reused_ranked_attribution.json",
            "sha256": sha256(ATTRIBUTION),
            "actor_turn": False,
        },
    )

    copied_files = []
    for offset, source in enumerate(continuation_turns, start=30):
        target = RUN / f"iter_{offset:02d}"
        shutil.copytree(source, target)
        for source_file in source.rglob("*"):
            if not source_file.is_file():
                continue
            target_file = target / source_file.relative_to(source)
            if sha256(source_file) != sha256(target_file):
                raise RuntimeError(f"Copy verification failed: {source_file}")
            copied_files.append(
                {
                    "source": str(source.relative_to(RUN)),
                    "copy": str(target.relative_to(RUN)),
                    "file": str(source_file.relative_to(source)),
                    "sha256": sha256(source_file),
                }
            )
        write_json(
            target / "continuation_origin.json",
            {
                "iter": offset,
                "phase": "continuation_actor",
                "source": str(source.relative_to(RUN)),
                "source_actor_iter": iteration_number(source),
                "actor_turn": True,
            },
        )

    repair_transcript = read_json(REPAIR / "transcript.json")
    repair_transcript["segments"] = [
        {
            "phase": "original_actor",
            "first_iter": 1,
            "last_iter": 28,
            "messages_start": 0,
            "messages_end": 56,
            "source": "original_transcript_before_continuation.json",
        },
        {
            "phase": "continuation_actor",
            "first_iter": 30,
            "last_iter": 35,
            "messages_start": 56,
            "messages_end": 68,
            "source": "post_score/repair_001/transcript.json",
        },
    ]
    repair_transcript["non_actor_iterations"] = [
        {"iter": 29, "phase": "attribution", "source": "iter_29/attribution.json"}
    ]
    write_json(transcript_path, repair_transcript)

    result = read_json(result_path)
    result["runtime_iters_before_flattening"] = result.get("iters")
    result["iters"] = 35
    result["original_actor_iters"] = 28
    result["attribution_iters"] = 1
    result["continuation_actor_iters"] = 6
    result["actor_iters_total"] = 34
    result["flat_iteration_layout"] = {
        "original_actor": {"first": 1, "last": 28, "count": 28},
        "attribution": {"first": 29, "last": 29, "count": 1},
        "continuation_actor": {"first": 30, "last": 35, "count": 6},
    }
    write_json(result_path, result)

    layout = {
        "task": "task_076",
        "score_before": 0.9500000000000001,
        "score_after": result["score"],
        "iteration_count": 35,
        "layout": result["flat_iteration_layout"],
        "attribution_source": "reused_ranked_attribution.json",
        "continuation_source": "post_score/repair_001",
        "copies_verified_by_sha256": True,
        "copied_files": copied_files,
        "note": "Existing records were flattened; no agent or evaluator was rerun.",
    }
    write_json(RUN / "continuation_layout.json", layout)

    if len(list(RUN.glob("iter_*"))) != 35:
        raise RuntimeError("Flattened run does not contain exactly 35 iterations")
    if len(read_json(transcript_path)["messages"]) != 68:
        raise RuntimeError("Combined transcript does not contain 34 Actor exchanges")
    print(json.dumps({
        "run": str(RUN),
        "iterations": 35,
        "layout": result["flat_iteration_layout"],
        "score": result["score"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
