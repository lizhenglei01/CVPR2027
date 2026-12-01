"""Pass archived Actor observations to a continuation without grading data.

Only files written within an original Actor iteration are eligible.  The
caller must supply that original run, rather than an evaluation or repair run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil


ACTOR_OBSERVATION_FILES = frozenset({"trace.txt", "program.py", "turn.txt", "look.json"})


def stage_historical_actor_observations(original_run: Path, destination: Path) -> dict:
    """Copy the original Actor's per-iteration observations with provenance.

    Evaluation reports, verifier folders, and files outside ``iter_N`` are
    excluded by construction.  Screenshot metadata is retained; an image is
    never claimed to be available merely because its old path was recorded.
    """
    original_run = Path(original_run)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    if not (original_run / "transcript.json").is_file():
        raise ValueError("Original Actor run has no transcript provenance")
    records = []
    for iteration in sorted(original_run.glob("iter_*"), key=lambda p: p.name):
        if (iteration.is_symlink() or not iteration.is_dir()
                or not iteration.name[5:].isdigit()):
            continue
        for name in sorted(ACTOR_OBSERVATION_FILES):
            source = iteration / name
            if source.is_symlink() or not source.is_file():
                continue
            relative = Path(iteration.name) / name
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            records.append({
                "path": relative.as_posix(),
                "bytes": target.stat().st_size,
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            })
    if not records:
        raise ValueError("Original Actor run has no archived iteration observations")
    manifest = {
        "source_run_id": original_run.name,
        "scope": "original_actor_iterations_only",
        "grading_or_verifier_files_staged": False,
        "image_files_staged": False,
        "records": records,
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest
