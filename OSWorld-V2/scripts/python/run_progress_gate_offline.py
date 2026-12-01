#!/usr/bin/env python3
"""Run the minimal Progress Gate over one or more existing trajectories."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("trajectories", nargs="+", type=Path)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for traj in args.trajectories:
        name = traj.parent.parent.name if traj.parent.name == "input_osworld" else traj.stem
        out = args.output_dir / f"{name}_progress_gate.json"
        subprocess.run([sys.executable, str(Path(__file__).with_name("progress_gate.py")), str(traj), "--output", str(out)], check=True)
        data = json.loads(out.read_text(encoding="utf-8"))
        decisions = data["decisions"]
        counts = {s: sum(d["state"] == s for d in decisions) for s in ("OBSERVE", "EXECUTE", "RECOVER")}
        first = {}
        for d in decisions:
            first.setdefault(d["state"], d["step"])
        print(json.dumps({"run": name, "counts": counts, "first": first, "output": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
