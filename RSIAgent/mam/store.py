"""Immutable candidates plus an atomic per-run active-version registry."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import uuid


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


class VersionStore:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.registry = self.root / "registry.json"
        if not self.registry.exists():
            atomic_json(self.registry, {"memory": None, "skill": None})

    def active(self):
        return json.loads(self.registry.read_text())

    def candidate(self, layer, files, metadata):
        if layer not in {"memory", "skill"} or not files:
            raise ValueError("candidate must contain memory or skill files")
        from mam.skill_bundle import validate_files
        validate_files(layer, files)
        version = uuid.uuid4().hex
        root = self.root / "versions" / layer / version
        root.mkdir(parents=True)
        for name, text in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        manifest = {name: hashlib.sha256(text.encode()).hexdigest()
                    for name, text in files.items()}
        record = {"version": version, "layer": layer, "path": str(root),
                  "files": manifest, "metadata": metadata}
        atomic_json(root / "candidate.json", record)
        return record

    def content(self, record):
        result = {}
        if record['layer'] not in {'memory', 'skill'} or not re.fullmatch(
                r'[a-f0-9]{32}', record['version']):
            raise ValueError('Invalid component identity')
        root = self.root / 'versions' / record['layer'] / record['version']
        if root.is_symlink() or Path(record['path']).resolve() != root:
            raise ValueError('Component belongs to a different store')
        for name, digest in record["files"].items():
            path = root / name
            if path.is_symlink() or root not in path.resolve().parents:
                raise ValueError("component escaped its immutable version")
            text = path.read_text()
            if hashlib.sha256(text.encode()).hexdigest() != digest:
                raise ValueError("component integrity check failed")
            result[name] = text
        return result

    def activate(self, record):
        self.content(record)
        current = self.active()
        current[record["layer"]] = record
        atomic_json(self.registry, current)

    def promote(self, record, destination):
        """Copy an integrity-checked candidate into an optional shared library.

        Promotion is deliberately separate from per-task activation.  A candidate
        can only reach this method after the online Verifier confirms behavior,
        and the destination is never allowed to be inside this run's store.
        """
        files = self.content(record)
        destination = Path(destination).expanduser().resolve()
        if destination == self.root or self.root in destination.parents:
            raise ValueError("shared promotion library must be outside the run store")
        target = destination / record["layer"] / record["version"]
        if target.exists():
            existing = {str(path.relative_to(target)): path.read_text()
                        for path in target.rglob("*") if path.is_file()
                        and path.name != "promotion.json"}
            if existing != files:
                raise ValueError("promotion target already contains different content")
            return target
        destination.mkdir(parents=True, exist_ok=True)
        staging = destination / record["layer"] / ("." + record["version"] + ".tmp-" + uuid.uuid4().hex)
        staging.mkdir(parents=True, exist_ok=False)
        try:
            for name, text in files.items():
                path = staging / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            atomic_json(staging / "promotion.json", {
                "version": record["version"],
                "layer": record["layer"],
                "source_run_store": str(self.root),
                "source_candidate": record,
                "files": {name: hashlib.sha256(text.encode()).hexdigest()
                          for name, text in files.items()},
                "promotion_scope": "component_library_only",
            })
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staging, target)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return target

    def event(self, data):
        with (self.root / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(data, ensure_ascii=False) + "\n")
