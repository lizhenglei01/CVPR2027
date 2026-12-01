"""Evidence boundaries for MAM actions.

This module records compact, replayable metadata around Actor actions.  It does
not change the baseline/rsi loop and never treats a command exit code as proof
that the requested GUI state is correct.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import time
import difflib
from collections import deque
from pathlib import Path
import ast


_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])/(?:[A-Za-z0-9_@%+=:,.-]+/)*[A-Za-z0-9_@%+=:,.-]+"
)
_ARTIFACT_SUFFIXES = (
    ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx", ".ods", ".odt",
    ".pdf", ".csv", ".json", ".xml", ".html", ".htm", ".txt", ".md",
    ".tex", ".bib",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp3", ".wav", ".mp4",
    ".webm", ".rpp", ".step", ".stp", ".stl", ".svg",
)
_IGNORED_PREFIXES = ("/proc/", "/sys/", "/dev/", "/usr/", "/bin/", "/sbin/", "/opt/")
_FACTS_MARKER = "MAM_FILE_FACTS="
_MAX_HASH_FILE_BYTES = 16 * 1024 * 1024
_MAX_HASH_BATCH_BYTES = 32 * 1024 * 1024
_MAX_TEXT_PREVIEW_BYTES = 12 * 1024
_MAX_TEXT_PREVIEW_BATCH_BYTES = 24 * 1024
_MAX_DIFF_LINES = 80
_MAX_DIFF_CHARS = 6000

_FILE_FACTS_SCRIPT = '''import hashlib, json, os, stat, time
paths = %r
remaining = %d
preview_remaining = %d
deadline = time.monotonic() + 2
text_suffixes = ('.txt', '.md', '.tex', '.bib', '.csv', '.json', '.xml',
                 '.html', '.htm', '.py', '.sh', '.yaml', '.yml', '.toml',
                 '.ini', '.cfg', '.log')
facts = {}
for path in paths:
    item = {}
    facts[path] = item
    try:
        before = os.stat(path)
        item.update(exists=True, bytes=before.st_size, mtime=before.st_mtime,
                    mtime_ns=before.st_mtime_ns)
        if not stat.S_ISREG(before.st_mode):
            item['capture_status'] = 'not_regular_file'
            continue
        suffix = os.path.splitext(path)[1].lower()
        if suffix in text_suffixes and preview_remaining > 0:
            preview_limit = min(%d, preview_remaining)
            try:
                with open(path, 'rb') as stream:
                    raw = stream.read(preview_limit + 1)
                truncated = len(raw) > preview_limit
                if truncated:
                    raw = raw[:preview_limit]
                item['content_preview'] = raw.decode('utf-8', 'replace')
                item['content_preview_truncated'] = truncated
                item['content_capture_status'] = 'captured'
                preview_remaining -= len(raw)
            except Exception as error:
                item['content_capture_status'] = 'unavailable'
                item['content_error_type'] = type(error).__name__
        elif suffix in text_suffixes:
            item['content_capture_status'] = 'preview_budget_exhausted'
        else:
            item['content_capture_status'] = 'not_text_candidate'
        if before.st_size > min(%d, remaining):
            item['capture_status'] = 'hash_size_limit'
            continue
        digest = hashlib.sha256()
        count = 0
        with open(path, 'rb') as stream:
            while True:
                if time.monotonic() > deadline:
                    raise TimeoutError('file hashing time limit')
                block = stream.read(256 * 1024)
                if not block:
                    break
                count += len(block)
                remaining -= len(block)
                if remaining < 0 or count > %d:
                    raise ValueError('file hashing byte limit')
                digest.update(block)
        after = os.stat(path)
        unchanged = (before.st_size, before.st_mtime_ns, before.st_ino) == (
            after.st_size, after.st_mtime_ns, after.st_ino)
        if unchanged:
            item.update(sha256=digest.hexdigest(), capture_status='captured')
        else:
            item['capture_status'] = 'changed_during_capture'
    except FileNotFoundError:
        item.update(exists=False, capture_status='absent')
    except Exception as error:
        item.update(capture_status='unavailable', error_type=type(error).__name__)
print('MAM_FILE_FACTS=' + json.dumps(facts))
'''


def candidate_paths(*texts: str, explicit: list[str] | None = None) -> list[str]:
    """Extract likely user/task artifacts without scanning the guest filesystem.

    Actor programs commonly build guest paths with ``Path.home() / ...`` and
    variables.  Resolve only literal, statically visible path fragments; never
    walk the guest filesystem or execute Actor code while collecting evidence.
    """
    values = set(str(path) for path in (explicit or []) if path)
    for text in texts:
        text = str(text or "")
        for path in _PATH_RE.findall(str(text or "")):
            if path.startswith(_IGNORED_PREFIXES):
                continue
            if path.startswith(("/home/", "/tmp/", "/mnt/", "/workspace/")):
                if path.lower().endswith(_ARTIFACT_SUFFIXES):
                    values.add(path)
        values.update(_literal_path_expressions(text))
    return sorted(values)[:24]


def _literal_path_expressions(text: str) -> set[str]:
    """Resolve simple pathlib expressions used in Actor code.

    This intentionally handles only literal expressions such as
    ``project = Path.home() / 'Documents/report'`` and
    ``tex = project / 'main.tex'``.  Dynamic values remain the Verifier's
    responsibility to discover with its own current-state tools.
    """
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, TypeError):
        return set()

    aliases: dict[str, str] = {}
    found: set[str] = set()
    pathlib_names = {"pathlib"}
    path_names = {"Path"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            pathlib_names.update(alias.asname or alias.name for alias in node.names
                                 if alias.name == "pathlib")
        elif isinstance(node, ast.ImportFrom) and node.module == "pathlib":
            path_names.update(alias.asname or alias.name for alias in node.names
                              if alias.name == "Path")

    def literal(node):
        return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None

    def is_path_constructor(node):
        return (
            isinstance(node, ast.Name) and node.id in path_names
        ) or (
            isinstance(node, ast.Attribute) and node.attr == "Path"
            and isinstance(node.value, ast.Name) and node.value.id in pathlib_names
        )

    def base(node):
        if isinstance(node, ast.Name):
            return aliases.get(node.id)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if is_path_constructor(node.func.value) and node.func.attr == "home" \
                    and not node.args and not node.keywords:
                return "/home/user"
        if isinstance(node, ast.Call) and is_path_constructor(node.func):
            if len(node.args) == 1 and not node.keywords:
                path = literal(node.args[0])
                if path and path.startswith("/") and ".." not in Path(path).parts:
                    return path
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            left = base(node.left)
            right = literal(node.right)
            if left and right and not right.startswith("/") and ".." not in Path(right).parts:
                return f"{left.rstrip('/')}/{right.lstrip('/')}"
        return None

    # A few passes resolve aliases in source order while remaining purely
    # syntactic.  This covers the normal Actor pattern without guessing data.
    for _ in range(3):
        changed = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            value = base(node.value)
            if not value:
                continue
            for target in node.targets:
                if isinstance(target, ast.Name) and aliases.get(target.id) != value:
                    aliases[target.id] = value
                    changed = True
                    if value.lower().endswith(_ARTIFACT_SUFFIXES):
                        found.add(value)
        if not changed:
            break

    for value in aliases.values():
        if value.lower().endswith(_ARTIFACT_SUFFIXES):
            found.add(value)

    # Also cover a direct expression used as an argument, e.g. read_text(Path.home()
    # / 'Documents/report.tex'), without treating arbitrary strings as files.
    for node in ast.walk(tree):
        value = base(node)
        if value and value.lower().endswith(_ARTIFACT_SUFFIXES):
            found.add(value)
    return {path for path in found if path.startswith(("/home/", "/tmp/", "/mnt/", "/workspace/"))}


def _local_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()


def _remote_file_facts(vm, paths: list[str]) -> dict[str, dict]:
    """Read-only guest metadata/hash for a bounded list of candidate files."""
    if not paths:
        return {}
    if not hasattr(vm, "run_command"):
        return {path: {"capture_status": "unavailable", "error_type": "NoCommandInterface"}
                for path in paths}
    script = _FILE_FACTS_SCRIPT % (paths, _MAX_HASH_BATCH_BYTES,
                                  _MAX_TEXT_PREVIEW_BATCH_BYTES,
                                  _MAX_TEXT_PREVIEW_BYTES,
                                  _MAX_HASH_FILE_BYTES, _MAX_HASH_FILE_BYTES)
    try:
        output = vm.run_command("python3 -c " + shlex.quote(script), timeout=5, cap=60000)
        line = next(line for line in str(output or "").splitlines()
                    if line.startswith(_FACTS_MARKER))
        facts = json.loads(line[len(_FACTS_MARKER):])
        if not isinstance(facts, dict) or any(not isinstance(value, dict)
                                             for value in facts.values()):
            raise ValueError("Malformed guest file facts")
        return {path: facts.get(path, {"capture_status": "missing_record"}) for path in paths}
    except Exception as error:  # evidence collection must not affect the Actor
        return {"__capture_error__": {"error_type": type(error).__name__, "error": str(error)}}


def _content_changes(before: dict, after: dict) -> list[dict]:
    """Summarize bounded content changes without treating them as completion proof."""
    paths = sorted((set(before) | set(after)) - {"__capture_error__"})
    changes = []
    for path in paths:
        before_item = before.get(path) or {}
        after_item = after.get(path) or {}
        before_preview = before_item.get("content_preview")
        after_preview = after_item.get("content_preview")
        if before_item.get("exists") is False and after_item.get("exists"):
            status = "added"
        elif before_item.get("exists") and after_item.get("exists") is False:
            status = "removed"
        elif before_preview is not None and after_preview is not None:
            before_hash = before_item.get("sha256")
            after_hash = after_item.get("sha256")
            if before_preview != after_preview:
                status = "changed"
            elif before_hash and after_hash:
                status = "unchanged" if before_hash == after_hash else "changed"
            else:
                status = "not_captured"
        elif before_item.get("sha256") and after_item.get("sha256"):
            status = "unchanged" if before_item["sha256"] == after_item["sha256"] else "changed"
        else:
            status = "not_captured"

        item = {
            "path": path,
            "status": status,
            "before_preview_truncated": bool(before_item.get("content_preview_truncated")),
            "after_preview_truncated": bool(after_item.get("content_preview_truncated")),
        }
        if before_preview is not None and after_preview is not None and before_preview != after_preview:
            raw_diff_lines = list(difflib.unified_diff(
                before_preview.splitlines(), after_preview.splitlines(),
                fromfile=f"{path} (before)", tofile=f"{path} (after)",
                lineterm="", n=1))
            diff_lines = [
                line if len(line) <= 512 else line[:250] + " [line truncated] " + line[-250:]
                for line in raw_diff_lines
            ]
            diff_text = "\n".join(diff_lines)
            item["unified_diff"] = diff_text[:_MAX_DIFF_CHARS]
            item["diff_truncated"] = (len(diff_lines) > _MAX_DIFF_LINES
                                      or len(diff_text) > _MAX_DIFF_CHARS
                                      or diff_lines != raw_diff_lines)
            if len(diff_lines) > _MAX_DIFF_LINES:
                item["unified_diff"] = "\n".join(diff_lines[:_MAX_DIFF_LINES])[:_MAX_DIFF_CHARS]
        elif status == "not_captured":
            item["reason"] = "bounded content preview or file facts unavailable"
        elif status == "changed" and before_preview is not None \
                and after_preview is not None and before_preview == after_preview:
            item["reason"] = "file hash changed outside the captured text preview"
        changes.append(item)
    return changes


class ActionEvidenceRecorder:
    """MAM-only action boundary recorder attached to one Controller."""

    def __init__(self, root, vm):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.vm = vm
        self.path = self.root / "action_evidence.jsonl"
        self.next_id = 1
        self.pending: dict[str, dict] = {}
        self.recent = deque(maxlen=8)

    def _write(self, payload: dict) -> None:
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def start(self, event: dict) -> str:
        action_id = f"A{self.next_id}"
        self.next_id += 1
        code = str(event.get("code") or "")
        text = "\n".join(str(event.get(key) or "") for key in ("path", "question", "observation"))
        paths = candidate_paths(code, text, explicit=event.get("paths"))
        capture_started = time.monotonic()
        before = _remote_file_facts(self.vm, paths)
        record = {
            "action_event_id": action_id,
            "phase": "start",
            "action_type": event.get("action_type", "unknown"),
            "iters": event.get("iters"),
            "timestamp": event.get("timestamp", time.time()),
            "code_sha256": _local_digest(code) if code else None,
            "code_bytes": len(code.encode("utf-8")),
            "candidate_paths": paths,
            "before": before,
            "before_capture_seconds": time.monotonic() - capture_started,
            "visual_evidence": "look_action_required_for_program" if event.get("action_type") == "program" else "look_boundary",
        }
        self.pending[action_id] = record
        self._write(record)
        return action_id

    def complete(self, event: dict) -> None:
        action_id = str(event.get("action_event_id") or "")
        record = self.pending.pop(action_id, None)
        if record is None:
            self._write({"phase": "complete_without_start", "action_event_id": action_id,
                         "iters": event.get("iters"), "timestamp": time.time()})
            return
        code = str(event.get("code") or "")
        stdout = str(event.get("stdout") or "")
        paths = candidate_paths(code, stdout, explicit=record["candidate_paths"])
        capture_started = time.monotonic()
        after = _remote_file_facts(self.vm, paths)
        record.update({
            "phase": "complete",
            "completed_iters": event.get("iters"),
            "completed_timestamp": event.get("timestamp", time.time()),
            "exit_code": event.get("exit_code"),
            "timed_out": bool(event.get("timed_out", False)),
            "infra_fail": bool(event.get("infra_fail", False)),
            "stdout_sha256": _local_digest(stdout),
            "stdout_bytes": len(stdout.encode("utf-8", "replace")),
            "candidate_paths": paths,
            "after": after,
            "content_changes": _content_changes(record.get("before", {}), after),
            "after_capture_seconds": time.monotonic() - capture_started,
            "image_paths": list(event.get("image_paths") or []),
            "result_summary": {
                "exit_code": event.get("exit_code"),
                "stdout_present": bool(stdout),
                "visual_capture": bool(event.get("image_paths")),
            },
        })
        self._write(record)
        self.recent.append(record)

    def verification_context(self) -> str:
        """Bounded mechanical leads; never supply an Actor completion verdict."""
        fact_keys = (
            "exists", "bytes", "mtime_ns", "sha256", "capture_status",
            "content_capture_status", "content_preview_truncated",
        )

        def compact_facts(facts):
            return {
                path: {key: item[key] for key in fact_keys if key in item}
                for path, item in facts.items() if isinstance(item, dict)
            }

        rows = []
        for record in reversed(self.recent):
            row = {key: record[key] for key in (
                "action_event_id", "action_type", "iters", "completed_iters",
                "candidate_paths", "exit_code", "timed_out",
                "infra_fail") if key in record}
            row["before"] = compact_facts(record.get("before", {}))
            row["after"] = compact_facts(record.get("after", {}))
            row["content_changes"] = [
                {**{key: change[key] for key in (
                    "path", "status", "reason", "before_preview_truncated",
                    "after_preview_truncated", "diff_truncated") if key in change},
                 **({"unified_diff": change["unified_diff"][:1600]}
                    if change.get("unified_diff") else {})}
                for change in record.get("content_changes", [])
            ]
            # Host image paths are not guest-readable witnesses. Existing Actor
            # Looks are leads, not evidence from the current independent inspection.
            row["actor_look_image_count"] = len(record.get("image_paths", []))
            if len(json.dumps(rows + [row])) > 14000:
                row["content_changes"] = [
                    {key: change[key] for key in ("path", "status", "reason")
                     if key in change}
                    for change in row["content_changes"]
                ]
            if len(json.dumps(rows + [row])) > 14000:
                if rows:
                    break
                row = {key: row[key] for key in (
                    "action_event_id", "action_type", "iters", "completed_iters",
                    "exit_code", "timed_out", "infra_fail") if key in row}
                row["candidate_paths"] = record.get("candidate_paths", [])[:8]
                row["evidence_summary_truncated"] = True
            rows.append(row)
        if not rows:
            return ""
        return (
            "\nMAM ACTION EVIDENCE LEADS (partial recent history, not completion proof):\n"
            "These are mechanical action-boundary observations, not the Actor's reasoning. "
            "A hash change proves only different bytes; unchanged bytes do not prove an "
            "ineffective action (GUI, mail and web state may change elsewhere). "
            "Metadata, successful commands and prior Actor Looks cannot alone establish "
            "SATISFIED or VIOLATED. Independently read the CURRENT target and the property "
            "required by the original task using your existing tools. For replacement or "
            "deletion check the old content at the intended location as well as the new "
            "content. Missing captures are UNKNOWN evidence, not task failure. "
            "Quote only your own current investigation observations in the report.\n"
            + json.dumps({"actions": list(reversed(rows))}, ensure_ascii=True))
