"""Host-controlled CAD dependency checks and candidate export."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import shlex

import requests

log = logging.getLogger("rsiagent.cad_environment")

_PROBE = r'''
import os, tempfile
import FreeCAD as App
import Part
import numpy
import scipy
with tempfile.TemporaryDirectory(prefix="rsi-cad-preflight-") as directory:
    doc = App.newDocument("InfrastructureProbe")
    obj = doc.addObject("PartDesign::Feature", "Probe")
    obj.Shape = Part.makeBox(2, 3, 4)
    doc.recompute()
    path = os.path.join(directory, "probe.step")
    Part.export([obj], path)
    shape = Part.Shape()
    shape.read(path)
    assert shape.isValid() and len(shape.Solids) == 1
    assert abs(shape.Volume - 24) < 1e-6
    App.closeDocument(doc.Name)
print("RSI_CAD_PREFLIGHT_OK", flush=True)
'''


def _execute(env, script, timeout=120):
    response = requests.post(
        env.controller.http_server + "/execute",
        json={"command": ["bash", "-c", script], "shell": False,
              "timeout": timeout}, timeout=timeout + 15)
    response.raise_for_status()
    result = response.json()
    if result.get("returncode") != 0:
        raise RuntimeError("CAD environment command failed: " + json.dumps(result)[-6000:])
    return result


def ensure_freecad(env, *, install=False):
    """Check native STEP roundtrip without looking at any task/evaluator assets."""
    script = (
        "set -eu\ncommand -v freecad\ncommand -v freecadcmd\n"
        "scratch=$(mktemp -d)\ntrap 'rm -rf \"$scratch\"' EXIT\n"
        "printf %s " + shlex.quote(_PROBE) + " > \"$scratch/probe.py\"\n"
        "freecadcmd \"$scratch/probe.py\" > \"$scratch/output\" 2>&1\n"
        "cat \"$scratch/output\"\ngrep -q RSI_CAD_PREFLIGHT_OK \"$scratch/output\"\n")
    try:
        result = _execute(env, script)
    except (RuntimeError, requests.RequestException):
        if not install:
            raise
        proxy = os.environ.get("RSIAGENT_GUEST_APT_PROXY", "").strip()
        # The host owns provisioning; credentials are never put in Agent prompts.
        passwords = list(dict.fromkeys([env.client_password,
                                       "osworld-public-evaluation", "password"]))
        credentials = " ".join(shlex.quote(p) for p in passwords if p)
        install_script = """set -eu
chosen=''
for candidate in CREDENTIALS; do
    if printf '%s\n' "$candidate" | sudo -S -p '' -v 2>/dev/null; then
        chosen="$candidate"
        break
    fi
done
test -n "$chosen" || { echo 'CAD provisioning sudo authentication failed'; exit 1; }
sudo_cmd() { printf '%s\n' "$chosen" | sudo -S -p '' "$@"; }
apt_options=(-o Acquire::http::Proxy=PROXY -o Acquire::https::Proxy=PROXY
             -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30
             -o Acquire::Retries=1 -o Acquire::ForceIPv4=true
             -o DPkg::Lock::Timeout=60)
# The base VM already has Ubuntu package indexes. Avoid a full update here:
# unrelated third-party repositories can stall and consume the task deadline.
sudo_cmd env DEBIAN_FRONTEND=noninteractive apt-get "${apt_options[@]}" install -y --no-install-recommends freecad python3-numpy python3-scipy
sudo_cmd apt-get clean
sudo -k
""".replace("CREDENTIALS", credentials).replace("PROXY", shlex.quote(proxy or "DIRECT"))
        log.info("Provisioning native FreeCAD dependencies with guest APT route %s",
                 "configured proxy" if proxy and proxy != "DIRECT" else "direct")
        try:
            _execute(env, install_script, timeout=1200)
        except RuntimeError as error:
            if not proxy or proxy == "DIRECT" or not any(
                    marker in str(error) for marker in ("502", "503", "Failed to fetch", "Connection failed")):
                raise
            log.warning("APT proxy route failed; retrying cached installation using direct repository access")
            direct_script = install_script.replace(
                "Acquire::http::Proxy=" + shlex.quote(proxy), "Acquire::http::Proxy=DIRECT").replace(
                "Acquire::https::Proxy=" + shlex.quote(proxy), "Acquire::https::Proxy=DIRECT")
            _execute(env, direct_script, timeout=600)
        result = _execute(env, script)
    log.info("Native FreeCAD STEP export/import and NumPy/SciPy preflight passed")
    return result


def uses_freecad(task_config):
    apps = (task_config.get("related_apps", []) if isinstance(task_config, dict)
            else getattr(task_config, "related_apps", []))
    return "freecad" in [str(app).lower() for app in apps]


def archive_cad_candidate(env, destination):
    """Copy only user CAD deliverables, preserving bytes and recording hashes."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    script = r'''
import json, pathlib
root = pathlib.Path('/home/user/Documents/FreeCAD')
files = []
if root.is_dir():
    for p in sorted(root.rglob('*')):
        if p.is_symlink() or not p.is_file() or p.suffix.lower() not in {'.step', '.stp', '.fcstd'}:
            continue
        if not p.resolve().is_relative_to(root.resolve()):
            continue
        files.append({'path': str(p), 'relative': str(p.relative_to(root)), 'bytes': p.stat().st_size})
print(json.dumps(files))
'''
    response = requests.post(env.controller.http_server + "/execute",
                             json={"command": ["python3", "-c", script],
                                   "shell": False, "timeout": 10}, timeout=15)
    response.raise_for_status()
    listing = response.json()
    if listing.get("returncode") != 0:
        raise RuntimeError("Could not list CAD candidate files")
    records = json.loads(listing["output"])
    for record in records:
        relative = Path(record["relative"])
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError("Invalid CAD archive path")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        response = requests.post(env.controller.http_server + "/file",
                                 data={"file_path": record["path"]}, timeout=15)
        response.raise_for_status()
        data = response.content
        if len(data) != record["bytes"]:
            raise RuntimeError("CAD file changed while being archived: " + record["path"])
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_bytes(data)
        temporary.replace(target)
        record["sha256"] = hashlib.sha256(data).hexdigest()
    (destination / "manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    log.info("Archived %d CAD deliverables to %s", len(records), destination)
    return records
