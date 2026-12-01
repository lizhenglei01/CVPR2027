#!/usr/bin/env bash
# Source this file to resolve code and writable outputs to this copied workspace.
_ONLINEMAM_ICML_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RSIAGENT_ROOT="${_ONLINEMAM_ICML_ROOT}/RSIAgent"
export OSWORLD_ROOT="${_ONLINEMAM_ICML_ROOT}/OSWorld-V2"
export PYTHONPATH="${RSIAGENT_ROOT}:${OSWORLD_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export OSWORLD_FILE_BASE_URL="${_ONLINEMAM_ICML_ROOT}/osworld_v2_assets"
# The copied Docker provider mounts this existing base image read-only.
export OSWORLD_DOCKER_VM_DIR="/mnt/docker_disk/tmp/data/v2_vm_clean2"
# Any future guest changes belong to a new local working disk, never the base.
export OSWORLD_DOCKER_VM_STATE_DIR="${_ONLINEMAM_ICML_ROOT}/runs/manual/vm_state"
unset _ONLINEMAM_ICML_ROOT
