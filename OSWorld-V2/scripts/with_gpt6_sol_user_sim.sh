#!/usr/bin/env bash
set -euo pipefail

# Run an OSWorld HITL task with its simulated user on the authenticated Codex
# Relay. The official task source and evaluator remain unchanged.
export OSWORLD_USER_SIM_PROVIDER=codex_relay
export OSWORLD_USER_SIM_MODEL=gpt-6-sol
export OSWORLD_USER_SIM_REASONING_EFFORT=high

exec "$@"
