# Official AgentDebugX periodic Harness adapter

`agentdebugx-periodic.mjs` is the OSWorld experiment glue for the official
AgentDebugX implementation. It is not an RCA implementation and it does not
contain a Task080-specific recovery policy.

At Harness step 51, 101, ..., it invokes
`scripts/python/run_agentdebugx_checkpoints.py` for the completed checkpoint.
That runner preserves the OSWorld trajectory and screenshots, then calls the
official `agentdebug ingest` and `agentdebug diagnose --mode gui-rca` commands.
If the official report contains a finding and a suggestion, the plugin passes
that suggestion back to the original Harness agent as a normal user message.
The agent remains responsible for deciding and executing the next GUI action.

The recorder must run before the Harness session so that every state-changing
`computer` action has its corresponding screenshot. For a live OSWorld run,
pass `--vm-url http://127.0.0.1:5000` to obtain a fresh read-only `/screenshot`
after each action; this avoids relying on the mutable Harness screenshot path.
The adapter fails closed
when the trace directory or evidence directory is not configured; it never
creates synthetic screenshots for a missing observation.

## Configuration

```bash
export AGENTDEBUGX_PYTHON=/home/lzl/OSWorld-V2/.venv-agentdebugx/bin/python
export AGENTDEBUGX_BIN=/home/lzl/OSWorld-V2/.venv-agentdebugx/bin/agentdebug
export AGENTDEBUGX_CHECKPOINT_RUNNER=/home/lzl/OSWorld-V2/scripts/python/run_agentdebugx_checkpoints.py
export AGENTDEBUGX_GUI_TRACE_DIR=/absolute/path/to/live_osworld_trace
export AGENTDEBUGX_CHECKPOINT_OUT=/absolute/path/to/agentdebugx_checkpoints
export AGENTDEBUGX_CHECKPOINT_MODE=gui-rca
export AGENTDEBUGX_INTERVAL=50
export AGENTDEBUGX_MAX_STEPS=500
```

For an official comparison arm, load the patch together with the installed
`dsh-agentdebugx` bundle:

```bash
DSH_HOME=/home/lzl/dsh_task080_home \
  dsh --profile sdk --patch /home/lzl/OSWorld-V2/scripts/dsh/agentdebugx-periodic.patch.yml \
  --dump-config
```

The existing `sdk` profile already contains the official local
`dsh-agentdebugx` dependency. The patch above adds only this periodic
checkpoint listener. The old external `osworld-plugin/cuadebug-periodic.mjs`
is not used by this arm and must not be described as AgentDebugX.

Each checkpoint directory contains the copied OSWorld input, normalized trace,
official report, command stdout/stderr, and `recovery_injection.json`. The
aggregate `recovery_injections.jsonl` records whether a report was passed back
to Harness.
