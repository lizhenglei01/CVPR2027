# Third-party context-management audit

This is the initial code-level audit for the ContextGuard research line. The
repositories below were cloned from their official GitHub locations. No
benchmark, training job, or API-consuming example was run during this audit.

## Frozen sources

| Project | Official repository | License | HEAD commit | Initial role in our work |
| --- | --- | --- | --- | --- |
| LongHorizon-Harness | `AMAP-ML/LongHorizon-Harness` | MIT | `a1dd930614972b92361c1b9cd6aac441a6db5a65` | architecture/reference; possible later adapter study |
| ACON | `microsoft/acon` | MIT | `d63f9ae18959dc7215ff62899c94c5e8c56847ae` | compression design/component reference |
| MemGUI-Agent | `kwai/MemGUI-Agent` | Apache-2.0 | `39472615c01192b28173b74fc2a22d92956ede14` | GUI memory design reference, not an external plugin |

Local checkouts:

- `third_party/LongHorizon-Harness`
- `third_party/acon`
- `third_party/MemGUI-Agent`

## Findings

### LongHorizon-Harness

Relevant modules:

- `src/lh_harness/manager.py`: round orchestration and externally maintained
  task state.
- `src/lh_harness/adapters/base.py`: `AgentAdapter` boundary.
- `src/lh_harness/adapters/deepseek_harness.py`: DeepSeek Harness CLI adapter.
- `src/lh_harness/auditor_agent.py` and `src/lh_harness/environment/*`:
  auditor/environment boundary and verified state handling.
- `src/lh_harness/trajectory_artifacts.py`: persisted trajectory artifacts.

The repository is a genuine outer harness: Manager, Executor, and Auditor are
separate roles, and execution rounds use fresh context reconstructed from
task state and verification evidence. It is therefore the strongest source
for our adapter/state boundary design.

Important limitation for direct reuse: the checked-in README describes the
DeepSeek integration as phase-1 CLI support. GUI computer-use and MCP support
are explicitly not part of that DeepSeek path. It is not a drop-in adapter for
the current DeepSeek Harness GUI/OSWorld loop.

Decision: reuse the interface ideas and state/audit schema only after a small
compatibility test. Do not copy its Manager/Executor behavior into
`ContextGuard-v0`; that would change decision/control logic.

### ACON

Relevant modules:

- `src/productive_agents/ctxopt/base.py`: common context-optimizer base.
- `src/productive_agents/ctxopt/history_optimizer.py`: history compression.
- `src/productive_agents/ctxopt/obs_optimizer.py`: observation compression and
  threshold checks.
- `src/productive_agents/agents/base.py`: Agent prompt/context construction
  and environment loop.
- `experiments/*/configs/context_opt/*`: compression configuration examples.

ACON has the clearest directly relevant compression concepts: separate history
and observation optimization, configurable thresholds, prompt templates, and
optional distillation. Its published pipeline is organized around an Agent,
Environment, Compressor, and evaluation loop.

Important limitation for our plugin goal: the optimizer is called from the
Agent/LLM flow and can issue additional LLM requests. It is not already a
transparent middleware layer that can intercept an arbitrary external Agent.

Decision: use ACON as the first compression baseline/design reference. If we
reuse code, isolate it behind our own adapter and record the exact files and
commit. `ContextGuard-v0` must only compact/select context; its prompts must
not contain execution commands or Progress Gate policy.

### MemGUI-Agent

Relevant public surfaces:

- `README.md`: ConAct, Folded Action History, Folded UI State, and Recent Step
  Record.
- `data/memgui3k/training_data_converter/*`: trajectory/memory data schema.
- `evaluation/memgui3k_offline_eval/*`: action and memory-action evaluation.
- `training/ms_swift/*`: released SFT template.

The repository is real open source and includes data conversion, offline
evaluation, and training utilities. However, the public checkout does not
contain a standalone external context controller for arbitrary agents.
ConAct makes memory folding part of the model response/action space. That is
an Agent architecture/protocol, not a transparent ContextGuard plugin.

Decision: use the three folded fields and trajectory schema as design
references; reimplement only the minimum needed for an external adapter. Do
not label a MemGUI-style implementation as direct MemGUI reuse unless a
specific file/module is actually imported and its license/commit is recorded.

## Reuse boundary for our implementation

### ContextGuard-v0: pure Context Hygiene

Allowed:

- recent-window retention;
- old screenshot eviction;
- folding old tool results and reasoning;
- task/state summary storage;
- threshold-based early compaction;
- token/context-length accounting.

Forbidden in v0:

- “must execute now” instructions;
- observation limits or execution forcing;
- failure diagnosis or recovery actions;
- Task080-specific answers or hard-coded workbook rules;
- changing the Base Agent's decision policy.

The implementation boundary is:

```text
ContextGuard Core
        |
   Adapter Interface
        |
  DeepSeek adapter   (first real implementation)
  Claude adapter     (interface only for now)
  GPT adapter        (interface only for now)
```

### Later ablations

- `ContextGuard-v0`: compression/retention only.
- `Progress Monitor`: continuous observation, information gain, environment
  change, and execution debt.
- `Recovery-v1`: Progress Monitor plus Progress Gate, directed recovery, and
  post-recovery verification.

Task080 will be the first engineering/debug case, not the final generality
claim. After the DeepSeek adapter works, smoke tests must include different
OSWorld categories such as table, document, browser, and multi-application
tasks. Every run must report non-cache input, cache-read, output, reasoning,
total tokens, context length, API calls, screenshot/read_image calls, and
actual cost when available.

## Current status

- Downloaded and commit-pinned: complete.
- License and source-surface audit: complete.
- Dependencies installed: intentionally not done.
- ContextGuard implementation: not started.
- DeepSeek adapter implementation: not started.
- Task080 ContextGuard-v0 A/B: not started.

## DeepSeek Harness official compaction audit

The first compression experiment uses the official package already shipped by
DeepSeek Harness, not a new compressor in this repository:

`/home/lzl/deepseek-harness/packages/compaction/compaction-basic`

Source-level behavior confirmed from `src/config.ts`, `src/index.ts`,
`src/region.ts`, `src/summarizer.ts`, and the package README:

- Default pressure trigger: `floor(contextWindow * 0.8)`.
- Default verbatim recent tail: `floor(contextWindow * 0.16)` tokens.
- Pressure is checked in `agent/pre-step` using the routed model's
  `ctx.tokenMeter` measurement.
- The selected span starts after the system head, ends at an older balanced
  boundary, and never splits a tool-call/result pair.
- The default compaction replaces the selected span with one text checkpoint;
  it does not reduce the system prompt, tool schemas, or session prefix.
- Summarization replays the system prompt, tool schemas, and selected history,
  then makes one additional `ctx.llm.stream()` request with
  `purpose: "compaction"`. Only returned text is stored; reasoning and tool
  calls from that auxiliary request are not placed in the checkpoint.
- Images in the summarizer output are rejected. Input screenshots are replayed
  as part of the selected history/tool schema and are not independently
  evicted by `compaction-basic`.
- The optional official `dsh-compaction-tool-result-pruner` can rewrite large
  tool results without a model call, but it runs only after a compaction trigger
  qualifies. The current sdk profile mounts this pruner, so the raw control
  explicitly disables both it and `compaction-basic`.

The current model is `deepseek-v4-flash-vision-exp`. Therefore the default
trigger is not assumed to be effective: the run artifacts must record the
routed `contextWindow` and actual `compaction/start`, `compaction/summary`, and
`compaction/end` events. If no compaction event appears by step 500, that is a
valid result rather than an implementation failure.

The three Task080 arms are now defined in
`scripts/python/run_task080_dsh_arm.py`:

1. `raw`: official backend and official tool-result pruner disabled.
2. `compaction-default`: sdk profile defaults (`0.8` trigger, `0.16` tail).
3. `compaction-early`: same official backend and algorithm, with
   `thresholdRatio: 0.10` and `retainRatio: 0.05` (100,000-token trigger and
   50,000-token recent tail for the current 1,000,000-token model context).
   The retention is deliberately below the trigger to satisfy the official
   backend's configuration invariant.

The two patch files passed `dsh --dump-config`; the raw dump shows both rows
disabled and the early dump shows the official backend with `thresholdRatio:
0.1` and `0.05`. No complete benchmark result has been recorded for the early
arm yet.

The next step is to run these three arms with the same Task080 orchestration
and then parse their raw sessions at 50-step checkpoints. A ContextGuard
adapter will only be considered after this official-compaction comparison.
