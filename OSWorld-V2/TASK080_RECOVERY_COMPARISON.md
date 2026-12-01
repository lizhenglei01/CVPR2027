# Task080 recovery comparison (work in progress)

This file is the comparison ledger for the shared Task080 experiment. It is
not yet a final result table: no fresh, uniform 500-step four-arm run has been
claimed until the baseline, official AgentDebugX arm, Ours-v1, and Ours-v2 all
share the same model, GUI-only permissions, coordinate protocol, assets, and
budget.

## Fixed protocol

- Model: `DeepSeek-V4-Flash-Vision-Exp`
- Runtime: DeepSeek Harness
- Tools: `computer` + `read_image` only
- Coordinates: normalized 0–1000, mapped to 1920×1080
- Task: official OSWorld-V2 Task080 setup/evaluator
- Budget: at most 500 logical steps
- Checkpoints: 50, 100, 150, 200, …
- Every checkpoint must retain the raw Harness session, one historical
  screenshot per tool step, AgentDebugX input/output, recovery decision/action,
  and evaluator output.
- The live evidence recorder is
  [`capture_harness_gui_trajectory.py`](/home/lzl/OSWorld-V2/scripts/python/capture_harness_gui_trajectory.py);
  it binds each post-action screenshot to the preceding state-changing
  `computer` call and never fabricates screenshots for missing steps.
- The official checkpoint runner is
  [`run_agentdebugx_checkpoints.py`](/home/lzl/OSWorld-V2/scripts/python/run_agentdebugx_checkpoints.py);
  it creates independent sliced inputs and stores the raw CLI stdout/stderr,
  normalized trace, and official report for each checkpoint.
- The DSH periodic listener is
  [`agentdebugx-periodic.mjs`](/home/lzl/OSWorld-V2/scripts/dsh/agentdebugx-periodic.mjs);
  it invokes that official runner and injects only the official report's
  suggestion back into the original Harness message stream.

## Formal result ledger

| Method | First real workbook modification | Recovery count | Effective GUI modifications | Total steps | Binary | Partial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek baseline | 161 (first confirmed Role_Assumptions write) | 0 | pending contextual audit | 500 logical | 0 | 0.4114746942262572 |
| DeepSeek + official AgentDebugX | 309 (first confirmed intended repair write) | 9 | 213 write-like GUI actions* | 500 logical | 0 | 0.41385647351820243 |
| DeepSeek + Ours-v1 | pending fresh run | pending | pending | pending | pending | pending |
| DeepSeek + Ours-v2 optimized | pending fresh run | pending | pending | pending | pending | pending |

## Official integration evidence already verified

The first-party checkout and its raw outputs are in
[`results_agentdebugx_task080_official`](/home/lzl/OSWorld-V2/results_agentdebugx_task080_official/).

- Official checkout: [`third_party/AgentDebugX`](/home/lzl/OSWorld-V2/third_party/AgentDebugX), v0.5.2, commit `e180ac2`.
- Thin Harness adapter: [`agentdebugx_official_adapter.py`](/home/lzl/OSWorld-V2/scripts/python/agentdebugx_official_adapter.py).
- Live screenshot recorder: [`capture_harness_gui_trajectory.py`](/home/lzl/OSWorld-V2/scripts/python/capture_harness_gui_trajectory.py).
- Periodic official-Harness patch: [`agentdebugx-periodic.patch.yml`](/home/lzl/OSWorld-V2/scripts/dsh/agentdebugx-periodic.patch.yml).
- C4 official GUI RCA smoke: R7 at step 11.
- Preserved-screenshot long-trajectory GUI RCA smoke: R3 at step 5. This is an integration smoke test, not a formal arm, because the historical trajectory contains terminal/PDF actions and has no unified evaluator result.
- Real Harness session conversion: 6,765 JSONL rows → 5,125 AgentDebugX events through the first-party `dsh-agentdebugx` bridge; the official bridge test suite is 9/9 passing.

## Remaining execution gates

1. Start the live recorder before each run so every GUI step has a unique
   screenshot; do not change the frozen baseline policy.
2. Run the fresh baseline and official AgentDebugX arm with the fixed protocol.
3. Run Ours-v1, analyze the first comparison, make one evidence-based generic
   optimization, and run Ours-v2.
4. Fill this ledger only from saved evaluator and trajectory artifacts.

The first completed fixed-protocol baseline is
`results_task080_formal/baseline_v4`.  Its Harness session ended at logical
step 500 with `finish_reason=blocked`; the official Task080 evaluator returned
Binary `0` and Partial `0.4114746942262572`.  The raw compressed session is
copied into that result directory, alongside 304 normalized GUI records and
304 historical screenshots.  Step 161 is the first confirmed workbook write;
earlier typing was used for desktop search, PDF zoom/navigation, or cell
location and is not counted as a workbook modification.

The completed official AgentDebugX arm is
`results_task080_formal/agentdebugx_v7`.  Its Harness session reached logical
step 500 with `finish_reason=blocked`; the evaluator returned Binary `0` and
Partial `0.41385647351820243`.  All nine official RCA checkpoints (50 through
450) completed with `status=ok` and `injected=true`.  The first intended
workbook repair write is step 309; the automated broad write-like counter is
213 and includes navigation/tests, so it is not equivalent to 213 validated
effective edits.  The run metadata confirms the official AgentDebugX arm,
GUI-only tools, and preserved raw session/final workbook/evaluator artifacts.

## Current execution blocker and preserved official evidence

The earlier
`agentdebugx_v2` reached step 319 before its runner failed while copying the
raw session because the host filesystem was full; its official checkpoint
reports and injection records remain preserved.  `agentdebugx_v6` is a clean
official-interface run through step 87: checkpoint 50 produced report
`report_352c88e2f832444fa3062534d23f74c3` (G3 at step 4) with
`status=ok`, `injected=true`, and the original Harness session contains the
injected report message.  At step 87 the DeepSeek API returned
`Insufficient Balance` / `QUOTA` / HTTP 402, so its evaluator output is not a
valid task-performance score.  The complete arm, Ours-v1, and Ours-v2 remain
blocked until the shared API quota is restored.

The earlier balance endpoint reported `is_available=false` and total balance
`-0.11 CNY`; that quota blocker was resolved for `agentdebugx_v7`.  The formal runner is now hardened so a host-disk failure while
copying the raw session is recorded as `session_copy_error.json` without
skipping VM evaluation or environment cleanup.

The preserved `agentdebugx_v2` run has six successful official RCA decisions
before its incomplete termination: checkpoints 50 (G1, step 35), 100 (R4,
step 35), 150 (R4, step 12), 200 (R4, step 82), 250 (R4, step 82), and 300
(R4, step 12).  Every recorded decision has `status=ok` and `injected=true`.
These are valid official-interface observations, but not a completed arm
score because the Harness session ends at step 319 without an evaluator result.
