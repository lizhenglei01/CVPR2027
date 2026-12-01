# CUADebug offline diagnostic pilot

This pilot adds an offline trajectory adapter and compares diagnostics. It does
not change the Actor, Verifier, Monitor, Controller, skills, VM, or official
evaluator. Existing uncommitted runtime edits predate this pilot.

## Reuse and adaptation

- Source: `/mnt/docker_disk/tmp/data/external_debug_sources/AgentDebugX`, commit
  `2437c73c3183e6b6495259dfbb12464a7f07f6b8`.
- Reused: native `agentdebug.gui.agent.run_react_loop`, RCA prompt, taxonomy and
  tool descriptors, response block classes, conversation logging.
- Added: RSIAgent prefix-event reader, bounded inspection dispatcher, JSON tool
  transport over the existing MAM model client, call accounting, quote binding.
- MAM comparator: reads the current router prompt directly from Controller AST;
  uses the existing ModelAdapter and GUI-HARVEST EvidenceAdapter.
- Both arms receive the same original instruction and the same last 12 events,
  with string fields bounded at 6000 characters. Earlier causal steps may fall
  outside the window. Event indices differ from Actor iteration numbers.
- This first pilot is text-only. Look descriptions are observations reported in
  text, not screenshot pixels. Paired before/after visual analysis is not tested.
- The native RCA failure assumption is explicitly overridden: a prefix can have
  no confirmed error, an uncertain root, or multiple plausible causes. Root zero
  and None/UNKNOWN are allowed. This is an adapted method, not a reproduction of
  the published failed-episode experiment.
- The native loop selects steps and submits diagnoses. The offline dispatcher
  exposes only frozen events, never filesystem/GUI tools. A claimed root must
  actually have been inspected. Verifier reports remain reported judgments.
- Each arm has a four-call ceiling. MAM normally uses one call; CUADebug can use
  several. This pilot measures that cost difference, not equal-compute efficacy.
- Quotes bound to logs establish provenance only, not causal or semantic truth.
  No generated diagnosis is installed as Memory or Skill.

## Fixed cases and execution

`config/mam_debug_offline_cases.json` fixes T056 at iteration 37, T058 at
iteration 95, and T044 at iteration 26. Selection rationale and historical
success/failure labels are outside diagnostic inputs. Final scores, hidden GT,
future actions, and previous offline conclusions are not supplied.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_mam_debug_comparison.py
/home/lzl/OSWorld-V2/.venv/bin/python -m mam.debug_comparison \
  --manifest config/mam_debug_offline_cases.json \
  --output results/mam_comparisons/cuadebug_prefix_pilot_20261013
```

Use a new output directory for a repeat: historical results are never overwritten.
Every arm saves its actual diagnosis, raw tool responses, native conversation,
quote binding, call count, elapsed time, and available usage metrics. The frozen
input has a SHA-256 digest. Zero GUI actions and zero official evaluator calls.

## Public annotation source verified

The author's [project page](https://cuadebug.github.io/) links to
[CyT1ng/cua_debugger_traj](https://huggingface.co/datasets/CyT1ng/cua_debugger_traj).
On 2026-10-13 the dataset card and repository tree advertise 204 human-annotated
failed OSWorld trajectories, Apache-2.0, and the following files:

| File | Repository byte size | Advertised cases |
| --- | ---: | ---: |
| `data/train.parquet` | 131726 | 204 annotation rows |
| `claude_4.5_sonnet_traj_144.zip` | 2630044314 | 144 |
| `gemini_2.5_pro_traj_30.zip` | 406807876 | 30 |
| `qwen_3.5_traj_30.zip` | 2351176444 | 30 |

Only the dataset card and file-tree metadata were read in this pilot. Neither
the annotation table nor any trajectory archive was downloaded. Archive
integrity, actual annotation content and local compatibility remain untested.
These are OSWorld trajectories, not the RSIAgent OSWorld-V2 108-task collection.
The card uses 31 subtype labels including IF1/IF2; the paper describes 30
subtypes. Preserve original labels rather than silently equating the versions.

This pilot cannot establish diagnostic accuracy over the 204-case benchmark,
Actor repair, online self-evolution, or final score improvement.
