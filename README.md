# Online-MAM: diagnosis and recovery research workspace

This repository contains the current source snapshot of our GUI-agent failure
diagnosis and recovery work, together with preparation tools for a prospective
controlled recovery study. The original CVPR working directories are maintained
separately; this is an independent workspace for subsequent research.

## Source layout

| Directory | Contents |
| --- | --- |
| `RSIAgent/` | Actor–Verifier integration, hierarchical evidence inspection, multi-perspective decision attribution, intervention routing, skills, and regression tests |
| `OSWorld-V2/`, `OSWorld-V1/` | Locally adapted benchmark and desktop integration source; upstream licenses are retained |
| `GUI-HARVEST/`, `MMG2Skill/` | Dependency source used by the existing recovery adapters |
| `controlled_recovery/` | Three-arm protocol draft, arm instructions, paired-trial validation, and outcome-accounting utilities |
| `failure_atlas/collect_failure_records.py` | Read-only inventory and trajectory indexing for locally archived baseline failures |
| `reproduction/` | Source snapshot and deterministic archive-replay scripts |

The proposed three comparison arms are a CUADebug-style adaptation, unrestricted
model-led inspection, and decision-sensitive inspection. They are prospective
experimental conditions. The common control layer is implemented; the complete
decision-sensitive policy and three-arm GUI execution backend are not yet
implemented. Model settings and budgets in the draft protocol are intentionally
unset, so it cannot silently start an experiment.

## Check the new protocol utilities

With Python and pytest available, run from this repository root:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest controlled_recovery/test_protocol.py -q
```

These 16 tests use synthetic fixtures. They check pairing, state verification,
cost accounting, missing trials, and checkpoint regressions; they are not GUI
recovery results.

The inherited agent test suite requires the dependencies described in
`RSIAgent/requirements-dev.txt`, the benchmark integrations, and additional
local assets. It retains known historical compatibility failures and should not
be interpreted as a fully passing source release.

## Local data and execution

VM images, credentials, task assets, raw trajectories, saved task states,
generated reports, and large binaries are deliberately excluded. The full
archive replay and failure inventory scripts require the author's local input
archives. They do not recreate those archives from this source repository.

`activate_local.sh` describes the existing workstation's directory conventions;
its VM and asset paths must be configured for another machine before a real
desktop run. Historical launch scripts may also reference retired local binary
versions. No fresh 50-task GUI evaluation is claimed by this snapshot.

## Attribution

See the original READMEs and licenses within each imported source directory.
Locally adapted source is distributed alongside its upstream attribution; the
top-level license does not replace dependency-specific licensing terms.
