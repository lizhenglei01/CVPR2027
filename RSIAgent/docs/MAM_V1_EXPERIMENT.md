# MAM-V1 Online Comparison

The first real comparison is fixed to `task_005`, `task_012`, and `task_044`.
The task set is declared before execution and is not selected from whichever run
gets the best score. The detailed manifest is
`config/mam_v1_probe.json`.

Each task has three separately tagged arms:

1. Original RSIAgent.
2. Monitor + Retry control, with the same task and role-turn budget.
3. Online MAM-V1, with Memory/Skill evolution enabled.

The control arm uses the same trigger monitor and existing recovery boundary,
but only sends a retry/evidence reminder and never generates a component.
Original RSIAgent here means the current Actor/Verifier task runner used in the
existing queue, not the public RSI three-phase learning campaign. Instrumentation
does not send feedback in the original arm. All arms disable inspection iteration
extensions in their copied config to enforce the same cumulative ceiling.

For an isolated post-score candidate experiment, set
`post_score_candidate_direct_score: true` in its MAM configuration (example:
`config/osworld/mam.candidate_trial.json`). This option defaults to false and does
not disable verification for the initial attempt or for baseline/rsi/both. An
active admitted Memory/Skill candidate is required. The follow-up Actor retains
its own submission checks, then the host scores the sealed candidate without a
Verifier call. Its submission status is `candidate_submitted`, not a Verifier
PASS. Ordinary program errors and partial attempts that exhaust their existing
budget retain their actual status and can be scored; infrastructure failures
still follow the runner's existing failure handling.

Each direct-score invocation executes one candidate branch. Other hypotheses are
deferred and require a fresh copy of the same checkpoint. Trial observations are
recorded without triggering a different MAM hypothesis during execution. A score
increase is recorded separately from Verifier confirmation; it neither proves
the causal premise nor promotes the component into the shared library. This
experimental option does not modify prior Verifier reports or historical scores.

For direct-score trials, candidate generation and the local gate must preserve
the authorized conditional intervention. They cannot require confirmation of the
disputed premise before trying it or substitute another draft/session for the
scored object. The gate supplies a source-grounded, read-only `effect_probe`.
The same code observes a stable target identity and decision-relevant state
before and after Actor execution. A `change_path` and `alternative_value`, locked
before execution, select the one decision property the host compares. The host
does not trust an inspection script's own `applied` verdict or add unrelated task
completion conditions to this comparison. This narrow
application check neither grades the task nor decides a Verifier verdict.

Attribution refutations require an exclusion argument, not merely missing
confirmation. In the same existing analysis call, each opposite records whether
the observations and alternative can coexist, whether rejection relies on the
disputed premise, and exact primary-source counterevidence. Earlier Memory,
Actor/Verifier conclusions, and prior attributions are not primary evidence.
The runtime checks the returned structure, consistency flags, and source spans.
Incomplete refutations return to UNRESOLVED, never automatically to SUPPORTED.
Rejected audit entries remain linked to their alternative trial records; genuinely
refuted entries stay outside the queue. Without a grounded plan, an unresolved
claim is not given an invented executable action. This is a provenance and
consistency guard, not a semantic proof certificate or another task Verifier.
It adds no mandatory model call and does not modify the task verdict.

Candidate priority is assessed inside that same attribution call. Each candidate
records its observed evidence basis, dependency on missing external facts, current
target relevance and a proposed observable intervention. Runtime checks literal
primary-source references before giving an evidence-based priority advantage.
Observed conflicts or tradeoffs with an informative conditional intervention come
before interpretation-only candidates. Tests requiring unobserved external state
and unassessed candidates stay later; audit-only entries are last. Incomplete or
unanchored metadata cannot outrank source-backed external-fact candidates.
Within a comparable tier,
retain the evidence-basis distinction: observed conflicts, observed tradeoffs,
interpretation-only questions, then missing-information-only conjectures.
Current-target relevance breaks remaining ties. Neither confidence nor hypothesis
status establishes priority or truth. Legacy records without this metadata keep
their input order after history exclusions.
No task-specific candidate names, product answers or model-call cap are added.

A hypothesis with a recorded performed validation is excluded from later execution
queues in this run, not merely ranked lower, even if its score did not improve or
its premise remains UNRESOLVED. The full hypothesis and trial remain in the audit.
Existing identity links use stable candidate IDs, normalized statement equality,
or references to actual performed trial IDs. Invented trial references do not count.
Generation, analysis, an in-progress action, an unapplied change or an unknown
application is not a performed validation. Legacy history without an explicit
validation flag must record both execution and completion. Exclusion never promotes
the hypothesis to fact. When no untested admitted candidate remains, the legacy
generation route cannot reschedule tested hypotheses or ask the Actor to repeat them.

Before the first Skill draft in an authorized isolated trial, the adapter forwards
an execution intent derived only from the selected attribution and its predicted
change. Both native MMG2Skill analysis and refinement receive that intent: the
original scored target, the conditional change, and preparation -> intervention
-> outcome inspection. Outcome proof is not a drafting precondition. Named
unknowns remain unknown, and concrete source constraints and genuine permissions
remain binding. This adds no planning model call and changes neither ordinary
Skill generation nor the attribution/Memory/Verifier prompts. It aims to prevent
observation-only drafts; the gate and rejection-feedback revision remain necessary.

In an opted-in isolated trial, a rejected generated component is returned to the
same generator with its exact gate feedback and rejected content. MMG2Skill
refines that Skill for the same selected hypothesis; Memory uses the same scoped
correction path. Attribution and hypothesis selection are not repeated. Each
revision is an immutable version, is gated again, and consumes the existing
shared task and evolution budgets. A rejected or unchanged revision is never
installed or counted as an executed validation. Exhausted budgets or concrete
source constraints still stop the trial; rejection feedback does not authorize
bypassing the gate. Ordinary online candidate rejection retains its prior behavior.

Structural Skill failures are handled before the content gate. The controller
archives the raw draft, original Refiner request and exact `SkillFormatError`,
then resubmits that same request with the rejected draft and format feedback.
It does not rerun attribution or the MMG trajectory analyzer. Each correction
uses the existing shared task and evolution budgets; no new call limit is added.
Malformed drafts never become component versions or active Skills. A corrected
draft must still normalize and pass the original content gate before installation.
Transport failures are not relabeled as format rejections, and original artifacts
are retained even if correction fails or the shared budget is exhausted.

An unchanged target, a different target, or an unreadable result is not counted
as a performed validation. An Actor submission without the intervention becomes
`candidate_not_applied`; actual grading is still recorded independently. Such a
record does not establish a refuted hypothesis or lower that candidate's priority
as if it had received a valid counterfactual test. Budget-stopped partial results
retain their original stop status. The final host read occurs on the sealed
candidate outside Agent work, just before official evaluation.

Every arm uses one predeclared run. Official evaluation occurs only after the
Agent process terminates. Historical scores are reported as context, never used to
select a favorable result.

## Evidence Required

MAM must provide this chain when it evolves:

`failure observation -> root-cause diagnosis -> route -> candidate -> local gate ->`
`guest hash verification -> actor context loaded -> later Actor observation ->`
`Verifier behavior confirmation or component rollback`.

`actor_context_loaded` proves the version was delivered to the next Actor context;
`actor_after_activation_observation` proves a later action/observation occurred
after loading. Neither event claims that the model semantically followed the skill.
Semantic use requires comparing the later action with the candidate procedure.

Component rollback only restores the MAM active-version pointer. MAM-V1 does not
restore the VM, documents, application state, database, or other environment side
effects. The result explicitly records `environment_rollback_performed: false`.

The final report separates Actor iterations, Verifier turns, Programs, MAM model
requests, returned token counts, unknown Relay usage, wall time, official evaluator
calls, evolution attempts, accepted candidates, behavior confirmations, and
component rollbacks.

Launch the fixed campaign from the RSIAgent checkout:

```bash
/home/lzl/OSWorld-V2/.venv/bin/python -u -m mam.campaign \
  --root results/mam_comparisons/mam_v1_fixed3_20261011 \
  --actor-config /mnt/docker_disk/tmp/data/OSWorld-V1/runtime_runs/rsi_scope82_relay_20261011_restart/actor_config.yaml
```

This runs nine predeclared attempts serially, MAM/original/monitor_retry for each
task, with 500 cumulative Actor iterations and 500 shared Actor/Verifier/MAM
rounds. There is no new task wall deadline. Each run has an independent Relay,
cache, result directory, port group and VM. Existing queue tasks are not stopped.
The campaign waits when eight global VM containers are occupied or host available
memory is below 2 GiB. It preserves blocked grading/Verifier candidates and stops
the experiment if one remains. `state.json`, `summary.json` and `summary.csv`
contain only the predeclared run tags, never historical best scores.
