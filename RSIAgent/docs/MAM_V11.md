# MAM-V1.1: goal-aware trigger policy

This is an opt-in extension of the existing online MAM controller. Original
baseline/rsi/both and the default MAM `legacy` trigger policy remain available.
No Actor, Verifier, VM execution loop, external MMG/HARVEST source, or official
evaluator was changed for this extension.

## Responsibilities

The original Verifier judges task completion. The progress ledger records its
requirement-specific findings. The Monitor detects candidate intervention
conditions. The existing Root Cause Analyzer/Router decides whether to evolve
Memory/Skill, and the existing Gate and installation mechanism remain in use.

`mam/progress.py` derives coarse, verbatim requirement spans from the original
instruction, without a model call. It intentionally leaves compound requirements
intact. Each goal retains its exact instruction quote, source=user_instruction,
inferred=false, and satisfied/unsatisfied/unknown status. This is not a claim of
an exhaustive, atomic requirement decomposition.

## Evidence and failed attempts

Only original Verifier reports update completion status. Full reports are saved
before parsing under `mam/verifier_reports/`, independently of the diagnosis
window. Optional bounded extraction runs only at verification events; it does
not re-score the task. The model maps existing statements and literal references
to goals. Field extraction is still model interpretation and can be wrong even
if quotes exist. Verbatim anchoring is provenance validation, not proof of truth.

A certified failed repair requires:

- The goal was already unsatisfied at a previous verification boundary.
- A subsequent executed program with a literal code reference.
- A later Look/program observation supporting the failure, or the current
  original Verifier's failed inspection of the repaired result. Earlier reports,
  unverified reports, and reused observations cannot serve as failed outcomes.
  Event order must place the outcome after the executed repair, even when both
  share an artifact iteration number.
- A meaningful method description; repeated code ASTs, methods, observation text,
  or image hashes do not count as independent repairs.
- For the next repair, a grounded contrast with the previous repair mechanism.
  Variable names, formatting, and parameters alone are not substantive methods.
- The inspected object and specific failed property must be identified by literal
  spans in the preceding and current original WRONG reports. If wording differs,
  separate bindings and an explicit semantic comparison must identify the same
  object and property; ungrounded comparisons are rejected. Different defects
  within a compound goal are not combined. Issue IDs alone cannot establish this link.

Two accepted failed repairs of the same goal produce
`goal_specific_semantic_stagnation`. Code diversity by itself is insufficient.
The ledger records confirmed goal progress and action/outcome mismatch evidence.
This stagnation signal strengthens analysis but is no longer its prerequisite:
the first original WRONG report permits the Controller to diagnose. Unknown
evidence and network/environment faults do not count as failed skills.
Unverified reports cannot certify unsatisfied repairs; positively verified
subrequirements may still be retained. Missing/invalid mappings and exhausted
parsing budgets preserve existing failure records without certifying additional
failed repairs from stale mappings. A current original WRONG independently
permits diagnosis without a goal mapping. An unverified report still suspends the affected
failure streak; when parsing is unavailable, prior attempts are archived rather
than deleted. No new goal status or failed repair is inferred from missing parsing.

## Trigger and cost controls

The goal policy retains exact repetition and Actor-stalled signals. It replaces
the global wrong/unverified counter with goal-specific failed attempts. PASS and
UNVERIFIED are recorded without MAM retry/stop decisions or additional model
calls. Optional notes and evidence gaps cannot override the original Verifier's
verdict; investigation requested by that Verifier uses the existing task loop.
Unknown evidence for one goal does not prevent analyzing an original WRONG.
The two-failed-repair threshold and cooldown still govern the ledger's stagnation
signal, not eligibility to analyze a fresh failure. Repeated identical reports
without another execution do not repeat diagnosis. Earlier original reports and
Router hypotheses remain bounded context so different concrete failures can be
examined for a shared procedural cause, without combining their repair counts.

The policy does not infer no-progress from elapsed iterations alone. It can
analyze at the first failed Verifier boundary. Certified repair counting
still requires post-action inspections; missing inspections cannot be invented.
Earlier eligibility does not prove accurate attribution or improved task scores.

`config/osworld/mam.v11.json` enables goal policy and optional extraction.
Extraction and diagnosis have no separate per-task call limit. Removed
`max_progress_calls` and `max_llm_calls` settings are ignored when loading older
configuration files. Calls consume the original shared task role-round and time
budgets; extraction retains the existing generation reserve and Actor headroom.
The Router can run with one available call plus Actor headroom; generation is
checked separately after a reusable deficiency is proposed. No LLM polling is added on Program/Look
events. Actual model requests, known/unknown token usage, extraction time,
rejections, cooldowns, and risk-review decisions are recorded. Unknown usage is
not reported as zero consumption.
One retry of the identical prefix is allowed after a parsing or transport error;
both attempts consume the existing shared MAM allowance. If a valid mapping omits
its repair association, the same two-attempt boundary can fill only that association
from existing actions. The original goal status and quote remain intact. An explicit
negative repair assessment is not retried. Failed responses
and exceptions are archived. JSON fences are accepted, but malformed JSON is
never heuristically changed into evidence.

The legacy configuration has no goal extraction or extra calls. Set
progress_parse_reports=false to require trusted structured annotations instead
of model parsing. Without adequate structured mappings, goal tracking stays
conservative; the original Verifier keeps control of completion.

## Reproduction

```bash
/home/lzl/OSWorld-V2/.venv/bin/python -m unittest tests.test_mam_progress tests.test_mam tests.test_mam_skill_schema tests.test_run_budget
```

Offline replay uses `python -m mam.replay --manifest ... --output ...
--actor-config ...`. Add `--extract-live` to permit bounded model calls.
Without it, only exact-prefix cached extractions are accepted. Replay streams
observations chronologically; no official result file, score, future trajectory,
GUI action, or installation is used in policy decisions. `--validate-candidates`
permits diagnosis, generation and the local static/evidence Gate only after the
actual policy triggers. Accepted candidates remain offline and are never installed;
Actor usage and behavior improvement remain unproven.

The frozen low-score cohort is under
`results/mam_comparisons/mam_v11_low_score_offline_20261011/`.
Its repaired replay is under the sibling directory with suffix `_repaired`.
`python -m mam.offline --restore-frozen SOURCE --output NEW_DIRECTORY` restores
exact `_rsiagent_images` attachments with SHA-256 checking. It asserts that event
order, text, task selection and cutoff remain unchanged. It cannot reconstruct
an unarchived screenshot from current VM state. Artifact turn numbering is retained
and may differ from recorded Actor iteration counts; this replay is a diagnostic,
not an exact budget-matched execution experiment.

The predeclared four-task manifest and reports are under
`results/mam_comparisons/mam_v11_prefix_replay_20261011/`. Task 058 is frozen at
iteration 232. This cohort is diagnostic, not an unbiased benchmark sample.
Trigger precision, false-intervention rate, and delay from the first actionable
error remain null without independent error-boundary labels and counterfactual
execution. A successful recorded trajectory receiving an alarm is only a
potential intervention, not proof that the alarm would harm it.

The independent online A/B protocol is under
`results/mam_comparisons/mam_v11_online_ab_20261011/`. Its scheduler waits for the
current post-SkillAdapter-fix T058 attempt to end, then runs one fresh legacy
MAM attempt and one fresh goal-policy attempt with equal ceilings. No running
T058 policy is hot-reloaded. All final scores are reported; no historical-best
selection, hidden feedback, or offline skills are provided to the online Actor.
This protocol is deferred; no new online A/B is started during the current
offline-first validation.

This implementation follows the requested goal/evidence and cost-control design.
It is not a claimed reproduction of the cited papers' trained risk predictors,
RGE algorithm, or CAFE reinforcement-learning procedure.

## Deterministic event policy

`config/osworld/mam.event.json` opts into `trigger_policy=event`. Legacy and goal
policies remain available for comparisons. `mam/event_progress.py` records each
executor event, assigned E-number, execution exit status and original Verifier
verdict before making a model request. A-numbered records bind each verification
to the intervening Programs and previous verification. These are candidate repair
intervals, not automatically certified repairs. Live callbacks provide timestamp
and exit code; unavailable historical timestamps stay null.

`execution_facts.jsonl` and `progress_ledger.json` retain facts even if parsing
fails, semantic fields are absent, or model allowance is exhausted. The recorded
fact is "the original Verifier reported wrong", not objective task failure.
No official evaluator output is exposed. Goal status and repair counts are separate.

The model selects existing action indices and interprets goal association, repair
mechanism, fresh inspection and substantive difference from a previous repair. It
does not recreate event IDs, objective execution history or result quotes. Unknown
semantic associations stay pending and do not count. This still depends on model
interpretation; deterministic bookkeeping does not establish causal truth.

Counting requires a previously unsatisfied goal, selected real Programs in the
current interval and a fresh wrong inspection of the same failed object/property.
A nonzero exit does not erase earlier mutations: eligibility requires captured
action-boundary changes or a literal current Verifier observation establishing
the resulting edited target, followed by semantic association to the defect.
File changes and Actor success assertions alone do not establish a repair.
Repeated checks without edits, identical code/observation reuse, unconfirmed
execution effects and unverified inspections cannot produce two independent failed repairs. Pass or
unknown resets the active streak while retaining its history. Each attempt keeps
its action IDs, verifier ID and semantic interpretation for audit.

If semantic mapping is unavailable, facts and prior accepted repairs remain
recorded. Raw wrong reports and completed Programs cannot substitute for two
confirmed repairs of the same defect; the former diagnosis fallback is disabled.
The existing Router is eligible at the first original WRONG. It distinguishes
ordinary correction, environment faults, Memory and Skill. The two-repair
threshold is not required for diagnosis or a grounded reusable proposal. Existing shared
budget and candidate Gate limits remain in force. No Memory/Skill/Gate/resume
implementation is replaced. Identical wording is not required when both reports
have grounded object/property bindings and an explicit same-defect comparison.
The recorded `observed_problem_key` preserves the current wording independently
of the linked problem identity. Such comparisons remain model interpretation,
not a mechanical proof that two differently worded reports describe one defect.

The same frozen T025/T058 inputs are replayed under
`results/mam_comparisons/mam_event_offline_20261011/`. Summaries include original
policy alarms, new alarms and complete goal accounting. Offline Gate acceptance
does not prove Actor use, GUI effectiveness or score improvement.
