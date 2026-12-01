# MAM evidence-aware Verifier

The OSWorld `--arm mam` runner also supports post-score repair. By default,
`post_score_diagnosis_enabled` is true and `post_score_threshold` is 1.0. After
the Actor and original Verifier stop, a successful official score strictly below
that threshold permits a separate causal review and repair phase on the same VM.
Set the flag false to retain terminal, sealed grading without score feedback.
Baseline/rsi/both entrypoints are unchanged.

Only the below-target aggregate outcome reaches attribution; evaluator details, expected
answers and target configurations remain private. Original Verifier reports are
not relabeled. The review uses the original task and retained untruncated action
observations, then the existing Memory/Skill classification, generation and gate.
It may select ordinary repair or unresolved attribution without generating a
component. Prewritten components are not required by this trigger.

The Actor continues with the same live VM, its conversation and the existing
Verifier session, under the original absolute deadline, model-round budget and
cumulative Actor-iteration ceiling. Official grading runs again only after Agent
work stops. Further below-target scores can permit another review while that budget lasts;
there is no new attribution-call cap. `post_score/score_history.json` preserves
every successful score and `post_score/repair_NNN` retains each continuation.
The final result distinguishes initial and final scores and explicitly records
the aggregate feedback protocol; it is not a score-feedback-free baseline run.

In an isolated direct-score trial, matching the currently active Skill does not
skip execution. The unchanged SOP and current diagnosis/usage guidance pass the
existing candidate gate together, including a grounded effect probe. A separate
reuse record carries this trial without altering or regenerating the original
Skill. After acceptance, Actor receives both SOP and guidance; the same target is
checked before/after the intervention and then scored. Reuse does not increment
new-Skill generation counts, and a rejected gate never starts Actor execution.

Enable with `--arm mam --mam-config config/osworld/mam.evidence.json` on the
existing OSWorld task entrypoint. Existing MAM configurations keep this feature
off unless `evidence_aware_verifier` is true. baseline/rsi/both retain their
default Verifier contract and do not instantiate an additional reviewer.

The original Verifier is the sole task-review authority. It investigates the
candidate using its existing Program/Look tools and returns its own terminal
verdict. Optional requirement notes explain that decision for later diagnosis.
There is no additional completion reviewer or online citation validator.

Evidence sufficiency is now a shared Verifier policy, not a MAM-only Memory.
It applies to both the probe and Agent inspection prompts. Sufficient observations
and justified contextual interpretation should lead to a decision; an uncertainty
report identifies a missing necessary fact and its requirement source rather than
requesting exhaustive evidence by default. This does not change verdict transport
or turn missing material evidence into acceptance. Domain-specific knowledge stays
in the applicable Memory.

The `evidence_aware_verifier` compatibility flag enables these notes and action
context. Missing notes, malformed JSON, paraphrased observations and unmatched
literal quotations do not change the terminal verdict, findings, items or doubts.
The report sink only records the original report and parses available notes.
`assess_report` remains an offline diagnostic helper; its warnings cannot change
any task verdict or per-requirement status.

MAM preserves PASS and UNVERIFIED and returns CONTINUE without ordering additional
checks or stopping the task. Verifier-requested investigation continues through
the existing task loop. `max_unknown_rechecks` is retained only so historical
configuration files still load; it has no task-control effect. The online loop
also rejects attempts by an observer callback to overrule these verdicts.

After an UNVERIFIED report, a later UNVERIFIED with additional observed source
content or images permits causal analysis of the unresolved difficulty. A raw
count of two reports is insufficient. Identical observations, silent or failed
Actor programs do not supply a new observation. UNKNOWN notes associate the
instruction, target and property; an issue ID alone cannot merge different claims.
Free-form reports can instead be compared by the existing root-cause model.
Before learning, that model must confirm a persistent claim and relevant supplement.
It may still select none for missing evidence; no Memory/Skill route is forced.
Uncertainty never increments failed-repair counts or causes candidate rollback.

The existing router also examines the premise behind a request for more evidence.
It distinguishes missing decision-relevant facts from missing explicit wording
connecting already observed facts, and checks whether the task actually requires
the proposed evidence threshold or downstream condition. Its reason explains
the premise, source, established facts and need for additional evidence. An
unsupported reusable premise can suggest Memory; genuinely missing events or
documents cannot be supplied by learned guidance. This does not add a task reviewer
or an extra model call, prescribe field answers, or override the Verifier.

Active Memory is supplied through the existing context channels to both Actor
and Verifier. It is reusable guidance whose applicability must be assessed, not
candidate evidence or a prescribed verdict. Delivery is logged at the actual
request boundary. No additional task reviewer or attribution call cap is added.

For a controlled reuse experiment, `memory_candidate_path` can name a user-supplied
host file. It is not loaded at task start or exposed to the root-cause model.
Only an evidence-anchored Memory diagnosis with adequate confidence can send that
candidate to the existing component gate; acceptance then permits installation
and context delivery. Rejected candidates remain inactive. Reuse is logged as
reuse and does not increment newly generated content or evolution-attempt counts.
This option supplies a selected candidate, not autonomous library retrieval.

An optional `memory_library_roots` list enables reuse before any failure. Paths in
a JSON config resolve relative to that config. The default empty list preserves
existing startup behavior. Only those directories are searched for `MEMORY.txt`;
historical run directories are not implicitly searched. A sibling `metadata.json`
may describe `name`, `description`, `applicability`, and provenance. The existing
MAM model compares the task with actual Memory bodies and can select one or none.
Selection must name a supplied file and quote its contents; it is not a task
verdict or proof that every applicability condition holds. Task sources still
control the Actor's and Verifier's use of the selected knowledge.

The selected text is copied into the per-run immutable component store and
installed with the existing transport and hash verification. It reaches the Actor
at attempt start and the Verifier through the existing active-Memory context.
Resume keeps already active knowledge. Source libraries are never modified.
`offline_validation_only` may validate selection but neither installs nor activates
it. Startup reuse increments `initial_memory_reuses`, with actual deliveries
counted separately by recipient in `initial_memory_context_deliveries`; it does not
increment diagnosis, generation, evolution or behavior-confirmation counts. A
successful task after reuse alone does not establish that the Memory caused it.
This helps reuse prior experience; it does not create a new detector for a first
shared Actor/Verifier misunderstanding. Baseline/rsi/both paths do not load it.

A first WRONG from the Verifier permits root-cause analysis, even without
structured notes or two certified failed repairs. Repeated identical reports
without new execution do not repeat analysis. Ordinary omissions return repair
feedback; reusable Memory/Skill proposals still need grounded trajectory evidence
and the existing component gate. Different defects can be examined for a common
method deficiency, but their failed-repair counts remain separate.
MAM has no separate inference-call cap; old `max_llm_calls` configuration is ignored.
Calls still consume the original task's time and role-round budgets.
MAM may propose and validate reusable Memory/Skill changes; this
component validation is separate from judging task completion. The original
Verifier judges the repaired task. Runtime budgets and infrastructure failures
remain operational termination conditions, not task verdicts.

Reports preserve optional `requirement_evidence` in verify2.json and MAM events.
Historical reports may contain code-normalized verdicts from the removed
validator; retain those artifacts as recorded. New runs preserve the Verifier's
terminal verdict exactly. No official score, evaluator code or hidden expected
value enters the online report.

When MAM evidence-aware verification is enabled, the existing loop supplies up
to eight recent action-boundary records (at most 14,000 JSON characters) through
the Controller's optional `verification_context` callback. These contain action
IDs, candidate file paths, bounded before/after metadata and command disposition.
They exclude Actor code, stdout assertions, and host-only image paths. They are
investigation leads; the Verifier must read the current target using its own
tools before citing evidence. Changed bytes do not establish correctness, and
unchanged bytes do not refute GUI/mail/web state changes. Missing optional
context does not block the original live inspection. Ordinary modes do not call
this callback. Hashing is limited to 16 MiB per file, 32 MiB per boundary, with
a time limit; larger files keep metadata and an explicit skipped-hash status.

`python -m mam.action_validation_smoke --output <new-directory>` is an offline
report experiment. Citation diagnostics are recorded for analysis only and cannot
supply or replace a task verdict. It executes no GUI or official scoring calls.

Authority regression tests cover missing and malformed notes, unmatched quotes,
all three Verifier verdicts, repeated uncertainty, and observer RETRY/STOP attempts.
These tests establish the control boundary; they do not prove improved task scores.
