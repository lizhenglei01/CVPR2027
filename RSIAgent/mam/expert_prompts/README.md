# Opt-in attribution modes

`MAMConfig.attribution_mode` defaults to `legacy`. Its original adapter,
53,678-character prompt, evidence guards and execution path are retained.
Existing configuration files keep the default. Baseline/RSI entry points are
unchanged.

`parallel_experts` substitutes only the attribution stage. Four independently
isolated model requests analyze requirements, correspondence, derivation and
execution. `common.md` applies to every direction. `compact_single` combines
those same directions in one request for an attribution-only control.

The fifth `compatibility` expert is optional. Enable
`attribution_compatibility_expert_enabled` in `parallel_experts` mode, or select
`config/osworld/mam.parallel_experts_compatibility.json`. It examines delivered
representation and reader compatibility using the same source-only evidence,
without receiving evaluator rules or proposed task-specific answers. Its
candidates follow the same quote checks, uncertainty states, queue and Router.
The original four prompts and the compact-single control are unchanged by this
option. Budget admission reserves five expert calls plus the existing Router;
the default four-expert profile remains unchanged. A failed fifth request is
reported as incomplete coverage while usable results from other experts remain.

Independent edits use separate candidate IDs, evidence and trials. The fifth
expert can put image readings in `image_evidence` with an attached `image_path`,
`location` and `quote`. The host checks the attachment and its frozen hash,
not the transcription's truth. Such proposals are archived in
`pending_candidates` as `needs_source_readback`, outside the execution queue.
They cannot supply primary text evidence, clear coverage, or reject an unrelated
text candidate. Unknown paths, changed images and fabricated primary quotes
still fail provenance checks. No extra inference or OCR pass is introduced.

The compatibility specialist uses fixed check IDs C1--C9. C9 considers standalone
and within-word symbols only for a grounded task-related representation concern.
It does not inventory symbols, require per-expression records, or make every
equivalent spelling a trial. Mathematical meaning, units, identifiers, grammar
and item boundaries remain protected. General applicability
is reviewed separately from each observed structural change. Complete JSON cell
readbacks with the same artifact/sheet and address inventory yield source-linked
change assignments: a new column receives meaning, field-pairing and template
checks; a changed existing record receives meaning and template checks; a sparse
new row also receives a record/explanation check. No task ID, score rule, field
name or desired answer determines these assignments. The first readback is only
an observed pre-state, not automatically an authoritative original template.
Partial or unsupported snapshots do not establish a structural change.

Within text already under review or a proposed edit, prefer plain words/spaces
and avoid discretionary hyphenated compounds when an equally accurate,
grammatical expression is available. Convention alone does not require a hyphen;
exceptions need grounds. Preserve required names and identifiers. This naming
default does not trigger a new scan of every word or establish a scoring defect.

Grounded alternatives are registered in candidate_hypotheses before exclusion.
The fifth expert submits exclusion_proposals separately, with a specific loss
and literal task/source quotes. Current correctness, readability, convention or
unknown reader behavior alone cannot remove a registered candidate. The merge
step audits the proposal's basis and provenance, retains the candidate as
UNRESOLVED, and leaves semantic refutation to independent validation. Even a
well-quoted model proposal is not verified refutation. Source quote admission
for the candidate itself remains unchanged; invented candidates are still rejected.
An alternative mentioned only in a not_retained record without registration is
reported as a registration gap, not silently invented by the host. This mechanism
cannot detect alternatives the model never mentioned or guarantee semantic truth.

For isolated diagnostics, `tools/probe_compatibility_after_mapping.py` accepts
`--only-check C9 --compact-reviews`. The complete task, content units and source
observations remain available; only review obligations are narrowed. Compact
`symbol_reviews` preserve model-provided text, alternatives and decisions. The
host expands field names, fixed submission/C9 IDs and the model's shared task
quote; it does not choose replacement values. Normal expert requests still review
all nine checks. These diagnostic flags do not change default attribution modes.

Isolated expert workers persist visible relay messages to `stream.jsonl` as they
arrive. An optional `output_char_limit` is enforced locally and stops the request
without transport retry when exceeded. This is a Unicode character bound on
visible output, not a model token limit or reasoning budget. Partial streams are
diagnostics only: they are never parsed as successful attribution or graded.

Missing or malformed item/check records prompt only the fifth expert to supply
the missing assessments. Calls are charged to the existing shared budget and
archived separately; completed checks and the other experts are not repeated.
Completion stops when coverage is complete, stops making progress, encounters a
transport failure or cannot use the existing budget. There is no new fixed retry
quota. Coverage failure remains visible and does not erase usable candidates or
block their normal routing. A justified change may receive `not_retained` with a
reason and no candidate. These checks establish coverage and quote provenance,
not semantic correctness, a task verdict, score improvement or an evaluator rule.
Coverage records may cite related cells, headers or merge metadata in the same
artifact readback. A separately observed application row can be linked by exact
equality to that saved row's values; its literal quote must still occur in the
primary tool output. An inapplicable general check can leave its requirement
quote null instead of inventing a task constraint. Candidate admission keeps its
existing independent provenance checks.

Every request receives the same complete history through the existing
`source_only_attribution_input` filter, not a manually selected excerpt. Image
attachment policy currently matches legacy: only the latest archived visual
event is attached by `ModelAdapter.json`. Paths to older images are not a claim
that their pixels were seen. No new image-access advantage is introduced.

The shared prompt retains explicit counter-premise and grounded-alternative
exploration instructions, including for otherwise reasonable choices. It asks
for compact candidates and minimal primary quotes, rather than full decision
reviews, refutation tables or routine compliance recaps. This is a prompt-level
output contract, not a hard transport output cap or proof that reasoning quality
is preserved. Compare frozen-input behavior before claiming latency gains.

Current judgments and alternatives use a symmetric evidence standard. A
task-compatible alternative may remain unresolved on a specific observational
or relevant general-knowledge rationale without first disproving the current
answer. General-knowledge premises must be labeled as inferences, while evidence
quotes still refer to actual task observations. This does not authorize guessing
required source facts or generating candidates from low scores alone. These
shared instructions also apply to the `compact_single` comparison mode; legacy
prompts and downstream routing remain unchanged.

For task-authorized inference, the shared prompt explicitly asks experts to
compare plausible explanation categories and retain defensible concrete values
as separate unresolved trials. A named domain prior may justify a trial without
claiming that observations identify that value. Such alternatives belong in the
candidate list, rather than only an audit note or a generic reinspection plan.
Required extraction inputs still need source facts; this is not a license to
enumerate guesses or use hidden answers.

Inference reviews must not stop at the first alternative when other materially
different categories have independent support. Unsupported categories may be
excluded with a short reason; no fixed category list or quota is supplied.

In the new modes only, quote anchoring tolerates paired Markdown strong-emphasis
markers and whitespace differences. It recovers the exact original source span
before invoking existing guards and ranking, and records each formatting repair.
Raw expert responses and source observations remain unchanged. Code spans,
unpaired delimiters and changes to words, numbers or punctuation are not treated
as harmless formatting. This checks provenance, not semantic correctness.

Quotes traced only to an explicitly retained `source_observation` are stored as
`reported_observations` with event provenance and fallibility labels. They are
context, not primary facts or verified ranking quotes. A candidate must still
have independently anchored primary evidence and priority quotes; a report alone
cannot supply those. Report-dependent supported candidates remain unresolved.
Unclassified reviewer judgments and quotes absent from every eligible source
are rejected. Archived raw outputs are not rewritten.

Processes isolate the old Codex Relay's global lock; the existing model transport
and CC Switch route remain in use. Parent-owned budgets charge each expert call.
Each worker has an independent relay session and a bounded timeout. Failed
experts are reported as incomplete coverage; total failure raises an error.
Unknown or lost token usage remains unknown, including on timeout.

The merger checks literal primary-source quote provenance and structural fields.
It does not prove semantic entailment. Exact normalized mechanism/intervention
duplicates are merged with provenance. Ready isolated edits of the same target
and explicit value share one trial. One budgeted, queue-only model proposal can
also coalesce equivalent execution plans, guarded by concrete target/value
identity. Uncertain equivalence stays separate. All member causes, evidence,
plans and ID aliases remain archived. Differing status assessments stay unresolved
regardless of majority; distinct values/interventions remain alternatives.

The opt-in analyzers then make one budgeted output-scheduling request using the
instruction and admitted candidate records, without re-sending the full trajectory
or reading item scores. It distinguishes requested answers, delivery/provenance,
and auxiliary repairs. Literal requirement quotes and concrete target overlap
are guarded; semantic links remain model proposals, not verified truth. A real
observed target-value quote can repair malformed arrow-shaped priority metadata;
no alternative value or plan is rewritten. The new order puts executable answer
trials before content investigations, delivery checks and auxiliary restoration.
Invalid proposals or exhausted budgets preserve candidates and native ordering.
Legacy prompts, adapter and ranking are unchanged.

Different alternatives now share a problem group, while independently checkable
cells remain separate suboutputs. Host-owned ProblemProgress survives rollback,
preserving trial outcomes and public Actor tool/visual-reader observations. New
Actor attempts receive a scoped public context file when transfer is available;
host evaluation files and completion certificates are not put into that file.
Observations from rolled-back states must be rechecked against current artifacts.

Positive aggregate score alone NEVER closes a group. The opt-in batch runner now
binds supported normalized official partial-score reports on the host, using unique
literal criterion names present in the task and public observed worksheet question
labels. No descriptions or expected answers are inspected for binding. Complete
unambiguous coverage and stable scored-artifact readback are required. Completed
answer outputs suppress further alternatives; a later retained-state regression
reopens them. Unsupported schemas or ambiguous mappings remain unknown.
Callers with a trusted public
completion check may supply session['candidate_group_completion_observer'] as a
host-only callable (candidate, retained_trial_row) -> certificate. The certificate
requires host_verified:true, the actual candidate_id, retained_score, a nonempty
state_fingerprint, and checks:[{output_id, complete:true, evidence:string}]. It is
accepted only after an applied retained trial; every suboutput needed by a later
candidate must be certified at the current retained revision to skip that trial.
A later retained edit invalidates older certificates until rechecked. Exceptions,
partial checks, self-reports and missing checks fail open. There is no inferred
item weight, guessed maximum gain, task-specific checker, or hidden-answer lookup.
Without an explicit custom observer, sealed item completion is installed by the
new-mode batch runner, including the T101 launcher. The Actor receives only the
completed/pending target flags, not item score values, criterion keys, descriptions
or answers. These flags ARE item-level feedback; summaries disclose that protocol
permission separately from aggregate feedback and full grading details.

Existing executed-trial exclusion, Router, Memory/Skill generation, Gate and Actor
repair remain in use. Do not equate candidate counts, group closure in a scripted
test, or expert agreement with actual task accuracy or official online success.

Select the new configuration explicitly with
`config/osworld/mam.parallel_experts.json`; no existing online default is changed.
That configuration retains evaluator-guided candidate repair permissions and is
not a new verifier-only evaluation protocol.

For an isolated offline comparison, from the repository root:

```bash
python tools/compare_mam_attribution.py --input /absolute/path/formal_request.json
```

For the optional fifth expert, use `--modes parallel_experts
--compatibility-expert` (and `--execute` for actual inference). Compare saved
per-expert outputs on identical frozen evidence; additional candidate counts or
agreement are not evidence that the fifth expert found a cause.

The command prepares three prompt/input configurations in a new directory under
the current working directory without inference. Add `--execute` to run real
attribution requests via the current CC Switch route. It stops before Router,
Actor, evolution, VM operations and official evaluation. Optional `--output`
must name a new directory; historical results are never overwritten.

Comparison artifacts include prompts, input hashes, raw expert outputs,
rejected candidates, admitted queues, per-request usage and wall time.
Attribution quality and missed causes require independently reviewed labels
withheld from model inputs. This implementation does not establish a speed or
accuracy improvement; compare on frozen inputs and matched feedback permissions.
