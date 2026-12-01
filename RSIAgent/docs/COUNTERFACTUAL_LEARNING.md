# Counterfactual outcome learning pilot

The intended loop is:

1. Existing MAM experts propose evidence-backed alternative hypotheses.
2. The outcome ranker estimates which candidate is worth testing first.
3. The existing candidate batch executor runs one candidate against a restorable checkpoint, obtains the host-owned score, retains a genuine improvement, and restores a non-improvement.
4. The trial is recorded as an outcome observation.
5. River is updated only from eligible, separately scored, official-evaluator trials; a held-out task is never used for training.
6. A separate human/review process may label attribution quality. Score improvement never fills that label automatically.

## Current implementation

`mam/candidate_batch.py` already owns per-candidate checkpoint/execute/score/retain-or-restore. `mam/counterfactual_learning.py` adds the training record schema, an idempotent JSONL writer, conservative eligibility gates, whole-task holdout checks, and an optional River logistic-regression learner. `tools/record_counterfactual_batch.py` converts one saved candidate batch into samples. `tools/train_counterfactual_ranker.py` trains only after the configured sample/task/class thresholds are met.

The post-score candidate runner has an opt-in ranker hook, but no production model is loaded or approved by default. The four-expert ordering remains authoritative unless the host explicitly injects a trained model and marks it approved. The ranker must first pass held-out-task evaluation and show useful improvement over the existing ordering. River is optional and installed separately with `pip install -r requirements-counterfactual.txt`.

## Labels and leakage boundary

The learned target is only whether an applied single-candidate intervention increased the score returned by the named evaluator at that checkpoint. It is not a root-cause correctness label, a general task success guarantee, or proof that a score-friendly state is semantically correct.

Combined interventions are rejected because their score change cannot be attributed to each member. Unapplied, deferred, unscored, or proxy-scored trials are retained as non-training observations. Features omit task IDs, candidate IDs, scores, score deltas, and post-intervention facts. They include the known execution mode so a host-edited result is not silently treated as an Actor-executed result. Training and test separation is by whole task ID, not by trial row. A changed feature schema invalidates readiness until the dataset is regenerated consistently.

## First pilot limits

The current T038 continuation is an aggregate three-candidate change and must not be split into three labels. Prior T038 isolated trials can be recorded as `host_direct_edit`, but they are all from one task and do not meet the default readiness threshold. They are useful pipeline smoke data, not evidence that a ranker generalizes. Any serialized River model must be loaded only from a trusted local artifact; this pilot does not auto-load model files.

## Retrospective real-log shadow pilot (2026-10-23)

Twenty-one separately scored one-candidate observations were extracted from six Task IDs. After holding out all T029 rows, River trained on twelve observations from five Task IDs, with both outcome classes represented. River 0.26.1 trained an actual River `StandardScaler | LogisticRegression` pipeline; the trained model was used only for shadow predictions and was not serialized or activated.

On the three T029 candidate groups with at least two actually applied and scored alternatives, the original ordering's mean top-candidate score delta was -0.0505 with 0/3 improvements. River produced the same top choices and the same result. Uniform-random first-choice expectation was -0.0337 with an expected 0.11/3 improvement groups. These are tiny retrospective groups, and T029 had already been used during project development, so this is not clean generalization evidence. It shows no benefit from River in this pilot; the ranker stays disabled.

The exact dataset, extraction audit, and shadow comparison are saved under `runtime_runs/counterfactual_learning_real_log_pilot_20261023/`. The feature schema and input hashes are recorded in `shadow_comparison.json`.

## Candidate-specific causal features and data intake (2026-10-23)

The v3 shadow schema now uses one frozen extractor for trial snapshots and later predictions. It combines the existing 35 structural fields, candidate-specific causal structure, and deterministic role-tagged lexical hashes of the **pretrial** requirement, current judgment, competing premises, proposed edit, expected result and supporting/contrary evidence. This is a lexical encoding, not a semantic embedding or proof of causal understanding. The training, held-out prediction, queue prediction and incremental update interfaces accept the same explicit feature-schema choice. The default remains v2, and the production four-expert order is unchanged. Incomplete or missing pretrial causal snapshots fail the v3 training gate rather than being reconstructed from the scored outcome.

The T106 parallel Actor trial archive supplied a same-checkpoint comparison independent of T029. Three distinct hypotheses began from byte-identical baseline deliverables (hashes in `t106_same_checkpoint_audit.json`) and were separately host-scored with the original task evaluator. Outflow and portal edits increased the score from 0.3451 to 0.3907 and 0.3599 respectively. The target-selection inspection returned the original files byte-for-byte and stayed at 0.3451; it is a no-edit observation, **not** a negative training example. The two positive historical candidates lack complete provenance-verified pretrial causal contrasts, so v3 correctly refused to train on them. This archive adds an audited comparison and a no-edit control, but still does not establish that River ranks candidates better. The two earlier T038 single-field positives share a checkpoint but likewise supply no negative comparator.

A separate T106 portal execution began from the same files, changed its target, and decreased the score by 0.0001. It tests the **same** `C_PORTAL_BOUNDARY` hypothesis as the positive portal trial, so the audit records it as execution variability, not as another independent hypothesis or a ranking-training negative. Candidate quality and Actor execution quality must remain separate labels.

The intake script is `tools/collect_t106_parallel_counterfactuals.py`; it does not rerun the Actor. The v3 gate report is `runtime_runs/counterfactual_learning_real_log_pilot_20261023/t106_shadow_v3_readiness.json`. A true positive-versus-negative same-checkpoint ranking example still needs a separately executed, actually modified, officially scored negative candidate with its causal packet frozen before execution. T029 remains an engineering regression, not an unseen evaluation task.
