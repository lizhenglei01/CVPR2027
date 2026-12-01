# Cognition-first attribution mode

`cognition_first` is an opt-in attribution mode. The existing `legacy`,
`compact_single`, and `parallel_experts` modes remain available, and existing
configuration defaults remain unchanged.

The mode reuses the existing four experts and downstream candidate, Router,
Memory/Skill, Actor, and scoring paths. It changes the order in which the four
expert requests run:

1. `requirements` analyzes task interpretation and decision premises.
2. `correspondence` and `derivation` analyze source-to-artifact alignment,
   procedure, and calculations in parallel. They receive the first stage's
   candidate statements as unverified leads and must check them against the
   original source evidence.
3. `execution` analyzes the recorded operations, persistence, and delivered
   state. It receives prior findings as unverified leads.

The three stages use the same original source packet. Prior findings are passed
in a separate `prior_stage_findings` field; they are not merged into evidence
and do not satisfy source-quote checks. All four experts still run, including
when an earlier stage returns no candidate. The existing deterministic
candidate merge and validation rules remain in use. In the new mode only, the
final queue first orders candidates by their earliest originating stage
(`cognition`, then `method`, then `execution`), while preserving the existing
priority order within each stage. The same Router and evolution flow then
handle the selected candidate.

The mode uses the same number of expert model calls as `parallel_experts` but
runs them in three waves, so it can increase elapsed time. It does not enforce
that cognition is wrong, does not treat a stage's candidate as a confirmed root
cause, and does not make Memory/Skill selection from the stage label alone.

To select it, copy the desired existing MAM configuration and set
`attribution_mode` to `cognition_first`. Do not edit an existing baseline
configuration when an experiment needs a separate mode.
