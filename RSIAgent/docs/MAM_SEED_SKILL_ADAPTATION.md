# Seed Skill Integration After the Frozen T056 Comparison

Updated 2026-10-14. The MAM online/evidence/event/v11 configurations now provide
three local libraries for matching after a Skill diagnosis. Earlier frozen runs
retain their original configuration and code.

## Available Sources

`/mnt/docker_disk/tmp/data/OSWorld-V2/third_party/MMSkills/full_skills_library/ubuntu`
has 247 application workflow packages. Each has SKILL.md, runtime_state_cards.json
and an Images directory. An extra multi_apps/SKILL.md is a routing guide and is
excluded from the 247 package count. The collection covers ten application domains;
there is no dedicated Shotcut or REAPER workflow package in this local snapshot.

MMSkills provides ready-made workflows and visual state references. MMG2Skill is
the existing analyzer/refiner. They have different roles and neither should replace
the RSIAgent Actor, Verifier or task runner. Keep the current T056 Skill as a
separate development seed, with its same-task provenance disclosed.

EvoSkill-GUI is already local under the same third_party directory. Its
`src/mobile_world/skills/skill_retriever.py::KeywordSkillRetriever` offers lightweight
metadata scoring, and `skill_manager.py::SkillMeta/SkillPackage` represents intent,
application, keywords and plan/backup/recover documents. Its default retriever is
lexical; the code's description of BM25 does not establish a trained semantic
retriever. Do not import its environment, agent runner or budget-resetting loop.

The local MMSkills and EvoSkill-GUI code license files are Apache-2.0. Preserve
source notices and inspect any asset-specific terms before redistributing assets.
Other suggested repositories require separate source inspection; their advertised
features and sample counts are not assumed to be verified here.

## Concrete Reuse Boundaries

| Existing source | Use | Adapter needed |
| --- | --- | --- |
| MMSkills adapter scripts/search_skills.py::score | Lightweight metadata ranking | Build metadata from the local Ubuntu packages, without network downloads |
| MMSkills mm_agents/skill_loader.py | Skill text and visual reference conventions | Respect applicability and per-state transfer limits; no task-ID mappings |
| EvoSkill-GUI SkillMeta and KeywordSkillRetriever | Optional metadata ranking comparison | Translate metadata; thresholds are ranking settings, not calibrated probabilities |
| MMG2Skill reviser/skills_io.py::load_skills_from_dir | Read selected existing workflows | Stage selected packages in a private one-level skill directory |
| MMG2Skill ReviserAnalyzer/ReviserRefiner | Analyze and revise the selected skill | Existing MAM ModelAdapter and recorded trajectory protocol |
| RSIAgent explore/commit.py::push_memory | Frozen seed attachment | Existing interface, verified by the T056 Actor read |
| MAM VersionStore/GuestInstaller/Controller | Candidate integrity, install, activation and rollback | Only isolated copies, never overwrite the upstream seed directory |

The MMG2Skill loader expects `<root>/<skill-name>/SKILL.md`, whereas MMSkills has
`ubuntu/<application>/<skill-name>/SKILL.md`. A direct root substitution will not
load the intended skills. The current SkillAdapter also rejects revised skills
with images, so multimodal assets must remain separately managed references until
that interface is explicitly extended and tested.

## Implemented Integration

1. After a grounded Skill diagnosis, the catalog contains all configured library
   metadata: MMSkills (247), A-Evolve (6), Skill-Evo4GUI (3), plus any active
   current-run Skill. Entries include actual source paths and content hashes.
   Routing guides are excluded; the libraries remain read-only.
2. Native MMG2Skill `SoftPlanner` first selects catalog IDs, then compares selected
   full SOPs against the diagnosis and original trajectory evidence. Adapter
   guidance extends its JSON with candidate IDs and reuse/refine/create/defer;
   these are integration fields, not native Planner actions. Native done/fail
   actions cannot decide the task's verdict.
3. Reuse supplies an applicable existing procedure without generating a duplicate.
   Refine passes an immutable copy of the selected Skill to native Analyzer and
   Refiner. Create uses the existing grounded cold-start path. Uncertain coverage
   defers generation. Reuse/refine must quote actual selected SOP content.
4. Generated or externally reused candidates pass the existing Gate before online
   installation and activation. Active unrelated content is retained. Ordinary
   repair feedback survives matching, generation, and Gate failures.
5. Native empty Steps wrappers with explicit sibling Procedure and Validation
   sections are normalized without inventing content. Missing fields, ambiguous
   nesting and duplicate sections remain invalid. Local acceptance does not
   establish successful Actor use or improved task scores.

Startup seed loading remains a separate optional feature, disabled by default.
Baseline/rsi/both do not retrieve third-party skills implicitly. The new matching
boundary does not change their paths or the original Verifier's authority.

The initial reviewed seed is active context, not a pending mutation. Online
MAM-created or revised candidates are the only versions that wait for a clean
existing-Verifier result before optional promotion. Promotion is disabled by
default and, when enabled, writes an immutable copy outside the task-local
store with source provenance.

## Validation Order

The real offline T019 window selected create and produced two Skill files in one
candidate bundle, accepted by the local Gate. The T077 window selected refinement
of A-Evolve's self-verification. Its archived Refiner output initially failed
format normalization; replaying identical recorded inputs with the format fix
produced a candidate, which the live Gate rejected for missing explicit checks of
units, legend colors and graphical proportions. The failed attempt is retained.
Neither test installed a Skill, executed Actor actions, or proved score gains.
Artifacts are in `runtime_runs/mam_t019_t077_full_skill_pipeline_20261014_v1`.

An independent same-budget online comparison is needed to measure Actor use.
Freeze source versions and the seed collection before testing; do not feed official
evaluations into online routing. Same-task generated seeds cannot establish
unseen-task transfer.
