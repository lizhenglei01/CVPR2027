"""Independent Judge–Probe investigation over attested read-only observations.

Judge chooses the missing fact. Probe chooses an observation action. Neither
can edit an artifact, issue a shell command, or use a scorer through this API.
The two roles receive separate model calls and share only criteria and direct
tool observations. This shadow path does not dispatch an Actor.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import json

from mam.bounded_evidence import (EvidenceReader, acquire_archived_measurements,
                                  verify_discovered_original)
from mam.evidence_context import ContextContract
from mam.evidence_planner import validate_observation_sources


JUDGE_PROMPT = """You are the Judge for one historical claim, not a task
executor. Compare the original task with the consequential Actor/Verifier
judgment and the direct observations below. Identify one concrete missing fact
whose answer could change the judgment. Do not prescribe a tool or command.
If stated_basis is supplied, it records what the Verifier cited for this
particular judgment. It is an assertion to test, not independent evidence.
Check both the reported target state and whether the stated basis actually
supports the judgment; do not replace an evidence-gap judgment with a claim
that the reported target value is false.
Do not treat an Agent's assertion, repeated by another Agent, as independent
evidence. A Probe's interpretation is not an observation.

Return JSON with:
criteria: [{"id":string,"text":one independently checkable material part
of the focal claim,"status":"SUPPORTED|REFUTED|UNKNOWN",
"evidence_refs":[{"observation_id":string,"quote":exact text substring} or
{"observation_id":string,"image_sha256":string}]}];
status: SUPPORTED, REFUTED, or UNKNOWN for the whole focal claim;
next_check: one short, falsifiable question, or null if settled/no useful check;
reason: concise explanation distinguishing observed facts from inference;
remaining_unknowns: list of material facts still needed for this claim.

On the first call, use fixed_criteria exactly when supplied; otherwise split
the claim into independent material parts and mark every part UNKNOWN.
On later calls, preserve all criterion IDs and texts
exactly; update their states from direct observations. The whole claim is
SUPPORTED only if every part is supported. A cited image proves the image was
viewed, not that a visual interpretation is infallible. Keep UNKNOWN when a
material premise or source applicability is unresolved.
Do not infer hidden grading rules or score, and do not repair the task.
"""


PROBE_PROMPT = """You are a separate read-only Probe. The Judge supplies one
fact to check, not a command. Choose one observation action using the listed
source references and the available actions. You may choose what to inspect,
but cannot edit, submit, execute code, or access paths outside the catalog.
Prefer an observation that distinguishes the competing explanations. Do not
repeat an action whose observation is already present unless a different view
could reveal a specific missing property.

Return JSON {"action":{"name":"read_source|inspect_pdf|hash_source|
read_archived|search_history|done","source_ref":string|null,
"query":string|null},"reason":string}.
Use inspect_pdf when visual page layout may decide what text extraction cannot.
Use search_history to trace the source of a past assertion; choose a short
literal query yourself and refine it if the first search is unhelpful. A
historical Agent statement is a lead, not proof of the underlying fact.
Use done only when no available safe observation can answer the Judge's check.
Do not return a shell command or a conclusion about task completion.
"""


class ReadOnlyObservationSession:
    def __init__(self, *, run: Path, discovered: dict, output: Path,
                 cutoff_iteration: int, verifier_text: str | None = None):
        self.run = Path(run).resolve(strict=True)
        self.cutoff = cutoff_iteration
        self.output = Path(output).resolve()
        self.originals = {}
        self.source_errors = []
        for ref, source in discovered.items():
            if source.get('kind') not in {'attested_initial_asset',
                                          'same_run_witnessed_public_asset'}:
                continue
            try:
                dependencies = verify_discovered_original(
                    self.run, source, cutoff_iteration)
                self.originals[ref] = {**source, 'dependencies': dependencies}
            except (ValueError, OSError, KeyError, TypeError) as error:
                self.source_errors.append({'source_ref': ref, 'reason': str(error)})
        self.reader = EvidenceReader(
            self.output / 'observations', self.run.name,
            [item['provenance'] for item in self.originals.values()])
        acquire_archived_measurements(self.run, self.reader, cutoff_iteration)
        self.archived = {ref for ref, source in self.reader.sources.items()
                         if source['method'].startswith('archived_')}
        self.actions_done = set()
        self.transcript_path = self.run / 'transcript.json'
        self.transcript_sha256 = None
        self.history_messages = []
        if self.transcript_path.is_file():
            self.transcript_path = self.transcript_path.resolve(strict=True)
            self.transcript_sha256 = sha256(self.transcript_path.read_bytes()).hexdigest()
            transcript = json.loads(self.transcript_path.read_text())
            self.history_messages = transcript.get('messages', [])
            if not isinstance(self.history_messages, list):
                raise ValueError('Archived transcript has no messages')
        self.history_cutoff = None
        marker = verifier_text[:120].strip() if isinstance(verifier_text, str) else ''
        if len(marker) >= 20:
            self.history_cutoff = next((index for index, message in
                enumerate(self.history_messages)
                if isinstance(message, dict) and marker in str(message.get('content', ''))), None)

    def catalog(self) -> list[dict]:
        items = []
        if self.history_cutoff is not None:
            items.append({'source_ref': 'same_run_transcript',
                          'kind': 'historical_trajectory',
                          'state_scope': 'through_decision',
                          'actions': ['search_history']})
        for ref, source in self.originals.items():
            path = Path(source['provenance'])
            witness_label = None
            witness_path = source.get('witness_path')
            if isinstance(witness_path, str):
                witness = Path(witness_path)
                if witness.is_file() and witness.stat().st_size <= 2 * 1024 * 1024:
                    lines = [line for line in witness.read_text(
                        errors='replace').splitlines() if source['sha256'] in line]
                    if lines:
                        witness_label = min(lines, key=lambda line: (
                            not line.startswith('ORIGINAL_HASH '), len(line)))[:240]
            items.append({'source_ref': ref, 'kind': 'witnessed_original',
                          'name': path.name, 'format': path.suffix.lower(),
                          'sha256': source['sha256'],
                          'same_run_witness': witness_label,
                          'actions': ['read_source', 'hash_source'] +
                                     (['inspect_pdf'] if path.suffix.lower() == '.pdf'
                                      else [])})
        for ref in sorted(self.archived):
            source = self.reader.sources[ref]
            items.append({'source_ref': ref, 'kind': 'archived_observation',
                          'method': source['method'], 'target': source['target'],
                          'state_scope': source['state_scope'],
                          'actions': ['read_archived']})
        return items

    def observe(self, action: dict) -> dict:
        if not isinstance(action, dict):
            raise ValueError('Probe action must be an object')
        name, ref = action.get('name'), action.get('source_ref')
        if name == 'done':
            return {'status': 'DONE', 'action': {'name': 'done'}}
        query = action.get('query') if name == 'search_history' else None
        if name == 'search_history':
            if (ref != 'same_run_transcript' or self.history_cutoff is None
                    or not isinstance(query, str) or not 2 <= len(query.strip()) <= 100):
                raise ValueError('Historical search needs an available transcript and bounded query')
            query = query.strip()
        action_key = (name, ref, query.casefold() if query else None)
        if type(ref) is not str or action_key in self.actions_done:
            raise ValueError('Unknown or repeated source action')
        self.actions_done.add(action_key)
        if name == 'read_archived' and ref in self.archived:
            observation_id = ref
        elif name == 'search_history':
            hits = []
            for index, message in enumerate(self.history_messages[:self.history_cutoff + 1]):
                if not isinstance(message, dict):
                    continue
                content = message.get('content')
                if not isinstance(content, str):
                    continue
                pos = content.casefold().find(query.casefold())
                if pos < 0:
                    continue
                hits.append({'message_index': index,
                             'role': message.get('role', 'unknown'),
                             'direct_tool_output': message.get('role') == 'user'
                                and content.startswith(('PROGRAM OUTPUT (exit 0',
                                                        'VISION TOOL REPORT:')),
                             'excerpt': content[max(0, pos - 300):pos + len(query) + 500]})
                if len(hits) >= 8:
                    break
            text = json.dumps({'query': query, 'hits': hits}, ensure_ascii=False)
            observation_id = self.reader.save(
                text, method='historical_literal_search',
                dependencies=[{'path': str(self.transcript_path),
                               'sha256': self.transcript_sha256}],
                target=self.run.name + '/transcript',
                state_scope=f'through_message_{self.history_cutoff}',
                data={'query': query, 'hits': hits}, scope='historical_message_index')
        elif name in {'read_source', 'inspect_pdf', 'hash_source'} and ref in self.originals:
            source = self.originals[ref]
            path = source['provenance']
            deps = source['dependencies']
            if name == 'hash_source':
                observation_id = self.reader.hash_file(path, dependencies=deps)
            elif name == 'inspect_pdf':
                if Path(path).suffix.lower() != '.pdf':
                    raise ValueError('inspect_pdf requires an attested PDF')
                observation_id = self.reader.read_file(
                    path, dependencies=deps, render=True, layout=True)
            else:
                observation_id = self.reader.read_file(path, dependencies=deps)
            if observation_id is None:
                raise ValueError('Existing reader cannot inspect this format')
        else:
            raise ValueError('Action or source is outside the read-only catalog')
        observed = self.reader.sources[observation_id]
        binding = validate_observation_sources(
            {'source_ids': [observation_id]}, self.reader,
            ContextContract(self.run.name))
        if not binding['valid']:
            raise ValueError('Observation source failed provenance binding')
        return {'status': 'OBSERVED', 'observation_id': observation_id,
                'action': {'name': name, 'source_ref': ref,
                           **({'query': query} if query else {})},
                'method': observed['method'], 'target': observed['target'],
                'state_scope': observed['state_scope'],
                'run_id': observed['run_id'],
                'provenance': observed['provenance'],
                'sha256': observed['sha256'],
                'text': observed['text'][:9000],
                'evidence_grade': ('lead' if name == 'search_history' else 'direct'),
                'text_truncated': observed['text_truncated'] or
                                  len(observed['text']) > 9000,
                'images': observed['images'],
                'source_binding': binding}

    @staticmethod
    def image_bytes(observation: dict) -> list[bytes]:
        images = []
        for item in observation.get('images', []):
            path = Path(item['path'])
            data = path.read_bytes()
            if sha256(data).hexdigest() != item['sha256']:
                raise ValueError('Probe image changed after observation')
            images.append(data)
        return images


def _valid_judge_refs(rows, observations: list[dict]) -> list[dict]:
    known = {row['observation_id']: row for row in observations
             if row.get('status') == 'OBSERVED'
             and row.get('source_binding', {}).get('valid')
             and row.get('evidence_grade', 'direct') == 'direct'}
    valid = []
    for ref in rows if isinstance(rows, list) else []:
        if not isinstance(ref, dict):
            continue
        source = known.get(ref.get('observation_id'))
        if source is None:
            continue
        quote = ref.get('quote')
        image_hash = ref.get('image_sha256')
        if isinstance(quote, str) and quote and quote in source['text']:
            valid.append({'observation_id': source['observation_id'],
                          'quote': quote})
        elif isinstance(image_hash, str) and any(
                image_hash == item['sha256'] for item in source['images']):
            valid.append({'observation_id': source['observation_id'],
                          'image_sha256': image_hash})
    return valid


def _initial_criteria(judge: dict) -> list[dict]:
    rows = judge.get('criteria')
    if not isinstance(rows, list) or not 1 <= len(rows) <= 8:
        return []
    frozen, seen = [], set()
    for row in rows:
        if not isinstance(row, dict):
            return []
        ident, statement = row.get('id'), row.get('text')
        if (not isinstance(ident, str) or not ident.strip() or ident in seen
                or not isinstance(statement, str) or not statement.strip()):
            return []
        seen.add(ident)
        frozen.append({'id': ident, 'text': statement})
    return frozen


def _assess_criteria(judge: dict, frozen: list[dict],
                     observations: list[dict]) -> dict:
    rows = judge.get('criteria')
    if (not isinstance(rows, list) or len(rows) != len(frozen)
            or [(r.get('id'), r.get('text')) for r in rows
                if isinstance(r, dict)] != [(r['id'], r['text']) for r in frozen]):
        return {'status': 'UNKNOWN', 'error': 'Judge changed or omitted a criterion'}
    assessed = []
    for row in rows:
        state = row.get('status')
        refs = _valid_judge_refs(row.get('evidence_refs'), observations)
        if state not in {'SUPPORTED', 'REFUTED'} or not refs:
            state = 'UNKNOWN'
        assessed.append({'id': row['id'], 'text': row['text'],
                         'status': state, 'evidence_refs': refs})
    unresolved = judge.get('remaining_unknowns')
    if not isinstance(unresolved, list):
        unresolved = ['Judge did not account for remaining unknowns']
    if any(row['status'] == 'REFUTED' for row in assessed):
        status = 'REFUTED'
    elif all(row['status'] == 'SUPPORTED' for row in assessed) and not unresolved:
        status = 'SUPPORTED'
    else:
        status = 'UNKNOWN'
    return {'status': status, 'criteria': assessed,
            'remaining_unknowns': unresolved,
            'basis': 'model_assessment_of_bound_observations'}


def run_judge_probe(*, claim: str, original_task: str, verifier_record: str,
                    session: ReadOnlyObservationSession, judge_model,
                    probe_model, max_probes: int = 5,
                    fixed_criteria: list[dict] | None = None,
                    stated_basis: list[str] | None = None,
                    basis_gaps: list[str] | None = None) -> dict:
    """Each model callback takes (prompt, packet, role, image_bytes)."""
    if not 0 <= max_probes <= 12:
        raise ValueError('Probe budget must be between 0 and 12')
    observations, rounds = [], []
    latest_images = []
    judge = judge_model(JUDGE_PROMPT, {
        'claim': claim, 'original_task': original_task,
        'historical_verifier_record': verifier_record[:18000],
        'stated_basis': stated_basis or [], 'basis_gaps': basis_gaps or [],
        'fixed_criteria': fixed_criteria,
        'direct_observations': []}, 'egpst_judge_initial', [])
    initial_judge = judge
    frozen = (_initial_criteria({'criteria': fixed_criteria})
              if fixed_criteria is not None else
              _initial_criteria(judge) if isinstance(judge, dict) else [])
    if (fixed_criteria is not None and isinstance(judge, dict)
            and [(x.get('id'), x.get('text')) for x in judge.get('criteria', [])
                 if isinstance(x, dict)] != [(x['id'], x['text']) for x in frozen]):
        frozen = []
    status = 'UNKNOWN'
    if not frozen:
        return {'status': status, 'claim': claim, 'run_id': session.run.name,
                'rounds': [], 'direct_observations': [],
                'source_errors': session.source_errors,
                'initial_judge': judge,
                'stop_reason': 'invalid_initial_criteria',
                'model_roles_separate': True, 'actor_dispatched': False,
                'hidden_grading_used': False}
    for turn in range(max_probes):
        if not isinstance(judge, dict):
            break
        check = judge.get('next_check')
        if not isinstance(check, str) or not check.strip():
            break
        probe = probe_model(PROBE_PROMPT, {
            'judge_check': check, 'source_catalog': session.catalog(),
            'direct_observations': observations,
            'remaining_probes': max_probes - turn},
            'egpst_probe_action', latest_images)
        action = probe.get('action') if isinstance(probe, dict) else None
        try:
            observed = session.observe(action)
        except (ValueError, OSError, KeyError, TypeError) as error:
            observed = {'status': 'PROBE_ERROR', 'action': action,
                        'error_type': type(error).__name__, 'error': str(error)}
        rounds.append({'round': turn + 1, 'judge_check': check,
                       'probe_action': action, 'observation': observed})
        if observed['status'] != 'OBSERVED':
            if observed['status'] == 'DONE':
                break
            # The Judge may decide whether another available observation can
            # answer the same fact, but a tool error never becomes a fact.
            latest_images = []
        else:
            observations.append(observed)
            latest_images = session.image_bytes(observed)
        judge = judge_model(JUDGE_PROMPT, {
            'claim': claim, 'original_task': original_task,
            'historical_verifier_record': verifier_record[:18000],
            'stated_basis': stated_basis or [], 'basis_gaps': basis_gaps or [],
            'previous_check': check,
            'frozen_criteria': frozen,
            'direct_observations': observations,
            'probe_error': observed if observed['status'] == 'PROBE_ERROR' else None},
            'egpst_judge_update', latest_images)
        if not isinstance(judge, dict):
            break
        decision = _assess_criteria(judge, frozen, observations)
        rounds[-1]['judge_response'] = judge
        rounds[-1]['judge_decision'] = decision
        status = decision['status']
        if status in {'SUPPORTED', 'REFUTED'}:
            break
    return {'status': status, 'claim': claim, 'run_id': session.run.name,
            'initial_judge': initial_judge,
            'frozen_criteria': frozen,
            'rounds': rounds, 'direct_observations': observations,
            'source_errors': session.source_errors,
            'remaining_unknowns': (judge.get('remaining_unknowns', [])
                                   if isinstance(judge, dict) else []),
            'stop_reason': ('judge_settled' if status != 'UNKNOWN' else
                            'budget_exhausted' if len(rounds) >= max_probes else
                            'no_further_safe_probe_or_invalid_model_output'),
            'model_roles_separate': True, 'actor_dispatched': False,
            'hidden_grading_used': False}
