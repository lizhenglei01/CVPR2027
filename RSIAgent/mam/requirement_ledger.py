"""Shadow-only requirement ledger. No Actor, Verifier, or scorer integration."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Literal
import json


State = Literal['SATISFIED', 'VIOLATED', 'UNKNOWN']
RelationKind = Literal['AND', 'OR', 'IF', 'DEPENDS_ON']


@dataclass(frozen=True)
class Source:
    id: str
    text: str
    kind: str = 'task_instruction'
    path: str = ''
    designated_by: str = ''

    @property
    def sha256(self) -> str:
        return sha256(self.text.encode('utf-8')).hexdigest()

    def public_record(self) -> dict:
        return {key: value for key, value in asdict(self).items() if key != 'text'} | {
            'sha256': self.sha256, 'chars': len(self.text)}


@dataclass(frozen=True)
class SourceRef:
    source_id: str
    start: int
    end: int
    quote: str


@dataclass
class Requirement:
    id: str
    source_refs: list[SourceRef]
    target: str
    predicate: str
    evidence_needed: str
    kind: Literal['OBLIGATION', 'CONDITION'] = 'OBLIGATION'
    status: State = 'UNKNOWN'
    applicability: Literal['APPLIES', 'DOES_NOT_APPLY', 'UNKNOWN'] = 'UNKNOWN'
    evidence_ids: list[str] = field(default_factory=list)
    missing_evidence: str = ''


@dataclass(frozen=True)
class Relation:
    id: str
    kind: RelationKind
    members: tuple[str, ...]
    source_refs: tuple[SourceRef, ...]
    # Members may refer to requirements or other relations. IF is (guard, duty).


@dataclass(frozen=True)
class ArtifactEvidence:
    id: str
    run_id: str
    path: str
    sha256: str
    method: str
    scope: str
    observed_text: str
    complete_for_predicate: bool
    original_submission_confirmed: bool
    provenance: str
    target: str
    evidence_kind: Literal['final_artifact', 'terminal_state'] = 'final_artifact'
    terminal_state_confirmed: bool = False
    positive_completion_attested: bool = False


class RequirementLedger:
    """Separate item states from coverage of the original task."""

    def __init__(self, task_id: str, run_id: str, sources: list[Source],
                 requirements: list[Requirement], relations: list[Relation] = ()):
        self.task_id, self.run_id = task_id, run_id
        self.sources = {source.id: source for source in sources}
        self.requirements = {row.id: row for row in requirements}
        if len(self.requirements) != len(requirements):
            raise ValueError('Duplicate requirement ID')
        self.relations = list(relations)
        if len({row.id for row in self.relations}) != len(self.relations) or any(
                row.id in self.requirements for row in self.relations):
            raise ValueError('Duplicate or colliding relation ID')
        self.evidence: dict[str, ArtifactEvidence] = {}
        self.assessments: dict[str, dict] = {}
        self.coverage_state = 'UNKNOWN'
        self.coverage_verified = False
        self.coverage_issues: list[dict] = []

    def bind(self, requirement_id: str, evidence: ArtifactEvidence, *,
             assessment: State, evidence_quote: str, reason: str) -> State:
        """Only a confirmed original artifact and sufficient scope can resolve a row.

        An assessment is a checker/reviewer claim. This method enforces provenance
        and evidence sufficiency; it does not certify the reviewer's semantics.
        """
        if assessment not in {'SATISFIED', 'VIOLATED', 'UNKNOWN'}:
            raise ValueError('Invalid assessment')
        if requirement_id not in self.requirements:
            raise KeyError(requirement_id)
        if evidence.run_id != self.run_id or not evidence.path or not evidence.sha256 \
                or len(evidence.sha256) != 64 or not evidence.scope or not evidence.method:
            raise ValueError('Evidence lacks matching run, file hash, scope, or method')
        if evidence.id in self.evidence and self.evidence[evidence.id] != evidence:
            raise ValueError('Evidence ID reused with different contents')
        row = self.requirements[requirement_id]
        if evidence.id not in row.evidence_ids:
            row.evidence_ids.append(evidence.id)
        self.evidence[evidence.id] = evidence
        grounded = bool(evidence_quote and evidence_quote in evidence.observed_text)
        final_source_confirmed = (
            evidence.original_submission_confirmed
            if evidence.evidence_kind == 'final_artifact'
            else evidence.terminal_state_confirmed
            if evidence.evidence_kind == 'terminal_state' else False)
        positive_terminal_supported = (
            evidence.evidence_kind != 'terminal_state'
            or assessment != 'SATISFIED'
            or evidence.positive_completion_attested)
        sufficient = (grounded and evidence.complete_for_predicate
                      and final_source_confirmed and evidence.target == row.target
                      and positive_terminal_supported)
        self.assessments[evidence.id] = {
            'requirement_id': requirement_id, 'claimed_state': assessment,
            'admitted': sufficient, 'evidence_quote': evidence_quote, 'reason': reason}
        admitted = {claim['claimed_state'] for claim in self.assessments.values()
                    if claim['requirement_id'] == requirement_id and claim['admitted']
                    and claim['claimed_state'] != 'UNKNOWN'}
        row.status = next(iter(admitted)) if len(admitted) == 1 else 'UNKNOWN'
        row.missing_evidence = ('' if row.status != 'UNKNOWN' else
                                'Conflicting admitted evidence' if len(admitted) > 1 else
                                reason or 'Original submission or check coverage is unconfirmed')
        return row.status

    def serialize(self) -> dict:
        logical_state = self.logical_state()
        return {
            'schema': 'requirement_ledger_v1', 'task_id': self.task_id,
            'run_id': self.run_id,
            'sources': [source.public_record() for source in self.sources.values()],
            'requirements': [asdict(row) for row in self.requirements.values()],
            'relations': [asdict(row) for row in self.relations],
            'coverage': {'state': self.coverage_state,
                         'independently_verified': self.coverage_verified,
                         'issues': self.coverage_issues},
            'evidence': [asdict(row) for row in self.evidence.values()],
            'assessments': dict(self.assessments),
            'logical_task_state_from_known_items': logical_state,
            'task_completion_claim_allowed': (
                self.coverage_verified and self.coverage_state == 'PROVISIONAL_COVERED'
                and logical_state == 'SATISFIED'),
        }

    def logical_state(self) -> State:
        """Three-valued AND/OR/IF semantics for extracted nodes, not task proof."""
        relations = {row.id: row for row in self.relations}
        nested = {member for row in self.relations for member in row.members}

        def and_state(states):
            return ('VIOLATED' if 'VIOLATED' in states else
                    'SATISFIED' if states and all(s == 'SATISFIED' for s in states)
                    else 'UNKNOWN')

        def evaluate(identity, stack=()):
            if identity in stack:
                raise ValueError('Cyclic requirement relation')
            if identity in self.requirements:
                row = self.requirements[identity]
                return 'SATISFIED' if row.applicability == 'DOES_NOT_APPLY' else row.status
            row = relations[identity]
            states = [evaluate(member, stack + (identity,)) for member in row.members]
            if row.kind == 'OR':
                return ('SATISFIED' if 'SATISFIED' in states else
                        'VIOLATED' if all(state == 'VIOLATED' for state in states)
                        else 'UNKNOWN')
            if row.kind == 'IF':
                guard, duty = states
                return ('SATISFIED' if guard == 'VIOLATED' or duty == 'SATISFIED' else
                        'VIOLATED' if guard == 'SATISFIED' and duty == 'VIOLATED'
                        else 'UNKNOWN')
            return and_state(states)

        roots = ([row.id for row in self.requirements.values()
                  if row.kind == 'OBLIGATION' and row.id not in nested]
                 + [row.id for row in self.relations if row.id not in nested])
        return and_state([evaluate(identity) for identity in roots])

    def save(self, path: str | Path) -> None:
        from mam.store import atomic_json
        atomic_json(Path(path), self.serialize())


def locate_quote(source: Source, quote: str) -> SourceRef:
    if not quote or source.text.count(quote) != 1:
        raise ValueError('Source quote must occur exactly once')
    start = source.text.index(quote)
    return SourceRef(source.id, start, start + len(quote), quote)


def ledger_from_json(task_id: str, run_id: str, sources: list[Source], raw: dict) -> RequirementLedger:
    """Reject invented locations and relation edges before any status is set."""
    if not isinstance(raw, dict) or not isinstance(raw.get('requirements'), list):
        raise ValueError('Missing requirement list')
    source_index = {source.id: source for source in sources}

    def refs(items) -> list[SourceRef]:
        if not isinstance(items, list) or not items:
            raise ValueError('Requirement or relation lacks source references')
        result = []
        for item in items:
            if not isinstance(item, dict) or item.get('source_id') not in source_index:
                raise ValueError('Unknown source reference')
            source = source_index[item['source_id']]
            quote = item.get('quote')
            if not isinstance(quote, str):
                raise ValueError('Invalid source quote')
            if 'start' in item or 'end' in item:
                start, end = item.get('start'), item.get('end')
                if (type(start) is not int or type(end) is not int
                        or source.text[start:end] != quote or start < 0 or end <= start):
                    raise ValueError('Source offset does not match quote')
                result.append(SourceRef(source.id, start, end, quote))
            else:
                result.append(locate_quote(source, quote))
        return result

    requirements = []
    for item in raw['requirements']:
        if not isinstance(item, dict) or not all(isinstance(item.get(key), str) and item[key].strip()
                                              for key in ('id', 'target', 'predicate', 'evidence_needed')):
            raise ValueError('Incomplete requirement')
        requirements.append(Requirement(
            id=item['id'], source_refs=refs(item.get('source_refs')),
            target=item['target'], predicate=item['predicate'],
            evidence_needed=item['evidence_needed'],
            kind=item.get('kind', 'OBLIGATION'),
            missing_evidence=item['evidence_needed']))
        if requirements[-1].kind not in {'OBLIGATION', 'CONDITION'}:
            raise ValueError('Invalid requirement kind')
    ids = {row.id for row in requirements}
    relation_ids = {row.get('id') for row in raw.get('relations', []) if isinstance(row, dict)}
    if len(relation_ids) != len(raw.get('relations', [])) or any(
            not isinstance(identity, str) or not identity for identity in relation_ids):
        raise ValueError('Missing or duplicate relation ID')
    relations = []
    for item in raw.get('relations', []):
        if not isinstance(item, dict) or item.get('kind') not in {'AND', 'OR', 'IF', 'DEPENDS_ON'}:
            raise ValueError('Invalid relation')
        members = item.get('members')
        if (not isinstance(members, list) or len(members) < 2
                or len(set(members)) != len(members)
                or any(member not in ids | relation_ids for member in members)
                or (item['kind'] in {'IF', 'DEPENDS_ON'} and len(members) != 2)):
            raise ValueError('Invalid relation members')
        relations.append(Relation(item['id'], item['kind'], tuple(members),
                                  tuple(refs(item.get('source_refs')))))
    ledger = RequirementLedger(task_id, run_id, sources, requirements, relations)
    ledger.logical_state()  # Validate the relation graph before returning it.
    return ledger
