"""Structural and source-coverage audit for a shadow requirement ledger."""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import re

from mam.requirement_ledger import RequirementLedger, Source


def source_units(source: Source) -> list[dict]:
    """Stable spans to force an explicit account of every task/source passage.

    These are review units, not inferred requirements. A unit can be context,
    multiple requirements, or unresolved; semantic coverage needs a separate review.
    """
    units = []

    def append_span(left: int, right: int) -> None:
        raw = source.text[left:right]
        if not raw.strip():
            return
        start = left + len(raw) - len(raw.lstrip())
        end = right - len(raw) + len(raw.rstrip())
        units.append({'id': sha256(f'{source.id}:{start}:{end}'.encode()).hexdigest()[:16],
                      'source_id': source.id, 'start': start, 'end': end,
                      'text': source.text[start:end]})

    if source.kind != 'task_instruction':
        # Designated documents and scripts are source data. Review contiguous
        # bounded passages, not one model call for every code or bibliography line.
        offset, block_start = 0, None
        for line in source.text.splitlines(keepends=True):
            end = offset + len(line)
            if not line.strip():
                if block_start is not None:
                    append_span(block_start, offset)
                    block_start = None
            else:
                if block_start is None:
                    block_start = offset
                elif end - block_start > 1200:
                    append_span(block_start, offset)
                    block_start = offset
            offset = end
        if block_start is not None:
            append_span(block_start, len(source.text))
        return units

    for line in re.finditer(r'[^\n]+', source.text):
        raw = line.group()
        boundaries = [0]
        for endmark in re.finditer(r'[.!?][)\]]?\s+(?=[A-Z])', raw):
            whitespace = next(i for i, char in enumerate(endmark.group()) if char.isspace())
            boundaries.append(endmark.start() + whitespace)
        boundaries.append(len(raw))
        for left, right in zip(boundaries, boundaries[1:]):
            append_span(line.start() + left, line.start() + right)
    return units


def structural_issues(ledger: RequirementLedger) -> list[dict]:
    issues = []
    task = ledger.sources.get('task_instruction')
    if task is None:
        issues.append({'kind': 'missing_task_instruction'})
    for source in ledger.sources.values():
        if source.kind != 'task_instruction' and (task is None or
                not source.designated_by or source.designated_by not in task.text):
            issues.append({'kind': 'undesignated_source', 'source_id': source.id})
    for row in ledger.requirements.values():
        if not row.source_refs:
            issues.append({'kind': 'unanchored_requirement', 'requirement_id': row.id})
        for ref in row.source_refs:
            source = ledger.sources.get(ref.source_id)
            if source is None or source.text[ref.start:ref.end] != ref.quote:
                issues.append({'kind': 'invalid_quote', 'requirement_id': row.id})
    fingerprints = {}
    for row in ledger.requirements.values():
        key = (row.target.casefold().strip(), row.predicate.casefold().strip())
        if key in fingerprints:
            issues.append({'kind': 'possible_duplicate', 'requirement_ids': [fingerprints[key], row.id]})
        fingerprints[key] = row.id
    for relation in ledger.relations:
        for ref in relation.source_refs:
            source = ledger.sources.get(ref.source_id)
            if source is None or source.text[ref.start:ref.end] != ref.quote:
                issues.append({'kind': 'invalid_relation_quote', 'relation_id': relation.id})
    try:
        ledger.logical_state()
    except (ValueError, KeyError):
        issues.append({'kind': 'cyclic_or_invalid_relation'})
    return issues


def coverage_packet(ledger: RequirementLedger) -> dict:
    task = ledger.sources['task_instruction']
    sources = [task] + [s for s in ledger.sources.values() if s.id != task.id]
    units = [unit for source in sources for unit in source_units(source)]
    return {'task_id': ledger.task_id, 'run_id': ledger.run_id,
            'root_semantics': 'Independent root obligations are implicitly AND.',
            'sources': [source.public_record() for source in sources],
            'units': units,
            'requirements': [{'id': row.id, 'target': row.target,
                              'predicate': row.predicate,
                              'source_refs': [vars(ref) for ref in row.source_refs]}
                             for row in ledger.requirements.values()],
            'relations': [asdict(row) for row in ledger.relations]}


def audit_coverage(ledger: RequirementLedger, review: dict) -> dict:
    """Validate a second semantic review without treating agreement as proof."""
    issues = structural_issues(ledger)
    packet = coverage_packet(ledger)
    units = {row['id']: row for row in packet['units']}
    seen = set()
    for row in review.get('unit_reviews', []) if isinstance(review, dict) else []:
        if not isinstance(row, dict) or row.get('unit_id') not in units:
            issues.append({'kind': 'invalid_unit_review', 'unit_id': row.get('unit_id')
                           if isinstance(row, dict) else None})
            continue
        key = row['unit_id']
        if key in seen:
            issues.append({'kind': 'duplicate_unit_review', 'unit_id': key})
            continue
        seen.add(key)
        label = row.get('kind')
        linked = row.get('requirement_ids', [])
        if (label not in {'REQUIREMENT', 'CONTEXT', 'UNKNOWN'}
                or not isinstance(linked, list)
                or any(identity not in ledger.requirements for identity in linked)):
            issues.append({'kind': 'invalid_unit_mapping', 'unit_id': key})
        elif label == 'REQUIREMENT' and not linked:
            issues.append({'kind': 'unmapped_requirement_unit', 'unit_id': key})
        elif label == 'CONTEXT' and linked:
            issues.append({'kind': 'context_mapped_to_requirement', 'unit_id': key})
        elif label == 'UNKNOWN':
            issues.append({'kind': 'uncertain_source_unit', 'unit_id': key})
        if label == 'REQUIREMENT' and isinstance(linked, list):
            for identity in linked:
                requirement = ledger.requirements.get(identity)
                if requirement is not None and not any(
                        ref.source_id == units[key]['source_id']
                        and ref.start < units[key]['end']
                        and ref.end > units[key]['start']
                        for ref in requirement.source_refs):
                    issues.append({'kind': 'unanchored_unit_mapping',
                                   'unit_id': key, 'requirement_id': identity})
        if label in {'CONTEXT', 'UNKNOWN'} and not str(row.get('reason', '')).strip():
            issues.append({'kind': 'unexplained_source_unit', 'unit_id': key})
    for key in set(units) - seen:
        issues.append({'kind': 'unreviewed_source_unit', 'unit_id': key})
    for gap in review.get('missing_requirements', []) if isinstance(review, dict) else []:
        if isinstance(gap, dict) and 'quote' not in gap and 'exact_quote' in gap:
            gap = {**gap, 'quote': gap['exact_quote']}
        if not isinstance(gap, dict) or gap.get('source_id') not in ledger.sources \
                or not isinstance(gap.get('quote'), str) \
                or gap['quote'] not in ledger.sources[gap['source_id']].text:
            issues.append({'kind': 'unanchored_missing_requirement'})
        else:
            issues.append({'kind': 'missing_requirement', 'source_id': gap['source_id'],
                           'quote': gap['quote'], 'reason': gap.get('reason', '')})
    for claim in review.get('unsupported_requirements', []) if isinstance(review, dict) else []:
        if isinstance(claim, dict) and claim.get('requirement_id') in ledger.requirements:
            issues.append({'kind': 'unsupported_requirement',
                           'requirement_id': claim['requirement_id'],
                           'reason': claim.get('reason', '')})
        else:
            issues.append({'kind': 'invalid_unsupported_claim'})
    for claim in review.get('relation_issues', []) if isinstance(review, dict) else []:
        issues.append({'kind': 'relation_issue', 'detail': claim})
    ledger.coverage_issues = issues
    # A mapped unit without a locally overlapping quote can still be covered
    # by a task-level instruction such as "migrate the whole source". It needs
    # review, but is not by itself proof that a requirement was omitted.
    ledger.coverage_state = ('GAPS_FOUND' if any(row['kind'] in {
        'missing_requirement', 'unmapped_requirement_unit', 'unsupported_requirement',
        'relation_issue'} for row in issues) else
        'UNKNOWN' if issues else 'PROVISIONAL_COVERED')
    # A second LLM agreeing with the first is not independent proof.
    ledger.coverage_verified = False
    return {'state': ledger.coverage_state, 'independently_verified': False,
            'issues': issues, 'reviewed_units': len(seen), 'total_units': len(units)}
