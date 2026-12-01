"""Execution disposition and recorded artifact effects are separate facts."""
import re


def exit_code(event):
    value = event.get('exit_code')
    if type(value) is int:
        return value
    found = re.search(r'\[exit (-?\d+)\]', str(event.get('stdout', '')))
    return int(found[1]) if found else None


def captured_changes(record):
    if not record:
        return []
    changes = []
    for path in record.get('candidate_paths', []):
        before = record.get('before', {}).get(path, {})
        after = record.get('after', {}).get(path, {})
        row = dict(path=path, source='action_boundary',
                   before={key: before[key] for key in ('exists', 'sha256') if key in before},
                   after={key: after[key] for key in ('exists', 'sha256') if key in after})
        if recorded_change({'artifact_changes': [row]}):
            changes.append(row)
    return changes


def recorded_change(event):
    """Require captured before/after facts, never an Actor's stdout assertion."""
    for row in event.get('artifact_changes', []) or []:
        if not isinstance(row, dict) or row.get('source') != 'action_boundary' or not row.get('path'):
            continue
        before, after = row.get('before', {}), row.get('after', {})
        if not isinstance(before, dict) or not isinstance(after, dict):
            continue
        if type(before.get('exists')) is bool and type(after.get('exists')) is bool \
                and before['exists'] != after['exists']:
            return True
        hashes = [before.get('sha256'), after.get('sha256')]
        if all(isinstance(value, str) and re.fullmatch(r'[a-f0-9]{64}', value)
               for value in hashes) and hashes[0] != hashes[1]:
            return True
    return False


def repair_candidate(event):
    """Eligibility for semantic association, not a finding of task correctness."""
    return not event.get('infra_fail') and (exit_code(event) == 0 or recorded_change(event))


def verifier_effect_confirmed(quote, report):
    """The association must cite the current original Verifier's observation."""
    return (report.get('verdict') == 'wrong' and isinstance(quote, str)
            and len(quote.strip()) >= 8 and quote in str(report.get('findings', '')))


def problem_key(binding, report):
    """Bind the inspected object and failed property to the original report."""
    if not isinstance(binding, dict):
        return None
    parts = [binding.get('target_quote'), binding.get('property_quote')]
    if not all(isinstance(value, str) and len(value.strip()) >= 4
               and value in str(report.get('findings', '')) for value in parts):
        return None
    # Guest file names are case-sensitive; never merge A.txt with a.txt.
    return (re.sub(r'\s+', ' ', parts[0].strip()),
            re.sub(r'\s+', ' ', parts[1].strip()).casefold())


def problem_was_reported(binding, report):
    return report.get('verdict') == 'wrong' and problem_key(binding, report) is not None


def linked_problem_key(association, report, prior_report, previous=None):
    """Allow grounded semantic association when original reports use different words.

    Quotes establish provenance; the bounded extractor still interprets whether
    they describe the same defect. An issue ID is never sufficient for this link.
    """
    current = problem_key(association.get('problem_binding'), report)
    if current is None or prior_report.get('verdict') != 'wrong':
        return None
    prior_binding = association.get('previous_problem_binding')
    if prior_binding is None:
        return current if problem_was_reported(association.get('problem_binding'), prior_report) else None
    prior = problem_key(prior_binding, prior_report)
    reason = association.get('problem_comparison_reason')
    if (prior is None or association.get('same_problem_as_previous') is not True
            or not isinstance(reason, str) or len(reason.strip()) < 16):
        return None
    if previous:
        observed = tuple(previous.get('observed_problem_key', previous.get('problem_key', ())))
        # A longer literal span from the same prior report may enclose the exact
        # object/property already recorded. It is still the same quoted anchor.
        if len(observed)==2 and all(old in span for old,span in zip(observed,prior)):
            return tuple(previous['problem_key'])
    return current
