"""Trial ranking must reflect grounded mechanisms and missing-fact dependencies."""
from copy import deepcopy
from unittest.mock import Mock
import pytest

from mam.adapters import ModelAdapter
from mam.attribution import candidate_validation_queue
from mam.budget import BudgetController
from mam.types import MAMConfig


DATA = {'instruction': 'Choose a suitable tool and leave the result open.',
        'events': [{'kind': 'program', 'iters': 1,
                    'stdout': 'Tool A pauses during long jobs. Tool B supports continuous jobs. '
                              'Actual job lengths by user are not available.'}]}


def candidate(identity, basis='observed_tradeoff', dependency='test_outcome'):
    quote = ('Actual job lengths by user are not available.' if dependency == 'external_state'
             else 'Tool A pauses during long jobs.')
    return {'id': identity, 'statement': 'The current selection may not meet the requirement: ' + identity,
            'hypothesis_status': 'UNRESOLVED', 'evidence': [quote],
            'expected_decision_change': 'Test another permitted tool on the existing result.',
            'unresolved_facts': ['Whether the tool works on the actual job.'],
            'validation_plan': {'action': 'Apply and inspect the conditional alternative.',
                                'supports_if': 'The observed limitation affects the result.',
                                'refutes_if': 'The limitation does not affect the result.'},
            'trial_priority': {'evidence_basis': basis, 'fact_dependency': dependency,
                'current_target': True, 'intervention': 'Change the existing tool selection.',
                'source_quotes': [{'source_kind': 'observed_source', 'quote': quote}],
                'reason': 'An observed distinction enables a conditional comparison.'}}


def test_pretty_printed_primary_observation_keeps_its_ranking_evidence():
    data = {'instruction': 'Choose a suitable tool.', 'events': [{
        'kind': 'program', 'stdout': 'CANDIDATES [\n  {\n    "id": 1,\n    "size": 20\n  }\n]'}]}
    broad = candidate('structured-value')
    broad['trial_priority'].update(
        source_quotes=[{'source_kind': 'observed_source',
                        'quote': '"id": 1, "size": 20'}],
        trial_mode='multistep')
    inspect = candidate('read-again', dependency='existing_artifact')
    inspect['trial_priority']['trial_mode'] = 'inspect_existing'
    queue = candidate_validation_queue(
        {'candidate_hypotheses': [inspect, broad]}, [], data=data)
    assert [row['id'] for row in queue] == ['structured-value', 'read-again']
    assert queue[0]['priority_assessment']['verified_source_quotes']


def test_bad_observation_quote_does_not_erase_separately_anchored_task_goal():
    data = {'instruction': 'Save the required answer. Improve optional spacing.',
            'events': [{'kind': 'program', 'stdout': 'Current spacing is wide.'}]}
    required = candidate('answer')
    required['trial_priority'].update(
        goal_impact={'kind': 'required_result',
                     'requirement_quote': 'Save the required answer', 'reason': 'Required answer.'},
        source_quotes=[{'source_kind': 'observed_source', 'quote': 'Invented observation.'}])
    optional = candidate('spacing')
    optional['trial_priority'].update(
        goal_impact={'kind': 'incidental_presentation',
                     'requirement_quote': 'Improve optional spacing', 'reason': 'Optional polish.'},
        source_quotes=[{'source_kind': 'observed_source',
                        'quote': 'Current spacing is wide.'}])
    queue = candidate_validation_queue(
        {'candidate_hypotheses': [optional, required]}, [], data=data)
    assert [row['id'] for row in queue] == ['answer', 'spacing']
    assert queue[0]['priority_assessment']['category'] == 'unassessed'
    assert queue[0]['priority_assessment']['goal_kind'] == 'required_result'


def test_anchored_required_output_breadth_breaks_only_an_action_tie():
    data = {'instruction': 'Save the answer and its explanation.',
            'events': [{'kind': 'program', 'stdout': 'The answer and explanation are saved.'}]}
    broad, narrow = candidate('both'), candidate('answer-only')
    for row in (broad, narrow):
        row['trial_priority'].update(
            trial_mode='multistep',
            source_quotes=[{'source_kind': 'observed_source',
                            'quote': 'The answer and explanation are saved.'}],
            goal_impact={'kind': 'required_result',
                         'requirement_quote': 'Save the answer', 'reason': 'Required.'})
    broad['expected_decision_change'] = 'Revise answer and explanation.'
    narrow['expected_decision_change'] = 'Revise answer.'
    broad['trial_priority']['affected_required_outputs'] = [
        {'requirement_quote': 'Save the answer', 'artifact_field': 'answer',
         'relation': 'The answer changes.'},
        {'requirement_quote': 'its explanation', 'artifact_field': 'explanation',
         'relation': 'The explanation depends on the answer.'}]
    narrow['trial_priority']['affected_required_outputs'] = [
        {'requirement_quote': 'Save the answer', 'artifact_field': 'answer',
         'relation': 'The answer changes.'},
        {'requirement_quote': 'Unknown third field', 'artifact_field': 'third',
         'relation': 'An unsupported extra effect.'}]
    queue = candidate_validation_queue(
        {'candidate_hypotheses': [narrow, broad]}, [], data=data)
    assert [row['id'] for row in queue] == ['both', 'answer-only']
    assert queue[0]['priority_assessment']['verified_required_impacts'] == [
        'Save the answer', 'its explanation']


def test_grounded_single_value_hypotheses_rank_before_inspection_candidates():
    data = {'instruction': 'Update each lead status according to the screening rules.',
            'events': [{'kind': 'program', 'stdout':
                        'Title rule: manager-level. Lead A is an intern. Lead A status: New. '
                        'Revenue rule: at least $10M. Lead B revenue: $5M. Lead B status: New.'}]}
    inspection = candidate('inspect-other-record', basis='observed_tradeoff',
                           dependency='existing_artifact')
    inspection['trial_priority'].update(
        trial_mode='inspect_existing',
        source_quotes=[{'source_kind': 'observed_source',
                        'quote': 'Tool A pauses during long jobs.'}],
        goal_impact={'kind': 'required_result',
                     'requirement_quote': 'Update each lead status', 'reason': 'Required.'})

    multi_output_check = candidate('three-output-state-check',
                                   basis='observed_tradeoff',
                                   dependency='existing_artifact')
    multi_output_check['trial_priority'].update(
        trial_mode='multistep', current_target=True,
        source_quotes=[{'source_kind': 'observed_source',
                        'quote': 'Lead A is an intern.'}],
        goal_impact={'kind': 'required_result',
                     'requirement_quote': 'Update each lead status', 'reason': 'Required.'})
    multi_output_check['problem_group'] = {
        'role': 'answer',
        'output_ids': ['lead-a-status', 'lead-b-status', 'lead-c-status'],
        'candidate_output_ids': ['lead-a-status', 'lead-b-status', 'lead-c-status']}

    hypotheses = []
    for identity, target, alternative, quotes in (
        ('intern-status', 'Lead A status', 'Unqualified',
         ['Title rule: manager-level.', 'Lead A is an intern. Lead A status: New.']),
        ('revenue-status', 'Lead B status', 'Unqualified',
         ['Revenue rule: at least $10M.', 'Lead B revenue: $5M. Lead B status: New.']),
    ):
        row = candidate(identity, basis='interpretation_only', dependency='test_outcome')
        row.update(target_field=target, alternative_value=alternative)
        row['trial_priority'].update(
            trial_mode='single_value_edit', current_target=True,
            intervention=f'Change only {target} to {alternative}.',
            source_quotes=[{'source_kind': 'observed_source', 'quote': quote}
                           for quote in quotes],
            goal_impact={'kind': 'required_result',
                         'requirement_quote': 'Update each lead status',
                         'reason': 'This tests a required status.'})
        hypotheses.append(row)

    queue = candidate_validation_queue(
        {'candidate_hypotheses': [inspection, multi_output_check, *hypotheses]},
        [], data=data)
    assert [row['id'] for row in queue[:3]] == [
        'intern-status', 'revenue-status', 'three-output-state-check']
    assert all(row['hypothesis_status'] == 'UNRESOLVED' for row in queue[:2])
    assert all(row['priority_assessment']['category'] == 'interpretation_test'
               for row in queue[:2])


@pytest.mark.parametrize('reverse', [False, True])
def test_direct_property_observation_breaks_an_otherwise_equal_priority_tie(reverse):
    data = {'instruction': 'Check whether the displayed total is correct.',
            'events': [{'stdout': 'Displayed total: 12. Sum of entries: 12. '
                                  'The success banner is visible.'}]}
    direct, proxy = candidate('arithmetic'), candidate('banner')
    for row, quote, kind in (
        (direct, 'Displayed total: 12. Sum of entries: 12.', 'direct_property'),
        (proxy, 'The success banner is visible.', 'indirect_proxy'),
    ):
        row['trial_priority'].update(
            trial_mode='multistep',
            source_quotes=[{'source_kind': 'observed_source', 'quote': quote}],
            evidence_link={'kind': kind, 'requested_property': 'correct total',
                           'observed_property': 'sum equality' if row is direct else 'banner visibility',
                           'criterion_quote': 'displayed total is correct',
                           'observation_quote': quote,
                           'relation_reason': 'Entry sum directly tests the total.' if row is direct
                           else 'A success banner does not establish arithmetic correctness.'})
    rows = [direct, proxy] if reverse else [proxy, direct]
    before = deepcopy(rows)
    queue = candidate_validation_queue({'candidate_hypotheses': rows}, [], data=data)
    assert [row['id'] for row in queue] == ['arithmetic', 'banner']
    assert queue[0]['priority_assessment']['evidence_link_tier'] == 0
    assert all(row['hypothesis_status'] == 'UNRESOLVED' for row in queue)
    assert rows == before


def test_task_referenced_requirement_property_ranks_before_adjacent_polish_without_trial_permission():
    instruction = 'Please optimize the slides based on their speaker notes.'
    note = 'Adjust the positions of the text boxes so the texts remain visible without blocking.'
    cover_note = 'Vertically center the subtitle and team information, balancing overall white space.'
    measurement = 'Body boxes: lower y=5.20 in; measured edge gap=0.20 in.'
    data = {'instruction': instruction,
            'events': [{'kind': 'program', 'iters': 4,
                        'stdout': f'SLIDE 2 NOTE: {note}\nSLIDE 1 NOTE: {cover_note}\n'
                                  f'{measurement}\nTeam box y=4.80 in.\n'
                                  'Map labels wrap across short lines.'}]}

    direct = candidate('body-clearance', 'observed_tradeoff', 'test_outcome')
    direct.update(target_field='slide.body_text_box_gap',
                  requirement_quote=instruction,
                  evidence=[measurement],
                  expected_decision_change='Compare a small increase in the body-box gap.')
    direct['trial_priority'].update(
        goal_impact={'kind': 'explicit_presentation', 'requirement_quote': instruction,
                     'reason': 'The task designates speaker notes as the slide requirements.'},
        trial_mode='single_value_edit',
        intervention='Move only the lower text box slightly downward and compare the render.',
        source_quotes=[{'source_kind': 'task_requirement', 'quote': instruction},
                       {'source_kind': 'observed_source', 'quote': measurement}],
        evidence_link={'kind': 'direct_property', 'requested_property': 'separation of text boxes',
                       'observed_property': '0.20-inch edge gap',
                       'criterion_source_kind': 'task_referenced_source',
                       'criterion_quote': note,
                       'source_designation_quote': instruction,
                       'observation_quote': measurement,
                       'criterion_strength': 'explicit_constraint',
                       'intervention_relation': 'advances',
                       'relation_reason': 'The proposed edit changes the separation named by the note.'})

    cover = candidate('cover-balance', 'observed_tradeoff', 'test_outcome')
    cover.update(target_field='slide.cover_team_box_position', requirement_quote=instruction,
                 evidence=['Team box y=4.80 in.'],
                 expected_decision_change='Compare a lower team-box position.')
    cover['trial_priority'].update(
        goal_impact={'kind': 'explicit_presentation', 'requirement_quote': instruction,
                     'reason': 'The task directs the analysis to the slide notes.'},
        trial_mode='single_value_edit', intervention='Move only the team box downward.',
        source_quotes=[{'source_kind': 'task_requirement', 'quote': instruction},
                       {'source_kind': 'observed_source', 'quote': 'Team box y=4.80 in.'}],
        evidence_link={'kind': 'direct_property', 'requested_property': 'vertical balance',
                       'observed_property': 'team box at y=4.80 in',
                       'criterion_source_kind': 'task_referenced_source',
                       'criterion_quote': cover_note,
                       'source_designation_quote': instruction,
                       'observation_quote': 'Team box y=4.80 in.',
                       'criterion_strength': 'named_presentation_goal',
                       'intervention_relation': 'reverses',
                       'relation_reason': 'The trial reverses the upward placement described in the note.'})

    polish = candidate('map-label-polish', 'observed_tradeoff', 'test_outcome')
    polish.update(target_field='slide.map_marker_width', requirement_quote=instruction,
                  evidence=['Map labels wrap across short lines.'],
                  expected_decision_change='Compare slightly wider marker labels.')
    polish['trial_priority'].update(
        goal_impact={'kind': 'explicit_presentation', 'requirement_quote': instruction,
                     'reason': 'The task asks for a readable slide deck.'},
        trial_mode='multistep',
        intervention='Widen only the map-marker labels and compare the render.',
        source_quotes=[{'source_kind': 'task_requirement', 'quote': instruction},
                       {'source_kind': 'observed_source',
                        'quote': 'Map labels wrap across short lines.'}],
        evidence_link={'kind': 'indirect_proxy', 'requested_property': 'text-box separation',
                       'observed_property': 'map label wrapping',
                       'criterion_source_kind': 'task_referenced_source',
                       'criterion_quote': note,
                       'source_designation_quote': instruction,
                       'observation_quote': 'Map labels wrap across short lines.',
                       'relation_reason': 'Map label width is a different presentation property.'})

    queue = candidate_validation_queue(
        {'candidate_hypotheses': [polish, cover, direct]}, [], data=data)
    assert [row['id'] for row in queue] == [
        'body-clearance', 'cover-balance', 'map-label-polish']
    assert queue[0]['priority_assessment']['requirement_relation_tier'] == 0
    assert queue[0]['priority_assessment']['criterion_strength_tier'] == 0
    assert queue[0]['priority_assessment']['action_tier'] == 0


def test_legacy_layout_candidate_uses_anchored_source_object_and_property_for_rank():
    """Archived candidates without evidence_link still get conservative ranking."""
    instruction = 'Improve the slides based on their speaker notes.'
    note = 'Adjust the position of the text boxes so text is fully visible without blocking.'
    data = {'instruction': instruction,
            'events': [{'kind': 'program', 'stdout': f'Speaker note: {note}'}]}
    direct, adjacent = candidate('body-box-gap'), candidate('bullet-spacing')
    for row in (direct, adjacent):
        row['trial_priority'].update(
            trial_mode='single_value_edit', current_target=True,
            goal_impact={'kind': 'explicit_presentation',
                         'requirement_quote': instruction, 'reason': 'Use the notes.'},
            source_quotes=[{'source_kind': 'observed_source', 'quote': note}],
            intervention='Change only the named layout property and compare.')
    direct.update(target_field='slide 2 description text-box vertical position')
    adjacent.update(target_field='Slide 2 third-bullet marker-to-text spacing')
    queue = candidate_validation_queue(
        {'candidate_hypotheses': [adjacent, direct]}, [], data=data)
    assert [row['id'] for row in queue] == ['body-box-gap', 'bullet-spacing']
    assert queue[0]['priority_assessment']['requirement_relation_tier'] == 0
    assert queue[1]['priority_assessment']['requirement_relation_tier'] == 1


@pytest.mark.parametrize('invalid', ['observation_quote', 'criterion_quote', 'relation_reason'])
def test_asserted_directness_without_grounded_complete_chain_has_no_priority_boost(invalid):
    first, asserted = candidate('first'), candidate('asserted')
    link = {'kind': 'direct_property', 'requested_property': 'suitability',
            'observed_property': 'operating limit', 'criterion_quote': 'Choose a suitable tool',
            'observation_quote': 'Tool A pauses during long jobs.',
            'relation_reason': 'An observed limit bears directly on the required use.'}
    link[invalid] = '' if invalid == 'relation_reason' else 'Invented source quotation.'
    asserted['trial_priority']['evidence_link'] = link
    queue = candidate_validation_queue({'candidate_hypotheses': [first, asserted]}, [], data=DATA)
    assert [row['id'] for row in queue] == ['first', 'asserted']
    assert queue[1]['priority_assessment']['verified_evidence_link'] is None

def test_claimed_directness_cannot_promote_a_repair_requiring_unknown_external_facts():
    missing = candidate('unknown', 'missing_fact_only', 'external_state')
    ready = candidate('ready')
    missing['trial_priority']['evidence_link'] = {
        'kind': 'direct_property', 'requested_property': 'suitability',
        'observed_property': 'unknown job lengths', 'criterion_quote': 'Choose a suitable tool',
        'observation_quote': 'Actual job lengths by user are not available.',
        'relation_reason': 'The lengths are not known.'}
    queue = candidate_validation_queue({'candidate_hypotheses': [missing, ready]}, [], data=DATA)
    assert [row['id'] for row in queue] == ['ready', 'unknown']
    assert queue[1]['priority_assessment']['evidence_link_tier'] != 0


def test_complete_field_trial_defers_its_partial_edits_without_erasing_them():
    first, second, whole = (candidate(name) for name in ('first', 'second', 'whole'))
    for row in (first, second):
        row.update(target_field='narrative', intervention_scope='partial_field')
        row['hypothesis_status'] = 'SUPPORTED'
    whole.update(target_field='narrative', intervention_scope='whole_field',
                 subsumes_candidate_ids=['first', 'second'])
    attribution = {'candidate_hypotheses': [first, second, whole]}
    before = deepcopy(attribution)
    deferred = []
    queue = candidate_validation_queue(attribution, [], data=DATA, deferred=deferred)
    assert [row['id'] for row in queue] == ['whole']
    assert [row['candidate_id'] for row in deferred] == ['first', 'second']
    assert attribution == before

    # After testing the aggregate edit, the separate hypotheses remain available
    # for a later audit rather than being recorded as already validated.
    history = [{'trial_id': 'try-whole', 'candidate_id': 'whole',
                'validation_performed': True}]
    queue = candidate_validation_queue(attribution, history, data=DATA)
    assert [row['id'] for row in queue] == ['first', 'second']


def test_field_trial_grouping_requires_matching_declared_members_and_admitted_whole():
    partial = candidate('partial')
    partial.update(target_field='narrative', intervention_scope='partial_field')
    unrelated = candidate('unrelated')
    unrelated.update(target_field='other', intervention_scope='partial_field')
    whole = candidate('whole')
    whole.update(target_field='narrative', intervention_scope='whole_field',
                 subsumes_candidate_ids=['partial', 'unrelated'])
    rows = [partial, unrelated, whole]
    queue = candidate_validation_queue({'candidate_hypotheses': rows}, [], data=DATA)
    assert [row['id'] for row in queue] == ['unrelated', 'whole']
    whole['hypothesis_status'] = 'REFUTED'  # e.g. the task explicitly requires a merge
    queue = candidate_validation_queue({'candidate_hypotheses': rows}, [], data=DATA)
    assert [row['id'] for row in queue] == ['partial', 'unrelated']


def test_observed_tradeoff_precedes_configuration_requiring_invented_external_state():
    missing = candidate('allocation', 'missing_fact_only', 'external_state')
    observed = candidate('operating-limit')
    attribution = {'candidate_hypotheses': [missing, observed]}
    before = deepcopy(attribution)
    queue = candidate_validation_queue(attribution, [], data=DATA)
    assert [x['id'] for x in queue] == ['operating-limit', 'allocation']
    assert attribution == before
    assert all(x['hypothesis_status'] == 'UNRESOLVED' for x in queue)
    assert queue[0]['priority_assessment']['category'] == 'observed_mechanism_test'
    assert queue[1]['priority_assessment']['category'] == 'requires_external_facts'


def test_required_field_single_value_trial_precedes_incidental_layout():
    data = {'instruction': 'Complete the intake form and save it.',
            'isolated_execution_trial': True,
            'events': [{'kind': 'program', 'iters': 4,
                        'stdout': 'Saved field response: No. One table row crosses a page break.'}]}
    field = candidate('field', 'observed_tradeoff', 'external_state')
    field['trial_priority'].update(
        goal_impact={'kind': 'required_result',
                     'requirement_quote': 'Complete the intake form',
                     'reason': 'A saved field response is part of the requested form.'},
        trial_mode='single_value_edit', change_quote='Saved field response: No',
        source_quotes=[{'source_kind': 'observed_source',
                        'quote': 'Saved field response: No'}])
    layout = candidate('layout')
    layout['trial_priority'].update(
        goal_impact={'kind': 'incidental_presentation',
                     'requirement_quote': 'Complete the intake form',
                     'reason': 'The request does not specify pagination or show lost content.'},
        trial_mode='multistep', change_quote='',
        source_quotes=[{'source_kind': 'observed_source',
                        'quote': 'One table row crosses a page break.'}])
    queue = candidate_validation_queue({'candidate_hypotheses': [layout, field]}, [],
                                       data=data)
    assert [row['id'] for row in queue] == ['field', 'layout']
    assert queue[0]['priority_assessment']['action_tier'] == 0
    assert queue[1]['priority_assessment']['goal_kind'] == 'incidental_presentation'


def test_supported_required_content_precedes_unresolved_inspection():
    data = {'instruction': 'Complete the application.',
            'events': [{'kind': 'program', 'iters': 1,
                        'stdout': 'The saved narrative contains an unrelated section. '
                                  'The current limit is 40.'}]}
    content = candidate('content', 'observed_conflict', 'test_outcome')
    content['hypothesis_status'] = 'SUPPORTED'
    content['trial_priority'].update(
        goal_impact={'kind': 'required_result',
                     'requirement_quote': 'Complete the application',
                     'reason': 'The narrative is part of the requested result.'},
        trial_mode='single_value_edit',
        change_quote='The saved narrative contains an unrelated section.',
        source_quotes=[{'source_kind': 'observed_source',
                        'quote': 'The saved narrative contains an unrelated section.'}])
    limit = candidate('limit', 'interpretation_only', 'existing_artifact')
    limit['trial_priority'].update(
        goal_impact={'kind': 'required_result',
                     'requirement_quote': 'Complete the application',
                     'reason': 'The limit is another required value.'},
        trial_mode='inspect_existing',
        intervention='Read the existing limit rule.',
        source_quotes=[{'source_kind': 'observed_source',
                        'quote': 'The current limit is 40.'}])
    queue = candidate_validation_queue(
        {'candidate_hypotheses': [limit, content]}, [], data=data)
    assert [row['id'] for row in queue] == ['content', 'limit']


@pytest.mark.parametrize('reverse', [False, True])
def test_existing_multistep_repair_precedes_inspection_only_candidate(reverse):
    repair = candidate('apply-existing-alternative', 'interpretation_only', 'test_outcome')
    repair['trial_priority']['trial_mode'] = 'multistep'
    inspect = candidate('read-more', 'observed_conflict', 'existing_artifact')
    inspect['trial_priority'].update(trial_mode='inspect_existing',
                                     intervention='Read the existing tool manual.')
    rows = [repair, inspect] if reverse else [inspect, repair]
    before = deepcopy(rows)
    queue = candidate_validation_queue({'candidate_hypotheses': rows}, [], data=DATA)
    assert [row['id'] for row in queue] == [repair['id'], inspect['id']]
    assert queue[0]['priority_assessment']['action_tier'] < queue[1]['priority_assessment']['action_tier']
    assert all(row['hypothesis_status'] == 'UNRESOLVED' for row in queue)
    assert rows == before


@pytest.mark.parametrize('change', [
    {'fact_dependency': 'external_state'},
    {'fact_dependency': 'existing_artifact'},
    {'evidence_basis': 'missing_fact_only'},
    {'intervention': ''},
    {'current_target': False},
])
def test_unready_multistep_plan_does_not_gain_repair_priority(change):
    repair = candidate('not-yet-executable')
    repair['trial_priority'].update(trial_mode='multistep', **change)
    inspect = candidate('available-inspection', 'observed_tradeoff', 'existing_artifact')
    inspect['trial_priority']['trial_mode'] = 'inspect_existing'
    queue = candidate_validation_queue({'candidate_hypotheses': [repair, inspect]}, [], data=DATA)
    assert queue[0]['id'] == inspect['id']
    assert len(queue) == 2  # Unready repairs stay pending, rather than being refuted.


def test_executed_repair_still_excluded_when_actions_have_priority():
    repair = candidate('already-tried')
    repair['trial_priority']['trial_mode'] = 'multistep'
    inspect = candidate('fresh-inspection', 'observed_tradeoff', 'existing_artifact')
    inspect['trial_priority']['trial_mode'] = 'inspect_existing'
    history = [{'trial_id': 'actual', 'candidate_id': repair['id'],
                'validation_performed': True}]
    queue = candidate_validation_queue({'candidate_hypotheses': [repair, inspect]}, history, data=DATA)
    assert [row['id'] for row in queue] == [inspect['id']]


def test_existing_file_is_not_external_state():
    data = {'instruction': 'Complete the form.',
            'events': [{'kind': 'program', 'iters': 1,
                        'stdout': 'Local attachment exists on the desktop.'}]}
    local = candidate('local-file', 'observed_tradeoff', 'existing_artifact')
    local['trial_priority']['source_quotes'] = [
        {'source_kind': 'observed_source',
         'quote': 'Local attachment exists on the desktop.'}]
    queue = candidate_validation_queue({'candidate_hypotheses': [local]}, [], data=data)
    assert queue[0]['priority_assessment']['category'] == 'inspect_existing_artifact'


def test_completed_validation_excludes_a_candidate_instead_of_lowering_its_priority():
    tested, fresh = candidate('tested'), candidate('fresh')
    external = candidate('external', 'missing_fact_only', 'external_state')
    history = [{'trial_id': 'real', 'candidate_id': 'tested', 'validation_performed': True}]
    queue = candidate_validation_queue({'candidate_hypotheses': [external, tested, fresh]},
                                       history, data=DATA)
    assert [x['id'] for x in queue] == ['fresh', 'external']
    assert [x['prior_validation_count'] for x in queue] == [0, 0]


@pytest.mark.parametrize('basis', ['observed_conflict', 'observed_tradeoff'])
@pytest.mark.parametrize('reverse', [False, True])
def test_same_external_fact_group_preserves_concrete_evidence_before_missing_information(
        basis, reverse):
    missing = candidate('unknown-allocation', 'missing_fact_only', 'external_state')
    observed = candidate('source-limitation', basis, 'external_state')
    observed['trial_priority']['source_quotes'] = [
        {'source_kind': 'observed_source', 'quote': 'Tool A pauses during long jobs.'}]
    history = []
    rows = [observed, missing] if reverse else [missing, observed]
    before = deepcopy(rows)
    queue = candidate_validation_queue({'candidate_hypotheses': rows}, history, data=DATA)
    assert [x['id'] for x in queue] == [observed['id'], missing['id']]
    assert all(x['priority_assessment']['category'] == 'requires_external_facts' for x in queue)
    assert [x['prior_validation_count'] for x in queue] == [0, 0]
    assert all(x['hypothesis_status'] == 'UNRESOLVED' for x in queue)
    assert rows == before


def test_equally_grounded_current_target_precedes_an_untested_historical_target():
    current, historical = candidate('current'), candidate('historical')
    historical['trial_priority']['current_target'] = False
    history = [{'trial_id': 'earlier', 'candidate_id': current['id'],
                'execution_started': True, 'validation_performed': False}]
    queue = candidate_validation_queue({'candidate_hypotheses': [historical, current]},
                                       history, data=DATA)
    assert [x['id'] for x in queue] == ['current', 'historical']


def test_within_group_concrete_evidence_cannot_be_claimed_using_an_unmatched_quote():
    grounded = candidate('grounded', 'observed_tradeoff', 'external_state')
    grounded['trial_priority']['source_quotes'] = [
        {'source_kind': 'observed_source', 'quote': 'Tool A pauses during long jobs.'}]
    unsupported = candidate('unsupported', 'observed_conflict', 'external_state')
    unsupported['trial_priority']['source_quotes'] = [
        {'source_kind': 'memory', 'quote': 'Tool A pauses during long jobs.'}]
    queue = candidate_validation_queue({'candidate_hypotheses': [unsupported, grounded]}, [],
                                       data=DATA)
    assert queue[0]['id'] == 'grounded'
    assert queue[0]['priority_assessment']['evidence_basis'] == 'observed_tradeoff'
    assert queue[1]['priority_assessment']['category'] == 'unassessed'
    assert 'evidence_basis' not in queue[1]['priority_assessment']


def test_memory_prior_agreement_and_unmatched_quotes_cannot_boost_priority():
    observed = candidate('anchored')
    for source, quote in [('memory', 'Tool A pauses during long jobs.'),
                          ('observed_source', 'No such observation exists.'),
                          ('observed_source', 'The reviewer approves.')]:
        unsupported = candidate('unsupported')
        unsupported['trial_priority']['source_quotes'] = [{'source_kind': source, 'quote': quote}]
        data = {**DATA, 'events': DATA['events'] + [
            {'kind': 'verification', 'iters': 2, 'content': 'The reviewer approves.'}]}
        queue = candidate_validation_queue({'candidate_hypotheses': [unsupported, observed]}, [],
                                           data=data)
        assert queue[0]['id'] == 'anchored'
        assert queue[1]['priority_assessment']['category'] == 'unassessed'


def test_audit_only_and_refuted_candidates_do_not_outrank_an_intervention():
    audit = candidate('audit', 'audit_only', 'none')
    audit['trial_priority']['intervention'] = ''
    refuted = {**candidate('refuted'), 'hypothesis_status': 'REFUTED'}
    observed = candidate('change')
    queue = candidate_validation_queue({'candidate_hypotheses': [audit, refuted, observed]}, [],
                                       data=DATA)
    assert [x['id'] for x in queue] == ['change', 'audit']


def test_legacy_metadata_keeps_history_only_order_and_a_failed_application_is_not_a_test():
    first, second = candidate('first'), candidate('second')
    del first['trial_priority'], second['trial_priority']
    history = [{'trial_id': 'not-applied', 'candidate_id': 'first',
                'execution_started': True, 'validation_performed': False}]
    queue = candidate_validation_queue({'candidate_hypotheses': [first, second]}, history, data=DATA)
    assert [x['id'] for x in queue] == ['first', 'second']
    assert all(x['prior_validation_count'] == 0 for x in queue)


def test_priority_is_assessed_in_existing_attribution_call_and_planner_cannot_override_it():
    missing = candidate('missing', 'missing_fact_only', 'external_state')
    observed = candidate('observed')
    first = {'attribution_result': '', 'source_basis': observed['evidence'],
             'attribution_status': 'UNRESOLVED', 'candidate_hypotheses': [missing, observed]}
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(side_effect=[first, {'selected_candidate_id': 'observed', 'layer': 'skill',
        'prediction': 'Change the original tool and inspect the result.'}])
    routed, attribution = model.route_attribution('Classify the selected trial.', DATA)
    assert model.json.call_count == 2  # existing attribution + representation planning
    assert routed['selected_hypothesis']['id'] == 'observed'
    assert routed['selected_hypothesis']['hypothesis_status'] == 'UNRESOLVED'
    assert attribution is first
    assert 'trial_priority' in model.json.call_args_list[0].args[0]


def test_unresolved_inspection_hypothesis_does_not_become_an_edit_candidate():
    inspect = candidate('inspect-current-target', 'observed_tradeoff', 'existing_artifact')
    inspect['trial_priority'].update(
        trial_mode='inspect_existing', intervention='',
        goal_impact={'kind': 'required_result',
                     'requirement_quote': 'Choose a suitable tool',
                     'reason': 'The selection affects the requested result.'})
    inspect['validation_plan']['action'] = 'Read the current target and source rule.'
    first = {'attribution_result': '', 'source_basis': inspect['evidence'],
             'attribution_status': 'UNRESOLVED', 'candidate_hypotheses': [inspect]}
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(side_effect=[first, {
        'selected_candidate_id': inspect['id'], 'route': 'inspect_existing',
        'layer': 'none', 'reason': 'The current target must first be read.'}])

    routed, attribution = model.route_attribution('Classify the selected trial.', DATA)

    assert model.json.call_count == 2
    assert attribution is first
    assert routed['layer'] == 'none'
    assert routed['trial_route'] == 'inspect_existing'
    assert routed['candidate_trial'] is False
    assert 'Read the current target and source rule.' in routed['actor_feedback']


def test_planned_selection_cannot_turn_missing_external_fact_into_an_edit():
    selected = candidate('missing-cap-like-fact', 'missing_fact_only', 'external_state')
    selected['trial_priority']['trial_mode'] = 'inspect_existing'
    selected['trial_priority']['intervention'] = ''
    selected['validation_plan']['action'] = 'Ask for the governing value before changing the field.'
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(return_value={
        'selected_candidate_id': selected['id'], 'route': 'inspect_existing',
        'layer': 'none', 'reason': 'The governing value is not available.'})

    routed = model.classify_candidate_hypothesis(
        {'isolated_execution_trial': True}, {'candidate_hypotheses': [selected]}, [selected])

    model.json.assert_called_once()
    assert routed['layer'] == 'none'
    assert routed['trial_route'] == 'inspect_existing'
    assert routed['candidate_trial'] is False
    assert routed['actor_feedback'].endswith(selected['validation_plan']['action'])


def test_restored_audit_candidate_can_generate_an_executable_component_plan():
    selected = candidate('restored', 'audit_only', 'none')
    selected['trial_priority'].update(trial_mode='audit', intervention='')
    selected['validation_plan']['action'] = 'No trial; audit only.'
    before = deepcopy(selected)
    plan = {'action': 'Apply the observed alternative on a reversible copy.',
            'supports_if': 'The saved alternative improves the result.',
            'refutes_if': 'The saved alternative does not improve the result.'}
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(return_value={
        'selected_candidate_id': selected['id'], 'route': 'component',
        'layer': 'skill', 'confidence': .8, 'reason': 'A conditional procedure.',
        'evidence': selected['evidence'], 'prediction': 'The selected target changes.',
        'validation_plan': plan})
    routed = model.classify_candidate_hypothesis(
        {'isolated_execution_trial': True}, {}, [selected])
    assert routed['candidate_trial'] is True
    assert routed['layer'] == 'skill'
    assert routed['selected_hypothesis']['hypothesis_status'] == 'UNRESOLVED'
    assert routed['selected_hypothesis']['validation_plan'] == plan
    assert plan['action'] in routed['actor_feedback']
    assert 'No trial; audit only.' not in routed['actor_feedback']
    assert selected == before


def test_real_task_user_clarification_allows_the_same_candidate_to_be_classified():
    selected = candidate('missing-cap-like-fact', 'missing_fact_only', 'external_state')
    selected['trial_priority']['trial_mode'] = 'inspect_existing'
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(return_value={
        'selected_candidate_id': selected['id'], 'route': 'component',
        'layer': 'skill', 'confidence': .8, 'reason': 'Use the observed answer.',
        'evidence': selected['evidence'], 'prediction': 'Apply the confirmed value.',
        'actor_feedback': 'Invent a different trial.',
    })
    clarification = {'candidate_id': selected['id'], 'question': 'What value applies?',
                     'answer': 'The confirmed value is 60.'}

    routed = model.classify_candidate_hypothesis(
        {'isolated_execution_trial': True, 'candidate_clarification': clarification},
        {'candidate_hypotheses': [selected]}, [selected])

    model.json.assert_called_once()
    assert routed['candidate_trial'] is True
    assert selected['validation_plan']['action'] in routed['actor_feedback']
    assert 'Invent a different trial' not in routed['actor_feedback']


def test_task_user_answer_survives_source_only_attribution_filter():
    from mam.attribution import source_only_attribution_input
    clarification = {'candidate_id': 'missing-value', 'question': 'Which value applies?',
                     'answer': 'The applicable value is 60.'}
    packet = source_only_attribution_input({
        'instruction': 'Complete the form.', 'candidate_clarification': clarification,
        'events': [{'kind': 'ask', 'iters': 4, 'question': clarification['question'],
                    'observation': clarification['answer'],
                    'agent_verdict': 'This must be correct.'}],
    })
    assert packet['candidate_clarification'] == clarification
    assert packet['events'][0]['observation'] == clarification['answer']
    assert 'agent_verdict' not in packet['events'][0]


def test_component_classification_cannot_replace_attribution_validation_action():
    selected = candidate('source-supported-edit')
    selected['trial_priority']['trial_mode'] = 'single_value_edit'
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(return_value={
        'selected_candidate_id': selected['id'], 'route': 'component',
        'layer': 'skill', 'confidence': .8, 'reason': 'A reusable method.',
        'evidence': selected['evidence'], 'prediction': 'The target changes.',
        'actor_feedback': 'Clear an unrelated field instead.',
    })

    routed = model.classify_candidate_hypothesis(
        {'isolated_execution_trial': True}, {'candidate_hypotheses': [selected]}, [selected])

    assert routed['layer'] == 'skill'
    assert selected['validation_plan']['action'] in routed['actor_feedback']
    assert selected['expected_decision_change'] in routed['actor_feedback']
    assert 'Clear an unrelated field' not in routed['actor_feedback']


@pytest.mark.parametrize('status', ['SUPPORTED', 'UNRESOLVED'])
def test_exhausted_queue_does_not_reenter_legacy_generation_or_request_repeat_validation(status):
    tested = {**candidate('completed-question'), 'hypothesis_status': status}
    first = {'attribution_result': 'The original interpretation may be wrong.',
             'source_basis': tested['evidence'], 'attribution_status': status,
             'candidate_hypotheses': [tested]}
    before = deepcopy(first)
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(return_value=first)
    history = [{'trial_id': 'actual-trial', 'candidate_id': tested['id'],
                'statement': tested['statement'], 'validation_performed': True,
                'aggregate_score_improved': False}]
    routed, attribution = model.route_attribution('Classify the selected trial.',
        {**DATA, 'candidate_validation_history': history})
    model.json.assert_called_once()
    assert routed['layer'] == 'none'
    assert routed['actor_feedback'] == ''
    assert not routed.get('candidate_trial')
    assert first == before
    assert attribution['candidate_hypotheses'][0]['hypothesis_status'] == status
    assert attribution['validation_history_exclusions'][0]['prior_trial_ids'] == ['actual-trial']


@pytest.mark.parametrize('match', ['id', 'statement', 'trial_reference'])
def test_validation_history_excludes_same_hypothesis_under_existing_identity_links(match):
    hypothesis = candidate('new-id')
    history = [{'trial_id': 'actual-trial', 'candidate_id': 'old-id',
                'statement': 'A different statement.', 'validation_performed': True}]
    if match == 'id':
        history[0]['candidate_id'] = hypothesis['id']
    elif match == 'statement':
        history[0]['statement'] = '  ' + hypothesis['statement'].upper() + '  '
    else:
        hypothesis['prior_trial_ids'] = ['invented-trial', 'actual-trial']
    skipped = []
    before = deepcopy(hypothesis)
    assert candidate_validation_queue({'candidate_hypotheses': [hypothesis]}, history,
                                       data=DATA, skipped=skipped) == []
    assert skipped[0]['prior_trial_ids'] == ['actual-trial']
    assert skipped[0]['reason'] == 'same_intervention_already_validated'
    assert hypothesis == before


def test_no_gain_keeps_same_issue_eligible_for_a_different_intervention():
    hypothesis = candidate('same-gap-issue')
    hypothesis['target_field'] = 'slide body-box gap'
    hypothesis['trial_priority']['intervention'] = 'Move lower box down by 0.3 inches.'
    history = [{'trial_id': 'first-small-move', 'candidate_id': hypothesis['id'],
                'statement': hypothesis['statement'], 'target_field': 'slide body-box gap',
                'intervention': 'Move lower box down by 0.1 inches.',
                'validation_performed': True,
                'score_effect_status': 'no_detectable_aggregate_change'}]

    queue = candidate_validation_queue({'candidate_hypotheses': [hypothesis]}, history,
                                       data=DATA)

    assert [row['id'] for row in queue] == [hypothesis['id']]
    assert queue[0]['prior_trial_ids'] == ['first-small-move']
    assert queue[0]['prior_validation_count'] == 1


def test_no_gain_followup_resolves_prior_candidate_origin_even_if_target_label_expands():
    hypothesis = candidate('new-merged-id')
    hypothesis['target_field'] = 'Slide 2 TextBox 3 vertical position and clearance'
    hypothesis['origins'] = [{'expert_id': 'correspondence', 'original_id': 'old-id',
                              'status': 'UNRESOLVED'}]
    hypothesis['trial_priority']['intervention'] = 'Move the same box down by 0.25 inches.'
    history = [{'trial_id': 'first-small-move', 'candidate_id': 'old-id',
                'statement': 'Older wording for the same clearance hypothesis.',
                'target_field': 'slide 2 description text-box vertical position',
                'intervention': 'Move lower box down by 0.1 inches.',
                'validation_performed': True,
                'score_effect_status': 'no_detectable_aggregate_change'}]

    queue = candidate_validation_queue({'candidate_hypotheses': [hypothesis]}, history,
                                       data=DATA)

    assert [row['id'] for row in queue] == [hypothesis['id']]
    assert queue[0]['prior_trial_ids'] == ['first-small-move']


def test_no_gain_does_not_allow_repeating_the_same_intervention():
    hypothesis = candidate('same-gap-issue')
    hypothesis['target_field'] = 'slide body-box gap'
    intervention = 'Move lower box down by 0.1 inches.'
    hypothesis['trial_priority']['intervention'] = intervention
    history = [{'trial_id': 'first-small-move', 'candidate_id': hypothesis['id'],
                'statement': hypothesis['statement'], 'target_field': 'slide body-box gap',
                'intervention': intervention, 'validation_performed': True,
                'score_effect_status': 'no_detectable_aggregate_change'}]
    skipped = []

    queue = candidate_validation_queue({'candidate_hypotheses': [hypothesis]}, history,
                                       data=DATA, skipped=skipped)

    assert queue == []
    assert skipped[0]['reason'] == 'same_intervention_already_validated'


@pytest.mark.parametrize('record', [
    {'status': 'generated', 'execution_started': False},
    {'status': 'executed', 'execution_started': True},
    {'status': 'not_applied', 'execution_started': True, 'validation_performed': False},
    {'status': 'application_unknown', 'execution_started': True, 'validation_performed': False},
])
def test_generation_or_unperformed_validation_cannot_exclude_a_hypothesis(record):
    hypothesis = candidate('not-validated')
    history = [{'trial_id': 'attempt', 'candidate_id': hypothesis['id'], **record}]
    skipped = []
    queue = candidate_validation_queue({'candidate_hypotheses': [hypothesis]}, history,
                                       data=DATA, skipped=skipped)
    assert [c['id'] for c in queue] == [hypothesis['id']]
    assert skipped == []
