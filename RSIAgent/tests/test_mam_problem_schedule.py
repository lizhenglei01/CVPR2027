"""Output-focused scheduling, honest group completion and rollback progress."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mam.attribution import candidate_validation_queue
from mam.candidate_batch import TrialDeferred, TrialResult, evaluate_ranked_candidates
from mam.problem_schedule import (ProblemProgress, apply_schedule,
                                   rank_scheduled_queue, schedule_request)
from test_mam_candidate_batch import Checkpoint
from test_mam_expert_attribution import adapter, candidate


INSTRUCTION = 'Compute the two totals and infer the label. Save the answers in output.xlsx.'
PACKET = {'instruction': INSTRUCTION, 'remaining': 100, 'isolated_execution_trial': True,
          'events': [{'kind': 'program', 'stdout': 'D2=1 D3=2 E2=old F1=wrong'}]}


def row(identity, target, value=None, mode='single_value_edit'):
    r = candidate()
    r.update(id=identity, target_field=target, alternative_value=value,
             evidence=['D2=1 D3=2 E2=old F1=wrong'])
    r['trial_priority'].update(
        change_quote='old -> new', trial_mode=mode,
        source_quotes=[{'source_kind': 'observed_source',
                        'quote': 'D2=1 D3=2 E2=old F1=wrong'}],
        goal_impact={'kind': 'required_result', 'requirement_quote': 'Save the answers',
                     'reason': 'The initial broad file-level label.'})
    return r


def proposal():
    return {'outputs': [
        {'id': 'first', 'label': 'first total', 'requirement_quote': 'Compute the two totals',
         'target_field': 'output.xlsx!D2'},
        {'id': 'second', 'label': 'second total', 'requirement_quote': 'Compute the two totals',
         'target_field': 'output.xlsx!D3'},
        {'id': 'label', 'label': 'label', 'requirement_quote': 'infer the label',
         'target_field': 'output.xlsx!E2'}], 'assignments': []}


def assignment(identity, ids, role='answer', quote=''):
    return {'candidate_id': identity, 'role': role, 'output_ids': ids,
            'reason': 'Declared relation to the requested output.', 'current_value_quote': quote}


def scheduled():
    rows = [row('template', 'output.xlsx!F1', mode='multistep'),
            row('save', 'output.xlsx!D2:D3', mode='multistep'),
            row('count', 'output.xlsx!D2:D3', [3, 4], mode='multistep'),
            row('label-a', 'output.xlsx!E2', 'one'),
            row('label-b', 'output.xlsx!E2', 'two')]
    p = proposal()
    p['assignments'] = [assignment('template', [], 'support'),
                        assignment('save', ['first', 'second'], 'delivery'),
                        assignment('count', ['first', 'second']),
                        assignment('label-a', ['label'], quote='E2=old'),
                        assignment('label-b', ['label'], quote='E2=old')]
    return rows, p


def test_actual_source_quote_restores_fast_edit_without_fabricating_arrow():
    rows, p = scheduled()
    old = deepcopy(rows)
    prepared, audit = apply_schedule(rows, p, PACKET)
    queue = candidate_validation_queue({'candidate_hypotheses': prepared}, [], data=PACKET)
    ranked = rank_scheduled_queue(queue)
    assert [r['id'] for r in ranked] == ['label-a', 'label-b', 'count', 'save', 'template']
    assert len(audit['groups']) == 4
    assert ranked[0]['trial_priority']['change_quote'] == 'E2=old'
    assert ranked[0]['priority_quote_repair']['original_change_quote'] == 'old -> new'
    assert rows == old
    assert ranked[0]['alternative_value'] == 'one'
    assert ranked[1]['alternative_value'] == 'two'
    assert ranked[0]['problem_group']['id'] == ranked[1]['problem_group']['id']
    assert ranked[2]['problem_group']['id'] != ranked[3]['problem_group']['id']


@pytest.mark.parametrize('quote', ['old -> new', 'SECRET', 'D2=1'])
def test_fast_edit_requires_literal_observation_of_the_actual_target(quote):
    rows, p = scheduled()
    p['assignments'][3]['current_value_quote'] = quote
    prepared, _ = apply_schedule(rows, p, PACKET)
    assert prepared[3]['output_schedule']['ready_single_edit'] is False
    assert prepared[3]['trial_priority']['change_quote'] == 'old -> new'


def test_source_output_quote_and_concrete_target_link_are_required():
    rows, p = scheduled()
    p['assignments'][0] = assignment('template', ['label'])
    p['outputs'][0]['requirement_quote'] = 'SECRET expected output'
    prepared, audit = apply_schedule(rows, p, PACKET)
    assert 'problem_group' not in prepared[0]
    assert 'answer_target_not_linked' in [r['reason'] for r in audit['rejected']]
    assert all(r['id'] != 'first' for g in audit['groups'] for r in g['outputs'])


def test_overlapping_suboutput_methods_share_group_and_keep_individual_scope():
    rows = [row('all', 'output.xlsx!D2:D3', mode='multistep'),
            row('part', 'output.xlsx!D3', mode='multistep')]
    p = proposal()
    p['assignments'] = [assignment('all', ['first', 'second']), assignment('part', ['second'])]
    prepared, _ = apply_schedule(rows, p, PACKET)
    assert prepared[0]['problem_group']['id'] == prepared[1]['problem_group']['id']
    assert len(prepared[1]['problem_group']['candidate_output_ids']) == 1
    assert len(prepared[1]['problem_group']['output_ids']) == 2


def test_invalid_or_duplicate_assignment_never_discards_or_rewrites_candidates():
    rows, p = scheduled()
    p['assignments'].append(assignment('label-a', ['label']))
    p['assignments'][4]['output_ids'] = ['unknown']
    prepared, audit = apply_schedule(rows, p, PACKET)
    assert len(prepared) == len(rows)
    assert 'problem_group' not in prepared[3] and 'problem_group' not in prepared[4]
    assert prepared[3] == rows[3]
    assert audit['rejected']


def test_unscheduled_queue_keeps_existing_order_even_with_conflicting_action_labels():
    rows = [dict(id='a', validation_priority=1, priority_assessment={'action_tier': 4}),
            dict(id='b', validation_priority=2, priority_assessment={'action_tier': 0})]
    assert [r['id'] for r in rank_scheduled_queue(rows)] == ['a', 'b']


def test_model_input_contains_no_full_trajectory_scores_or_completion_claims():
    rows, _ = scheduled()
    packet = {**PACKET, 'events': [{'stdout': 'SECRET raw history'}],
              'official_report': {'answer': 'SECRET'}}
    request = schedule_request(rows, packet)
    assert 'events' not in request and 'official_report' not in request
    assert 'SECRET' not in str(request)


def test_multi_cell_output_is_split_without_needing_model_to_enumerate_parts():
    p={'outputs':[{'id':'totals','label':'Two totals',
                   'requirement_quote':'Compute the two totals','target_field':'output.xlsx!D2:D3'}],
       'assignments':[assignment('all',['totals']),assignment('part',['totals'])]}
    rows=[row('all','output.xlsx!D2:D3',mode='multistep'),
          row('part','output.xlsx!D3',mode='multistep')]
    prepared,_=apply_schedule(rows,p,PACKET)
    assert len(prepared[0]['problem_group']['outputs'])==2
    assert len(prepared[1]['problem_group']['candidate_output_ids'])==1
    assert prepared[0]['problem_group']['id']==prepared[1]['problem_group']['id']
    assert {p['target_field'] for p in prepared[0]['problem_group']['outputs']}=={
        'output.xlsx!D2','output.xlsx!D3'}


def test_group_identity_does_not_depend_on_model_ids_or_quote_length():
    rows,p=scheduled()
    before,_=apply_schedule(rows,p,PACKET)
    p['outputs'][2]['requirement_quote']='infer the label.'
    after,_=apply_schedule(rows,p,PACKET)
    assert before[3]['problem_group']['id']==after[3]['problem_group']['id']


def group_rows():
    rows, p = scheduled()
    prepared, _ = apply_schedule(rows, p, PACKET)
    return [prepared[3], prepared[4], prepared[2]]


def certificate(candidate, row, outputs=None):
    return {'host_verified': True, 'candidate_id': candidate['id'],
            'retained_score': row['score_after_decision'], 'state_fingerprint': 'saved-state',
            'checks': [{'output_id': x, 'complete': True, 'evidence': 'Public host readback check.'}
                       for x in (outputs if outputs is not None else candidate['problem_group']['output_ids'])]}


def test_one_confirmed_output_skips_its_alternatives_but_runs_other_problem():
    checkpoint, progress, executed = Checkpoint(), ProblemProgress(), []
    rows = group_rows()
    def execute(c):
        executed.append(c['id']); checkpoint.state.append(c['id'])
        return TrialResult(.7 if c['id']=='label-a' else .8, True)
    result = evaluate_ranked_candidates(rows, .5, checkpoint, execute,
        problem_progress=progress, completion_observer=certificate)
    assert executed == ['label-a', 'count']
    assert result['skipped_candidates'][0]['candidate_id'] == 'label-b'
    assert result['skipped_candidates'][0]['validation_performed'] is False
    assert result['remaining_candidate_ids'] == []


def test_positive_aggregate_score_alone_does_not_close_problem():
    checkpoint, progress, executed = Checkpoint(), ProblemProgress(), []
    def execute(c):
        executed.append(c['id']); checkpoint.state.append(c['id'])
        return TrialResult(.7, True)
    result = evaluate_ranked_candidates(group_rows()[:2], .5, checkpoint, execute,
                                         problem_progress=progress)
    assert executed == ['label-a', 'label-b']
    assert not result['skipped_candidates']


def test_partial_completion_of_multipart_problem_continues_next_method():
    rows = [group_rows()[2], deepcopy(group_rows()[2])]
    rows[1]['id'] = 'count-alternative'
    checkpoint, progress, executed = Checkpoint(), ProblemProgress(), []
    def execute(c):
        executed.append(c['id']); checkpoint.state.append(c['id'])
        return TrialResult(.7, True)
    def partial(c,r):
        return certificate(c,r,c['problem_group']['output_ids'][:1])
    evaluate_ranked_candidates(rows, .5, checkpoint, execute,
                              problem_progress=progress, completion_observer=partial)
    assert executed == ['count', 'count-alternative']


@pytest.mark.parametrize('bad', ['self_report', 'wrong_candidate', 'wrong_score', 'missing_state', 'foreign_output'])
def test_invalid_completion_never_skips_other_alternatives(bad):
    rows = group_rows()[:2]
    checkpoint, progress, executed = Checkpoint(), ProblemProgress(), []
    def execute(c):
        executed.append(c['id']);checkpoint.state.append(c['id'])
        return TrialResult(.7, True)
    def observer(c,r):
        result = certificate(c,r)
        if bad == 'self_report':result['host_verified']=False
        if bad == 'wrong_candidate':result['candidate_id']='other'
        if bad == 'wrong_score':result['retained_score']=.99
        if bad == 'missing_state':result.pop('state_fingerprint')
        if bad == 'foreign_output':result['checks'][0]['output_id']='another-output'
        return result
    evaluate_ranked_candidates(rows, .5, checkpoint, execute,
                              problem_progress=progress, completion_observer=observer)
    assert executed == ['label-a', 'label-b']


def test_observations_survive_rollback_but_failed_edits_and_certificates_are_not_current_facts():
    checkpoint, progress = Checkpoint(), ProblemProgress()
    rows = group_rows()[:2]
    contexts = []
    def execute(c):
        contexts.append(progress.context(c));checkpoint.state.append(c['id'])
        return TrialResult(.4, True)
    evaluate_ranked_candidates(rows, .5, checkpoint, execute, problem_progress=progress,
        trial_observations=lambda c:[{'stdout':'Public object observation for '+c['id']}])
    assert checkpoint.state == []
    assert contexts[1]['trials'][0]['public_observations'][0]['stdout'].endswith('label-a')
    assert contexts[1]['trials'][0]['retained'] is False
    assert 'verified_complete_outputs' not in contexts[1]


def test_later_retained_edit_invalidates_old_completion_until_rechecked():
    progress=ProblemProgress();a,b,count=group_rows()
    trial={'candidate_id':a['id'],'retained':True,'validation_performed':True,'score_after_decision':.7}
    progress.record(a,trial,certificate=certificate(a,trial))
    assert progress.solved(b)
    progress.record(count,{**trial,'candidate_id':count['id'],'score_after_decision':.8})
    assert not progress.solved(b)


def test_schedule_adapter_budget_failure_is_fail_open(tmp_path):
    m=adapter(tmp_path,lambda *args:None)
    rows,_=scheduled();m.budget.can_diagnose=Mock(return_value=False)
    m.json=Mock(side_effect=AssertionError('No model call'))
    result,audit=m._schedule(rows,PACKET,tmp_path)
    assert result==rows and 'unavailable' in audit['status'];m.json.assert_not_called()


def test_schedule_adapter_transport_failure_keeps_native_queue(tmp_path):
    m=adapter(tmp_path,lambda *args:None)
    rows,_=scheduled();m.json=Mock(side_effect=RuntimeError('unavailable'))
    result,audit=m._schedule(rows,PACKET,tmp_path)
    assert result==rows and audit['status']=='failed_preserved_candidates'
