from copy import deepcopy
from hashlib import sha256
import json

import pytest

from mam.contextual_evidence_graph import make_source_bundle
from mam.judgment_discovery import discovery_packet, validate_discovery


def fixture():
    text = json.dumps({'items': [{'name': 'item one', 'choice': 'Alpha'},
                                 {'name': 'item two', 'choice': 'Beta'}]})
    bundle = make_source_bundle('generic', 'same_run',
        'Apply the supplied policy to every item.', {
        'policy': {'role': 'initial_asset', 'sha256': sha256(b'policy').hexdigest(),
            'observed_text': '[rule] Select Alpha, Beta or Gamma according to item conditions.',
            'elements': [{'location': 'rule', 'text': 'Select Alpha, Beta or Gamma according to item conditions.'}]},
        'deliverable': {'role': 'final_artifact', 'sha256': sha256(text.encode()).hexdigest(),
            'observed_text': '[entire_file] ' + text,
            'elements': [{'location': 'entire_file', 'text': text}]}})
    task_ref = {'source_id': 'task_instruction', 'quote': 'Apply the supplied policy to every item.'}
    rule_ref = {'source_id': 'policy', 'location': 'rule', 'quote': 'Select Alpha, Beta or Gamma according to item conditions.'}
    raw = {'goals': [{'id': 'g', 'statement': 'Apply the policy', 'basis': 'EXPLICIT',
                      'source_refs': [task_ref]}],
        'targets': [{'id': 't1', 'label': 'First item', 'source_refs': [
            {'source_id': 'deliverable', 'location': '/items/0/name', 'quote': 'item one'}]},
            {'id': 't2', 'label': 'Second item', 'source_refs': [
            {'source_id': 'deliverable', 'location': '/items/1/name', 'quote': 'item two'}]}],
        'groups': [{'id': 'choice', 'predicate': 'select appropriate policy value',
                    'scope': 'individual items', 'source_refs': [rule_ref]}],
        'judgments': [], 'open_questions': [], 'limitations': []}
    for target in ('t1', 't2'):
        raw['judgments'].append({'id': 'j_' + target, 'target_id': target, 'goal_ids': ['g'],
            'group_id': 'choice', 'dimension': 'policy value', 'question': 'Which value applies?',
            'selection_reason': 'The instruction requires the policy for this item.',
            'hypotheses': [{'value': v, 'statement': 'Select ' + v, 'basis': 'EXPLICIT_OPTION',
                            'source_refs': [rule_ref]} for v in ('Alpha', 'Beta', 'Gamma')],
            'missing_evidence': ['Applicability conditions need investigation.']})
    return bundle, raw


def test_packet_contains_sources_but_no_supplied_target_hypothesis_or_score_list():
    b, _ = fixture(); p = discovery_packet(b)
    assert set(p) == {'task_id', 'run_id', 'task_instruction', 'sources', 'discovery_budget'}
    assert len(p['sources']) == 3 and p['discovery_budget']['max_judgments'] == 24


def test_three_grounded_alternatives_and_actual_record_anchors_are_preserved():
    b, raw = fixture(); result = validate_discovery(b, raw)
    assert not result['validation_errors'] and len(result['judgments']) == 2
    assert len(result['judgments'][0]['hypotheses']) == 3
    assert result['targets']['t1']['source_refs'][0]['validated_json_pointer'] == '/items/0/name'
    assert result['coverage_state'] == 'UNKNOWN' and not result['semantic_completeness_verified']
    assert result['judgments'][0]['status'] == 'CANDIDATE_JUDGMENT'


def test_equivalent_literal_options_in_same_group_get_matching_ids():
    b, raw = fixture(); result = validate_discovery(b, raw)
    first, second = result['judgments']
    assert [h['id'] for h in first['hypotheses']] == [h['id'] for h in second['hypotheses']]


@pytest.mark.parametrize('mode', ['unknown', 'invented_option', 'duplicate_option', 'bad_goal', 'bad_target'])
def test_one_bad_judgment_is_isolated_without_discarding_other_valid_judgment(mode):
    b, raw = fixture(); row = raw['judgments'][0]
    if mode == 'unknown': row['hypotheses'][0]['value'] = 'UNKNOWN'
    elif mode == 'invented_option': row['hypotheses'][0]['value'] = 'Delta'
    elif mode == 'duplicate_option': row['hypotheses'][1] = deepcopy(row['hypotheses'][0])
    elif mode == 'bad_goal': row['goal_ids'] = ['missing']
    else: row['target_id'] = 'missing'
    result = validate_discovery(b, raw)
    assert len(result['validation_errors']) == 1
    assert [j['id'] for j in result['judgments']] == ['j_t2']


def test_wrong_pointer_cannot_ground_an_object_from_another_record():
    b, raw = fixture()
    raw['targets'][0]['source_refs'][0]['location'] = '/items/1/name'
    result = validate_discovery(b, raw)
    assert 't1' not in result['targets']
    assert len(result['judgments']) == 1 and result['validation_errors']


def test_duplicate_proposal_does_not_create_another_judgment():
    b, raw = fixture(); extra = deepcopy(raw['judgments'][0]); extra['id'] = 'renamed'
    raw['judgments'].append(extra)
    result = validate_discovery(b, raw)
    assert len(result['judgments']) == 2 and len(result['exact_duplicates']) == 1


def test_uncovered_goal_stays_visible_and_does_not_imply_complete_coverage():
    b, raw = fixture(); extra = deepcopy(raw['goals'][0]); extra['id'] = 'uncovered'
    raw['goals'].append(extra)
    result = validate_discovery(b, raw)
    assert result['goals_without_judgments'] == ['uncovered']
    assert result['coverage_state'] == 'UNKNOWN'


def test_unresolved_question_is_not_forced_into_a_binary_hypothesis():
    b, raw = fixture(); raw['judgments'][0]['hypotheses'] = raw['judgments'][0]['hypotheses'][:1]
    raw['open_questions'] = ['No other applicable alternative has been established.']
    result = validate_discovery(b, raw)
    assert len(result['judgments']) == 1 and result['open_questions']


def test_cross_run_or_modified_observation_cannot_enter_model_packet():
    b, _ = fixture(); b['sources']['policy']['run_id'] = 'other'
    with pytest.raises(ValueError): discovery_packet(b)
    b, _ = fixture(); b['sources']['policy']['observed_text'] += ' changed'
    with pytest.raises(ValueError): discovery_packet(b)


def test_resource_limit_is_explicit_not_a_silent_truncated_discovery():
    b, raw = fixture()
    with pytest.raises(ValueError, match='budget'): validate_discovery(b, raw, max_judgments=1)
    with pytest.raises(ValueError): discovery_packet(b, max_judgments=True)


def test_descriptive_location_hint_may_bind_unique_literal_bytes_but_is_not_verified():
    b, raw = fixture()
    ref = raw['targets'][0]['source_refs'][0]
    ref['location'] = '开头记录，项目名称'
    result = validate_discovery(b, raw)
    anchored = result['targets']['t1']['source_refs'][0]
    assert anchored['quote'] == 'item one'
    assert anchored['unverified_location_hint'] == '开头记录，项目名称'
    assert 'validated_json_pointer' not in anchored
    assert anchored['binding_method'] == 'unique_exact_literal_span_not_location_hint'


def test_ambiguous_or_invented_quote_cannot_use_descriptive_location_fallback():
    b, raw = fixture()
    raw['targets'][0]['source_refs'][0].update(location='描述位置', quote='choice')
    result = validate_discovery(b, raw)
    assert 't1' not in result['targets']
    b, raw = fixture()
    raw['targets'][0]['source_refs'][0].update(location='描述位置', quote='invented text')
    assert 't1' not in validate_discovery(b, raw)['targets']
