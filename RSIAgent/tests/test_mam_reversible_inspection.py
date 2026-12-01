"""Evidence-led experiments must be possible without fabricating a known answer."""
from unittest.mock import Mock

import pytest

from config.settings import Config
from mam.controller import Controller
from mam.evidence_handoff import actor_evidence_packet
from mam.smoke import FakeVM
from mam.trial_execution import REVERSIBLE_CONTRACT_CHECKS
from mam.types import Diagnosis, MAMConfig


PROCEDURE = {
    'maps_observations_to_target': 'Map historical observations to the current source and target.',
    'requires_source_supported_alternative': 'Choose only an alternative supported by source observations.',
    'permits_uncertain_scored_edit': 'Uncertain correctness does not block submitting this trial for scoring.',
    'writes_scored_artifact': 'Edit the existing scored artifact, save and read it back.',
    'host_owns_keep_or_rollback': 'The host scores, keeps an improvement and otherwise restores the checkpoint.',
    'distinguishes_noop_from_trial': 'If no supported alternative is found, report inspection only, not an edit trial.',
}
FILES = {'method/SKILL.md': '\n'.join(PROCEDURE.values())}


def verdict():
    return dict(accepted=True, grounded=True, reusable=True, constraints_preserved=True,
        reversible_execution_contract={
            'invalid_prerequisites': [],
            **{key: {'satisfied': True, 'quote': PROCEDURE[key]}
               for key in REVERSIBLE_CONTRACT_CHECKS}})


def controller(tmp_path):
    c = Controller('Repair the existing document from its sources.', FakeVM(), Config(),
                   tmp_path / 'mam', MAMConfig(max_evolutions=3))
    c.model = Mock()
    return c


@pytest.mark.parametrize('fault', [None, 'missing_contract', 'confirmation',
                                  'scratch_only', 'missing_check', 'invented_quote',
                                  'check_false'])
def test_reversible_gate_rejects_ordinary_acceptance_or_a_conflicting_procedure(tmp_path, fault):
    c = controller(tmp_path)
    result = verdict()
    contract = result['reversible_execution_contract']
    if fault == 'missing_contract':
        result.pop('reversible_execution_contract')
    elif fault in {'confirmation', 'scratch_only'}:
        contract['invalid_prerequisites'] = [fault]
    elif fault == 'missing_check':
        contract.pop('writes_scored_artifact')
    elif fault == 'invented_quote':
        contract['writes_scored_artifact']['quote'] = 'A nonexistent instruction.'
    elif fault == 'check_false':
        contract['permits_uncertain_scored_edit']['satisfied'] = False
    c.model.json.return_value = result
    accepted, gate = c._gate(FILES,
        Diagnosis(layer='skill', confidence=.8, reason='A conditional procedure gap.',
                  candidate_trial=False, trial_route='inspect_existing'),
        reversible_inspection=True)
    assert accepted is (fault is None)
    assert gate['accepted'] is accepted
    assert 'REVERSIBLE INSPECTION TRIAL' in c.model.json.call_args.args[0]
    # No concrete alternative is invented or required before investigation.
    assert 'Return an effect_probe' not in c.model.json.call_args.args[0]


def test_rejected_inspection_skill_is_revised_without_repeating_attribution(tmp_path):
    c = controller(tmp_path)
    c.skill = Mock()
    c.skill.revise.side_effect = [
        {'method/SKILL.md': 'Confirm correctness before editing the existing artifact.'}, FILES]
    rejected = verdict()
    rejected['reversible_execution_contract']['invalid_prerequisites'] = ['confirmation required']
    c.model.json.side_effect = [rejected, verdict()]
    selected = {'id': 'source-selection', 'hypothesis_status': 'UNRESOLVED',
                'statement': 'The current source selection may be incomplete.'}
    diagnosis = Diagnosis(layer='skill', confidence=.8, reason='Investigate source mapping.',
                          selected_hypothesis=selected, candidate_trial=False)
    record = c._generate_gated_candidate(diagnosis, {}, [], None, None,
        'create_new', 100, reversible_inspection=True)
    assert record is not None
    assert c.store.content(record) == FILES
    assert c.skill.revise.call_count == c.budget.evolutions == 2
    assert [call.args[-1] for call in c.model.json.call_args_list] == ['mam_gate', 'mam_gate']
    for call in c.skill.revise.call_args_list:
        assert call.kwargs['diagnosis']['reversible_inspection_trial'] is True
        assert call.kwargs['diagnosis']['selected_hypothesis'] == selected
    feedback = c.skill.revise.call_args.kwargs['diagnosis']['candidate_revision_feedback']
    assert feedback['gate']['execution_contract_error']
    assert c.store.active()['skill'] is None  # generation is not application


def test_model_cannot_enable_the_host_execution_contract(tmp_path):
    c = controller(tmp_path)
    c.memory = Mock()
    c.memory.revise.return_value = {'MEMORY.txt': 'A conditional source distinction.'}
    c.model.json.return_value = {'accepted': True, 'grounded': True, 'reusable': True,
                                'constraints_preserved': True}
    c._generate_gated_candidate(Diagnosis(layer='memory', confidence=.8, reason='Source distinction.'),
        {'reversible_inspection_trial': True, 'isolated_execution_trial': True},
        [], None, None, 'create_new', 100)
    passed = c.memory.revise.call_args.args[1]
    assert passed['reversible_inspection_trial'] is False
    assert passed['isolated_execution_trial'] is False
    assert 'REVERSIBLE INSPECTION TRIAL' not in c.model.json.call_args.args[0]


def test_handoff_preserves_full_original_observations_without_private_audit_fields():
    stdout = 'Observed candidate: count=73, center=[12,34], box=[[9,15],[30,38]].\n' + 'x' * 20000
    events = [
        {'kind': 'program', 'iters': 4, 'code': 'inspect_source_and_candidates()',
         'stdout': stdout, 'exit_code': 0, 'source_artifact': '/host/private/archive',
         'host_score': .9, 'reference_mask': 'PRIVATE_REFERENCE'},
        {'kind': 'verification', 'iters': 5, 'findings': 'PRIVATE_JUDGMENT',
         'verdict': 'wrong', 'investigation_observations': ['Visible source excerpt.']},
        {'kind': 'look', 'iters': 6, 'path': 'view.png', 'question': 'Inspect context.',
         'reader_interpretation': 'PRIVATE_INTERPRETATION'},
    ]
    packet = actor_evidence_packet('Use the supplied source.', events)
    assert packet['events'][0]['stdout'] == stdout
    assert packet['events'][0]['code'] == events[0]['code']
    assert packet['events'][1] == {'kind': 'verification', 'iters': 5,
                                 'investigation_observations': ['Visible source excerpt.']}
    assert 'PRIVATE_' not in str(packet)
    assert '/host/private' not in str(packet)
    assert packet['historical_artifact_contents_restored'] is False
    packet['events'][1]['investigation_observations'].append('New observation.')
    assert len(events[1]['investigation_observations']) == 1
