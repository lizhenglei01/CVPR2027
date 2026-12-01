"""Use native MMG Planner and prevent unsupported reuse or duplicate generation."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from config.settings import Config
from mam.controller import Controller
from mam.skill_matching import match_skill
from mam.smoke import FakeVM
from mam.store import VersionStore
from mam.types import Diagnosis, MAMConfig


TEXT = ('---\nname: confirm-selection\ndescription: Confirm the selected heading\n---\n'
        '## Preconditions\nDocument is open.\n## Procedure\n'
        'Verify the selected heading before applying formatting.\n'
        '## Validation\nCheck the heading and unchanged body after saving.\n')
QUOTE = 'Verify the selected heading before applying formatting.'


def library(tmp_path):
    root = tmp_path / 'library'
    folder = root / 'writer' / 'confirm-selection'
    folder.mkdir(parents=True)
    path = folder / 'SKILL.md'
    path.write_text(TEXT)
    return root, path


class PlannerReplies:
    def __init__(self, identifier, route='reuse', quote=QUOTE, native_action='reflect'):
        self.identifier, self.route, self.quote = identifier, route, quote
        self.native_action = native_action
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if kwargs['role'] == 'mam_skill_catalog':
            return json.dumps(dict(action='reflect', reasoning='Relevant selection procedure.',
                                   guidance='Read the candidate.', candidate_ids=[self.identifier]))
        assert kwargs['role'] == 'mam_skill_planner'
        return json.dumps(dict(action=self.native_action, reasoning='Selection check already exists.',
            guidance='Follow the selected-heading check before editing.', skill_route=self.route,
            selected_id=self.identifier if self.route in {'reuse', 'refine'} else '',
            skill_evidence=[self.quote]))


def diagnosis():
    return Diagnosis('skill', .95, 'Selection confirmation was omitted.',
        ['body was formatted instead of heading'], 'Only heading changes.',
        'Restore body and select the named heading.')


def test_native_planner_receives_catalog_then_full_sop_and_preserves_library(tmp_path):
    root, path = library(tmp_path)
    model = PlannerReplies(str(path))
    result = match_skill(MAMConfig(seed_roots=[str(root)]), model,
        VersionStore(tmp_path / 'run'), 'Format the heading.', diagnosis(), [], None,
        tmp_path / 'matching')
    assert result['route'] == 'reuse'
    assert result['files'] == {'confirm-selection/SKILL.md': TEXT}
    assert path.read_text() == TEXT
    assert len(model.calls) == 2
    first = str(model.calls[0][0]); second = str(model.calls[1][0])
    assert 'metadata only' in first
    assert QUOTE in second


@pytest.mark.parametrize('route', ['refine', 'create', 'defer'])
def test_native_routes_are_preserved(tmp_path, route):
    root, path = library(tmp_path)
    result = match_skill(MAMConfig(seed_roots=[str(root)]), PlannerReplies(str(path), route),
        VersionStore(tmp_path / 'run'), 'Format heading.', diagnosis(), [], None,
        tmp_path / 'matching')
    assert result['route'] == route


def test_unsupported_skill_quote_cannot_authorize_reuse(tmp_path):
    root, path = library(tmp_path)
    with pytest.raises(ValueError, match='grounded'):
        match_skill(MAMConfig(seed_roots=[str(root)]),
            PlannerReplies(str(path), quote='Invented validation procedure.'),
            VersionStore(tmp_path / 'run'), 'Format heading.', diagnosis(), [], None,
            tmp_path / 'matching')


def test_unlisted_catalog_id_cannot_be_loaded(tmp_path):
    root, _ = library(tmp_path)
    with pytest.raises(ValueError, match='candidate IDs'):
        match_skill(MAMConfig(seed_roots=[str(root)]), PlannerReplies('/unknown/SKILL.md'),
            VersionStore(tmp_path / 'run'), 'Format heading.', diagnosis(), [], None,
            tmp_path / 'matching')


def test_existing_active_skill_reuse_does_not_generate_or_override_verifier(tmp_path):
    c = Controller('Format heading.', FakeVM(), Config(), tmp_path,
                   MAMConfig(), model=Mock())
    previous = c.store.candidate('skill', {'confirm-selection/SKILL.md': TEXT}, {})
    previous['receipt'] = {'guest_path': '/home/user/.mam/skill'}
    c.store.activate(previous)
    model = PlannerReplies('active:' + previous['version'], native_action='done')

    def router(system, data, role):
        assert role == 'mam_router'
        c.budget.charge_call()
        return vars(diagnosis())

    model.json = router
    c.model = model
    c.evidence = SimpleNamespace(anchor=lambda *args: [{'verified': True}], last_rejected_quotes=[])
    c.skill = SimpleNamespace(revise=Mock(side_effect=AssertionError('Must reuse existing Skill')))
    result = c(dict(kind='verification', iters=1, remaining=100, verdict='wrong',
                    findings='body was formatted instead of heading'))
    assert result['action'] == 'RETRY'
    assert 'Restore body' in result['feedback'] and QUOTE in result['feedback']
    assert c.budget.evolutions == c.budget.candidates_generated == 0
    assert c.store.active()['skill']['version'] == previous['version']
    c.skill.revise.assert_not_called()


def test_matching_error_preserves_ordinary_repair_feedback(tmp_path):
    root, _ = library(tmp_path)
    c = Controller('Format heading.', FakeVM(), Config(), tmp_path / 'run',
                   MAMConfig(seed_roots=[str(root)]), model=Mock())
    model = PlannerReplies('/unlisted/SKILL.md')
    model.json = lambda *args: vars(diagnosis())
    c.model = model
    c.evidence = SimpleNamespace(anchor=lambda *args: [{'verified': True}], last_rejected_quotes=[])
    result = c(dict(kind='verification', iters=1, remaining=100, verdict='wrong',
                    findings='body was formatted instead of heading'))
    assert result['action'] == 'RETRY'
    assert 'Restore body' in result['feedback']
    assert c.budget.evolutions == 0


def test_library_reuse_runs_gate_without_generation_or_offline_install(tmp_path):
    root, path = library(tmp_path)
    c = Controller('Format heading.', None, Config(), tmp_path / 'run',
                   MAMConfig(seed_roots=[str(root)]), model=Mock(), offline_validation_only=True)
    model = PlannerReplies(str(path))

    def respond(system, data, role):
        if role == 'mam_router':
            return vars(diagnosis())
        assert role == 'mam_gate'
        return dict(accepted=True, grounded=True, reusable=True,
                    constraints_preserved=True, reason='Existing selection check covers the gap.')

    model.json = respond
    c.model = model
    c.evidence = SimpleNamespace(anchor=lambda *args: [{'verified': True}], last_rejected_quotes=[])
    c.skill = SimpleNamespace(revise=Mock(side_effect=AssertionError('No generation for reuse')))
    c.installer = Mock()
    result = c(dict(kind='verification', iters=1, remaining=100, verdict='wrong',
                    findings='body was formatted instead of heading'))
    assert result['action'] == 'RETRY' and 'Restore body' in result['feedback']
    assert c.budget.evolutions == c.budget.candidates_generated == 0
    assert c.budget.candidates_accepted == 1
    assert c.store.active()['skill'] is None
    c.installer.install.assert_not_called()
    c.skill.revise.assert_not_called()
    assert path.read_text() == TEXT
