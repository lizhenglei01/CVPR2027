"""Compatibility checks anchored to the real T058 refusal and native parser."""

import json
import base64
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from mam.adapters import (SKILL_EXECUTION_EFFICIENCY, SkillAdapter,
                          SkillRecordingModel, source_import)
from mam.skill_schema import SkillFormatError, json_to_markdown, normalize_skill
from mam.types import MAMConfig


FIXTURE = Path(__file__).parent / 'fixtures/mam/task058_refiner_failure.json'
REFS = ['online_event:95:verification']


class SkillSchemaTests(unittest.TestCase):
    def setUp(self):
        self.real = json.loads(FIXTURE.read_text())
        self.parser = source_import('', 'MMG2Skill', 'anything2skill.parser.skill_extractor')

    def test_real_refiner_refusal_is_rejected_after_native_fallback(self):
        skills = self.parser._parse_skills_markdown(self.real['refiner'], {})
        self.assertEqual(skills[0].name, 'task-procedure')
        with self.assertRaises(SkillFormatError) as caught:
            normalize_skill(skills[0], REFS)
        self.assertIn('procedure', caught.exception.missing)
        self.assertIn('validation', caught.exception.missing)

    def test_real_analyzer_prose_is_not_an_executable_skill(self):
        skill = self.parser._parse_skills_markdown(self.real['analyzer'], {})[0]
        with self.assertRaises(SkillFormatError):
            normalize_skill(skill, REFS)

    def test_real_cold_start_output_with_nested_alias_is_normalized(self):
        saved = json.loads(FIXTURE.with_name('task058_refiner_cold_start.json').read_text())
        skill = self.parser._parse_skills_markdown(saved['response'], {})[0]
        schema = normalize_skill(skill, REFS)
        self.assertEqual(schema.skill_name, 'verify-wps-laptop-animation')
        self.assertEqual(len(schema.preconditions), 3)
        self.assertEqual(len(schema.procedure), 7)
        self.assertEqual(schema.procedure[0],
                         'Reopen the desktop `laptop.pptx` in WPS rather than relying on the '
                         'currently selected tab. Check the displayed slide count and content '
                         'to establish that the intended saved deck is open.')
        self.assertTrue(any('Exactness remains unverified' in item for item in schema.validation))
        self.assertFalse(any('Expected Result' in item for item in schema.validation))
        skill.content = schema.markdown()
        self.assertEqual(normalize_skill(skill, REFS), schema)

    def test_nested_alias_does_not_discard_parent_content(self):
        skill = SimpleNamespace(name='inspect-playback', description='Playback diagnosis',
            content='## Preconditions\nOpen the saved presentation.\n'
                    '## Steps\nCheck the selected application.\n'
                    '### Procedure\nPlay the entire saved sequence.\n'
                    '### Recovery\nStop if the application cannot play it.\n'
                    '## Checks\nObserve continuous motion between poses.\n')
        schema = normalize_skill(skill, REFS)
        self.assertEqual(schema.procedure, ['Check the selected application.',
                                          'Play the entire saved sequence.',
                                          'Stop if the application cannot play it.'])

    def test_different_required_field_nested_under_procedure_is_rejected(self):
        skill = SimpleNamespace(name='inspect-playback', description='Playback diagnosis',
            content='## Preconditions\nOpen the saved presentation.\n'
                    '## Steps\nPlay the entire saved sequence.\n'
                    '### Validation\nObserve continuous motion between poses.\n')
        with self.assertRaises(SkillFormatError) as caught:
            normalize_skill(skill, REFS)
        self.assertIn('validation (nested under procedure)', caught.exception.missing)

    def test_native_steps_wrapper_preserves_explicit_sibling_fields(self):
        skill = SimpleNamespace(name='inspect-playback', description='Playback diagnosis',
            content='## Preconditions\nOpen the saved presentation.\n'
                    '## Steps\n### Procedure\nPlay the entire saved sequence.\n'
                    '### Validation\nObserve continuous motion between poses.\n'
                    '## Expected Result\nA verified saved presentation.\n')
        schema = normalize_skill(skill, REFS)
        self.assertEqual(schema.procedure, ['Play the entire saved sequence.'])
        self.assertEqual(schema.validation, ['Observe continuous motion between poses.'])
        self.assertNotIn('A verified saved presentation.', schema.validation)
        skill.content = schema.markdown()
        self.assertEqual(normalize_skill(skill, REFS), schema)

    def test_populated_steps_wrapper_cannot_hide_nested_validation(self):
        skill = SimpleNamespace(name='inspect-playback', description='Playback diagnosis',
            content='## Preconditions\nOpen the saved presentation.\n'
                    '## Steps\nChange the saved presentation.\n'
                    '### Procedure\nPlay the entire saved sequence.\n'
                    '### Validation\nObserve continuous motion between poses.\n')
        with self.assertRaises(SkillFormatError):
            normalize_skill(skill, REFS)

    def test_full_adapter_with_recorded_native_analyzer_and_refiner_responses(self):
        saved = json.loads(FIXTURE.with_name('task058_refiner_cold_start.json').read_text())
        responses = iter([self.real['analyzer'], saved['response']])
        calls = []
        def chat(messages, **kwargs):
            calls.append((messages, kwargs))
            return next(responses)
        diagnosis = {'attribution_result': 'The validation checked generic playback, not the target application.',
                     'evidence': ['Visible trajectory observation'],
                     'prediction': 'Inspect playback in the actual target application.'}
        with tempfile.TemporaryDirectory() as directory:
            files = SkillAdapter(MAMConfig(), SimpleNamespace(chat=chat)).revise(
                'Verify playback in the target application.',
                [{'kind': 'verification', 'iters': 95, 'feedback': self.real['analyzer']}],
                None, directory, diagnosis=diagnosis)
            self.assertEqual(len(calls), 2)
            for messages, _ in calls:
                self.assertIn(diagnosis['attribution_result'], messages[0]['content'])
                self.assertIn(diagnosis['prediction'], messages[0]['content'])
            self.assertEqual(json.loads((Path(directory) / 'upstream_diagnosis.json').read_text()),
                             diagnosis)
            self.assertIn('Current Skills is intentionally empty', calls[1][0][0]['content'])
            self.assertEqual(calls[1][1]['role'], 'mam_skill_refiner')
            self.assertEqual(set(files), {'verify-wps-laptop-animation/SKILL.md',
                                          'verify-wps-laptop-animation/SKILL.json'})
            schema = json.loads(files['verify-wps-laptop-animation/SKILL.json'])
            self.assertEqual(len(schema['procedure']), 7)
            self.assertEqual(schema['evidence_refs'], REFS)
            self.assertEqual(json.loads((Path(directory) / 'refiner_status.json').read_text())
                             ['status'], 'normalized')
            self.assertEqual(json.loads((Path(directory) / 'refiner_raw.json').read_text())
                             ['response'], saved['response'])

    def test_refiner_receives_complete_execution_and_every_archived_image(self):
        saved = json.loads(FIXTURE.with_name('task058_refiner_cold_start.json').read_text())
        calls = []
        replies = iter([self.real['analyzer'], saved['response']])

        def chat(messages, **kwargs):
            calls.append(messages)
            return next(replies)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = []
            for index in range(3):
                path = root / f'view_{index}.png'
                path.write_bytes(b'\x89PNG\r\n\x1a\n' + bytes([index]))
                images.append(str(path))
            long_output = 'begin ' + 'x' * 7000 + ' final observed result'
            events = [
                {'kind': 'program', 'iters': 1, 'code': 'inspect()',
                 'stdout': long_output},
                {'kind': 'look', 'iters': 2, 'observation': 'three source views',
                 'image_paths': images},
            ]
            SkillAdapter(MAMConfig(), SimpleNamespace(chat=chat)).revise(
                'Inspect the saved result.', events, None, root / 'work')

            for messages in calls:
                blocks = messages[1]['content']
                image_urls = [part['image_url']['url'] for part in blocks
                              if part['type'] == 'image_url']
                self.assertEqual(len(image_urls), 3)
                self.assertEqual([base64.b64decode(url.split(',', 1)[1])
                                  for url in image_urls],
                                 [Path(path).read_bytes() for path in images])
                self.assertIn('final observed result', json.dumps(blocks))
            manifest = json.loads((root / 'work' / 'source_evidence_manifest.json').read_text())
            self.assertEqual(manifest['event_count'], 2)
            self.assertEqual(manifest['image_count'], 3)
            self.assertFalse(manifest['source_text_contains_prior_truncation'])

    def test_heading_aliases_preserve_content(self):
        body = ('# inspect-target-playback\n> Inspect playback in the target application\n\n'
                '## Prerequisites\nThe saved deck is open in the target application.\n'
                '## Steps\n1. Play the saved presentation and sample frames between poses.\n'
                '## Verification\nConfirm intermediate motion rather than abrupt static poses.\n')
        skill = self.parser._parse_skills_markdown(body, {})[0]
        schema = normalize_skill(skill, REFS)
        self.assertEqual(schema.procedure, ['Play the saved presentation and sample frames between poses.'])
        self.assertEqual(schema.evidence_refs, REFS)

    def test_first_draft_intent_reaches_native_analyzer_and_refiner_before_any_rejection(self):
        from mam.trial_execution import SKILL_TRIAL_DRAFTING_POLICY
        saved = json.loads(FIXTURE.with_name('task058_refiner_cold_start.json').read_text())
        responses = iter([self.real['analyzer'], saved['response']])
        calls = []

        def chat(messages, **kwargs):
            calls.append(messages)
            return next(responses)

        selected = {'id': 'selected-method', 'statement': 'The original validation method may miss motion.',
                    'expected_decision_change': 'Replace the static-frame check with playback inspection.',
                    'hypothesis_status': 'UNRESOLVED', 'unresolved_facts': ['Playback behavior unknown.'],
                    'validation_plan': {'action': 'Play the saved presentation and inspect intermediate frames.'}}
        diagnosis = {'isolated_execution_trial': True, 'selected_hypothesis': selected,
                     'hypothesis_queue': [selected, {'id': 'deferred', 'statement': 'DEFERRED_SENTINEL'}]}
        with tempfile.TemporaryDirectory() as directory:
            SkillAdapter(MAMConfig(), SimpleNamespace(chat=chat)).revise(
                'Verify playback in the target application.',
                [{'kind': 'verification', 'iters': 95, 'feedback': self.real['analyzer']}],
                None, directory, diagnosis=diagnosis)
            intent = json.loads((Path(directory) / 'trial_execution_intent.json').read_text())
            self.assertEqual(intent['required_change'], selected['expected_decision_change'])
            self.assertEqual(intent['required_validation_action'],
                             selected['validation_plan']['action'])
            self.assertEqual(intent['unknown_facts'], selected['unresolved_facts'])
            self.assertFalse(intent['proof_of_benefit_required_before_change'])
            self.assertEqual(len(calls), 2)  # native analysis + refinement, no planning call
            for messages in calls:
                system = messages[0]['content']
                self.assertIn(SKILL_TRIAL_DRAFTING_POLICY, system)
                self.assertIn(selected['expected_decision_change'], system)
                self.assertNotIn('Check the named uncertainty first', system)
                self.assertNotIn('candidate_revision_feedback', system)
                self.assertNotIn('DEFERRED_SENTINEL', system)

    def test_drafting_intent_is_not_enabled_for_an_ordinary_skill(self):
        from mam.trial_execution import skill_trial_execution_intent
        self.assertIsNone(skill_trial_execution_intent({'selected_hypothesis': {
            'statement': 'A conditional procedure needs investigation.'}}))

    def test_inspection_contract_reaches_analyzer_and_refiner_without_a_fixed_answer(self):
        from mam.trial_execution import REVERSIBLE_INSPECTION_POLICY, SKILL_TRIAL_DRAFTING_POLICY
        saved = json.loads(FIXTURE.with_name('task058_refiner_cold_start.json').read_text())
        responses = iter([self.real['analyzer'], saved['response']])
        calls = []

        def chat(messages, **kwargs):
            calls.append(messages)
            return next(responses)

        diagnosis = {'reversible_inspection_trial': True,
                     'selected_hypothesis': {'id': 'source-comparison',
                         'statement': 'Current validation may omit relevant observations.',
                         'hypothesis_status': 'UNRESOLVED'}}
        with tempfile.TemporaryDirectory() as directory:
            SkillAdapter(MAMConfig(), SimpleNamespace(chat=chat)).revise(
                'Inspect the saved presentation.',
                [{'kind': 'verification', 'iters': 95, 'feedback': self.real['analyzer']}],
                None, directory, diagnosis=diagnosis)
            intent = json.loads((Path(directory) / 'trial_execution_intent.json').read_text())
            self.assertEqual(intent['retention_owner'], 'host')
            self.assertNotIn('required_change', intent)
            self.assertFalse(intent['proof_of_benefit_required_before_change'])
            self.assertEqual(len(calls), 2)
            for messages in calls:
                self.assertIn(REVERSIBLE_INSPECTION_POLICY, messages[0]['content'])
                self.assertNotIn(SKILL_TRIAL_DRAFTING_POLICY, messages[0]['content'])

    def test_json_aliases_are_normalized_for_native_parser(self):
        fields = {'name': 'inspect-target-playback', 'scope': 'Presentation playback diagnosis',
                  'prerequisites': ['The saved deck is open in the target application.'],
                  'steps': ['Play and sample frames between poses.'],
                  'verification': ['Confirm continuous motion in the target application.']}
        response = json_to_markdown(json.dumps(fields), REFS)
        skill = self.parser._parse_skills_markdown(response, {})[0]
        self.assertEqual(normalize_skill(skill, REFS).skill_name, fields['name'])
        del fields['verification']
        with self.assertRaises(SkillFormatError):
            json_to_markdown(json.dumps(fields), REFS)

    def test_empty_or_ambiguous_fields_are_rejected(self):
        for content in ('## Preconditions\n\n## Steps\nDo it\n## Checks\nPASS',
                        '## Preconditions\nOpen the saved document\n## Steps\nPlay the document\n'
                        '## Workflow\nTry something else\n## Checks\nObserve motion between frames'):
            with self.assertRaises(SkillFormatError):
                normalize_skill(SimpleNamespace(name='inspect-playback',
                                description='Presentation playback diagnosis', content=content), REFS)
        with self.assertRaises(json.JSONDecodeError):
            json_to_markdown('{broken}', REFS)

    def test_raw_response_and_cold_start_contract_are_saved(self):
        received = []
        def chat(messages, **kwargs):
            received.extend(messages)
            return self.real['refiner']
        with tempfile.TemporaryDirectory() as directory:
            adapter = SkillRecordingModel(SimpleNamespace(chat=chat), directory,
                                          'refiner', REFS, cold_start=True)
            response = adapter.chat([{'role': 'system', 'content': 'Original refiner contract'},
                                     {'role': 'user', 'content': 'Visible trajectory root cause'}])
            self.assertEqual(response, self.real['refiner'])
            self.assertIn('Current Skills is intentionally empty', received[0]['content'])
            self.assertEqual(json.loads((Path(directory)/'refiner_raw.json').read_text())['response'],
                             self.real['refiner'])

    def test_execution_efficiency_guidance_is_opt_in(self):
        prompts = []
        def chat(messages, **kwargs):
            prompts.append(messages[0]['content'])
            return self.real['refiner']
        with tempfile.TemporaryDirectory() as directory:
            for enabled in (False, True):
                config = MAMConfig(skill_execution_efficiency_enabled=enabled)
                SkillRecordingModel(SimpleNamespace(chat=chat),
                                    Path(directory) / str(enabled), 'refiner',
                                    REFS, cold_start=True, build_config=config).chat([
                    {'role': 'system', 'content': 'Original refiner contract'},
                    {'role': 'user', 'content': 'Observed execution evidence'}])
        self.assertNotIn(SKILL_EXECUTION_EFFICIENCY, prompts[0])
        self.assertIn(SKILL_EXECUTION_EFFICIENCY, prompts[1])

    def test_actual_nested_draft_is_corrected_without_repeating_native_analysis(self):
        bad = json.loads(FIXTURE.with_name('task020_refiner_nested_applicability.json')
                         .read_text())['response']
        # A deterministic response fixture tests recovery plumbing, not model ability.
        corrected = bad.replace('## Steps\n\n', '', 1)
        for title in ('Applicability', 'Preconditions', 'Procedure', 'Validation'):
            corrected = corrected.replace('### ' + title, '## ' + title)
        replies = iter([self.real['analyzer'], bad, corrected])
        calls = []

        def chat(messages, **kwargs):
            calls.append((messages, kwargs))
            return next(replies)

        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / 'first', Path(directory) / 'second'
            image = Path(directory) / 'archived.png'
            image.write_bytes(b'\x89PNG\r\n\x1a\nsource')
            adapter = SkillAdapter(MAMConfig(), SimpleNamespace(chat=chat))
            with self.assertRaises(SkillFormatError) as caught:
                adapter.revise('Test the selected alternative.',
                    [{'kind': 'verification', 'iters': 95, 'feedback': 'Observed selection.',
                      'image_paths': [str(image)]}],
                    None, first)
            self.assertIn('applicability (nested under procedure)', caught.exception.missing)
            (first / 'format_rejection.json').write_text(json.dumps({
                'error': str(caught.exception), 'missing_fields': caught.exception.missing}))
            files = adapter.repair_format(first, second)
            self.assertEqual([kw['role'] for _, kw in calls],
                             ['mam_skill_analyzer', 'mam_skill_refiner', 'mam_skill_refiner'])
            correction_request = calls[-1][0]
            self.assertEqual(sum(block['type'] == 'image_url'
                                 for block in correction_request[1]['content']), 1)
            self.assertTrue((second / 'source_events.json').exists())
            self.assertEqual(correction_request[-2], {'role': 'assistant', 'content': bad})
            self.assertIn('applicability (nested under procedure)',
                          correction_request[-1]['content'])
            self.assertEqual(json.loads((first / 'refiner_raw.json').read_text())['response'], bad)
            self.assertEqual(json.loads((second / 'refiner_status.json').read_text())['status'],
                             'normalized')
            self.assertEqual(len(files), 2)

    def test_native_refiner_cannot_hide_json_format_failure_behind_existing_skill(self):
        replies = iter([self.real['analyzer'], '{broken'])
        adapter = SkillAdapter(MAMConfig(), SimpleNamespace(chat=lambda *a, **kw: next(replies)))
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(SkillFormatError) as caught:
                adapter.revise('Test the selected alternative.',
                    [{'kind': 'verification', 'iters': 95, 'feedback': 'Observed selection.'}],
                    None, directory)
            self.assertTrue(any('valid JSON' in field for field in caught.exception.missing))


if __name__ == '__main__':
    unittest.main()
