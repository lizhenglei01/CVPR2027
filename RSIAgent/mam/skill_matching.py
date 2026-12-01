"""Connect retrieved library Skills to MMG2Skill's native SoftPlanner."""
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

from mam.adapters import observation_blocks, source_import
from mam.seed_skills import SeedSkillRetriever
from mam.store import atomic_json


class PlannerModel:
    def __init__(self, model, work, role='mam_skill_planner'):
        self.model, self.work, self.role = model, Path(work), role

    def chat(self, messages, **kwargs):
        converted = []
        for message in messages:
            message = dict(message)
            if message['role'] == 'system' and isinstance(message['content'], list):
                message['content'] = '\n'.join(
                    block.get('text', '') for block in message['content'])
            converted.append(message)

        def redact(value):
            if isinstance(value, dict):
                return {key: '<image omitted>' if key == 'image_url' else redact(item)
                        for key, item in value.items()}
            if isinstance(value, list):
                return [redact(item) for item in value]
            return value

        atomic_json(self.work / 'planner_request.json', {'messages': redact(converted)})
        raw = self.model.chat(converted, role=self.role, json_object=True, **kwargs)
        atomic_json(self.work / 'planner_raw.json', {'response': raw})
        return raw


def match_skill(config, model, store, instruction, diagnosis, events, previous, work):
    """Return reuse/refine/create; native Planner actions never decide task verdicts."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    retriever = SeedSkillRetriever(config.seed_roots, config.seed_min_score, config.seed_top_k)
    retrieved = retriever.index()
    choices = {}
    if previous:
        identifier = 'active:' + previous['version']
        choices[identifier] = dict(id=identifier, source='current_active',
            files=store.content(previous), metadata={'version': previous['version'],
                'name': 'Currently active Skill',
                'description': '\n'.join(store.content(previous).values())})
    for candidate in retrieved:
        # Library frontmatter names can contain spaces; preserve source folder identity.
        path = Path(candidate.path)
        name = path.parent.name if path.name == 'SKILL.md' else path.stem
        choices[candidate.path] = dict(id=candidate.path, source=candidate.source,
            files={name + '/SKILL.md': candidate.text}, metadata=candidate.metadata())
    atomic_json(work / 'retrieval.json', {'roots': config.seed_roots,
        'candidates': [{'id': item['id'], 'metadata': item['metadata']}
                       for item in choices.values()]})
    if not choices:
        result = dict(route='create', selected_id='', reasoning='No existing Skill candidate was found.',
                      guidance='', files={}, source='none')
        atomic_json(work / 'match.json', result)
        return result

    planner = source_import(config.mmg2skill_root, 'MMG2Skill', 'anything2skill.agent.planner')
    state_type = source_import(config.mmg2skill_root, 'MMG2Skill', 'anything2skill.agent.state')
    types = source_import(config.mmg2skill_root, 'MMG2Skill', 'anything2skill.parser.data_types')
    catalog_skills = [types.Skill(name=item['metadata'].get('name', item['id']),
        description='Candidate ID: ' + item['id'],
        content=json.dumps(item['metadata'], ensure_ascii=False)) for item in choices.values()]
    catalog_kit = SimpleNamespace(planner_guidance=(
        'You are selecting candidate Skills for a reusable gap after Verifier failure. '
        'These catalog entries contain metadata only, not their complete SOP. '
        'Extend your native JSON with candidate_ids: a list of up to '
        + str(config.seed_top_k) + ' exact Candidate IDs. Select only candidates whose '
        'application and procedure description plausibly address the supplied diagnosis. '
        'Use an empty list if none is relevant. Do not select broad GUI skills just because '
        'the task mentions their application incidentally. Your action does not decide task verdicts.'))
    latest = next((event for event in reversed(events) if event.get('kind') == 'verification'), {})
    catalog_decision = planner.SoftPlanner(
        PlannerModel(model, work / 'catalog', 'mam_skill_catalog'), catalog_kit,
        llm_params={'max_tokens': 2400, 'temperature': 0.0}).plan(
            types.Skills('catalog', instruction, catalog_skills), state_type.AgentState(),
            [{'type': 'text', 'text': json.dumps({'diagnosis': asdict(diagnosis),
                'latest_verifier_report': {key: value for key, value in latest.items()
                                           if key != 'image_paths'}}, ensure_ascii=False)}], instruction)
    catalog_raw = planner._extract_json(catalog_decision.raw_response)
    selected_ids = catalog_raw.get('candidate_ids')
    if (not isinstance(selected_ids, list) or len(selected_ids) > config.seed_top_k
            or any(not isinstance(identifier, str) or identifier not in choices
                   for identifier in selected_ids)):
        raise ValueError('MMG Planner returned invalid catalog candidate IDs')
    selected_ids = list(dict.fromkeys(selected_ids))
    atomic_json(work / 'catalog_selection.json', {'candidate_ids': selected_ids,
        'reasoning': catalog_decision.reasoning, 'catalog_size': len(choices)})
    if not selected_ids:
        result = dict(route='create', selected_id='', reasoning=catalog_decision.reasoning,
                      guidance=catalog_decision.guidance, files={}, source='none')
        atomic_json(work / 'match.json', result)
        return result
    choices = {identifier: choices[identifier] for identifier in selected_ids}
    skills = []
    for choice in choices.values():
        for name, text in choice['files'].items():
            if name.endswith('SKILL.md'):
                skills.append(types.Skill(name=Path(name).parent.name or 'active-skill',
                    description='Candidate ID: ' + choice['id'], content=text))
    kit = SimpleNamespace(planner_guidance=(
        'This is a Skill applicability decision after the original Verifier reported failure. '
        'Your action is advisory; it cannot declare the task complete or stop it. '
        'Compare the concrete reusable gap with the supplied candidate SOP contents. '
        'Extend your JSON with skill_route (reuse, refine, create, or defer), selected_id, '
        'and skill_evidence (exact quotes from the selected SOP). '
        'Choose reuse when an existing SOP already covers the required procedure; tell the Actor '
        'which steps to follow instead of generating an identical Skill. Choose refine when a '
        'relevant SOP has a concrete missing or incorrect step. Choose create only when none of '
        'the candidates is relevant to the gap, with selected_id empty. Use defer if applicability '
        'cannot be established. Reuse/refine must name exactly one supplied candidate ID and '
        'quote its actual procedure. Do not confuse shared words or the same application with '
        'coverage of the required method. Preserve the original task constraints.'))
    observation = [{'type': 'text', 'text': json.dumps({
        'original_verifier_failure': True, 'diagnosis': asdict(diagnosis),
        'events': events, 'candidate_ids': list(choices)}, ensure_ascii=False)}]
    visual = next((event for event in reversed(events) if event.get('image_paths')), None)
    if visual:
        observation.extend(observation_blocks(visual))
    decision = planner.SoftPlanner(PlannerModel(model, work / 'coverage'), kit,
        llm_params={'max_tokens': 2400, 'temperature': 0.0}).plan(
            types.Skills('current', instruction, skills), state_type.AgentState(),
            observation, instruction)
    raw = planner._extract_json(decision.raw_response)
    route, selected = raw.get('skill_route'), raw.get('selected_id', '')
    if route not in {'reuse', 'refine', 'create', 'defer'}:
        raise ValueError('MMG Planner did not return a valid Skill route')
    choice = choices.get(selected)
    if route in {'reuse', 'refine'}:
        if not choice:
            raise ValueError('MMG Planner selected a Skill outside the retrieved candidates')
        text = '\n'.join(choice['files'].values())
        quotes = raw.get('skill_evidence', [])
        if not isinstance(quotes, list) or not any(
                isinstance(quote, str) and len(quote.strip()) >= 8 and quote.strip() in text
                for quote in quotes):
            raise ValueError('MMG Planner supplied no grounded existing-Skill quote')
    elif selected:
        raise ValueError('Create/defer must not select an existing Skill')
    result = dict(route=route, selected_id=selected, reasoning=decision.reasoning,
        guidance=decision.guidance, native_action=decision.action.value,
        skill_evidence=raw.get('skill_evidence', []),
        files=choice['files'] if choice else {}, source=choice['source'] if choice else 'none')
    atomic_json(work / 'match.json', result)
    return result
