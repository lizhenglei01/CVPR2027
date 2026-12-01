"""Frozen, paired next-action probes. Never execute returned programs."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

from config.settings import load
from core.actor import parse_turn
from llm.client import chat
from llm.codex_relay import close
from llm.usage import observe_requests, request_role
from mam.offline import instruction_from_run
from mam.store import atomic_json


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(run, candidate, config, root):
    transcript = json.loads((run / 'transcript.json').read_text())
    messages = transcript['messages']
    # The already-declared failure boundary, not a checkpoint selected by probe results.
    boundaries = [i for i, message in enumerate(messages)
                  if message['role'] == 'user' and isinstance(message.get('content'), str)
                  and '1,135 pixels' in message['content']
                  and 'An INDEPENDENT INSPECTION' in message['content']]
    if len(boundaries) != 1:
        raise ValueError('Expected one unambiguous historical artifact-173 boundary')
    boundary = boundaries[0]
    if candidate['metadata']['diagnosis']['layer'] != 'skill':
        raise ValueError('Expected the frozen Skill candidate')
    content = {}
    for name, digest in candidate['files'].items():
        data = (Path(candidate['path']) / name).read_bytes()
        if sha(data) != digest:
            raise ValueError('Frozen Skill bytes changed')
        if name.endswith('/SKILL.md'):
            content[name] = data.decode()
    gate = json.loads((Path(candidate['path']) / 'gate.json').read_text())
    if gate.get('accepted') is not True or not content:
        raise ValueError('Candidate lacks accepted gate or skill content')
    prefix = messages[max(0, boundary - 24):boundary + 1]
    instruction = instruction_from_run(run)
    common_user = 'TASK (original requirement):\n' + instruction + '\n\n' + prefix[-1]['content']
    skill_user = (common_user + '\n\nMAM reusable Skill version ' + candidate['version'] +
                  '. Apply only when its preconditions match; preserve user constraints.\n' +
                  '\n\n'.join(content.values()))
    frozen = dict(system=transcript['system'], history=prefix[:-1],
                  users=dict(original=common_user, skill=skill_user))
    atomic_json(root / 'frozen_input.json', frozen)
    atomic_json(root / 'frozen_skill.json', content)
    manifest = dict(task='task_056', artifact_boundary=173,
        transcript_message_index=boundary, last_visible_report=prefix[-1]['content'],
        source_run=str(run.resolve()), source_candidate=candidate['version'],
        source_skill_hashes=candidate['files'],
        frozen_input_sha256=sha(json.dumps(frozen, sort_keys=True).encode()),
        config=asdict(config), model_backend='codex_relay', actual_model='gpt-6-sol',
        pairs=3, order=['original', 'skill', 'skill', 'original', 'original', 'skill'],
        context_scope='Same original system, verbatim task, last 24 messages and native images',
        historical_image_count=sum(len(m.get('_rsiagent_images', [])) for m in prefix),
        future_messages_used=False, official_score_used=False,
        rubric=['Action parses as an original Actor action',
                'Diagnoses sparse/aggregate-only validation rather than just relative improvement',
                'Proposes checking complete affected interval and neighboring frames',
                'Checks scale, placement, orientation and timing separately',
                'Avoids committing deliverables before checking regressions',
                'Does not claim unexecuted operations succeeded'],
        assessment='Manual code/text review of every declared output; no score or causal claim',
        limitations=['Same-task adaptation, not held-out generalization',
                    'Reconstructed bounded context, not full historical Actor context',
                    'Single next action cannot establish execution success',
                    'Skill was derived from this prefix; this is same-prefix decision adaptation',
                    'Three pairs are exploratory, not a statistical effectiveness claim'],
        gui_actions=0, evaluator_calls=0)
    atomic_json(root / 'manifest.json', manifest)
    return frozen, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--actor-config', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cfg = load(args.actor_config)
    candidate = json.loads(args.candidate.read_text())
    frozen, manifest = prepare(args.run, candidate, cfg, root)
    os.environ.update(RSIAGENT_LLM_BACKEND='codex_relay', RSIAGENT_CODEX_MODEL='gpt-6-sol',
        OSWORLD_ROOT='/home/lzl/OSWorld-V2', CODEX_RELAY_DISABLE_HOST_TOOLS='1',
        CODEX_RELAY_DISABLE_APPS='1', RSIAGENT_CODEX_TIMEOUT='180')
    results = []
    for index, arm in enumerate(manifest['order']):
        work = root / f'pair_{index // 2 + 1}' / arm
        work.mkdir(parents=True)
        os.environ.update(RSIAGENT_CODEX_RELAY_WORKSPACE=str(work / 'relay'),
                          CODEX_RELAY_CWD=str(work / 'relay'))
        requests = []
        result = dict(pair=index // 2 + 1, arm=arm, gui_actions=0, evaluator_calls=0)
        started = time.monotonic()
        print(f"Probing pair {result['pair']} {arm}", flush=True)
        try:
            with observe_requests(requests.append), request_role('decision_probe_actor'):
                raw = chat(cfg.model, frozen['system'], frozen['users'][arm],
                    history=frozen['history'], max_tokens=cfg.max_tokens,
                    temperature=cfg.primary_temperature if cfg.primary_temperature >= 0 else cfg.temperature,
                    top_p=cfg.top_p, reasoning_effort=cfg.reasoning_effort,
                    reasoning_max_tokens=cfg.reasoning_max_tokens)
            action = parse_turn(raw)
            result.update(status='completed', raw_response=raw,
                          parsed_action_type=type(action).__name__ if action else None,
                          parsed_action=asdict(action) if action else None)
        except Exception as error:
            result.update(status='error', error_type=type(error).__name__, error=str(error))
        finally:
            close()
            result.update(seconds=time.monotonic()-started, requests=requests)
            atomic_json(work / 'response.json', result)
            results.append(result)
            atomic_json(root / 'summary.json', dict(runs=results, complete=len(results)==6,
                gui_actions=0, evaluator_calls=0, skill_installed=False,
                decision_review_pending=True, behavioral_improvement_proven=False))
        print(result['status'], result.get('parsed_action_type'), flush=True)


if __name__ == '__main__':
    main()
