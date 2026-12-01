"""Bounded, same-run observations for shadow requirement review.

These records are chronology and investigation leads. A tool output from an
intermediate iteration is never treated as the final submitted artifact.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import json
import re


MAX_OBSERVATIONS = 12
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_EXCERPT_CHARS = 4000
KINDS = {'actor_action', 'actor_tool_output', 'verifier_tool_output',
         'verifier_claim', 'terminal_observation'}


def read_run_observations(run: Path, rows: list[dict]) -> list[dict]:
    """Read explicitly selected history excerpts, anchored to archived bytes.

    A caller supplies the expected hash and an exact quote to avoid broad or
    accidental ingestion of an entire trajectory. Paths must stay under the
    selected run. Only an attested direct tool output in the last verifier
    record can become terminal-state evidence; other records remain leads.
    """
    run = run.resolve(strict=True)
    final_iter = max((int(p.name[5:]) for p in run.glob('iter_*')
                      if p.is_dir() and p.name[5:].isdigit()), default=-1)
    if len(rows) > MAX_OBSERVATIONS:
        raise ValueError('Too many run observations')
    result = []
    for row in rows:
        if not isinstance(row, dict) or row.get('kind') not in KINDS:
            raise ValueError('Invalid observation kind')
        relative = row.get('path')
        anchor = row.get('quote')
        expected_hash = row.get('sha256')
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
            raise ValueError('Observation path must be relative to the selected run')
        if not isinstance(anchor, str) or not anchor.strip() or len(anchor) > 1000:
            raise ValueError('Observation requires a bounded exact quote')
        if not isinstance(expected_hash, str) or not re.fullmatch(r'[0-9a-f]{64}', expected_hash):
            raise ValueError('Observation requires a SHA-256 hash')
        path = (run / relative).resolve(strict=True)
        if not path.is_relative_to(run) or not path.is_file():
            raise ValueError('Observation is outside the selected run')
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError('Observation exceeds read limit')
        match = re.search(r'(?:^|/)iter_(\d+)/(?:trace\.txt|turn\.txt|verify2\.json)$',
                          relative)
        verifier_match = re.search(r'(?:^|/)verifier_agent/.*/iter_(\d+)/trace\.txt$',
                                   relative)
        if match is None and verifier_match is None:
            raise ValueError('Observation must be an archived iteration record')
        if row['kind'] == 'actor_action' and not relative.endswith('/turn.txt'):
            raise ValueError('Actor action must come from a turn record')
        if row['kind'] in {'actor_tool_output', 'terminal_observation'} and not (
                relative.endswith('/trace.txt') or relative.endswith('/verify2.json')):
            raise ValueError('Tool or terminal observation requires tool output')
        if row['kind'] in {'verifier_tool_output', 'verifier_claim'} and not (
                'verifier_agent/' in relative or relative.endswith('/verify2.json')):
            raise ValueError('Verifier observation requires a verifier record')
        payload = path.read_bytes()
        digest = sha256(payload).hexdigest()
        if digest != expected_hash:
            raise ValueError('Observation hash does not match archived record')
        iteration = int((verifier_match or match).group(1))
        content = payload.decode('utf-8', 'replace')
        terminal = False
        if row['kind'] == 'verifier_tool_output' and row.get('terminal_state_attested') is True:
            state_key = row.get('state_key')
            probe_quote = row.get('probe_quote')
            if (path.name != 'verify2.json' or path.parent.parent != run
                    or iteration != final_iter or not isinstance(state_key, str)
                    or not state_key or not row.get('scope')
                    or not isinstance(probe_quote, str) or not probe_quote):
                raise ValueError('Terminal observation lacks final verifier provenance')
            transcript = json.loads(content).get('transcript', [])
            direct_outputs = []
            for index, message in enumerate(transcript):
                if (not isinstance(message, dict) or message.get('role') != 'user'
                        or not isinstance(message.get('content'), str)
                        or not message['content'].startswith('PROGRAM OUTPUT (exit 0')
                        or state_key not in message['content']):
                    continue
                preceding = transcript[index - 1] if index > 0 else {}
                if (not isinstance(preceding, dict)
                        or preceding.get('role') != 'assistant'
                        or probe_quote not in str(preceding.get('content', ''))):
                    continue
                direct_outputs.append(message['content'])
            if not direct_outputs:
                raise ValueError('Terminal state key lacks a successful direct probe')
            content = direct_outputs[-1]
            terminal = True
        position = content.find(anchor)
        if position < 0:
            raise ValueError('Observation quote is absent from archived record')
        start = max(0, position - 1200)
        end = min(len(content), position + len(anchor) + 2400)
        excerpt = content[start:end][:MAX_EXCERPT_CHARS]
        result.append({
            'kind': row['kind'], 'path': str(path), 'run_id': run.name,
            'iteration': iteration,
            'sha256': digest, 'quote': anchor, 'excerpt': excerpt,
            'scope': row.get('scope', 'selected_history_excerpt'),
            'provenance': row.get('provenance', 'archived_run_record'),
            'state_key': row.get('state_key', ''),
            'is_final_state_proof': terminal,
            'is_final_verifier_claim': (
                row['kind'] == 'verifier_claim' and path.name == 'verify2.json'
                and path.parent.parent == run and iteration == final_iter),
        })
    return result
