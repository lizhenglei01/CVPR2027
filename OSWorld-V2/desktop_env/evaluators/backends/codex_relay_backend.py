"""Sealed grading through Codex's currently selected provider and login."""
from __future__ import annotations

import asyncio
import base64
import copy
import json
import os
from pathlib import Path
import threading
import tempfile
import uuid

from .base import ModelBackend


def _run(awaitable):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)
    result, errors = [], []
    def worker():
        try:
            result.append(asyncio.run(awaitable))
        except BaseException as exc:
            errors.append(exc)
    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    if errors:
        raise errors[0]
    return result[0]


class CodexRelayEvaluationBackend(ModelBackend):
    def _generate_once(self, prompt, images, *, system=None):
        if os.environ.get('RSIAGENT_CC_SWITCH_ROUTE'):
            from config.cc_switch import assert_active_route
            assert_active_route()
        from experiments.longhorizon_osworld.codex_relay_backend import CodexRelayBackend
        root = Path(os.environ.get('RSIAGENT_CODEX_RELAY_WORKSPACE') or
                    os.environ.get('OSWORLD_EVAL_RELAY_WORKSPACE') or
                    Path.home() / '.cache/osworld-evaluator')
        # Separate process and workspace: sealed grader prompts never enter any
        # Actor/Verifier/user-simulator conversation or their recovery context.
        relay = CodexRelayBackend(
            workspace=root / 'sealed_evaluator', run_id='sealed_eval_' + uuid.uuid4().hex,
            model=self.config.model,
            reasoning_effort=self.config.extra.get('reasoning_effort'),
            disable_host_tools=True, disable_apps=True,
            role_timeout_seconds=float(os.environ.get('OSWORLD_EVAL_RELAY_TIMEOUT', '3600')),
        )
        try:
            result = _run(relay.request(
                role='sealed_evaluator', prompt=(system + '\n\n' if system else '') + prompt,
                image_paths=[Path(path) for path in images],
            ))
            text = str(result.get('text') or '').strip()
            if result.get('status') != 'completed' or not text:
                raise RuntimeError('Codex Relay evaluator did not return a completed text response')
            return text
        finally:
            relay._close_sync()

    def _chat_once(self, messages):
        history = copy.deepcopy(messages)
        with tempfile.TemporaryDirectory(prefix='sealed_eval_images_') as directory:
            images = []
            for message in history:
                content = message.get('content')
                if not isinstance(content, list):
                    continue
                for index, item in enumerate(content):
                    if item.get('type') != 'image_url':
                        continue
                    url = item.get('image_url', {}).get('url', '')
                    header, separator, payload = url.partition(',')
                    if not separator or not header.startswith('data:image/') or ';base64' not in header:
                        raise ValueError('Codex Relay chat requires embedded base64 images')
                    extension = header.split('/')[1].split(';')[0]
                    if extension not in {'png', 'jpeg', 'jpg', 'webp', 'gif'}:
                        raise ValueError('Unsupported evaluator chat image format')
                    path = Path(directory) / f'image_{len(images)}.{extension}'
                    path.write_bytes(base64.b64decode(payload, validate=True))
                    images.append(str(path))
                    content[index] = {'type': 'text', 'text': f'[Attached image {len(images)}]'}
            return self._generate_once(
                'Continue this conversation; preserve the message roles below.\n' +
                json.dumps(history, ensure_ascii=False), images)
