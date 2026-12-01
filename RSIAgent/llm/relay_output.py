"""Persist visible relay text and fail closed on an optional host character cap."""
import json
from pathlib import Path
import time


class RelayOutputLimitExceeded(RuntimeError):
    pass


class OutputRecorder:
    def __init__(self, path, char_limit=0):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.char_limit = int(char_limit)
        if self.char_limit < 0:
            raise ValueError('Relay output character limit must be nonnegative')
        self.characters = 0
        self.item_characters = {}
        self.limit_error = None

    def write(self, record):
        # Close each append so an outer worker termination retains prior deltas.
        with self.path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps({'ts': time.time(), **record}, ensure_ascii=False) + '\n')

    def observe(self, direction, message):
        method = message.get('method')
        params = message.get('params') or {}
        if direction == 'out' and method == 'turn/start':
            self.characters = 0
            self.item_characters = {}
            self.write({'event': 'turn_start', 'char_limit': self.char_limit})
            return
        if direction != 'in':
            return
        record = {'event': method, 'thread_id': params.get('threadId'),
                  'turn_id': params.get('turnId')}
        if method == 'item/agentMessage/delta':
            delta = str(params.get('delta') or '')
            item = params.get('itemId')
            self.characters += len(delta)
            self.item_characters[item] = self.item_characters.get(item, 0) + len(delta)
            record.update(item_id=item, delta=delta, characters=self.characters)
        elif method == 'item/completed' and (params.get('item') or {}).get('type') == 'agentMessage':
            item = params['item']
            text = str(item.get('text') or '')
            streamed = self.item_characters.get(item.get('id'), 0)
            self.characters += max(0, len(text) - streamed)
            self.item_characters[item.get('id')] = max(streamed, len(text))
            record.update(item_id=item.get('id'), text=text, characters=self.characters)
        elif method == 'turn/completed':
            record['status'] = (params.get('turn') or {}).get('status')
        elif method == 'error':
            record['error'] = params.get('error')
        else:
            return
        self.write(record)
        if self.char_limit and self.characters > self.char_limit:
            self.write({'event': 'output_limit_exceeded', 'characters': self.characters,
                        'char_limit': self.char_limit, 'complete': False})
            self.limit_error = RelayOutputLimitExceeded(
                f'Relay visible output exceeded host limit of {self.char_limit} characters; '
                f'partial stream saved to {self.path}. No complete result is available.')
            raise self.limit_error


def attach_output_recorder(backend, path, char_limit=0):
    recorder = OutputRecorder(path, char_limit)
    original = backend._log_protocol

    def log(direction, message):
        original(direction, message)
        recorder.observe(direction, message)

    backend._log_protocol = log
    # Some relay revisions wrap all exceptions as retryable transport errors.
    # Restore our local terminal error outside that wrapper, before its retry loop.
    original_request = backend._request_sync

    def request(*args, **kwargs):
        recorder.limit_error = None
        try:
            return original_request(*args, **kwargs)
        except Exception as error:
            if recorder.limit_error is not None:
                raise recorder.limit_error from error
            raise

    backend._request_sync = request
    return recorder
