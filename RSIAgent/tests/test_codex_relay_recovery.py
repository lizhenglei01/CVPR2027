"""A surviving app-server process must not hide a panicked worker or lose context."""
import asyncio
import importlib.util
import selectors
import subprocess
import sys
import time

import pytest
from llm import codex_relay


def relay_module():
    spec = importlib.util.spec_from_file_location('relay_under_test', codex_relay._relay_path())
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_panicked_worker_is_detected_while_process_and_pipe_remain_alive(tmp_path):
    module = relay_module()
    backend = module.CodexRelayBackend(workspace=tmp_path, run_id='test')
    proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], stdout=subprocess.PIPE)
    backend._process = proc
    backend._selector = selectors.DefaultSelector()
    backend._selector.register(proc.stdout, selectors.EVENT_READ)
    backend._stderr_path.write_text("thread 'tokio-rt-worker' panicked at core/src/util.rs:83:9:\nOutputTextDelta without active item\n")
    started = time.monotonic()
    try:
        with pytest.raises(module.CodexRelayError, match='worker panicked'):
            backend._read_message(20)
        assert proc.poll() is None
        assert time.monotonic() - started < 2
    finally:
        backend._reset_server()


def test_previous_process_panic_does_not_poison_new_generation(tmp_path):
    module = relay_module()
    backend = module.CodexRelayBackend(workspace=tmp_path, run_id='test')
    backend._stderr_path.write_text('old worker panicked at old.rs:1\n')
    backend._stderr_start_offset = backend._stderr_path.stat().st_size
    backend._check_server_health()
    with backend._stderr_path.open('a') as handle:
        handle.write('new worker panicked at core/src/util.rs:83:9\n')
    with pytest.raises(module.CodexRelayError, match='worker panicked'):
        backend._check_server_health()


def test_retry_and_other_roles_receive_full_context_after_server_restart(tmp_path):
    module = relay_module()
    backend = module.CodexRelayBackend(workspace=tmp_path, run_id='test')
    backend._threads['actor'] = 'old-actor'
    backend._threads['verifier'] = 'old-verifier'
    requests = []
    failures = [True]
    backend._ensure_server = lambda _: None
    backend._ensure_role_thread = lambda role, _: backend._threads.setdefault(role, 'new-' + role)

    def send(method, params, timeout):
        requests.append(params)
        return {'turn': {'id': 'turn-test'}}

    def read(*args):
        if failures.pop() if failures else False:
            raise module.CodexRelayError('worker panicked')
        return '{"ok":true}', True, 1

    backend._request = send
    backend._read_turn = read
    result = asyncio.run(backend.request(role='actor', prompt='latest actor delta',
                                        recovery_prompt='complete actor history',
                                        recovery_image_paths=[tmp_path / 'old-image.png']))
    assert result['status'] == 'completed'
    assert [r['input'][0]['text'] for r in requests] == ['latest actor delta', 'complete actor history']
    asyncio.run(backend.request(role='verifier', prompt='latest verifier delta',
                               recovery_prompt='complete verifier history'))
    assert requests[-1]['input'][0]['text'] == 'complete verifier history'
    backend._reset_server()


def test_rsia_chat_keeps_previous_observation_images_in_recovery_payload(monkeypatch, tmp_path):
    class FakeBackend:
        def __init__(self):
            self.requests = []

        async def request(self, **kwargs):
            self.requests.append({'prompt': kwargs['prompt'],
                                  'recovery_prompt': kwargs['recovery_prompt'],
                                  'recovery_images': [p.read_bytes() for p in kwargs['recovery_image_paths']]})
            return {'status': 'completed', 'text': '{"ok":true}'}

        async def rotate_role_session(self, role):
            pass

    fake = FakeBackend()
    monkeypatch.setattr(codex_relay, '_get_backend', lambda: fake)
    monkeypatch.setattr(codex_relay, '_states', {})
    previous_image = b'\x89PNG\r\n\x1a\nprevious observation'
    first = codex_relay.chat(model='test', system='role prompt', user='inspect this', image=previous_image)
    from llm.client import durable_user_message
    history = [durable_user_message('inspect this', previous_image), {'role': 'assistant', 'content': first}]
    codex_relay.chat(model='test', system='role prompt', user='continue', history=history, json_object=True)
    second = fake.requests[-1]
    assert 'inspect this' not in second['prompt']
    assert 'role prompt' in second['recovery_prompt']
    assert 'inspect this' in second['recovery_prompt']
    assert 'continue' in second['recovery_prompt']
    assert second['recovery_images'] == [previous_image]
    assert second['recovery_prompt'].endswith('Return one valid JSON object only.')


def test_retry_notifications_keep_waiting_for_the_same_turn(tmp_path):
    module = relay_module()
    backend = module.CodexRelayBackend(workspace=tmp_path, run_id='test')
    events = iter([
        {'method': 'item/agentMessage/delta', 'params': {'threadId': 'thread', 'turnId': 'turn', 'delta': 'partial'}},
        {'method': 'error', 'params': {'threadId': 'thread', 'turnId': 'turn', 'willRetry': True,
                                      'error': {'message': 'Reconnecting... 1/5'}}},
        {'method': 'error', 'params': {'threadId': 'thread', 'turnId': 'turn', 'willRetry': True,
                                      'error': {'message': 'Reconnecting... 2/5'}}},
        {'method': 'item/completed', 'params': {'threadId': 'thread', 'turnId': 'turn',
                                               'item': {'type': 'agentMessage', 'text': '{"ok":true}'}}},
        {'method': 'turn/completed', 'params': {'threadId': 'thread', 'turnId': 'turn',
                                               'turn': {'status': 'completed'}}},
    ])
    backend._read_message = lambda _: next(events)
    resets = []
    backend._reset_server = lambda: resets.append(True)
    text, completed, _ = backend._read_turn('thread', 'turn', 1)
    assert text == '{"ok":true}' and completed
    assert not resets


def test_exhausted_capacity_errors_wait_beyond_the_old_two_attempt_limit(monkeypatch, tmp_path):
    module = relay_module()
    backend = module.CodexRelayBackend(workspace=tmp_path, run_id='test', wait_on_transient_errors=True)
    calls, delays = [], []

    def request(*args):
        calls.append(args)
        if len(calls) <= 6:
            raise module.CodexRelayTransientError('Concurrency limit exceeded for user, please retry later')
        return {'status': 'completed', 'text': '{"ok":true}'}

    async def sleep(delay):
        delays.append(delay)

    backend._request_sync = request
    monkeypatch.setattr(module.asyncio, 'sleep', sleep)
    result = asyncio.run(backend.request(role='actor', prompt='delta', recovery_prompt='full history'))
    assert result['status'] == 'completed'
    assert len(calls) == 7
    assert delays == [5, 10, 20, 40, 60, 60]
    assert all(call[-2] == 'full history' for call in calls)


@pytest.mark.parametrize('terminal_event', ['error', 'turn/completed'])
def test_terminal_capacity_failure_is_retryable(tmp_path, terminal_event):
    module = relay_module()
    backend = module.CodexRelayBackend(workspace=tmp_path, run_id='test')
    error = {'message': 'Concurrency limit exceeded for user, please retry later',
             'codexErrorInfo': {'responseStreamDisconnected': {'httpStatusCode': None}}}
    params = {'threadId': 'thread', 'turnId': 'turn'}
    if terminal_event == 'error':
        params.update(willRetry=False, error=error)
    else:
        params['turn'] = {'status': 'failed', 'error': error}
    backend._read_message = lambda _: {'method': terminal_event, 'params': params}
    with pytest.raises(module.CodexRelayTransientError, match='Concurrency limit exceeded'):
        backend._read_turn('thread', 'turn', 1)


def test_configuration_failure_still_raises_instead_of_waiting(tmp_path):
    module = relay_module()
    backend = module.CodexRelayBackend(workspace=tmp_path, run_id='test', wait_on_transient_errors=True)
    backend._read_message = lambda _: {'method': 'error', 'params': {
        'threadId': 'thread', 'turnId': 'turn', 'willRetry': False,
        'error': {'message': 'Invalid API key', 'codexErrorInfo': {'httpConnectionFailed': {'httpStatusCode': 401}}},
    }}
    # Authentication/configuration errors must not become endless capacity retries.
    with pytest.raises(module.CodexRelayError, match='Invalid API key') as raised:
        backend._read_turn('thread', 'turn', 1)
    assert not isinstance(raised.value, module.CodexRelayTransientError)


def test_waiting_for_capacity_can_still_be_cancelled(monkeypatch, tmp_path):
    module = relay_module()
    backend = module.CodexRelayBackend(workspace=tmp_path, run_id='test', wait_on_transient_errors=True)
    aborted = []
    backend._abort_process = lambda: aborted.append(True)

    def unavailable(*args):
        raise module.CodexRelayTransientError('Concurrency limit exceeded')

    backend._request_sync = unavailable

    async def scenario():
        waiting = asyncio.Event()

        async def sleep(delay):
            waiting.set()
            await asyncio.Future()

        monkeypatch.setattr(module.asyncio, 'sleep', sleep)
        task = asyncio.create_task(backend.request(role='actor', prompt='request'))
        await asyncio.wait_for(waiting.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert aborted == [True]


def test_rsia_backend_enables_waiting_for_transient_errors(monkeypatch, tmp_path):
    options = {}

    def factory(**kwargs):
        options.update(kwargs)
        return object()

    monkeypatch.setattr(codex_relay, '_backend', None)
    monkeypatch.setattr(codex_relay, '_load_backend_class', lambda: factory)
    monkeypatch.setenv('RSIAGENT_CODEX_RELAY_WORKSPACE', str(tmp_path))
    assert codex_relay._get_backend() is not None
    assert options['wait_on_transient_errors'] is True
