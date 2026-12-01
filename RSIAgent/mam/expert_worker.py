"""One isolated model request for the opt-in attribution experiment."""
import json
import sys
import time
from types import SimpleNamespace


def main():
    from llm.usage import observe_requests
    from mam.adapters import ModelAdapter

    request = json.load(sys.stdin)
    records = []
    started = time.monotonic()

    class ParentChargedBudget:
        def charge_call(self):
            pass  # The parent reserves this request against the shared run budget.

    class OneRequestAdapter(ModelAdapter):
        def chat(self, messages, **kwargs):
            kwargs['max_tokens'] = 4800
            return super().chat(messages, **kwargs)

    adapter = OneRequestAdapter(
        request['model'], SimpleNamespace(reasoning_effort=request['reasoning_effort']),
        ParentChargedBudget())
    result = {'expert_id': request['expert_id'], 'usage': records}
    try:
        with observe_requests(records.append):
            result['output'] = adapter.json(
                request['system'], request['data'], 'mam_expert_' + request['expert_id'])
        result['status'] = 'completed'
    except Exception as error:
        result.update(status='error', error_type=type(error).__name__, error=str(error))
        if hasattr(error, 'raw_response'):
            result['raw_response'] = error.raw_response
    finally:
        # Close this worker's private relay before returning. The old shared
        # relay implementation and the parent's sessions are not changed.
        relay = sys.modules.get('llm.codex_relay')
        if relay is not None:
            relay.close()
    result['seconds'] = time.monotonic() - started
    json.dump(result, sys.stdout, ensure_ascii=False)


if __name__ == '__main__':
    main()
