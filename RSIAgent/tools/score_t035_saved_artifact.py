#!/usr/bin/env python3
"""Call the unchanged T035 evaluator on an already saved local workbook.

The local controller supplies bytes instead of downloading from a guest. The
evaluator's best-effort desktop save is explicitly unavailable; its extraction,
model prompt, matching and arithmetic are unchanged. No VM or Actor is used.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent/'OSWorld-V2')]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('artifact', type=Path)
    args = parser.parse_args()
    artifact = args.artifact.resolve(strict=True)
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    out = artifact.parent / ('offline_scoring_' + stamp)
    out.mkdir()
    empty = out / 'empty_context'
    empty.mkdir()
    os.environ.update(OSWORLD_FILE_BASE_URL=str(ROOT.parent/'osworld_v2_assets'),
        WEBSITE_HOST_SUFFIX='site.hku.icu',
        CODEX_RELAY_CWD=str(empty), RSIAGENT_CODEX_RELAY_WORKSPACE=str(out/'relay'),
        RSIAGENT_RUN_ID='t035_saved_artifact_' + stamp,
        CODEX_RELAY_APP_SERVER_BINARY=str(ROOT/'runtime_runs/t024_official_smoke_20261014/current_app_server.sh'),
        OSWORLD_EVAL_SAVE_RAW_DIR=str(out/'scoring_raw'))
    from benchmarks.osworld.runtime import _install_paths
    _install_paths()
    from config.cc_switch import configure_runtime
    from config.settings import load
    from desktop_env.evaluators.model_client import evaluate_with_model_guard
    from evaluation_examples.task_class.task_035 import Task035
    from llm.codex_relay import close
    _, route = configure_runtime(load(str(ROOT/'config/osworld/mam_codex_relay_online.yaml')))
    assert route['model'] == 'gpt-6.1-sol' and route['kind'] in ('official_api', 'official_chatgpt'), route
    protected = [ROOT.parent/'OSWorld-V2/evaluation_examples/task_class/task_035.py',
                 ROOT.parent/'OSWorld-V2/desktop_env/evaluators/model_client.py', artifact]
    hashes = {str(p): sha(p) for p in protected}
    record = {'status': 'scoring', 'mode': 'offline_saved_artifact',
        'artifact': str(artifact), 'artifact_sha256': sha(artifact),
        'model': route['model'], 'provider_kind': route['kind'],
        'actor_calls': 0, 'attribution_calls': 0, 'vm_used': False,
        'desktop_presave_skipped': True, 'score': None,
        'official_scoring_logic_modified': False, 'protected_hashes_before': hashes}
    def save():
        (out/'result.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    save()
    def local_file(path):
        if path != '/home/user/Desktop/purchase_order_form.xlsx':
            raise ValueError('Unexpected guest path in offline evaluator: ' + path)
        return artifact.read_bytes()
    def no_desktop(*args, **kwargs):
        raise RuntimeError('Offline input is already persisted; desktop pre-save is not applicable')
    env = SimpleNamespace(controller=SimpleNamespace(get_file=local_file),
        setup_controller=SimpleNamespace(setup=no_desktop),
        cache_dir=str(out/'cache'), enable_proxy=False)
    started = time.monotonic()
    print(json.dumps({'status': 'official_scoring_started', 'model': route['model'],
                      'result': str(out/'result.json')}, ensure_ascii=False), flush=True)
    try:
        score = evaluate_with_model_guard(lambda: Task035().evaluate(env))
        record.update(status='scored', score=score, elapsed_seconds=time.monotonic()-started,
                      protected_files_unchanged=all(sha(Path(p)) == h for p, h in hashes.items()))
        assert record['protected_files_unchanged']
        save()
        print(json.dumps({'status':'scored', 'score':score, 'result':str(out/'result.json')}, ensure_ascii=False), flush=True)
    except BaseException as error:
        record.update(status='scoring_error', elapsed_seconds=time.monotonic()-started,
                      error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
        save()
        raise
    finally:
        close()


if __name__ == '__main__':
    main()
