"""Provision and verify a separate CAD VM image before starting Agents."""
import argparse
import json
import logging
import os
from pathlib import Path
import subprocess
import time

import docker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-image', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--guest-proxy', required=True)
    parser.add_argument('--port', type=int, default=25000)
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    image = root / 'osworld-v2-ubuntu-x86.qcow2'
    if image.exists():
        raise RuntimeError('Prepared image already exists; refusing to overwrite it')
    client = docker.from_env()
    if sum(c.name.startswith('osworld-') for c in client.containers.list()) >= 4:
        raise RuntimeError('No free VM slot for CAD environment preparation')
    os.environ.update({
        'OSWORLD_DOCKER_VM_STATE_DIR': str(root / 'state'),
        'OSWORLD_DOCKER_PORT_BASE': str(args.port),
        'OSWORLD_DOCKER_RUN_ID': 'rsi-cad-preparation-' + str(os.getpid()),
        'OSWORLD_DOCKER_RAM_SIZE': '2048M',
        'OSWORLD_DOCKER_RAM_CHECK': 'N',
        'RSIAGENT_GUEST_APT_PROXY': args.guest_proxy,
    })
    os.environ.pop('OSWORLD_DOCKER_RESTORE_SNAPSHOT', None)
    from desktop_env.desktop_env import DesktopEnv
    from benchmarks.osworld.cad_environment import ensure_freecad

    env = DesktopEnv(provider_name='docker', path_to_vm=str(args.base_image.resolve()),
                     headless=True, action_space='pyautogui', os_type='Ubuntu',
                     require_a11y_tree=False, cache_dir=str(root / 'cache'),
                     volume_size=60)
    try:
        result = ensure_freecad(env, install=True)
        # Flush the guest before stopping QEMU and exporting the persistent overlay.
        from benchmarks.osworld.cad_environment import _execute
        _execute(env, 'sync')
        (root / 'preflight.json').write_text(json.dumps({
            'at': time.time(), 'base_image': str(args.base_image.resolve()),
            'status': 'passed', 'native_step_roundtrip': result,
        }, indent=2) + '\n')
    finally:
        env.close()
    overlay = root / 'state/boot.qcow2'
    if not overlay.is_file():
        raise RuntimeError('Persistent preparation disk was not found')
    # The overlay refers to /System.qcow2 inside its former Docker container.
    subprocess.run(['qemu-img', 'rebase', '-u', '-f', 'qcow2', '-F', 'qcow2',
                    '-b', str(args.base_image.resolve()), str(overlay)], check=True)
    partial = image.with_suffix('.partial.qcow2')
    subprocess.run(['qemu-img', 'convert', '-f', 'qcow2', '-O', 'qcow2',
                    str(overlay), str(partial)], check=True)
    subprocess.run(['qemu-img', 'check', str(partial)], check=True)
    partial.replace(image)
    logging.info('Prepared independent CAD image: %s', image)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')
    main()
