import logging
import io
import json
import os
import platform
import socket
import subprocess
import tarfile
import time
import docker
import psutil
import requests
import uuid
from filelock import FileLock
from pathlib import Path

from desktop_env.providers.base import Provider
from desktop_env.providers.volume import expand_guest_volume, normalize_volume_size

logger = logging.getLogger("desktopenv.providers.docker.DockerProvider")
logger.setLevel(logging.INFO)

WAIT_TIME = 3
RETRY_INTERVAL = 1
LOCK_TIMEOUT = 10


class PortAllocationError(Exception):
    pass


class DockerProvider(Provider):
    def __init__(self, region: str):
        super().__init__(region)
        self.client = docker.from_env()
        self.server_port = None
        self.vnc_port = None
        self.chromium_port = None
        self.vlc_port = None
        self.monitor_port = None
        self.container = None
        self._checkpoint_state_dir: Path | None = None
        self._qmp_socket_dir: Path | None = None
        self._restore_snapshot = ""
        self.environment = {
            "DISK_SIZE": "32G",
            "RAM_SIZE": os.getenv("OSWORLD_DOCKER_RAM_SIZE", "4G"),
            "CPU_CORES": "4",
        }  # Modify if needed

        temp_dir = Path(os.getenv('TEMP') if platform.system() == 'Windows' else '/tmp')
        self.lock_file = temp_dir / "docker_port_allocation.lck"
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)

    def prepare_volume(self, path_to_vm: str, volume_size: int | None, os_type: str):
        requested_size = normalize_volume_size(volume_size)
        if requested_size is None:
            return
        self.volume_size = requested_size
        self.environment["DISK_SIZE"] = f"{requested_size}G"
        logger.info("Configured Docker VM disk size: %s", self.environment["DISK_SIZE"])

    def finalize_volume(
            self,
            path_to_vm: str,
            volume_size: int | None,
            os_type: str,
            controller,
            setup_controller,
            client_password: str,
    ):
        if normalize_volume_size(volume_size) is None:
            return
        expand_guest_volume(
            os_type=os_type,
            controller=controller,
            setup_controller=setup_controller,
            client_password=client_password,
        )

    def _get_used_ports(self):
        """Get all currently used ports (both system and Docker)."""
        # Get system ports
        system_ports = set(conn.laddr.port for conn in psutil.net_connections())
        
        # Get Docker container ports
        docker_ports = set()
        for container in self.client.containers.list():
            ports = container.attrs['NetworkSettings']['Ports']
            if ports:
                for port_mappings in ports.values():
                    if port_mappings:
                        docker_ports.update(int(p['HostPort']) for p in port_mappings)
        
        return system_ports | docker_ports

    def _get_available_port(self, start_port: int) -> int:
        """Find next available port starting from start_port."""
        used_ports = self._get_used_ports()
        port = start_port
        while port < 65354:
            if port not in used_ports:
                return port
            port += 1
        raise PortAllocationError(f"No available ports found starting from {start_port}")

    def _reserve_port_block(self, base_port: int) -> tuple[int, int, int, int]:
        """Reserve one complete host-port block while the startup lock is held.

        A separate base can be supplied per run so concurrent Docker providers
        never fall back to the same default endpoint.  The offsets preserve
        the historical defaults: server=5000, vnc=8006, chromium=9222,
        vlc=8080 when base_port is 5000.
        """
        used_ports = self._get_used_ports()
        offsets = (0, 3006, 4222, 3080)
        ports = []
        for offset in offsets:
            port = base_port + offset
            while port in used_ports:
                port += 1
            ports.append(port)
            used_ports.add(port)
        return tuple(ports)  # type: ignore[return-value]

    def _wait_for_vm_ready(self, timeout: int = 300):
        """Wait for VM to be ready by checking screenshot endpoint."""
        start_time = time.time()
        
        def check_screenshot():
            try:
                response = requests.get(
                    f"http://localhost:{self.server_port}/screenshot",
                    timeout=(10, 10)
                )
                return response.status_code == 200
            except Exception:
                return False

        while time.time() - start_time < timeout:
            if check_screenshot():
                return True
            logger.info("Checking if virtual machine is ready...")
            time.sleep(RETRY_INTERVAL)
        
        raise TimeoutError("VM failed to become ready within timeout period")

    def _wait_for_vm_api(self, timeout: int = 90):
        """Wait for the guest API after snapshot restore without requiring video.

        A restored guest can have a live API but a failed graphical output. The
        screenshot client owns retrying/diagnosing that condition; startup must
        not discard a usable restored VM just because /screenshot is unhealthy.
        """
        start_time = time.time()
        url = f"http://localhost:{self.server_port}/"
        while time.time() - start_time < timeout:
            try:
                response = requests.get(url, timeout=(3, 5))
                if response.status_code < 500:
                    return True
            except Exception:
                pass
            time.sleep(RETRY_INTERVAL)
        raise TimeoutError("VM API did not become reachable after snapshot restore")

    def _monitor_command(self, command: str, timeout: float = 120.0) -> str:
        if self._checkpoint_state_dir is None:
            raise RuntimeError("QEMU checkpoint state directory is not configured")
        request_id = f"osworld-{uuid.uuid4().hex}"
        if self._qmp_socket_dir is None:
            raise RuntimeError("QEMU QMP socket directory is not configured")
        monitor_socket = self._qmp_socket_dir / "qmp.sock"
        if not monitor_socket.exists():
            raise FileNotFoundError(f"QEMU QMP socket is missing: {monitor_socket}")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(10)
            client.connect(str(monitor_socket))
            client.settimeout(timeout)
            stream = client.makefile("rwb")
            greeting = json.loads(stream.readline().decode("utf-8"))
            if not isinstance(greeting, dict) or "QMP" not in greeting:
                raise RuntimeError(f"QEMU did not return a QMP greeting: {greeting!r}")
            stream.write(b'{"execute":"qmp_capabilities","id":"capabilities"}\r\n')
            stream.flush()
            while True:
                response = json.loads(stream.readline().decode("utf-8"))
                if response.get("id") == "capabilities":
                    if "error" in response:
                        raise RuntimeError(f"QMP capability negotiation failed: {response['error']}")
                    break
            request = {
                "execute": "human-monitor-command",
                "arguments": {"command-line": command},
                "id": request_id,
            }
            stream.write(json.dumps(request).encode("utf-8") + b"\r\n")
            stream.flush()
            while True:
                response = json.loads(stream.readline().decode("utf-8"))
                if response.get("id") != request_id:
                    continue
                if "error" in response:
                    raise RuntimeError(f"QMP command failed ({command}): {response['error']}")
                return str(response.get("return") or "")

    def _prepare_checkpoint_scripts(self, state_dir: Path) -> tuple[Path, Path, Path]:
        """Patch image hooks for a persistent disk layer and snapshot-safe CPU."""
        runtime_dir = state_dir / "runtime"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        install_target = runtime_dir / "install.sh"
        proc_target = runtime_dir / "proc.sh"
        boot_target = runtime_dir / "boot.sh"
        if install_target.is_file() and proc_target.is_file() and boot_target.is_file():
            return install_target, proc_target, boot_target
        probe = self.client.containers.create("happysixd/osworld-docker", command=["/bin/true"])
        try:
            scripts = {}
            for source_path in ("/run/install.sh", "/run/proc.sh", "/run/boot.sh"):
                archive, _ = probe.get_archive(source_path)
                contents = b"".join(archive)
                with tarfile.open(fileobj=io.BytesIO(contents), mode="r:*") as bundle:
                    member = next((item for item in bundle.getmembers() if item.isfile()), None)
                    if member is None:
                        raise RuntimeError(f"OSWorld Docker image did not provide {source_path}")
                    stream = bundle.extractfile(member)
                    if stream is None:
                        raise RuntimeError(f"Could not read {source_path} from OSWorld Docker image")
                    scripts[Path(source_path).name] = stream.read().decode("utf-8")
        finally:
            probe.remove(force=True)
        original = 'findBackingFile "qcow2" && qemu-img create -f qcow2 -b /System.qcow2 -F qcow2 /boot.qcow2'
        persistent = (
            'if findBackingFile "qcow2"; then\n'
            '  [ -s "$STORAGE/boot.qcow2" ] || qemu-img create -f qcow2 -b /System.qcow2 -F qcow2 "$STORAGE/boot.qcow2"\n'
            '  ln -sf "$STORAGE/boot.qcow2" /boot.qcow2\n'
            'fi'
        )
        install_source = scripts["install.sh"]
        if install_source.count(original) != 1:
            raise RuntimeError("OSWorld Docker image install.sh changed; refusing unsafe checkpoint patch")
        install_target.write_text(install_source.replace(original, persistent, 1), encoding="utf-8")
        install_target.chmod(0o644)

        proc_source = scripts["proc.sh"]
        replacements = (
            ('if grep -qw "tsc_scale" <<< "$flags"; then', 'if [[ "${OSWORLD_QEMU_CHECKPOINTS:-N}" != [Yy1]* ]] && grep -qw "tsc_scale" <<< "$flags"; then'),
            ('if grep -qw "tsc_scaling" <<< "$vmx"; then', 'if [[ "${OSWORLD_QEMU_CHECKPOINTS:-N}" != [Yy1]* ]] && grep -qw "tsc_scaling" <<< "$vmx"; then'),
        )
        for before, after in replacements:
            if proc_source.count(before) != 1:
                raise RuntimeError("OSWorld Docker image proc.sh changed; refusing unsafe CPU checkpoint patch")
            proc_source = proc_source.replace(before, after, 1)
        proc_target.write_text(proc_source, encoding="utf-8")
        proc_target.chmod(0o644)

        boot_source = scripts["boot.sh"]
        pflash_line = 'BOOT_OPTS+=" -pflash $DEST.rom"'
        readonly_pflash = 'BOOT_OPTS+=" -drive if=pflash,format=raw,unit=0,readonly=on,file=$DEST.rom"'
        if boot_source.count(pflash_line) != 1:
            raise RuntimeError("OSWorld Docker image boot.sh changed; refusing unsafe pflash checkpoint patch")
        boot_target.write_text(boot_source.replace(pflash_line, readonly_pflash, 1), encoding="utf-8")
        boot_target.chmod(0o644)

        return install_target, proc_target, boot_target

    def start_emulator(self, path_to_vm: str, headless: bool, os_type: str):
        vm_image = os.path.abspath(path_to_vm)
        if not os.path.isfile(vm_image) or os.path.getsize(vm_image) == 0:
            raise FileNotFoundError(
                f"Docker VM image must be a non-empty file: {vm_image}"
            )

        # Use a single lock for all port allocation and container startup
        lock = FileLock(str(self.lock_file), timeout=LOCK_TIMEOUT)
        
        try:
            with lock:
                # Allocate all required ports as one reserved block.  Set
                # OSWORLD_DOCKER_PORT_BASE per concurrent run (for example
                # 5000 and 6000) for explicit isolation.
                base_port = int(os.getenv("OSWORLD_DOCKER_PORT_BASE", "5000"))
                (
                    self.server_port,
                    self.vnc_port,
                    self.chromium_port,
                    self.vlc_port,
                ) = self._reserve_port_block(base_port)
                checkpoint_dir = os.getenv("OSWORLD_DOCKER_VM_STATE_DIR", "").strip()
                self._checkpoint_state_dir = Path(checkpoint_dir).expanduser().resolve() if checkpoint_dir else None
                self._restore_snapshot = os.getenv("OSWORLD_DOCKER_RESTORE_SNAPSHOT", "").strip()
                vm_mounts = {
                    vm_image: {"bind": "/System.qcow2", "mode": "ro"}
                }
                if self._checkpoint_state_dir is not None:
                    self._checkpoint_state_dir.mkdir(parents=True, exist_ok=True)
                    # AF_UNIX socket paths are limited to roughly 108 bytes.
                    # Keep the short QMP socket directory under the configured
                    # runs root so task-run writes stay with their artifacts.
                    qmp_root = self._checkpoint_state_dir.parent.parent
                    self._qmp_socket_dir = qmp_root / f".owq-{uuid.uuid4().hex[:10]}"
                    self._qmp_socket_dir.mkdir(mode=0o755)
                    install_script, proc_script, boot_script = self._prepare_checkpoint_scripts(self._checkpoint_state_dir)
                    vm_mounts[str(install_script)] = {"bind": "/run/install.sh", "mode": "ro"}
                    vm_mounts[str(proc_script)] = {"bind": "/run/proc.sh", "mode": "ro"}
                    vm_mounts[str(boot_script)] = {"bind": "/run/boot.sh", "mode": "ro"}
                    vm_mounts[str(self._checkpoint_state_dir)] = {"bind": "/storage", "mode": "rw"}
                    vm_mounts[str(self._qmp_socket_dir)] = {"bind": "/qmp", "mode": "rw"}

                # Start container while still holding the lock
                # Check if KVM is available
                devices = []
                if os.path.exists("/dev/kvm"):
                    devices.append("/dev/kvm")
                    logger.info("KVM device found, using hardware acceleration")
                else:
                    self.environment["KVM"] = "N"
                    logger.warning("KVM device not found, running without hardware acceleration (will be slower)")

                run_id = os.getenv("OSWORLD_DOCKER_RUN_ID", uuid.uuid4().hex[:12])
                container_name = f"osworld-{run_id}"
                container_environment = dict(self.environment)
                ram_check = os.getenv("OSWORLD_DOCKER_RAM_CHECK", "N")
                if ram_check is not None:
                    normalized_ram_check = ram_check.strip().upper()
                    if normalized_ram_check not in {"Y", "N"}:
                        raise ValueError("OSWORLD_DOCKER_RAM_CHECK must be Y or N")
                    container_environment["RAM_CHECK"] = normalized_ram_check
                # happysixd/osworld-docker requires an explicit boot disk.
                # The qcow2 is mounted read-only below; keep the image path
                # generic so this works for every OSWorld task and VM image.
                container_environment["BOOT"] = "/System.qcow2"
                if self._checkpoint_state_dir is not None:
                    # QEMU VM snapshots require every writable virtual disk to
                    # support internal snapshots; the image defaults this
                    # auxiliary disk to raw unless DISK_FMT is explicit.
                    container_environment["DISK_FMT"] = "qcow2"
                    # Leave headroom for the host when another OSWorld VM is
                    # already running; the default 4 GiB can make QEMU refuse
                    # startup on a 16 GiB workstation under concurrent load.
                    container_environment["RAM_SIZE"] = os.getenv(
                        "OSWORLD_CHECKPOINT_RAM_SIZE", "3G"
                    )
                    container_environment["CPU_MODEL"] = "host"
                    container_environment["OSWORLD_QEMU_CHECKPOINTS"] = "Y"
                    container_environment["ARGUMENTS"] = "-qmp unix:/qmp/qmp.sock,server=on,wait=off"
                self.container = self.client.containers.run(
                    "happysixd/osworld-docker",
                    environment=container_environment,
                    cap_add=["NET_ADMIN"],
                    devices=devices,
                    volumes=vm_mounts,
                    ports={
                        8006: self.vnc_port,
                        5000: self.server_port,
                        9222: self.chromium_port,
                        8080: self.vlc_port,
                    },
                    detach=True,
                    name=container_name,
                )

            logger.info(f"Started container with ports - VNC: {self.vnc_port}, "
                       f"Server: {self.server_port}, Chrome: {self.chromium_port}, VLC: {self.vlc_port}")

            # Wait for VM to be ready
            self._wait_for_vm_ready()
            if self._checkpoint_state_dir is not None:
                assert self._qmp_socket_dir is not None
                qmp_socket = self._qmp_socket_dir / "qmp.sock"
                for _ in range(30):
                    if qmp_socket.exists():
                        break
                    time.sleep(0.1)
                if not qmp_socket.exists():
                    raise RuntimeError("QEMU did not create the configured QMP socket")
                chmod = self.container.exec_run(["chmod", "0666", "/qmp/qmp.sock"])
                if chmod.exit_code != 0:
                    raise RuntimeError("Could not grant the host process access to the QEMU QMP socket")
            if self._restore_snapshot:
                self._monitor_command(f"loadvm {self._restore_snapshot}", timeout=180.0)
                self._wait_for_vm_api(timeout=90)

        except Exception as e:
            # Clean up if anything goes wrong
            if self.container:
                try:
                    try:
                        logs = self.container.logs(tail=80).decode("utf-8", errors="replace")
                        if logs:
                            logger.error("QEMU Docker startup/checkpoint diagnostics:\n%s", logs[-8000:])
                    except Exception:
                        pass
                    self.container.stop()
                    self.container.remove()
                except:
                    pass
            self._cleanup_qmp_socket()
            raise e

    def _cleanup_qmp_socket(self) -> None:
        socket_dir = self._qmp_socket_dir
        self._qmp_socket_dir = None
        if socket_dir is None:
            return
        is_legacy_temp = socket_dir.parent == Path("/tmp") and socket_dir.name.startswith("owq-")
        is_run_local = socket_dir.parent.name == "runs" and socket_dir.name.startswith(".owq-")
        if not (is_legacy_temp or is_run_local):
            return
        try:
            socket_path = socket_dir / "qmp.sock"
            if socket_path.exists() or socket_path.is_socket():
                socket_path.unlink()
            socket_dir.rmdir()
        except OSError as exc:
            logger.warning("Could not clean temporary QMP socket directory %s: %s", socket_dir, exc)

    def get_ip_address(self, path_to_vm: str) -> str:
        if not all([self.server_port, self.chromium_port, self.vnc_port, self.vlc_port]):
            raise RuntimeError("VM not started - ports not allocated")
        return f"localhost:{self.server_port}:{self.chromium_port}:{self.vnc_port}:{self.vlc_port}"

    def save_state(self, path_to_vm: str, snapshot_name: str):
        if self._checkpoint_state_dir is None:
            raise NotImplementedError("Enable OSWORLD_DOCKER_VM_STATE_DIR to use Docker/QEMU round checkpoints")
        name = str(snapshot_name or "").strip()
        if not name or any(char.isspace() for char in name):
            raise ValueError("snapshot_name must be a non-empty token")
        save_output = self._monitor_command(f"savevm {name}", timeout=600.0)
        snapshots = self._monitor_command("info snapshots", timeout=30.0)
        if name not in snapshots:
            raise RuntimeError(
                f"QEMU did not list the saved snapshot {name!r}; savevm returned: {save_output!r}; "
                f"info snapshots returned: {snapshots!r}"
            )
        return {"snapshot_name": name, "save_output": save_output, "monitor_output": snapshots}

    def revert_to_snapshot(self, path_to_vm: str, snapshot_name: str):
        if self._checkpoint_state_dir is None:
            raise NotImplementedError("Enable OSWORLD_DOCKER_VM_STATE_DIR to restore Docker/QEMU snapshots")
        output = self._monitor_command(f"loadvm {snapshot_name}", timeout=180.0)
        if str(output).lstrip().startswith("Error:"):
            raise RuntimeError(f"Could not restore Docker/QEMU snapshot {snapshot_name!r}: {output}")
        # DesktopEnv interprets this return value as a VM image path. HMP output
        # is diagnostic text; the existing image path remains the same on loadvm.
        return path_to_vm

    def stop_emulator(self, path_to_vm: str, region=None, *args, **kwargs):
        # Note: region parameter is ignored for Docker provider
        # but kept for interface consistency with other providers
        if self.container:
            logger.info("Stopping VM...")
            try:
                self.container.stop()
                self.container.remove()
                time.sleep(WAIT_TIME)
            except Exception as e:
                logger.error(f"Error stopping container: {e}")
            finally:
                self.container = None
                self.server_port = None
                self.vnc_port = None
                self.chromium_port = None
                self.vlc_port = None
                self.monitor_port = None
                self._cleanup_qmp_socket()
