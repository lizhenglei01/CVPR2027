from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from lh_harness.environment.local import LocalEnvironment


class OSWorldEnvironmentBridge(LocalEnvironment):
    """把现有 OSWorld VM 的截图接入官方 Environment 协议。

    LongHorizon 的账本、Manager 和 Auditor 不在这里重写；这里只提供
    官方协议所需的环境边界。命令和提示文件仍在本次实验自己的目录中运行。
    """

    def __init__(self, desktop_env, staging_dir: str) -> None:
        super().__init__(tmp_dir=staging_dir)
        self.desktop_env = desktop_env
        self._evidence_dir = Path(staging_dir).resolve().parent / "workspace" / "action_evidence"
        self._auditor_snapshot_dir = self._evidence_dir / "auditor_snapshots"

    def _screenshot_provider_state(self) -> dict[str, object]:
        provider = getattr(self.desktop_env, "provider", None)
        container = getattr(provider, "container", None)
        if container is None:
            return {
                "provider": getattr(self.desktop_env, "provider_name", "unknown"),
                "container_status": "unavailable",
                "checked_at": datetime.now(timezone.utc).isoformat(),
            }
        try:
            container.reload()
            status = str(getattr(container, "status", "unknown"))
            name = str(getattr(container, "name", ""))
            return {
                "provider": "docker",
                "container_name": name,
                "container_status": status,
                "checked_at": datetime.now(timezone.utc).isoformat(),
            }
        except Exception as exc:  # noqa: BLE001 - diagnostics must not mask capture failure
            return {
                "provider": "docker",
                "container_status": "status_check_failed",
                "status_error": f"{type(exc).__name__}: {exc}",
                "checked_at": datetime.now(timezone.utc).isoformat(),
            }

    def _record_screenshot_recovery(self, event: dict[str, object]) -> None:
        try:
            self._evidence_dir.mkdir(parents=True, exist_ok=True)
            with (self._evidence_dir / "screenshot_recovery.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError:
            # A diagnostic write failure must not turn a recovered screenshot
            # into a task failure.
            pass

    def _checkpoint_activity(self) -> dict[str, object]:
        policy_path = self._evidence_dir.parent.parent / "checkpoint_policy.jsonl"
        if not policy_path.is_file():
            return {"status": "not_recorded"}
        last_event: dict[str, object] | None = None
        try:
            for line in policy_path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict):
                    last_event = event
        except OSError as exc:
            return {"status": "read_error", "error": f"{type(exc).__name__}: {exc}"}
        if last_event is None:
            return {"status": "no_events"}
        phase = str(last_event.get("phase") or "")
        if phase == "save_started":
            status = "saving"
        elif phase == "save_completed":
            status = "saved"
        elif phase == "save_failed":
            status = "failed"
        elif last_event.get("action") == "skip":
            status = "skipped"
        else:
            status = "unknown"
        return {
            "status": status,
            "round_index": last_event.get("round_index"),
            "event_at": last_event.get("event_at"),
            "elapsed_seconds": last_event.get("elapsed_seconds"),
            "error": last_event.get("error"),
        }

    @staticmethod
    def _probe_endpoint(url: str, *, capture_image: bool) -> tuple[dict[str, object], bytes | None]:
        """Probe the guest API separately from the normal screenshot retry loop."""
        started = time.monotonic()
        record: dict[str, object] = {
            "url": url,
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            response = requests.get(
                url,
                timeout=(2, 4),
                headers={"Cache-Control": "no-cache", "Pragma": "no-cache"},
            )
            record["http_status"] = response.status_code
            record["content_type"] = response.headers.get("Content-Type", "")
            record["byte_length"] = len(response.content)
            if not capture_image and response.status_code < 500:
                record["result"] = "reachable"
            elif response.status_code != 200:
                record["result"] = "http_error"
                record["response_hint"] = " ".join(response.text.split())[:160]
            else:
                # The controller owns the same image validation used by normal
                # screenshot requests; do not treat an HTML/error body as a frame.
                if not OSWorldEnvironmentBridge._is_valid_screenshot(response):
                    record["result"] = "invalid_image_payload"
                elif OSWorldEnvironmentBridge._is_suspicious_black(response.content):
                    record["result"] = "suspicious_black_image"
                else:
                    record["result"] = "reachable_image"
                    record["finished_at"] = datetime.now(timezone.utc).isoformat()
                    record["elapsed_seconds"] = round(time.monotonic() - started, 3)
                    return record, bytes(response.content)
        except Exception as exc:  # noqa: BLE001 - diagnostics must never mask the screenshot failure
            record["result"] = "request_error"
            record["error_type"] = type(exc).__name__
            record["error"] = str(exc)
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        record["elapsed_seconds"] = round(time.monotonic() - started, 3)
        return record, None

    @staticmethod
    def _is_valid_screenshot(response) -> bool:
        content = response.content
        content_type = response.headers.get("Content-Type", "")
        return (
            isinstance(content, (bytes, bytearray))
            and bool(content)
            and (
                content.startswith(b"\x89PNG\r\n\x1a\n")
                or content.startswith(b"\xff\xd8\xff")
                or "image/png" in content_type
                or "image/jpeg" in content_type
                or "image/jpg" in content_type
            )
        )

    @staticmethod
    def _is_suspicious_black(data: bytes) -> bool:
        try:
            from PIL import Image
            import io

            with Image.open(io.BytesIO(data)) as source:
                image = source.convert("RGB")
                image.thumbnail((64, 64))
                pixels = list(image.getdata())
            if not pixels:
                return True
            near_black = sum(1 for pixel in pixels if max(pixel) <= 12)
            mean_luma = sum(
                0.2126 * pixel[0] + 0.7152 * pixel[1] + 0.0722 * pixel[2]
                for pixel in pixels
            ) / len(pixels)
            return near_black / len(pixels) >= 0.995 and mean_luma <= 2.5
        except Exception:  # noqa: BLE001 - malformed images are classified by normal validation
            return False

    def _probe_guest_endpoints(self, controller) -> tuple[dict[str, object], bytes | None]:
        base_url = str(getattr(controller, "http_server", "")).rstrip("/")
        if not base_url:
            return {"api": {"result": "unavailable", "reason": "controller has no http_server URL"}}, None
        api_result, _ = self._probe_endpoint(f"{base_url}/", capture_image=False)
        screenshot_result, screenshot = self._probe_endpoint(
            f"{base_url}/screenshot", capture_image=True
        )
        return {"api": api_result, "screenshot": screenshot_result}, screenshot

    async def screenshot(self) -> bytes:
        controller = self.desktop_env.controller
        started = time.monotonic()
        diagnostics: list[dict[str, object]] = []
        # PythonController already retries individual HTTP requests. This
        # outer reconnect loop covers a guest screenshot service that is
        # briefly restarting between requests, without restarting QEMU or
        # changing the desktop state.
        delays = (2.0, 4.0, 8.0)
        for attempt in range(len(delays) + 1):
            attempt_started_at = datetime.now(timezone.utc).isoformat()
            screenshot = await asyncio.to_thread(controller.get_screenshot)
            if screenshot:
                if diagnostics:
                    self._record_screenshot_recovery({
                        "status": "recovered",
                        "recovered_at": datetime.now(timezone.utc).isoformat(),
                        "attempts": len(diagnostics) + 1,
                        "elapsed_seconds": round(time.monotonic() - started, 3),
                        "last_error": diagnostics[-1].get("error"),
                        "failure_diagnostics": diagnostics,
                        "checkpoint_activity": self._checkpoint_activity(),
                        **self._screenshot_provider_state(),
                    })
                return bytes(screenshot)

            provider_state = self._screenshot_provider_state()
            error = str(getattr(controller, "last_screenshot_diagnostic", None) or "截图服务无响应")
            endpoint_probes, probe_screenshot = await asyncio.to_thread(
                self._probe_guest_endpoints, controller
            )
            attempt_record = {
                "attempt": attempt + 1,
                "failed_at": datetime.now(timezone.utc).isoformat(),
                "attempt_started_at": attempt_started_at,
                "error": error,
                "controller_http_attempts": list(
                    getattr(controller, "last_screenshot_attempts", []) or []
                ),
                "endpoint_probes": endpoint_probes,
                "checkpoint_activity": self._checkpoint_activity(),
                **provider_state,
            }
            if probe_screenshot:
                diagnostics.append(attempt_record)
                self._record_screenshot_recovery({
                    "status": "recovered_by_probe",
                    "recovered_at": datetime.now(timezone.utc).isoformat(),
                    "attempts": len(diagnostics),
                    "elapsed_seconds": round(time.monotonic() - started, 3),
                    "failure_diagnostics": diagnostics,
                    "checkpoint_activity": self._checkpoint_activity(),
                    **self._screenshot_provider_state(),
                })
                return probe_screenshot
            diagnostics.append(attempt_record)
            container_status = provider_state.get("container_status")
            if container_status not in ("unavailable", "status_check_failed", "running"):
                break
            if attempt < len(delays):
                await asyncio.sleep(delays[attempt])

        self._record_screenshot_recovery({
            "status": "unrecovered",
            "failed_at": datetime.now(timezone.utc).isoformat(),
            "attempts": len(diagnostics),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "diagnostics": diagnostics,
            "checkpoint_activity": self._checkpoint_activity(),
        })
        return b""

    async def close(self) -> None:
        await asyncio.to_thread(self.desktop_env.close)

    def evaluate(self):
        """Delegate official OSWorld scoring to the loaded DesktopEnv task.

        ``OSWorldEnvironmentBridge`` is the Harness-facing environment, but it
        must not replace the native OSWorld evaluator.  The loaded task and its
        evaluator live on ``DesktopEnv``; forwarding here keeps per-round and
        final scoring on the same official path.
        """
        return self.desktop_env.evaluate()

    def read_artifact_evidence(
        self,
        limit: int = 80,
        since_index: int = 0,
    ) -> dict[str, object]:
        """把当前轮次的动作证据交给只读 Auditor。

        完整的历史证据持续保存在 ``events.jsonl``，但不能把所有轮次的
        原始记录拼进 DeepSeek Harness 的命令行参数。调用方通过
        ``since_index`` 只取当前轮次，并额外得到一个文件清单路径。
        """
        log_path = self._evidence_dir / "events.jsonl"
        rows: list[dict[str, object]] = []
        if log_path.exists():
            all_rows: list[dict[str, object]] = []
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            for line_index, line in enumerate(lines):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if line_index < int(since_index):
                    continue
                for key in ("before", "after"):
                    item = row.get(key)
                    if isinstance(item, dict):
                        path = str(item.get("path") or "")
                        try:
                            item["workspace_relative"] = str(Path(path).resolve().relative_to(self._evidence_dir.parent))
                        except ValueError:
                            item["workspace_relative"] = path
                all_rows.append(row)
            rows = all_rows[-max(1, int(limit)) :]

        latest_sequence = max(
            [int(row.get("sequence", 0)) for row in rows if str(row.get("sequence", "")).isdigit()]
            or [0]
        )
        total_lines = 0
        if log_path.exists():
            total_lines = len(log_path.read_text(encoding="utf-8", errors="replace").splitlines())
        self._auditor_snapshot_dir.mkdir(parents=True, exist_ok=True)
        snapshot_path = self._auditor_snapshot_dir / f"round_lines_{int(since_index) + 1:06d}_to_{total_lines:06d}.json"
        snapshot_path.write_text(
            json.dumps(
                {
                    "status": "available" if rows else "empty",
                    "first_sequence": int(rows[0].get("sequence", 0)) if rows else None,
                    "last_sequence": latest_sequence if rows else None,
                    "first_log_index": int(since_index) if rows else None,
                    "last_log_index": total_lines - 1 if rows else None,
                    "events": rows,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        # Keep the prompt small: the Auditor only needs the paths and compact
        # outcome flags here; the full records remain available in the JSON
        # snapshot for targeted inspection.
        compact_events = []
        for row in rows:
            compact_events.append(
                {
                    "sequence": row.get("sequence"),
                    "action": row.get("action"),
                    "args": row.get("args"),
                    "before": (row.get("before") or {}).get("workspace_relative"),
                    "after": (row.get("after") or {}).get("workspace_relative"),
                    "screenshot_changed": row.get("screenshot_changed"),
                    "execution_error": row.get("execution_error"),
                }
            )
        return {
            "status": "available" if rows else "empty",
            "evidence_manifest": str(snapshot_path),
            "evidence_count": len(rows),
            "first_sequence": compact_events[0]["sequence"] if compact_events else None,
            "last_sequence": compact_events[-1]["sequence"] if compact_events else latest_sequence,
            "last_log_index": total_lines,
            "events": compact_events,
            "instruction": "动作前后截图是过程证据；截图变化本身不能单独证明业务目标完成，必须结合子任务完成标准判断。",
        }

    def startup_preflight(self, attempts: int = 4, initial_delay: float = 2.5) -> dict[str, object]:
        """清理应用启动时的最上层通用提示，不参与 LongHorizon 决策。

        Task setup 会启动目标应用，但 WPS 可能额外显示系统检查或默认软件提示。
        这里仅使用有限次数的退出键处理最上层提示，并保存前后截图数量；不识别
        任务名称、不使用坐标，也不修改官方 Manager/Executor/Auditor。
        """
        results: list[dict[str, object]] = []
        time.sleep(max(0.0, float(initial_delay)))
        controller = self.desktop_env.controller
        for index in range(max(0, int(attempts))):
            before = controller.get_screenshot()
            try:
                controller.execute_action(
                    {"action_type": "PRESS", "parameters": {"key": "esc"}}
                )
                time.sleep(0.5)
                after = controller.get_screenshot()
                results.append(
                    {
                        "attempt": index + 1,
                        "status": "sent",
                        "before_screenshot_bytes": len(before or b""),
                        "after_screenshot_bytes": len(after or b""),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - preserve preflight evidence
                results.append(
                    {
                        "attempt": index + 1,
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        return {"attempts": results, "status": "completed"}


def ensure_local_layout(root: Path) -> dict[str, Path]:
    root = root.resolve()
    layout = {
        "workspace": root / "workspace",
        "runs": root / "runs",
        "tmp": root / "tmp",
        "dsh_home": root / "dsh_home",
    }
    for path in layout.values():
        path.mkdir(parents=True, exist_ok=True)
    return layout
