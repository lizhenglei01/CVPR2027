from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from .manual_gui_relay import ManualGUIExecutorAdapter
from .desktop_bridge import OSWorldEnvironmentBridge
from .codex_relay_backend import CodexRelayBackend, _normalize_executor_action
from .safe_gui_actions import (
    ActionContractError,
    move_object_safe_start_region,
    parse_contract,
    validate_drag_from_to,
)
from lh_harness.provider_errors import classify_agent_runtime_failure
from lh_harness.types import EpisodeBudget


def _move_contract():
    return parse_contract(
        {
            "intent": "MOVE_OBJECT",
            "target_bbox": {"x1": 100, "y1": 200, "x2": 500, "y2": 600},
            "handle_clearance_px": 20,
        }
    )


def test_move_object_safe_start_region_is_derived_from_bbox_and_clearance():
    assert move_object_safe_start_region(_move_contract()) == {
        "x_min": 120,
        "x_max": 480,
        "y_min": 220,
        "y_max": 580,
    }


def test_unsafe_move_start_rejects_and_returns_retryable_region():
    with pytest.raises(ActionContractError, match=r"安全起点范围: x∈\[120,480\], y∈\[220,580\]"):
        validate_drag_from_to(
            {"start_x": 110, "start_y": 300, "end_x": 110, "end_y": 250},
            _move_contract(),
        )


def test_safe_move_start_is_accepted():
    assert validate_drag_from_to(
        {"start_x": 300, "start_y": 400, "end_x": 300, "end_y": 350},
        _move_contract(),
    ) == {"start_x": 300.0, "start_y": 400.0, "end_x": 300.0, "end_y": 350.0}


def test_manual_relay_propagates_safety_rejection_as_action_failed(tmp_path):
    """A rejected GUI action reaches the Harness as retryable task evidence."""

    class Controller:
        def __init__(self):
            self.calls = []

        def execute_python_command(self, command):
            self.calls.append(command)

        def execute_action(self, action):
            self.calls.append(action)

    controller = Controller()
    env = SimpleNamespace(
        desktop_env=SimpleNamespace(controller=controller),
        screenshot=lambda: None,
    )

    async def screenshot():
        return b"screen"

    env.screenshot = screenshot
    adapter = ManualGUIExecutorAdapter(workspace=tmp_path, poll_seconds=0.01)

    async def write_rejected_response():
        request_dirs = tmp_path / "manual_relay"
        response_path = None
        while response_path is None:
            candidates = list(request_dirs.glob("request_*/request.json"))
            if candidates:
                response_path = candidates[0].with_name("response.json")
                break
            await asyncio.sleep(0.01)
        response_path.write_text(
            json.dumps(
                {
                    "action_type": "DRAG_FROM_TO",
                    "parameters": {
                        "start_x": 110,
                        "start_y": 300,
                        "end_x": 110,
                        "end_y": 250,
                    },
                    "action_contract": {
                        "intent": "MOVE_OBJECT",
                        "target_bbox": {"x1": 100, "y1": 200, "x2": 500, "y2": 600},
                        "handle_clearance_px": 20,
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    async def run():
        result, _ = await asyncio.gather(
            adapter.run_episode(
                "执行一个通用对象移动步骤",
                env,
                EpisodeBudget(max_duration_seconds=5),
            ),
            write_rejected_response(),
        )
        return result

    result = asyncio.run(run())

    assert result.status == "done"
    assert result.metadata["action_result"] == "ACTION_FAILED"
    assert result.metadata["failure_kind"] == "safety_rejection"
    assert "x∈[120,480]" in result.metadata["retry_feedback"]
    assert "y∈[220,580]" in result.metadata["retry_feedback"]
    assert "ACTION_FAILED" in result.metadata["assistant_visible_output"]
    assert classify_agent_runtime_failure(result) is None
    assert controller.calls == []


def test_executor_restart_prompt_keeps_only_compact_action_history(tmp_path):
    adapter = ManualGUIExecutorAdapter(
        workspace=tmp_path,
        executor_session_actions=8,
        relay_recovery_attempts=2,
    )
    history = adapter._compact_action_history(
        [
            {
                "episode_step": 1,
                "action": {"action_type": "CLICK"},
                "action_result": "ACTION_SUCCESS",
                "semantic_verifier": {"quality": "EFFECTIVE", "decision": "CONTINUE"},
            },
            {
                "episode_step": 2,
                "action": {"action_type": "WAIT"},
                "action_result": "ACTION_SUCCESS",
                "semantic_verifier": {"quality": "REDUNDANT", "decision": "CONTINUE"},
            },
        ]
    )
    assert "第1步: CLICK" in history
    assert "语义质量=REDUNDANT" in history
    assert "第2步: WAIT" in history


def test_environment_bridge_retries_screenshot_without_restarting_vm(tmp_path, monkeypatch):
    class Controller:
        last_screenshot_diagnostic = "截图请求失败：ConnectionError"

        def __init__(self):
            self.responses = [None, b"png-bytes"]
            self.calls = 0

        def get_screenshot(self):
            self.calls += 1
            return self.responses.pop(0)

    controller = Controller()
    desktop_env = SimpleNamespace(controller=controller, provider_name="docker", provider=None)
    bridge = OSWorldEnvironmentBridge(desktop_env, str(tmp_path / "tmp"))

    async def no_wait(_seconds):
        return None

    monkeypatch.setattr("experiments.longhorizon_osworld.desktop_bridge.asyncio.sleep", no_wait)
    result = asyncio.run(bridge.screenshot())

    assert result == b"png-bytes"
    assert controller.calls == 2
    record = json.loads((tmp_path / "workspace/action_evidence/screenshot_recovery.jsonl").read_text().splitlines()[0])
    assert record["status"] == "recovered"
    assert record["attempts"] == 2


def test_environment_bridge_stops_retrying_when_docker_container_exited(tmp_path, monkeypatch):
    class Controller:
        last_screenshot_diagnostic = "截图服务连接被拒绝"

        def __init__(self):
            self.calls = 0

        def get_screenshot(self):
            self.calls += 1
            return None

    class Container:
        status = "exited"
        name = "osworld-test"

        def reload(self):
            return None

    controller = Controller()
    desktop_env = SimpleNamespace(
        controller=controller,
        provider_name="docker",
        provider=SimpleNamespace(container=Container()),
    )
    bridge = OSWorldEnvironmentBridge(desktop_env, str(tmp_path / "tmp"))

    async def no_wait(_seconds):
        return None

    monkeypatch.setattr("experiments.longhorizon_osworld.desktop_bridge.asyncio.sleep", no_wait)
    result = asyncio.run(bridge.screenshot())

    assert result == b""
    assert controller.calls == 1
    record = json.loads((tmp_path / "workspace/action_evidence/screenshot_recovery.jsonl").read_text().splitlines()[0])
    assert record["status"] == "unrecovered"
    assert record["diagnostics"][0]["container_status"] == "exited"


def test_role_rotation_drops_thread_without_touching_other_roles(tmp_path):
    backend = CodexRelayBackend(workspace=tmp_path, run_id="rotation-test")
    backend._threads.update({"gui_executor": "executor-old", "manager": "manager-old"})
    backend._role_turn_counts.update({"gui_executor": 8, "manager": 2})
    backend._rotate_role_session_sync("gui_executor", False)
    assert "gui_executor" not in backend._threads
    assert "gui_executor" not in backend._role_turn_counts
    assert backend._threads["manager"] == "manager-old"
    assert backend._role_turn_counts["manager"] == 2


def test_action_verifier_context_is_rotated_when_semantic_step_changes(tmp_path):
    backend = CodexRelayBackend(workspace=tmp_path, run_id="verifier-step-rotation")
    backend._threads["action_verifier"] = "old-step-thread"
    backend._role_turn_counts["action_verifier"] = 3
    adapter = ManualGUIExecutorAdapter(workspace=tmp_path, backend=backend)
    adapter._action_verifier_semantic_step_id = "S0003"
    recovery_events = []

    asyncio.run(
        adapter._ensure_action_verifier_step_context("S0004", 1, recovery_events)
    )

    assert "action_verifier" not in backend._threads
    assert "action_verifier" not in backend._role_turn_counts
    assert recovery_events == [
        {
            "type": "action_verifier_step_context_rotation",
            "step": 1,
            "semantic_step_id": "S0004",
            "restart_process": False,
        }
    ]


def test_drag_aliases_nested_in_parameters_are_normalized():
    action = _normalize_executor_action(
        {
            "action_type": "drag",
            "parameters": {
                "from_x": 1219,
                "from_y": 308,
                "to_x": 1575,
                "to_y": 561,
            },
        }
    )

    assert action is not None
    assert action["parameters"]["start_x"] == 1219
    assert action["parameters"]["start_y"] == 308
    assert action["parameters"]["end_x"] == 1575
    assert action["parameters"]["end_y"] == 561


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (
            {"action_type": "SCROLL", "parameters": {"direction": "down", "amount": 657}},
            {"dy": -657},
        ),
        (
            {
                "action_type": "SCROLL",
                "parameters": {"x": 1100, "y": 900, "scroll_y": 640, "scroll_x": 0},
            },
            {"dx": 0, "dy": -640},
        ),
        (
            {"action_type": "scroll", "direction": "right", "amount": 12},
            {"dx": 12},
        ),
        (
            {"action_type": "SCROLL", "parameters": {"dx": -3, "dy": 8}},
            {"dx": -3, "dy": 8},
        ),
    ],
)
def test_scroll_aliases_are_normalized_to_osworld_dx_dy(payload, expected):
    action = _normalize_executor_action(payload)

    assert action == {
        "action_type": "SCROLL",
        "parameters": expected,
        "note": "Codex Relay action",
    }


def test_scroll_without_direction_or_supported_deltas_is_rejected():
    assert _normalize_executor_action(
        {"action_type": "SCROLL", "parameters": {"x": 100, "y": 200}}
    ) is None


def test_pixel_scroll_normalizes_content_delta_and_visible_geometry():
    action = _normalize_executor_action(
        {
            "action_type": "SCROLL_PIXELS",
            "parameters": {
                "start_x": 1879,
                "start_y": 520,
                "content_scroll_delta_y_px": 120,
                "viewport_height_px": 800,
                "thumb_height_px": 180,
            },
        }
    )

    assert action == {
        "action_type": "SCROLL_PIXELS",
        "parameters": {
            "start_x": 1879.0,
            "start_y": 520.0,
            "content_scroll_delta_x_px": 0.0,
            "content_scroll_delta_y_px": 120.0,
            "viewport_width_px": None,
            "thumb_width_px": None,
            "viewport_height_px": 800.0,
            "thumb_height_px": 180.0,
        },
        "note": "Codex Relay action",
    }


def test_pixel_scroll_converts_content_distance_to_thumb_distance():
    class Controller:
        def __init__(self):
            self.commands = []

        def execute_python_command(self, command):
            self.commands.append(command)

    controller = Controller()
    details = ManualGUIExecutorAdapter._execute_scroll_pixels(
        controller,
        {
            "start_x": 1879,
            "start_y": 520,
            "content_scroll_delta_y_px": 120,
            "viewport_height_px": 800,
            "thumb_height_px": 180,
        },
    )

    assert controller.commands[0] == "pyautogui.moveTo(1879.0, 520.0, duration=0.15)"
    assert "pyautogui.dragTo(1879.0, 547.0" in controller.commands[1]
    assert all("vscroll" not in command for command in controller.commands)
    assert details["vertical"]["applied_content_delta_px"] == 120
    assert details["thumb_delta_y_px"] == 27


def test_pixel_scroll_caps_large_content_jump_to_quarter_viewport():
    thumb_delta, details = ManualGUIExecutorAdapter._content_scroll_thumb_delta(
        content_delta_px=460,
        viewport_size_px=800,
        thumb_size_px=180,
    )

    assert details["applied_content_delta_px"] == 200
    assert details["capped"] is True
    assert thumb_delta == 45


def test_pixel_scroll_rejects_missing_or_invalid_geometry():
    class Controller:
        def __init__(self):
            self.commands = []

        def execute_python_command(self, command):
            self.commands.append(command)

    controller = Controller()
    with pytest.raises(ValueError, match="viewport_height_px"):
        ManualGUIExecutorAdapter._execute_scroll_pixels(
            controller,
            {"start_x": 1879, "start_y": 520, "content_scroll_delta_y_px": 120},
        )
    assert controller.commands == []


def test_executor_target_contract_does_not_inherit_whole_scope_completion():
    prompt = """原始 Manager 提示和历史记录中可能包含多个互相冲突的任务字段。
CURRENT_MANAGER_TASK_CONTRACT_BEGIN
任务: 将候选 2 的正文移回所属卡片内部。
验收标准: 重新扫描全部候选，所有候选必须 PASS。
边界: 仅允许移动候选 2，不处理候选 3、5。
语义步骤 ID: S0002
CURRENT_MANAGER_TASK_CONTRACT_END

历史当前执行步骤: 完成所有候选审计并返回完整清单。
"""
    contract = ManualGUIExecutorAdapter._build_executor_target_contract(prompt)
    assert "候选 2" in contract
    assert "候选 3" not in contract
    assert "候选 5" not in contract
    assert "验收标准" not in contract
    assert "边界" not in contract
    assert "任务定义目标" in contract
    assert "当前执行步骤：将候选 2" in contract
    assert "返回五个候选" not in contract


def test_executor_and_supervisor_contract_ignores_stale_boundary_and_route():
    prompt = """CURRENT_MANAGER_TASK_CONTRACT_BEGIN
任务: 将 “Hey, I'm your virtual assistant.” 气泡尾部指向手机 Siri 图标中心。
执行步骤: 选中 Hey 气泡，定位黄色尾柄并拖向 Siri 图标中心。
验收标准: Hey 气泡尾端对准 Siri 图标。
边界: 保持 Steve Jobs、手机与黄色圆环不动。
语义步骤 ID: S0005
CURRENT_MANAGER_TASK_CONTRACT_END

历史审计报告:
边界: 只打开文件，不要修改任何内容。
当前执行步骤: 仅调整长文本气泡，使其尾部指向 Steve Jobs 嘴部。
"""
    contract = ManualGUIExecutorAdapter._build_executor_target_contract(prompt)
    assert 'Hey, I\'m your virtual assistant.' in contract
    assert "Siri 图标中心" in contract
    assert "选中 Hey 气泡，定位黄色尾柄" in contract
    assert "只打开文件" not in contract
    assert "Steve Jobs 嘴部" not in contract
    assert "保持 Steve Jobs" not in contract


def test_unmarked_executor_prompt_with_history_fails_closed():
    prompt = """原始任务: 修改演示文稿。
任务: 关闭遮挡窗口并读清气泡文字，本轮不修改。
验收标准: 两个气泡文字可读。
当前执行步骤: 关闭遮挡窗口。
边界: 只观察，不修改。

旧审计记录:
任务: 调整长文本气泡指向 Steve Jobs 嘴部。

当前 Manager 计划:
任务: 将 “Hey, I'm your virtual assistant.” 气泡尾部指向手机 Siri 图标中心。
验收标准: Hey 气泡尖端对准 Siri 图标。
边界: 仅调整目标气泡。
当前执行步骤: 仅拖动 Siri 台词气泡，使尾尖指向 Siri 图标。
    """
    contract = ManualGUIExecutorAdapter._build_executor_target_contract(prompt)
    assert "Manager 未提供可识别的当前任务" in contract
    assert "Hey, I'm your virtual assistant." not in contract
    assert "关闭遮挡窗口" not in contract
    assert "长文本气泡" not in contract


def test_live_supervisor_corrects_off_target_verifier_advice_before_executor(tmp_path):
    class FakeBackend:
        def __init__(self):
            self.rotations = []
            self.requests = []

        async def rotate_role_session(self, role):
            self.rotations.append(role)

        async def request(self, **kwargs):
            self.requests.append(kwargs)
            return {
                "text": json.dumps({
                    "gate": "CORRECT",
                    "decision": "CONTINUE",
                    "guidance": "只调整 Hey 气泡尾部，使尾尖指向手机 Siri 图标中心。",
                    "reason": "原建议指向长文本气泡和 Steve，与当前任务中的 Hey 气泡及 Siri 图标不符。",
                }, ensure_ascii=False)
            }

    backend = FakeBackend()
    adapter = ManualGUIExecutorAdapter(workspace=tmp_path, backend=backend)
    adapter._action_advice_supervisor_semantic_step_id = None
    task_contract = (
        "当前 Manager 派发的唯一任务：\n"
        "持久语义步骤 ID：S0005\n"
        "任务：将 Hey 气泡尾部指向手机 Siri 图标中心。"
    )
    raw_feedback = {
        "semantic_step_id": "S0005",
        "decision": "CONTINUE",
        "guidance": "调整长文本 Siri 气泡，让尾端指向 Steve Jobs 嘴部。",
    }
    before_path = tmp_path / "before.png"
    after_path = tmp_path / "after.png"
    before_path.write_bytes(b"before")
    after_path.write_bytes(b"after")
    recovery_events = []

    result = asyncio.run(adapter._gate_action_verifier_feedback(
        manager_task_contract=task_contract,
        action={"action_type": "drag", "parameters": {"start_x": 1, "start_y": 2, "end_x": 3, "end_y": 4}},
        action_result="success",
        execution_error=None,
        verifier_feedback=raw_feedback,
        before_path=before_path,
        after_path=after_path,
        request_id="offline-replay",
        step_index=2,
        remaining_seconds=10,
        recovery_events=recovery_events,
    ))

    assert result["gate"] == "CORRECT"
    assert result["approved"] is True
    assert result["feedback"]["guidance"].startswith("只调整 Hey")
    assert backend.requests[0]["role"] == "action_advice_supervisor"
    assert "当前 Manager 派发的唯一任务" in backend.requests[0]["prompt"]
    assert "其他轮次" in backend.requests[0]["prompt"]
    assert backend.rotations == ["action_advice_supervisor"]
    assert recovery_events[0]["type"] == "action_advice_supervisor_step_context_rotation"


def test_live_feedback_prompts_require_generic_target_object_identity_check():
    task = "任务：只调整界面中名称为‘Quarterly Report’的目标文本框。"
    feedback = {
        "semantic_step_id": "S0001",
        "decision": "CONTINUE",
        "target_status": "FAIL",
        "target_identity": "Quarterly Report 文本框",
        "observed_object": "Logo 图片",
        "identity_status": "MISMATCH",
        "identity_evidence": "选框覆盖图标图片；目标文本框未显示选框",
        "guidance": "重新识别并选中目标文本框后再调整。",
    }
    supervisor_prompt = ManualGUIExecutorAdapter._action_advice_supervisor_prompt(
        task,
        {"action_type": "DRAG_FROM_TO", "parameters": {}},
        "ACTION_SUCCESS",
        None,
        feedback,
    )
    guard_prompt = ManualGUIExecutorAdapter._action_feedback_guard_prompt(
        task,
        {"action_type": "CLICK", "parameters": {"x": 10, "y": 20}},
        feedback,
        {"action_type": "DRAG_FROM_TO", "parameters": {}},
    )

    for prompt in (supervisor_prompt, guard_prompt):
        assert "目标对象" in prompt
        assert "实际" in prompt
        assert "可见证据" in prompt or "截图" in prompt
        assert "Siri" not in prompt
        assert "圆环" not in prompt
    assert "不能因身份不确定就自动阻止进展" in supervisor_prompt
    assert "对象身份不确定本身不是拒绝动作的理由" in guard_prompt
    assert "只有候选动作可能造成不可恢复的边界违反时才 REVISE" in guard_prompt


def test_uncertain_object_identity_does_not_require_endless_evidence_requests():
    task = "任务：在当前界面完成指定的可见状态变化。"
    feedback = {
        "semantic_step_id": "S0001",
        "decision": "CONTINUE",
        "target_status": "FAIL",
        "target_identity": "目标对象",
        "observed_object": "多个相似对象之一",
        "identity_status": "UNCERTAIN",
        "identity_evidence": "截图无法分辨对象的来源",
        "guidance": "身份无法确认，先继续获取证据。",
    }
    supervisor_prompt = ManualGUIExecutorAdapter._action_advice_supervisor_prompt(
        task,
        {"action_type": "CLICK", "parameters": {"x": 20, "y": 20}},
        "ACTION_SUCCESS",
        None,
        feedback,
    )
    guard_prompt = ManualGUIExecutorAdapter._action_feedback_guard_prompt(
        task,
        {"action_type": "WAIT", "parameters": {"seconds": 1}},
        feedback,
        {"action_type": "DRAG_FROM_TO", "parameters": {"x1": 20, "y1": 20, "x2": 25, "y2": 25}},
    )
    source = (__import__("pathlib").Path(__file__).with_name("manual_gui_relay.py")).read_text(encoding="utf-8")
    verifier_start = source.index("你是当前动作的独立语义效果判断器")
    verifier_end = source.index("persisted_reading_context", verifier_start)
    verifier_prompt = source[verifier_start:verifier_end]

    for prompt in (supervisor_prompt, guard_prompt, verifier_prompt):
        assert "重复" in prompt
        assert "可撤销" in prompt or "可控动作" in prompt
    assert "不能因身份不确定就自动阻止进展" in supervisor_prompt
    assert "对象身份不确定本身不是拒绝动作的理由" in guard_prompt
    assert "身份不确定可以让完成状态保持 UNCERTAIN，" in source
    assert "不得把同名列表轮换、无变化查看或 WAIT 当成有效进展" in source


def test_direct_action_supervisor_receives_persisted_reading_context():
    reading_context = '{"observations":[{"unit":"Page 3","fact":"已读到题目 6"}]}'
    prompt = ManualGUIExecutorAdapter._direct_action_supervisor_prompt(
        "当前任务：阅读文档并记录目标内容。",
        {"action_type": "SCROLL_PIXELS", "parameters": {"content_scroll_delta_y_px": -180}},
        "ACTION_SUCCESS",
        None,
        {"decision": "CONTINUE", "guidance": "继续核对目标内容。"},
        reading_context=reading_context,
    )

    assert "跨批次阅读记录" in prompt
    assert "Page 3" in prompt
    assert "已读到题目 6" in prompt
    assert "只作为历史记录，不是真值" in prompt

    source = (__import__("pathlib").Path(__file__).with_name("manual_gui_relay.py")).read_text(encoding="utf-8")
    assert "reading_context=persisted_reading_context" in source


def test_action_verifier_prompt_schema_has_generic_object_identity_fields(tmp_path):
    # The production prompt is assembled in the action loop; keep its identity
    # fields visible in a focused source-level regression check.
    source = (__import__("pathlib").Path(__file__).with_name("manual_gui_relay.py")).read_text(encoding="utf-8")
    verifier_start = source.index("你是当前动作的独立语义效果判断器")
    verifier_end = source.index("persisted_reading_context", verifier_start)
    verifier_prompt = source[verifier_start:verifier_end]
    assert '"target_identity"' in source
    assert '"observed_object"' in source
    assert '"identity_status":"MATCH|MISMATCH|UNCERTAIN|NOT_APPLICABLE"' in source
    assert "对象识别要求跨应用通用" in source
    assert '"recommended_next_action"' in verifier_prompt
    assert "SCROLL_PIXELS" in verifier_prompt
    assert "content_scroll_delta_y_px" in verifier_prompt
    assert "不是滚轮刻度" in verifier_prompt


def test_live_supervisor_blocks_invalid_or_unavailable_feedback(tmp_path):
    class FakeBackend:
        async def rotate_role_session(self, role):
            pass

        async def request(self, **kwargs):
            return {"text": "not json"}

    adapter = ManualGUIExecutorAdapter(workspace=tmp_path, backend=FakeBackend())
    before_path = tmp_path / "before.png"
    after_path = tmp_path / "after.png"
    before_path.write_bytes(b"before")
    after_path.write_bytes(b"after")
    result = asyncio.run(adapter._gate_action_verifier_feedback(
        manager_task_contract="任务：只调整当前目标。",
        action={"action_type": "click"},
        action_result="success",
        execution_error=None,
        verifier_feedback={"semantic_step_id": "S0001", "decision": "CONTINUE", "guidance": "继续"},
        before_path=before_path,
        after_path=after_path,
        request_id="offline-invalid-replay",
        step_index=1,
        remaining_seconds=10,
        recovery_events=[],
    ))
    assert result["gate"] == "BLOCK"
    assert result["approved"] is False
    assert result["feedback"] is None


def test_executor_preflights_next_action_after_low_progress_feedback(tmp_path):
    class FakeBackend:
        def __init__(self):
            self.requests = []
            self.executor_actions = iter(
                [
                    {"action_type": "SCROLL", "parameters": {"dy": -500}},
                    {"action_type": "SCROLL", "parameters": {"dy": -500}},
                    {"action_type": "SCROLL", "parameters": {"dy": -40}},
                ]
            )
            self.guard_decisions = iter(
                [
                    {"decision": "REVISE", "reason": "重复了上一项过大的滚动", "guidance": "改用小幅滚动"},
                    {"decision": "ALLOW", "reason": "小幅滚动回应了纠正意见", "guidance": ""},
                ]
            )
            self.verifier_results = iter(
                [
                    {
                        "target_status": "FAIL",
                        "decision": "CONTINUE",
                        "quality": "LOW_PROGRESS",
                        "observed_change": "越过目标区域",
                        "remaining_gap": "目标区域未检查",
                        "next_strategy": "小幅调整位置",
                        "recommended_next_action": {
                            "action_type": "SCROLL",
                            "parameters": {"dy": -40},
                            "reason": "上次 dy=-500 越过目标；按截图中目标与视口的相对距离缩小滚动量。",
                        },
                        "avoid_repeat": "不要重复大幅滚动",
                        "reason": "滚动幅度过大",
                        "guidance": "回到目标附近后小幅滚动",
                    },
                    {
                        "target_status": "PASS",
                        "decision": "COMPLETE",
                        "quality": "EFFECTIVE",
                        "observed_change": "目标区域已检查",
                        "remaining_gap": "无",
                        "next_strategy": "停止当前步骤",
                        "avoid_repeat": "不要继续滚动",
                        "reason": "当前目标完成",
                        "guidance": "当前目标完成",
                    },
                ]
            )

        async def request(self, *, role, **kwargs):
            self.requests.append({"role": role, **kwargs})
            if role == "gui_executor":
                return {"structured_action": next(self.executor_actions), "text": ""}
            if role == "action_verifier":
                return {"text": json.dumps(next(self.verifier_results), ensure_ascii=False)}
            if role == "action_advice_supervisor":
                feedback = json.loads(kwargs["prompt"].split("动作判断器反馈：\n", 1)[1].split("\n\n", 1)[0])
                decision = feedback["decision"]
                return {
                    "text": json.dumps(
                        {
                            "gate": "ALLOW",
                            "decision": decision,
                            "guidance": feedback["guidance"],
                            "reason": "反馈符合当前任务",
                        },
                        ensure_ascii=False,
                    )
                }
            if role == "action_feedback_guard":
                return {"text": json.dumps(next(self.guard_decisions), ensure_ascii=False)}
            if role == "skill_matcher":
                return {"text": json.dumps({"selected_candidate_id": None, "confidence": "high", "reason": "无适用技能"})}
            raise AssertionError(f"unexpected role: {role}")

        async def rotate_role_session(self, role, **kwargs):
            return None

    class Controller:
        def __init__(self):
            self.calls = []

        def execute_action(self, action):
            self.calls.append(action)

    backend = FakeBackend()
    controller = Controller()
    screenshot_index = 0

    async def screenshot():
        nonlocal screenshot_index
        screenshot_index += 1
        return f"screen-{screenshot_index}".encode()

    env = SimpleNamespace(
        desktop_env=SimpleNamespace(controller=controller),
        screenshot=screenshot,
    )
    adapter = ManualGUIExecutorAdapter(
        workspace=tmp_path,
        backend=backend,
        max_steps=5,
    )
    prompt = (
        "CURRENT_MANAGER_TASK_CONTRACT_BEGIN\n"
        "任务：检查当前目标区域。\n"
        "执行步骤：检查当前目标区域。\n"
        "验收标准：目标区域已检查。\n"
        "边界：只检查当前目标。\n"
        "语义步骤 ID：S0001\n"
        "CURRENT_MANAGER_TASK_CONTRACT_END\n"
    )

    result = asyncio.run(
        adapter.run_episode(prompt, env, EpisodeBudget(max_duration_seconds=60))
    )

    assert result.status == "done"
    assert result.metadata["action_count"] == 2
    assert [call["parameters"]["dy"] for call in controller.calls] == [-500, -40]
    guard_events = [item for item in backend.requests if item["role"] == "action_feedback_guard"]
    assert len(guard_events) == 2
    assert "avoid_repeat" in guard_events[0]["prompt"]
    revising_executor_request = next(
        item for item in backend.requests
        if item["role"] == "gui_executor" and "该动作尚未发送到桌面" in item["prompt"]
    )
    assert revising_executor_request is not None
    assert '"dy": -40' in revising_executor_request["prompt"]
    first_guard_request = next(item for item in guard_events if item["request_id"].endswith("p002"))
    assert '"dy": -40' in first_guard_request["prompt"]


@pytest.mark.parametrize(
    ("task", "execution_step", "decision", "expected_allowed"),
    [
        (
            "检查 PDF 第 2 页文字是否清晰可读。",
            "打开 PDF，切到第 2 页并放大正文区域。",
            "ALLOW_SUBSTEP",
            True,
        ),
        (
            "调整 Hey 气泡尾部，使其指向手机 Siri 图标。",
            "改为调整 Siri 长文本气泡，使其指向 Steve Jobs 嘴部。",
            "REJECT",
            False,
        ),
        (
            "调整 Hey 气泡尾部，使其指向手机 Siri 图标。",
            "只观察界面，不得调整任何气泡。",
            "REJECT",
            False,
        ),
    ],
)
def test_manager_execution_step_must_refine_task_not_replace_it(
    tmp_path, task, execution_step, decision, expected_allowed
):
    class FakeBackend:
        def __init__(self):
            self.request_args = None

        async def rotate_role_session(self, role):
            self.rotated_role = role

        async def request(self, **kwargs):
            self.request_args = kwargs
            return {"text": json.dumps({
                "decision": decision,
                "current_step_id": "S0005",
                "reason": "离线标注：根据 Manager 当前任务判断该执行步骤是否为有效细化。",
            }, ensure_ascii=False)}

    backend = FakeBackend()
    adapter = ManualGUIExecutorAdapter(workspace=tmp_path, backend=backend)
    contract = (
        "当前 Manager 任务与执行细化：\n"
        "持久语义步骤 ID：S0005\n"
        f"任务：{task}\n"
        f"当前执行步骤：{execution_step}\n"
    )
    result = asyncio.run(adapter._validate_manager_execution_step(
        contract, request_id="offline-step-gate", timeout_seconds=15
    ))

    assert result["allowed"] is expected_allowed
    assert result["decision"] == decision
    assert backend.rotated_role == "semantic_step_judge"
    assert task in backend.request_args["prompt"]
    assert execution_step in backend.request_args["prompt"]
