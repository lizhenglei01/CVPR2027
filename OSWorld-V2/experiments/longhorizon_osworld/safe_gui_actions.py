"""通用 GUI 动作契约与安全校验。

这里不包含任何任务、应用或字段规则。Manager 只声明动作意图和需要保持
不变的几何属性，执行器负责在真正执行前拒绝含糊或高风险的拖动动作。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


class ActionContractError(ValueError):
    """动作缺少通用安全契约，或契约与动作不一致。"""


ALLOWED_INTENTS = {
    "MOVE_OBJECT",
    "RESIZE_OBJECT",
    "MOVE_ENDPOINT",
    "DRAG_FREEFORM",
}


@dataclass(frozen=True)
class PixelBBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


@dataclass(frozen=True)
class ActionContract:
    intent: str
    target_bbox: PixelBBox | None
    preserve: tuple[str, ...]
    handle_clearance_px: float
    expected_delta: tuple[float, float] | None


def move_object_safe_start_region(contract: ActionContract) -> dict[str, float] | None:
    """Return the generic interior region in which a MOVE_OBJECT may start.

    The region is derived only from the declared object bbox and handle
    clearance.  It is feedback for a retry, not a relaxation of the safety
    check and contains no application- or task-specific coordinates.
    """

    if contract.intent != "MOVE_OBJECT" or contract.target_bbox is None:
        return None
    bbox = contract.target_bbox
    margin = contract.handle_clearance_px
    return {
        "x_min": bbox.x1 + margin,
        "x_max": bbox.x2 - margin,
        "y_min": bbox.y1 + margin,
        "y_max": bbox.y2 - margin,
    }


def _safe_start_region_text(contract: ActionContract) -> str:
    region = move_object_safe_start_region(contract)
    if region is None:
        return ""
    return (
        "安全起点范围: "
        f"x∈[{region['x_min']:g},{region['x_max']:g}], "
        f"y∈[{region['y_min']:g},{region['y_max']:g}]；"
        f"已避开四周控制点 {contract.handle_clearance_px:g}px 禁区"
    )


def _number(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ActionContractError(f"{field} 必须是数字") from exc
    if number != number or number in (float("inf"), float("-inf")):
        raise ActionContractError(f"{field} 不能是 NaN/Infinity")
    return number


def parse_bbox(raw: Any, field: str = "target_bbox") -> PixelBBox:
    if not isinstance(raw, Mapping):
        raise ActionContractError(f"{field} 必须是包含 x1/y1/x2/y2 的对象")
    bbox = PixelBBox(
        _number(raw.get("x1"), f"{field}.x1"),
        _number(raw.get("y1"), f"{field}.y1"),
        _number(raw.get("x2"), f"{field}.x2"),
        _number(raw.get("y2"), f"{field}.y2"),
    )
    if bbox.width <= 0 or bbox.height <= 0:
        raise ActionContractError(f"{field} 的宽高必须为正数")
    return bbox


def parse_contract(raw: Any, *, require_target: bool = True) -> ActionContract:
    if not isinstance(raw, Mapping):
        raise ActionContractError("缺少 action_contract")
    intent = str(raw.get("intent") or "").upper().strip()
    if intent not in ALLOWED_INTENTS:
        raise ActionContractError(
            f"action_contract.intent 必须是 {sorted(ALLOWED_INTENTS)}"
        )
    target_raw = raw.get("target_bbox")
    target = parse_bbox(target_raw) if target_raw is not None else None
    if require_target and target is None:
        raise ActionContractError("该动作必须提供 target_bbox，避免拖动到未知对象")
    preserve_raw = raw.get("preserve", ["width", "height", "font_size", "text"])
    if not isinstance(preserve_raw, list) or not all(isinstance(item, str) for item in preserve_raw):
        raise ActionContractError("action_contract.preserve 必须是字符串数组")
    clearance = _number(raw.get("handle_clearance_px", 12), "handle_clearance_px")
    if clearance < 0:
        raise ActionContractError("handle_clearance_px 不能为负数")
    delta_raw = raw.get("expected_delta")
    expected_delta = None
    if delta_raw is not None:
        if not isinstance(delta_raw, Mapping):
            raise ActionContractError("expected_delta 必须是包含 dx/dy 的对象")
        expected_delta = (
            _number(delta_raw.get("dx"), "expected_delta.dx"),
            _number(delta_raw.get("dy"), "expected_delta.dy"),
        )
    return ActionContract(
        intent=intent,
        target_bbox=target,
        preserve=tuple(preserve_raw),
        handle_clearance_px=clearance,
        expected_delta=expected_delta,
    )


def validate_drag_from_to(
    parameters: Mapping[str, Any],
    contract: ActionContract,
) -> dict[str, float]:
    """校验明确起终点的拖动，并拒绝靠近对象控制点的移动动作。"""

    start_x = _number(parameters.get("start_x"), "start_x")
    start_y = _number(parameters.get("start_y"), "start_y")
    end_x = _number(parameters.get("end_x"), "end_x")
    end_y = _number(parameters.get("end_y"), "end_y")
    if start_x == end_x and start_y == end_y:
        raise ActionContractError("拖动起点和终点不能相同")

    bbox = contract.target_bbox
    if contract.intent == "MOVE_OBJECT":
        if bbox is None:
            raise ActionContractError("MOVE_OBJECT 必须提供 target_bbox")
        margin = contract.handle_clearance_px
        if not (bbox.x1 + margin <= start_x <= bbox.x2 - margin):
            raise ActionContractError(
                "MOVE_OBJECT 起点靠近左右控制点或不在目标框内；"
                + _safe_start_region_text(contract)
            )
        if not (bbox.y1 + margin <= start_y <= bbox.y2 - margin):
            raise ActionContractError(
                "MOVE_OBJECT 起点靠近上下控制点或不在目标框内；"
                + _safe_start_region_text(contract)
            )
    elif contract.intent == "RESIZE_OBJECT":
        if bbox is None:
            raise ActionContractError("RESIZE_OBJECT 必须提供 target_bbox")
        edge = str(parameters.get("resize_edge") or "").lower()
        if edge not in {"left", "right", "top", "bottom", "top_left", "top_right", "bottom_left", "bottom_right"}:
            raise ActionContractError("RESIZE_OBJECT 必须声明 resize_edge")
    elif contract.intent == "MOVE_ENDPOINT" and bbox is None:
        raise ActionContractError("MOVE_ENDPOINT 必须提供包含端点的 target_bbox")

    return {
        "start_x": start_x,
        "start_y": start_y,
        "end_x": end_x,
        "end_y": end_y,
    }


def geometry_violations(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    contract: ActionContract,
    *,
    tolerance: float = 2.0,
) -> list[str]:
    """比较可插拔几何观测器提供的前后对象状态。

    观测器可以来自 MCP、应用辅助功能树或视觉定位器；本函数不依赖任何
    特定应用。没有提供的属性不会被臆测为已验证。
    """

    violations: list[str] = []
    before_bbox = parse_bbox(before["bbox"], "before.bbox") if isinstance(before.get("bbox"), Mapping) else None
    after_bbox = parse_bbox(after["bbox"], "after.bbox") if isinstance(after.get("bbox"), Mapping) else None
    if "width" in contract.preserve or "height" in contract.preserve:
        if before_bbox is None or after_bbox is None:
            violations.append("缺少前后 bbox，无法验证宽高保持不变")
        else:
            if "width" in contract.preserve and abs(before_bbox.width - after_bbox.width) > tolerance:
                violations.append("width changed")
            if "height" in contract.preserve and abs(before_bbox.height - after_bbox.height) > tolerance:
                violations.append("height changed")
    if "font_size" in contract.preserve and before.get("font_size") is not None and after.get("font_size") is not None:
        if abs(_number(before["font_size"], "before.font_size") - _number(after["font_size"], "after.font_size")) > tolerance:
            violations.append("font_size changed")
    if "text" in contract.preserve and before.get("text") is not None and after.get("text") is not None:
        if str(before["text"]) != str(after["text"]):
            violations.append("text changed")
    if contract.intent == "MOVE_OBJECT" and before_bbox is not None and after_bbox is not None:
        if contract.expected_delta is not None:
            actual_dx = after_bbox.x1 - before_bbox.x1
            actual_dy = after_bbox.y1 - before_bbox.y1
            expected_dx, expected_dy = contract.expected_delta
            if abs(actual_dx - expected_dx) > tolerance:
                violations.append(f"x delta {actual_dx} != expected {expected_dx}")
            if abs(actual_dy - expected_dy) > tolerance:
                violations.append(f"y delta {actual_dy} != expected {expected_dy}")
    return violations
