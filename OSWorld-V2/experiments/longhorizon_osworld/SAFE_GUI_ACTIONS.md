# 通用 GUI 安全动作协议

这套协议不包含具体任务、应用、文件名或坐标。任务 Manager 只声明当前动作的通用意图，Executor 在执行前校验动作契约，Auditor 或 MCP/辅助功能观测器提供可选的前后对象几何观测。

## 拖动协议

不要使用依赖当前鼠标位置的 `DRAG_TO`。对象拖动必须使用明确起点和终点：

```json
{
  "action_type": "DRAG_FROM_TO",
  "parameters": {
    "start_x": 500,
    "start_y": 400,
    "end_x": 500,
    "end_y": 350
  },
  "action_contract": {
    "intent": "MOVE_OBJECT",
    "target_bbox": {"x1": 420, "y1": 320, "x2": 760, "y2": 520},
    "preserve": ["width", "height", "font_size", "text"],
    "handle_clearance_px": 12,
    "expected_delta": {"dx": 0, "dy": -50}
  }
}
```

`MOVE_OBJECT` 的起点必须位于目标框的安全内区，不能靠近控制点；`RESIZE_OBJECT` 必须明确 `resize_edge`；旧式 `DRAG_TO` 会被执行器拒绝。

如果动作违反安全契约，执行器返回显式 `ACTION_FAILED`，并反馈由 `target_bbox` 与 `handle_clearance_px` 计算出的安全起点范围。Executor 应根据该反馈重新选择合法起点或改用其他合法 GUI 动作；安全禁区不会因为重试而放宽。该结果交给 Auditor/Manager 作为可重试的任务级动作失败，不应被归类为 provider/runtime 故障。

## 按内容像素滚动

`SCROLL_PIXELS` 的位移表示阅读位置在文档中向下/向右推进的屏幕像素，不是滚动条滑块的位移。Executor 根据截图估算目标位置、内容视口尺寸和滑块尺寸；Harness 按 `滑块尺寸 / 视口尺寸` 换算实际拖动距离。单次内容位移最多为视口尺寸的四分之一，之后用新截图校正，避免一次大跳越过大量内容。换算请求值、限幅值和实际滑块位移都会写入动作证据。

```json
{
  "action_type": "SCROLL_PIXELS",
  "parameters": {
    "start_x": 1855,
    "start_y": 340,
    "content_scroll_delta_y_px": 120,
    "viewport_height_px": 800,
    "thumb_height_px": 180
  }
}
```

上例的 120 px 是希望在文档中向下推进的距离；按比例计算，滚动条滑块实际拖动 27 px。横向滚动使用对应的 `content_scroll_delta_x_px`、`viewport_width_px` 和 `thumb_width_px`。

## 几何观测与回滚

如果 MCP、应用辅助功能树或视觉定位器提供以下前后观测，执行器会检查契约中的不变量；发现宽度、高度、字号、文字或预期位移不满足时，自动尝试 `Ctrl+Z` 并记录回滚截图：

```json
{
  "bbox": {"x1": 420, "y1": 320, "x2": 760, "y2": 520},
  "font_size": 10.5,
  "text": "..."
}
```

没有可用观测时，状态会记录为 `pending_external_observer`，不能伪称几何属性已经验证；独立 Auditor 仍需审计截图。
