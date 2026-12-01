"""通用 OSWorld 运行结束评分适配。

评分逻辑完全由已加载的任务对象/任务评估器提供；这里不包含任何任务编号、
应用名称或字段规则，只负责把官方评估结果统一写入运行结果。
"""

from __future__ import annotations

from typing import Any


def evaluate_loaded_task(env: Any) -> dict[str, Any]:
    """调用当前环境已加载任务的官方评估器并统一返回结构。"""
    try:
        raw = env.evaluate()
        if isinstance(raw, dict):
            payload = dict(raw)
            score = float(payload.get("score", 0.0))
            payload["score"] = score
            return {"status": "ok", **payload, "binary_score": float(score >= 0.999999)}
        score = float(raw)
        return {
            "status": "ok",
            "score": score,
            "partial_score": score,
            "binary_score": float(score >= 0.999999),
        }
    except Exception as exc:  # noqa: BLE001 - score failure must be recorded
        return {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }
