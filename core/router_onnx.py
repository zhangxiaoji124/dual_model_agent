"""
【批次 9】ONNX 路由推論（邊緣裝置極低延遲路徑）

- 與 `router_ml.featurize` 特徵對齊；模型由 `scripts/export_router_onnx.py` 匯出。
- 設定 `ROUTER_ONNX_PATH` 指向 `.onnx` 檔；`ROUTER_MODE=onnx|hybrid_onnx` 啟用。
"""

from __future__ import annotations

import os
import threading
from typing import Any, List, Optional, Tuple

import numpy as np

from core.router_ml import featurize
from core.router_scheduler import RouteDecision, _decision_from_complexity

_LOCK = threading.Lock()
_SESSION_CACHE: dict[str, Any] = {}


def _load_session(model_path: str) -> Optional[Any]:
    try:
        import onnxruntime as ort  # type: ignore
    except Exception:  # noqa: BLE001
        return None
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        return ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    except Exception:  # noqa: BLE001
        return None


def _get_session(model_path: str) -> Optional[Any]:
    with _LOCK:
        if model_path in _SESSION_CACHE:
            return _SESSION_CACHE[model_path]
        sess = _load_session(model_path)
        if sess is not None:
            _SESSION_CACHE[model_path] = sess
        return sess


def _proba_cloud_from_outputs(outputs: List[np.ndarray]) -> Optional[float]:
    """從 ONNX 多輸出中找出 (batch, n_class) 機率列，取『雲端』類別機率。"""
    for arr in outputs:
        if arr is None:
            continue
        a = np.asarray(arr)
        if np.issubdtype(a.dtype, np.integer):
            continue
        if a.ndim == 2 and a.shape[1] >= 2:
            return float(max(0.0, min(1.0, a[0, 1])))
        if a.ndim == 2 and a.shape[1] == 1:
            return float(max(0.0, min(1.0, a[0, 0])))
    return None


def onnx_route_decision(user_text: str, cloud_threshold: float) -> Optional[RouteDecision]:
    path = os.getenv("ROUTER_ONNX_PATH", "").strip()
    if not path or not os.path.isfile(path):
        return None
    sess = _get_session(path)
    if sess is None:
        return None
    inp = sess.get_inputs()[0]
    name = inp.name
    x = np.asarray([featurize(user_text)], dtype=np.float32)
    try:
        outputs = sess.run(None, {name: x})
    except Exception:  # noqa: BLE001
        return None
    p_cloud = _proba_cloud_from_outputs(list(outputs))
    if p_cloud is None:
        return None
    complexity = p_cloud * 10.0
    reasons = [f"onnx:p(cloud)={p_cloud:.3f}", "ONNX離線路由（批次9）"]
    return _decision_from_complexity(complexity, reasons, cloud_threshold)


def onnx_runtime_status() -> Tuple[bool, str]:
    """健康檢查用：是否已安裝 onnxruntime 且模型路徑有效。"""
    try:
        import onnxruntime  # noqa: F401
    except Exception:  # noqa: BLE001
        return False, "onnxruntime_not_installed"
    path = os.getenv("ROUTER_ONNX_PATH", "").strip()
    if not path:
        return False, "ROUTER_ONNX_PATH_empty"
    if not os.path.isfile(path):
        return False, f"model_missing:{path}"
    sess = _get_session(path)
    if sess is None:
        return False, "onnx_load_failed"
    return True, "onnx_ok"
