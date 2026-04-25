"""
【批次 8】離線 sklearn 路由分類器（零額外 LLM 推理成本）

創新點：
- 以與啟發式一致的可解釋特徵向量描述使用者輸入。
- 訓練標籤由既有 `TaskComplexityEstimator` 自舉產生（teacher-student），無需人工標註資料集。
- 推論階段僅一次 `predict_proba`，適合答辯展示「可替換教師模型」的工程路徑。
"""

from __future__ import annotations

import random
import threading
from typing import Any, List, Optional

import numpy as np

from core.router_scheduler import (
    RouteDecision,
    TaskComplexityEstimator,
    _decision_from_complexity,
)

_EST = TaskComplexityEstimator()
_LOCK = threading.Lock()
_CLF_CACHE: dict[float, Any] = {}


def featurize(user_text: str) -> List[float]:
    """將文本轉為固定長度數值特徵（與啟發式訊號對齊）。"""
    t = (user_text or "").strip()
    n = max(len(t), 1)
    newlines = t.count("\n")
    cloud = 1.0 if TaskComplexityEstimator._CLOUD_HINTS.search(t) else 0.0
    tool = 1.0 if TaskComplexityEstimator._TOOL_HINTS.search(t) else 0.0
    simple = 1.0 if (TaskComplexityEstimator._SIMPLE_HINTS.search(t) and len(t) < 120) else 0.0
    non_ascii = sum(1 for ch in t if ord(ch) > 127)
    ratio = non_ascii / n
    sym = sum(t.count(x) for x in ["+", "-", "*", "/", "^", "=", "∑", "∫"])
    return [
        min(1.0, n / 1500.0),
        min(1.0, newlines / 15.0),
        cloud,
        tool,
        simple,
        ratio,
        min(1.0, sym / 12.0),
        min(1.0, n / 4000.0),
    ]


def _synthetic_text(rng: random.Random) -> str:
    """合成多樣化提示詞，覆蓋工具/問候/證明/長文本等區域。"""
    parts: List[str] = []
    if rng.random() < 0.34:
        parts.append(
            rng.choice(
                [
                    "請用數學歸納法嚴格證明",
                    "形式化安全證明與威脅模型",
                    "proof by contradiction for architecture",
                    "比較兩種共識演算法的複雜度並給出反例",
                ]
            )
        )
    if rng.random() < 0.28:
        parts.append(rng.choice(["幫我搜尋一下新聞", "search weather", "讀取 notes.txt", "calculate 12*(45+9)"]))
    if rng.random() < 0.22:
        parts.append(rng.choice(["你好", "現在幾點", "hello", "謝謝"]))
    body = "段落\n" * rng.randint(0, 10)
    body += ("++" * rng.randint(0, 6)) + ("x" * rng.randint(0, 1400))
    parts.append(body)
    return "\n".join(parts)


def _train_logreg(cloud_threshold: float) -> Any:
    from sklearn.linear_model import LogisticRegression

    rng = random.Random(42)
    xs: List[List[float]] = []
    ys: List[int] = []
    for _ in range(900):
        text = _synthetic_text(rng)
        score, _ = _EST.score(text)
        label = 1 if score >= cloud_threshold else 0
        xs.append(featurize(text))
        ys.append(label)
    if sum(ys) == 0 or sum(ys) == len(ys):
        xs.append(featurize("請嚴格數學歸納法證明：對所有 n，命題成立"))
        ys.append(1)
        xs.append(featurize("現在幾點"))
        ys.append(0)
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.int64)
    clf = LogisticRegression(max_iter=600, class_weight="balanced", solver="lbfgs")
    clf.fit(x_arr, y_arr)
    return clf


def _get_clf(cloud_threshold: float) -> Optional[Any]:
    try:
        import sklearn  # noqa: F401
    except Exception:  # noqa: BLE001
        return None

    key = round(float(cloud_threshold), 3)
    with _LOCK:
        if key in _CLF_CACHE:
            return _CLF_CACHE[key]
        try:
            clf = _train_logreg(cloud_threshold)
        except Exception:  # noqa: BLE001
            return None
        _CLF_CACHE[key] = clf
        return clf


def train_router_classifier(cloud_threshold: float) -> Any:
    """
    訓練與執行時相同的 LogisticRegression（供 ONNX 匯出腳本或測試使用）。
    """
    return _train_logreg(cloud_threshold)


def sklearn_route_decision(user_text: str, cloud_threshold: float) -> Optional[RouteDecision]:
    """
    以 LogisticRegression 估計「雲端偏好」機率，並映射為 0-10 complexity 再走既有門檻邏輯。
    """
    clf = _get_clf(cloud_threshold)
    if clf is None:
        return None
    x = np.asarray([featurize(user_text)], dtype=np.float64)
    try:
        proba = clf.predict_proba(x)[0]
        classes = [int(c) for c in list(getattr(clf, "classes_", []))]
        if len(classes) == 0:
            return None
        if len(classes) == 1:
            p_cloud = 1.0 if classes[0] == 1 else 0.0
        elif 1 in classes:
            p_cloud = float(proba[classes.index(1)])
        else:
            p_cloud = float(proba[-1])
    except Exception:  # noqa: BLE001
        return None
    p_cloud = max(0.0, min(1.0, p_cloud))
    complexity = p_cloud * 10.0
    reasons = [f"sklearn:p(cloud)={p_cloud:.3f}", "離線Logistic路由（批次8）"]
    return _decision_from_complexity(complexity, reasons, cloud_threshold)
