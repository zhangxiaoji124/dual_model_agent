"""
【核心創新】自研「任務複雜度判別器 + 異構雙 LLM 動態路由」

目標：
- 以可解釋的啟發式特徵（長度、結構、關鍵詞、是否需外部知識）估算複雜度分數。
- 依分數門檻在「本地 Ollama」與「雲端高階模型」之間切換，節省算力與成本。
- 輸出路由決策字典，便於 LangGraph 節點記錄與答辯展示。
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional


class RouteTarget(str, Enum):
    LOCAL = "local"
    CLOUD = "cloud"


@dataclass
class RouteDecision:
    target: RouteTarget
    complexity: float
    reasons: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target": self.target.value,
            "complexity": self.complexity,
            "reasons": self.reasons,
        }


class TaskComplexityEstimator:
    """
    複雜度判別器（自研啟發式，可替換為小型分類模型而不改上層介面）。
    """

    _CLOUD_HINTS = re.compile(
        r"(證明|數學歸納|嚴格證明|形式化|架構設計|安全證明|複雜度分析|"
        r"反例|悖論|多步推理|跨文件|對比.*?與.*?|最佳化證明|"
        r"proof|formal|architecture|security\s*proof)",
        re.IGNORECASE,
    )
    _TOOL_HINTS = re.compile(
        r"(搜索|搜尋|查一下|search|網上|新聞|股票|匯率|天氣|"
        r"讀取文件|打開.*?\.txt|打開.*?\.md|計算|calculate)",
        re.IGNORECASE,
    )
    _SIMPLE_HINTS = re.compile(
        r"(現在幾點|時間|hello|你好|謝謝|hi\b|幫我打招呼)",
        re.IGNORECASE,
    )

    def score(self, user_text: str) -> tuple[float, List[str]]:
        text = (user_text or "").strip()
        reasons: List[str] = []
        score = 0.0

        # 長度與結構
        n = len(text)
        score += min(3.0, n / 400.0)
        if n > 800:
            reasons.append("長文本傾向需要全局校驗與分段規劃")
        if text.count("\n") >= 6:
            score += 0.8
            reasons.append("多段落/多條列點，拆解成本高")

        # 關鍵詞
        if self._CLOUD_HINTS.search(text):
            score += 2.5
            reasons.append("偵測到高階推理/設計類關鍵詞，傾向雲端")

        if self._TOOL_HINTS.search(text):
            score += 0.6
            reasons.append("偵測到工具/檢索意圖，本地模型擅長工具編排")

        if self._SIMPLE_HINTS.search(text) and n < 120:
            score -= 1.2
            reasons.append("偵測到輕量問候/時間類短問答，傾向本地")

        # 中英混雜比例（粗略）
        non_ascii = sum(1 for ch in text if ord(ch) > 127)
        ratio = non_ascii / max(1, n)
        if ratio > 0.35:
            score += 0.2

        # 數學符號密度
        sym = sum(text.count(x) for x in ["+", "-", "*", "/", "^", "=", "∑", "∫"])
        if sym >= 6:
            score += 1.0
            reasons.append("數學符號密度偏高")

        # 夾逼到合理區間
        score = max(0.0, min(10.0, score))
        if not reasons:
            reasons.append("未命中強特徵：以分數門檻決策")
        return score, reasons


def _decision_from_complexity(complexity: float, reasons: List[str], cloud_threshold: float) -> RouteDecision:
    if complexity >= cloud_threshold:
        return RouteDecision(target=RouteTarget.CLOUD, complexity=complexity, reasons=list(reasons))
    return RouteDecision(target=RouteTarget.LOCAL, complexity=complexity, reasons=list(reasons))


def _ollama_route_decision(user_text: str) -> Optional[RouteDecision]:
    """
    【批次 7】以本地 Ollama 作為「小型分類頭」輸出 JSON 路由判決（非 sklearn，部署最輕）。

    失敗時回傳 None，由上層回退啟發式。
    """
    try:
        from llm.llm_factory import get_ollama_client
    except Exception:  # noqa: BLE001
        return None

    ollama = get_ollama_client()
    system = (
        "你是任務路由微分類器。請只輸出 JSON，欄位："
        "{\"target\":\"local或cloud\",\"complexity\":0到10的數字,\"reasons\":[\"...\"]}\n"
        "判定：嚴格證明/大型架構/深度安全或數學推演→cloud；"
        "工具調用、檢索、檔案讀取、日常問答→local。"
    )
    payload = (user_text or "").strip()[:8000]
    if not payload:
        return None
    try:
        raw = ollama.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": payload}],
            temperature=0.0,
            format_json=True,
        )
        obj = json.loads(raw)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(obj, dict):
        return None
    tgt_raw = str(obj.get("target", "")).strip().lower()
    target = RouteTarget.CLOUD if "cloud" in tgt_raw else RouteTarget.LOCAL
    try:
        comp = float(obj.get("complexity", 5.0))
    except (TypeError, ValueError):
        comp = 5.0
    comp = max(0.0, min(10.0, comp))
    rs = obj.get("reasons")
    if isinstance(rs, list):
        reasons = [str(x) for x in rs if str(x).strip()][:6]
    else:
        reasons = [str(rs)] if rs is not None and str(rs).strip() else []
    reasons = list(reasons) + ["LLM微分類器路由（批次7）"]
    return RouteDecision(target=target, complexity=comp, reasons=reasons)


def _router_mode() -> str:
    return os.getenv("ROUTER_MODE", "heuristic").strip().lower()


class DualModelRouter:
    """
    雙模型調度器：根據複雜度門檻選擇主推理端點。

    門檻可視實際模型能力調整；預設偏向「能本地就本地」。
    """

    def __init__(self, cloud_threshold: float = 4.2) -> None:
        self.estimator = TaskComplexityEstimator()
        self.cloud_threshold = cloud_threshold

    def route(self, user_text: str) -> RouteDecision:
        """
        ROUTER_MODE（.env）：
        - heuristic：純啟發式（預設）
        - ollama：優先 LLM JSON 分類，失敗回退啟發式
        - hybrid：融合分數 = 0.5*啟發式 + 0.5*LLM complexity（LLM 失敗則純啟發式）
        - sklearn：離線 LogisticRegression（批次 8），失敗回退啟發式
        - hybrid_ml：0.5*啟發式 + 0.5*sklearn complexity（sklearn 失敗則純啟發式）
        - onnx：ONNXRuntime 推論（批次 9，需 ROUTER_ONNX_PATH），失敗回退啟發式
        - hybrid_onnx：0.5*啟發式 + 0.5*onnx complexity（onnx 失敗則純啟發式）
        """
        mode = _router_mode()
        h_score, h_reasons = self.estimator.score(user_text)

        if mode == "heuristic":
            return _decision_from_complexity(h_score, h_reasons, self.cloud_threshold)

        if mode == "onnx":
            from core.router_onnx import onnx_route_decision

            od = onnx_route_decision(user_text, self.cloud_threshold)
            if od is not None:
                return od
            reasons_fb = list(h_reasons) + ["ONNX路由不可用：回退啟發式"]
            return _decision_from_complexity(h_score, reasons_fb, self.cloud_threshold)

        if mode == "hybrid_onnx":
            from core.router_onnx import onnx_route_decision

            od = onnx_route_decision(user_text, self.cloud_threshold)
            if od is None:
                return _decision_from_complexity(h_score, h_reasons, self.cloud_threshold)
            blended = 0.5 * h_score + 0.5 * float(od.complexity)
            reasons = list(h_reasons) + [f"hybrid_onnx：融合分數={blended:.2f}"]
            return _decision_from_complexity(blended, reasons, self.cloud_threshold)

        if mode == "sklearn":
            from core.router_ml import sklearn_route_decision

            sd = sklearn_route_decision(user_text, self.cloud_threshold)
            if sd is not None:
                return sd
            reasons_fb = list(h_reasons) + ["sklearn路由不可用：回退啟發式"]
            return _decision_from_complexity(h_score, reasons_fb, self.cloud_threshold)

        if mode == "hybrid_ml":
            from core.router_ml import sklearn_route_decision

            sd = sklearn_route_decision(user_text, self.cloud_threshold)
            if sd is None:
                return _decision_from_complexity(h_score, h_reasons, self.cloud_threshold)
            blended = 0.5 * h_score + 0.5 * float(sd.complexity)
            reasons = list(h_reasons) + [f"hybrid_ml：融合分數={blended:.2f}"]
            return _decision_from_complexity(blended, reasons, self.cloud_threshold)

        if mode == "ollama":
            llm_dec = _ollama_route_decision(user_text)
            if llm_dec is not None:
                return llm_dec
            reasons_fb = list(h_reasons) + ["LLM路由失敗：回退啟發式"]
            return _decision_from_complexity(h_score, reasons_fb, self.cloud_threshold)

        if mode == "hybrid":
            llm_dec = _ollama_route_decision(user_text)
            if llm_dec is None:
                return _decision_from_complexity(h_score, h_reasons, self.cloud_threshold)
            blended = 0.5 * h_score + 0.5 * float(llm_dec.complexity)
            reasons = list(h_reasons) + list(llm_dec.reasons) + [f"hybrid：融合分數={blended:.2f}"]
            return _decision_from_complexity(blended, reasons, self.cloud_threshold)

        # 未知模式：保守回退
        return _decision_from_complexity(h_score, h_reasons, self.cloud_threshold)

    def route_planning(self, user_text: str) -> RouteDecision:
        """
        規劃階段路由：預設以本地為主；若複雜度極高改走雲端規劃。
        """
        base = self.route(user_text)
        if base.complexity >= max(self.cloud_threshold + 1.5, 6.0):
            return RouteDecision(
                target=RouteTarget.CLOUD,
                complexity=base.complexity,
                reasons=base.reasons + ["規劃階段升級雲端：複雜度極高"],
            )
        return RouteDecision(
            target=RouteTarget.LOCAL,
            complexity=base.complexity,
            reasons=base.reasons + ["規劃階段預設本地：降低成本"],
        )


_TIME_OR_CLOCK_QUERY = re.compile(
    r"(現在幾點|目前幾點|幾點了|什麼時間|what\s*time|current\s*time)",
    re.IGNORECASE,
)


def is_trivial_chitchat(user_text: str) -> bool:
    """
    純寒暄／致謝等極短輪次：不應走工具編排（易遭記憶上下文干擾而答非所問）。

    排除「問時間」類（應保留工具閉環呼叫 time）。
    """
    t = (user_text or "").strip()
    if not t or len(t) > 100:
        return False
    if _TIME_OR_CLOCK_QUERY.search(t):
        return False
    if TaskComplexityEstimator._TOOL_HINTS.search(t):
        return False
    if TaskComplexityEstimator._SIMPLE_HINTS.search(t):
        return True
    return False


def softmax_weights(scores: List[float]) -> List[float]:
    """工具函式：展示「非模板化」數學小工具（答辯可講）。若無需可忽略。"""
    if not scores:
        return []
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    z = sum(exps) or 1.0
    return [e / z for e in exps]
