"""
【核心創新】高階模型反思 / 校驗 / 重規劃模組

職責拆分：
- validate：對「執行結果 + 工具日誌」做一致性與完整性檢查。
- reflect：失敗時回溯原因與風險點。
- replan：基於反思輸出可執行的新計畫。

降級策略：若無雲端 Key，則改由本地模型以較弱約束完成同結構輸出。
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional, Tuple

from llm.cloud_llm_client import CloudLLMClient
from llm.ollama_client import OllamaClient


def _parse_json_obj(text: str) -> Dict[str, Any]:
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


def validate_answer(
    *,
    cloud: Optional[CloudLLMClient],
    ollama: OllamaClient,
    user_message: str,
    plan: str,
    execution_log: str,
    candidate_answer: str,
) -> Tuple[bool, str]:
    system = (
        "你是嚴格校驗器。請閱讀使用者問題、計畫、工具執行日誌與候選回答。"
        "若候選回答充分、可信且與工具日誌一致，ok=true；否則 ok=false 並給出可操作的修正建議。"
        "只輸出 JSON：{\"ok\": true/false, \"feedback\": \"...\"}"
    )
    user = json.dumps(
        {
            "user_message": user_message,
            "plan": plan,
            "execution_log": execution_log,
            "candidate_answer": candidate_answer,
        },
        ensure_ascii=False,
    )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    raw = ""
    if cloud:
        try:
            raw = cloud.chat(messages, temperature=0.1, json_mode=True)
        except Exception:  # noqa: BLE001
            raw = ""
    if not raw.strip():
        raw = ollama.chat(messages, temperature=0.1, format_json=True)
    obj = _parse_json_obj(raw)
    ok = bool(obj.get("ok", False))
    feedback = str(obj.get("feedback", "")).strip() or "（校驗器未提供 feedback）"
    return ok, feedback


def reflect_failure(
    *,
    cloud: Optional[CloudLLMClient],
    ollama: OllamaClient,
    user_message: str,
    plan: str,
    execution_log: str,
    validation_feedback: str,
) -> str:
    system = (
        "你是全局反思引擎（繁體中文）。請指出失敗根因、遺漏工具步驟、以及下一步應補強的檢查點。"
        "不要重複唸日誌；要給出可執行的反思結論。"
    )
    payload = json.dumps(
        {
            "user_message": user_message,
            "plan": plan,
            "execution_log": execution_log,
            "validation_feedback": validation_feedback,
        },
        ensure_ascii=False,
    )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": payload}]
    if cloud:
        try:
            return cloud.chat(messages, temperature=0.25)
        except Exception:  # noqa: BLE001
            pass
    return ollama.chat(messages, temperature=0.25)


def replan(
    *,
    cloud: Optional[CloudLLMClient],
    ollama: OllamaClient,
    user_message: str,
    old_plan: str,
    reflection: str,
) -> str:
    system = (
        "你是重規劃器（繁體中文）。基於反思輸出新的分步計畫，必要時要求增加工具步驟。"
        "輸出 JSON：{\"plan\":\"...\"}"
    )
    payload = json.dumps(
        {"user_message": user_message, "old_plan": old_plan, "reflection": reflection},
        ensure_ascii=False,
    )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": payload}]
    raw = ""
    if cloud:
        try:
            raw = cloud.chat(messages, temperature=0.25, json_mode=True)
        except Exception:  # noqa: BLE001
            raw = ""
    if not raw.strip():
        raw = ollama.chat(messages, temperature=0.25, format_json=True)
    obj = _parse_json_obj(raw)
    plan = str(obj.get("plan", "")).strip()
    if plan:
        return plan
    return raw.strip()
