"""
【創新支線】輕量本地模型客戶端（Ollama）

負責：工具意圖解析、子任務拆解、向量檢索輔助提示、基礎 IO 類推理。
透過 HTTP `/api/chat` 與本機 Ollama 通訊，避免綁定特定 SDK 版本。
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import httpx


class OllamaClient:
    def __init__(self, base_url: str, model: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.2,
        format_json: bool = False,
        options: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        非串流聊天。若 format_json=True，要求模型輸出 JSON（仍建議在呼叫端做穩健解析）。
        """
        url = f"{self.base_url}/api/chat"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, **(options or {})},
        }
        if format_json:
            payload["format"] = "json"

        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()

        message = data.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            return ""
        if format_json:
            # 某些模型會在 JSON 外帶空白；嘗試擷取第一個 JSON 物件
            content = content.strip()
            try:
                json.loads(content)
            except json.JSONDecodeError:
                start = content.find("{")
                end = content.rfind("}")
                if start != -1 and end != -1 and end > start:
                    content = content[start : end + 1]
        return content
