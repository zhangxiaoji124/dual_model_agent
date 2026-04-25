"""
【創新支線】雲端高階模型客戶端（OpenAI 相容：OpenAI / DeepSeek 等）

負責：全局反思、結果校驗、失敗回溯、任務重規劃。
統一走 Chat Completions 介面，可用 base_url 切換供應商。
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from openai import OpenAI


class CloudLLMClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> str:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        completion = self._client.chat.completions.create(**kwargs)
        choice = completion.choices[0].message
        content = choice.content or ""
        if json_mode:
            content = content.strip()
            try:
                json.loads(content)
            except json.JSONDecodeError:
                start = content.find("{")
                end = content.rfind("}")
                if start != -1 and end != -1 and end > start:
                    content = content[start : end + 1]
        return content
