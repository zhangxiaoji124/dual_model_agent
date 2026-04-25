"""
【創新：短時記憶】滑動窗口 + 自動對話壓縮

策略：
- 以「訊息則數 + 粗估 token」雙閾值觸發壓縮。
- 壓縮時呼叫本地模型產生高密度摘要，保留最近若干原訊息避免失真。
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

from memory.memory_utils import rough_token_count


@dataclass
class ChatTurn:
    role: str
    content: str


@dataclass
class ShortTermMemory:
    user_id: str
    max_turns: int = 24
    max_tokens_soft: int = 2800
    keep_last_turns: int = 6
    _turns: Deque[ChatTurn] = field(default_factory=deque)

    def append(self, role: str, content: str) -> None:
        self._turns.append(ChatTurn(role=role, content=content))
        self._enforce_window()

    def _enforce_window(self) -> None:
        while len(self._turns) > self.max_turns:
            self._turns.popleft()

    def estimated_tokens(self) -> int:
        return sum(rough_token_count(f"{t.role}:{t.content}") for t in self._turns)

    def as_messages(self) -> List[Dict[str, str]]:
        return [{"role": t.role, "content": t.content} for t in self._turns]

    def as_prompt_block(self) -> str:
        lines = [f"{t.role}: {t.content}" for t in self._turns]
        return "\n".join(lines)

    def maybe_compress(self, ollama_client, *, model_hint: str) -> Optional[str]:
        """
        若超過 token 閾值：將舊訊息壓縮為單一摘要訊息（system），保留最近 keep_last_turns。
        回傳摘要文字（若未觸發則 None）。
        """
        if self.estimated_tokens() < self.max_tokens_soft:
            return None
        if len(self._turns) <= self.keep_last_turns + 1:
            return None

        old = list(self._turns)[: -self.keep_last_turns]
        recent = list(self._turns)[-self.keep_last_turns :]
        transcript = "\n".join(f"{x.role}: {x.content}" for x in old)

        messages = [
            {
                "role": "system",
                "content": (
                    "你是對話壓縮器。請用繁體中文，將下列對話壓縮成高密度摘要，"
                    "保留關鍵約束、數字、人名、檔名、未解問題與已確認結論。"
                    "禁止虛構。輸出 JSON：{\"summary\":\"...\"}"
                ),
            },
            {"role": "user", "content": transcript},
        ]
        raw = ollama_client.chat(messages, temperature=0.1, format_json=True)
        summary = ""
        try:
            obj = json.loads(raw)
            summary = str(obj.get("summary", "")).strip()
        except json.JSONDecodeError:
            summary = raw.strip()

        self._turns.clear()
        if summary:
            self._turns.append(ChatTurn(role="system", content=f"[對話壓縮摘要] {summary}"))
        for t in recent:
            self._turns.append(t)
        self._enforce_window()
        return summary or None
