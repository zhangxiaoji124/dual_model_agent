"""
【記憶子系統共用】雜湊、切片、token 粗估、會話協調器。

說明：
- token 粗估採 tiktoken（若不可用則退化为字元數/4）。
- MemoryCoordinator 聚合短/中/長三層，供 LangGraph 節點單點取用。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Iterable, List, Optional

try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:  # noqa: BLE001
    _ENC = None


def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rough_token_count(text: str) -> int:
    if not text:
        return 0
    if _ENC is not None:
        return len(_ENC.encode(text))
    return max(1, len(text) // 4)


def chunk_text(text: str, max_chars: int = 480, overlap: int = 40) -> List[str]:
    """固定字元窗口切片（中時記憶增量寫入用）。"""
    t = text.strip()
    if not t:
        return []
    chunks: List[str] = []
    start = 0
    n = len(t)
    while start < n:
        end = min(n, start + max_chars)
        piece = t[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(0, end - overlap)
    return chunks


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class MemoryCoordinator:
    """
    會話級協調器：持有三層記憶實例（延遲建立於構造函式外部以避免循環引用時可選）。
    """

    user_id: str
    short: Optional[Any] = None
    medium: Optional[Any] = None
    long: Optional[Any] = None

    def build_context_block(self, query: str, max_chars: int = 3500) -> str:
        parts: List[str] = []
        if self.short:
            parts.append("【短時記憶窗口】\n" + self.short.as_prompt_block())
        if self.medium:
            hits = self.medium.search(query, top_k=6)
            if hits:
                parts.append("【中時向量片段】\n" + "\n---\n".join(hits))
        if self.long:
            long_hits = self.long.retrieve(query, top_k=5)
            if long_hits:
                parts.append("【長時重要記憶】\n" + "\n---\n".join(long_hits))
        block = "\n\n".join(parts).strip()
        if len(block) > max_chars:
            return block[:max_chars] + "\n...[裁剪]"
        return block


def merge_lines(lines: Iterable[str]) -> str:
    return "\n".join(x.strip() for x in lines if x and x.strip())


def build_memory_coordinator(user_id: str) -> "MemoryCoordinator":
    """
    建立單一使用者的三層記憶協調器（集中工廠，避免 main.py 膨脹）。
    """
    import os
    from pathlib import Path

    from memory.long_memory import LongTermMemoryStore
    from memory.medium_memory import MediumTermMemory
    from memory.short_memory import ShortTermMemory
    from rag.chroma_store import get_chroma_store

    store_dir = Path(os.getenv("MEMORY_STORE_DIR", "./data/memory"))
    store = get_chroma_store()
    return MemoryCoordinator(
        user_id=user_id,
        short=ShortTermMemory(user_id),
        medium=MediumTermMemory(user_id, store),
        long=LongTermMemoryStore(user_id, store_dir),
    )


def persist_interaction_turn(coord: MemoryCoordinator, user_msg: str, assistant_msg: str, ollama_client) -> None:
    """
    回合結束後寫回短/中/長記憶：
    - 短：append + 可能觸發壓縮
    - 中：增量切片向量
    - 長：對較長回覆做弱假設式固化（可替換為顯式「重要性模型」）
    """
    coord.short.append("user", user_msg)
    coord.short.append("assistant", assistant_msg)
    coord.short.maybe_compress(ollama_client, model_hint="")
    coord.medium.ingest_text(f"{user_msg}\n{assistant_msg}", source="dialog")
    if len(assistant_msg) > 240:
        coord.long.upsert_note(assistant_msg[:1200], boost=0.8, tags=["auto_long"])

