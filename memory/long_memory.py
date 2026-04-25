"""
【創新：長時記憶】重要度打分 + 自適應遺忘 + 低頻歸檔

機制：
- 每條記憶維護 score、access_count、last_access_ts。
- 週期性 decay：score *= decay_factor。
- 低於 archive_threshold 的條目移到 archived（仍保留於檔案，預設檢索跳過）。
- 召回：簡化為「關鍵詞重合 + 重要度」加權排序（可替換為向量召回而不改檔案格式）。
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class LongMemoryItem:
    id: str
    text: str
    score: float
    access_count: int
    last_access: float
    archived: bool = False
    tags: List[str] = field(default_factory=list)

    @staticmethod
    def from_dict(obj: Dict[str, Any]) -> "LongMemoryItem":
        return LongMemoryItem(
            id=str(obj["id"]),
            text=str(obj["text"]),
            score=float(obj.get("score", 1.0)),
            access_count=int(obj.get("access_count", 0)),
            last_access=float(obj.get("last_access", time.time())),
            archived=bool(obj.get("archived", False)),
            tags=list(obj.get("tags") or []),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "score": self.score,
            "access_count": self.access_count,
            "last_access": self.last_access,
            "archived": self.archived,
            "tags": self.tags,
        }


class LongTermMemoryStore:
    def __init__(self, user_id: str, base_dir: Path) -> None:
        self.user_id = user_id
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.base_dir / f"{self._safe_user_id(user_id)}_long.json"
        self._lock = threading.Lock()
        self._items: Dict[str, LongMemoryItem] = {}
        self._load()

    @staticmethod
    def _safe_user_id(user_id: str) -> str:
        keep = [c if c.isalnum() or c in ("-", "_") else "_" for c in user_id.strip()]
        return "".join(keep) or "default"

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return
        items = data.get("items") or []
        for it in items:
            obj = LongMemoryItem.from_dict(it)
            self._items[obj.id] = obj
        self._flush()

    def _flush(self) -> None:
        payload = {"user_id": self.user_id, "items": [x.to_dict() for x in self._items.values()]}
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def upsert_note(self, text: str, *, boost: float = 1.0, tags: Optional[List[str]] = None) -> str:
        t = text.strip()
        if not t:
            return ""
        with self._lock:
            mem_id = f"lm_{int(time.time() * 1000)}"
            item = LongMemoryItem(
                id=mem_id,
                text=t,
                score=float(boost),
                access_count=0,
                last_access=time.time(),
                archived=False,
                tags=tags or [],
            )
            self._items[mem_id] = item
            self._flush()
            return mem_id

    def touch(self, mem_id: str) -> None:
        with self._lock:
            it = self._items.get(mem_id)
            if not it:
                return
            it.access_count += 1
            it.last_access = time.time()
            it.score += 0.15
            self._flush()

    def decay_and_archive(
        self,
        *,
        decay_factor: float = 0.92,
        archive_threshold: float = 0.35,
    ) -> Tuple[int, int]:
        """
        回傳 (decayed_count, archived_count)。
        調試：可在每次對話後呼叫，或於管理 API 手動觸發。
        """
        decayed = 0
        archived = 0
        now = time.time()
        with self._lock:
            for it in self._items.values():
                if it.archived:
                    continue
                old = it.score
                it.score *= decay_factor
                if it.score < old:
                    decayed += 1
                # 長時間未訪問則加速衰減
                idle_hours = max(0.0, (now - it.last_access) / 3600.0)
                if idle_hours > 24:
                    it.score *= max(0.5, 1.0 - min(0.5, idle_hours / (24 * 14)))
                if it.score < archive_threshold:
                    it.archived = True
                    archived += 1
            self._flush()
        return decayed, archived

    def retrieve(self, query: str, top_k: int = 5, include_archived: bool = False) -> List[str]:
        q = (query or "").strip().lower()
        tokens = [x for x in _tokenize(q) if len(x) > 1]
        scored: List[Tuple[float, LongMemoryItem]] = []
        with self._lock:
            for it in self._items.values():
                if it.archived and not include_archived:
                    continue
                s = it.score + _lexical_overlap(tokens, it.text.lower()) * 2.0
                s += min(1.5, it.access_count * 0.05)
                scored.append((s, it))
        scored.sort(key=lambda x: x[0], reverse=True)
        out: List[str] = []
        for _, it in scored[:top_k]:
            out.append(f"(score={it.score:.2f}) {it.text}")
        return out

    def list_items_debug(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [x.to_dict() for x in self._items.values()]


def _tokenize(text: str) -> List[str]:
    buf: List[str] = []
    cur = ""
    for ch in text:
        if ch.isalnum():
            cur += ch
        else:
            if cur:
                buf.append(cur)
                cur = ""
    if cur:
        buf.append(cur)
    return buf


def _lexical_overlap(query_tokens: List[str], doc_lower: str) -> float:
    if not query_tokens:
        return 0.0
    hit = sum(1 for t in query_tokens if t in doc_lower)
    return hit / max(1, len(set(query_tokens)))
