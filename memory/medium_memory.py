"""
【創新：中時記憶】增量切片向量入庫 + 重複內容去重

與一般 RAG 差異：
- 以「使用者維度 + 內容雜湊」做 idempotent upsert，僅新增片段寫入 Chroma。
- 檢索結果回灌到規劃/執行提示，形成「生命週期中時層」。
"""

from __future__ import annotations

from typing import List

from memory.memory_utils import chunk_text, normalize_ws, stable_hash
from rag.chroma_store import ChromaStore
from rag.incremental_emb import IncrementalEmbedder


class MediumTermMemory:
    def __init__(self, user_id: str, store: ChromaStore) -> None:
        self.user_id = user_id
        self.store = store
        self.collection = store.collection_medium_memory()
        self.embedder = IncrementalEmbedder(self.collection)

    def ingest_text(self, text: str, *, source: str = "dialog") -> int:
        t = normalize_ws(text)
        if not t:
            return 0
        return self.embedder.upsert_chunks(self.user_id, t, source=source)

    def search(self, query: str, top_k: int = 6) -> List[str]:
        q = normalize_ws(query)
        if not q:
            return []
        qid = f"query:{self.user_id}:{stable_hash(q)}"
        res = self.collection.query(
            query_texts=[q],
            n_results=top_k,
            where={"user_id": self.user_id},
            include=["documents", "distances"],
        )
        docs = (res.get("documents") or [[]])[0]
        flat: List[str] = []
        for d in docs:
            if isinstance(d, str) and d.strip():
                flat.append(d.strip())
        return flat

    def ingest_chunks_explicit(self, chunks: List[str], *, source: str) -> int:
        """測試或外部資料匯入用。"""
        n = 0
        for c in chunks:
            n += self.embedder.upsert_chunks(self.user_id, c, source=source)
        return n

    def chunk_only(self, text: str) -> List[str]:
        return chunk_text(text)
