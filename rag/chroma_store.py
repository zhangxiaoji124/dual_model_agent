"""
【向量儲存】Chroma 持久化封裝：分 collection 管理「中時記憶」與「私有知識庫」。

設計重點：
- 使用內建 embedding 函式，降低部署摩擦。
- 以 metadata.user_id 做會話隔離查詢。
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

import chromadb
from chromadb.api.models.Collection import Collection


class ChromaStore:
    def __init__(self, persist_dir: str) -> None:
        self.persist_dir = persist_dir
        os.makedirs(persist_dir, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_dir)

    def _collection(self, name: str) -> Collection:
        return self._client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    def collection_medium_memory(self) -> Collection:
        return self._collection("medium_memory_v1")

    def collection_private_kb(self) -> Collection:
        return self._collection("private_kb_v1")


@lru_cache(maxsize=1)
def get_chroma_store() -> ChromaStore:
    persist = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma")
    return ChromaStore(persist_dir=persist)
