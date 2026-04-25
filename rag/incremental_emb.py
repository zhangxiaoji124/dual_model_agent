"""
【創新：增量寫入】切片 + 內容雜湊去重 + 僅新增 upsert

說明：
- 以 chunk 文本 sha256 作為主鍵的一部分，避免重複寫入。
- 對 Chroma 使用 upsert；若 id 已存在則覆寫（內容相同時成本極低）。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from chromadb.api.models.Collection import Collection

from memory.memory_utils import chunk_text, stable_hash


class IncrementalEmbedder:
    def __init__(self, collection: Collection) -> None:
        self.collection = collection

    def upsert_chunks(self, user_id: str, text: str, *, source: str) -> int:
        chunks = chunk_text(text)
        if not chunks:
            return 0
        ids: List[str] = []
        docs: List[str] = []
        metas: List[dict] = []
        new_count = 0
        for ch in chunks:
            h = stable_hash(ch)[:24]
            cid = f"{user_id}:{h}"
            existing = self.collection.get(ids=[cid])
            if existing.get("ids"):
                # 已存在：視為重複內容，跳過寫入（增量語意）
                continue
            ids.append(cid)
            docs.append(ch)
            metas.append({"user_id": user_id, "source": source, "content_hash": h})
            new_count += 1
        if ids:
            self.collection.upsert(ids=ids, documents=docs, metadatas=metas)
        return new_count


def query_private_kb(collection: Collection, user_id: str, query: str, top_k: int = 6) -> List[str]:
    q = (query or "").strip()
    if not q:
        return []
    res = collection.query(
        query_texts=[q],
        n_results=top_k,
        where={"user_id": user_id},
        include=["documents"],
    )
    docs = (res.get("documents") or [[]])[0]
    out: List[str] = []
    for d in docs:
        if isinstance(d, str) and d.strip():
            out.append(d.strip())
    return out


def ingest_private_kb(user_id: str, text: str, *, source: str = "private_kb") -> int:
    """
    將文本增量寫入私有知識庫 collection（與中時記憶共用同一套切片/去重邏輯）。

    source 建議格式：
    - `private_kb`：手動貼上文本
    - `private_kb:notes/a.md`：批次索引時標記來源檔（便於除錯與追溯）
    """
    from rag.chroma_store import get_chroma_store

    col = get_chroma_store().collection_private_kb()
    embedder = IncrementalEmbedder(col)
    return embedder.upsert_chunks(user_id, text, source=source)


def _is_path_under(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def index_private_docs_directory(
    user_id: str,
    *,
    root_dir: Optional[str] = None,
    extensions: Tuple[str, ...] = (".md", ".txt", ".rst"),
    max_file_bytes: int = 2_000_000,
) -> Dict[str, Any]:
    """
    【批次 6：私有文件 pipeline】掃描 PRIVATE_DOCS_DIR（或可覆寫 root_dir），將文本增量寫入私有 KB。

    安全策略：僅索引落在解析後根目錄樹內的檔案；跳過超大檔與讀取失敗檔。
    """
    base = Path(root_dir or os.getenv("PRIVATE_DOCS_DIR", "./data/private_docs")).resolve()
    base.mkdir(parents=True, exist_ok=True)

    norm: List[str] = []
    for e in extensions:
        e2 = str(e).strip().lower()
        if not e2:
            continue
        norm.append(e2 if e2.startswith(".") else f".{e2}")
    exts = tuple(norm) if norm else (".md", ".txt", ".rst")
    per_file: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    files_indexed = 0
    chunks_new = 0

    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in exts:
            continue
        resolved = path.resolve()
        if not _is_path_under(resolved, base):
            errors.append({"file": str(path), "reason": "path_escape"})
            continue
        try:
            size = resolved.stat().st_size
        except OSError as exc:
            errors.append({"file": str(resolved), "reason": f"stat_error:{exc}"})
            continue
        if size > max_file_bytes:
            errors.append({"file": str(resolved), "reason": f"too_large:{size}"})
            continue
        try:
            text = resolved.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            errors.append({"file": str(resolved), "reason": f"read_error:{exc}"})
            continue

        rel = resolved.relative_to(base).as_posix()
        source = f"private_kb:{rel}"
        n = ingest_private_kb(user_id, text, source=source)
        files_indexed += 1
        chunks_new += int(n)
        per_file.append({"path": rel, "new_chunks": int(n), "bytes": int(size)})

    return {
        "root": str(base),
        "extensions": list(exts),
        "files_indexed": files_indexed,
        "new_chunks": chunks_new,
        "per_file": per_file,
        "errors": errors,
    }
