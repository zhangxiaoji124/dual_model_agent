"""
【內建工具】受限本地文件讀取：強制走檔案沙箱白名單。
"""

from __future__ import annotations

import os

from rag.chroma_store import get_chroma_store
from rag.incremental_emb import query_private_kb
from sandbox.file_sandbox import FileSandboxError, get_file_sandbox_from_env


def tool_read_sandbox_file(relative_path: str) -> str:
    rel = (relative_path or "").strip()
    if not rel:
        return "[讀檔] 空路徑"
    try:
        fs = get_file_sandbox_from_env()
        content = fs.read_text(rel)
        max_preview = int(os.getenv("DOC_READER_MAX_CHARS", "12000"))
        if len(content) > max_preview:
            content = content[:max_preview] + "\n...[已截斷]"
        return f"[讀檔:{rel}]\n{content}"
    except FileSandboxError as exc:
        return f"[讀檔] 拒絕：{exc}"
    except OSError as exc:
        return f"[讀檔] IO 錯誤：{exc}"


def tool_private_kb_search(user_id: str, query: str) -> str:
    """
    【內建工具】私有知識庫向量檢索（Chroma collection: private_kb_v1）。

    斷網或搜尋失敗時，由 Agent 節點改走此工具完成降級推理。
    """
    q = (query or "").strip()
    if not q:
        return "[私有RAG] 空查詢"
    col = get_chroma_store().collection_private_kb()
    hits = query_private_kb(col, user_id=user_id, query=q, top_k=6)
    if not hits:
        return "[私有RAG] 無命中片段（可先將文本寫入 SANDBOX 並觸發索引 API）"
    return "[私有RAG-命中片段]\n" + "\n---\n".join(hits)
