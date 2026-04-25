"""
預熱 Chroma 內建 embedding（首次會下載 ONNX，避免第一次 /api/agent/chat 逾時）。

【使用】啟動後先 GET /api/warmup，或設 WARMUP_ON_STARTUP=true 於服務啟動時執行。
"""

from __future__ import annotations

import time
from typing import Any, Dict

from rag.chroma_store import get_chroma_store


def warmup_chroma_embeddings() -> Dict[str, Any]:
    """
    觸發兩個 collection 各做一次微型 query，強制載入預設嵌入模型到記憶體/快取。
    """
    t0 = time.perf_counter()
    store = get_chroma_store()
    mm = store.collection_medium_memory()
    pk = store.collection_private_kb()
    # 各查 1 筆即可觸發 embedding 管線（無資料時仍會跑 encode）
    mm.query(query_texts=["__warmup__"], n_results=1)
    pk.query(query_texts=["__warmup__"], n_results=1)
    elapsed = time.perf_counter() - t0
    return {
        "ok": True,
        "elapsed_sec": round(elapsed, 3),
        "collections": ["medium_memory_v1", "private_kb_v1"],
        "note": "首次執行可能需下載 ~80MB 模型，耗時屬正常；完成後後續請求會快很多。",
    }
