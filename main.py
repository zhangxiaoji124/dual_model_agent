"""
FastAPI 應用入口：掛載雙模型 Agent（LangGraph）、記憶持久化與私有知識庫索引 API。

【答辯提示】本檔只做「組裝與 I/O」，核心創新在 core/、memory/、rag/、sandbox/。
"""

from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

load_dotenv()

from middleware.rate_limit import RateLimitMiddleware
from utils.logging_config import setup_logging

logger = setup_logging()

from core.agent_graph import (  # noqa: E402
    get_checkpoint_runtime_info,
    get_checkpoint_state,
    list_checkpoint_history,
    run_agent_turn,
    shutdown_checkpoint_resources,
)
from core.router_onnx import onnx_runtime_status  # noqa: E402
from llm.llm_factory import get_ollama_client, llm_health_probe  # noqa: E402
from memory.memory_utils import build_memory_coordinator, persist_interaction_turn  # noqa: E402
from rag.incremental_emb import index_private_docs_directory, ingest_private_kb  # noqa: E402
from rag.warmup import warmup_chroma_embeddings  # noqa: E402


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("服務啟動中...")
    if os.getenv("WARMUP_ON_STARTUP", "").strip().lower() in ("1", "true", "yes"):
        try:
            warmup_chroma_embeddings()
            logger.info("Chroma 預熱完成")
        except Exception:
            logger.exception("WARMUP_ON_STARTUP: Chroma 預熱失敗")
    yield
    logger.info("服務關閉中...")
    shutdown_checkpoint_resources()


app = FastAPI(
    title="DualModel Lifecycle AI Agent",
    version="1.0.0",
    description="異構雙模型 + 分層記憶 + 沙箱 — API 入口",
    lifespan=lifespan,
)

app.add_middleware(RateLimitMiddleware)

_sessions_lock = threading.Lock()
_sessions: Dict[str, Any] = {}


def _get_coordinator(user_id: str):
    with _sessions_lock:
        if user_id not in _sessions:
            _sessions[user_id] = build_memory_coordinator(user_id)
        return _sessions[user_id]


class ChatRequest(BaseModel):
    user_id: str = Field(default="demo", description="會話隔離鍵：每個 user_id 獨立記憶空間")
    message: str = Field(..., min_length=1, description="使用者輸入")
    thread_id: Optional[str] = Field(
        default=None,
        description="LangGraph checkpoint thread_id；不提供則每次自動新建，避免狀態跨請求殘留",
    )
    tenant_id: Optional[str] = Field(
        default=None,
        description="【批次9】多租戶 checkpoint 前綴（優先於 .env 的 CHECKPOINT_TENANT_ID）；回放時須與當初一致",
    )


class IndexTextRequest(BaseModel):
    user_id: str = Field(default="demo")
    text: str = Field(..., min_length=1, description="寫入私有知識庫的文本（會切片+去重）")


class IndexDirectoryRequest(BaseModel):
    user_id: str = Field(default="demo")
    root_dir: Optional[str] = Field(default=None, description="預設使用 .env 的 PRIVATE_DOCS_DIR")
    extensions: List[str] = Field(default_factory=lambda: [".md", ".txt", ".rst"])


class DecayRequest(BaseModel):
    user_id: str = Field(default="demo")
    decay_factor: float = Field(default=0.92, ge=0.5, le=1.0)
    archive_threshold: float = Field(default=0.35, ge=0.0, le=1.0)


@app.get("/health")
def health():
    ok, detail = llm_health_probe()
    cloud_on = bool(os.getenv("OPENAI_API_KEY", "").strip())
    onnx_ok, onnx_detail = onnx_runtime_status()
    hints: List[str] = []
    if not ok:
        hints.append("本地推理需 Ollama：請確認服務已啟動後再呼叫 /api/agent/chat。")
        hints.append("向量檢索首次較慢：建議先 GET /api/warmup 或設 WARMUP_ON_STARTUP=true。")
    rm = os.getenv("ROUTER_MODE", "heuristic").strip().lower()
    if "onnx" in rm and not onnx_ok:
        hints.append(
            "ROUTER_MODE 含 onnx 但 ONNX 路由未就緒：請 pip install onnxruntime 並執行 "
            "python scripts/export_router_onnx.py，再設定 ROUTER_ONNX_PATH。"
        )
    return {
        "status": "ok" if ok else "degraded",
        "ollama": {"ok": ok, "detail": detail, "base_url": os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")},
        "cloud_configured": cloud_on,
        "checkpoint": get_checkpoint_runtime_info(),
        "router_mode": os.getenv("ROUTER_MODE", "heuristic").strip(),
        "router_onnx": {"ok": onnx_ok, "detail": onnx_detail, "path": os.getenv("ROUTER_ONNX_PATH", "").strip() or None},
        "checkpoint_tenant_env": os.getenv("CHECKPOINT_TENANT_ID", "").strip() or None,
        "hints": hints,
    }


@app.get("/api/warmup")
def api_warmup():
    """
    預熱 Chroma 嵌入模型（首次約下載 80MB，可能需數十秒～數分鐘視網速而定）。

    建議：安裝依賴後、第一次對話前呼叫本端點，避免 Streamlit/前端逾時。
    """
    try:
        chroma = warmup_chroma_embeddings()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"warmup_failed:{exc}") from exc
    o_ok, o_detail = llm_health_probe()
    return {
        "chroma": chroma,
        "ollama": {"ok": o_ok, "detail": o_detail},
        "next_steps": (
            "若 ollama.ok 為 false：請啟動 Ollama 並執行 ollama pull <OLLAMA_MODEL>。"
            "若 chroma 已 ok：可開始 POST /api/agent/chat。"
        ),
    }


@app.get("/")
def root():
    return {"message": "DualModel Agent API", "docs": "/docs"}


@app.post("/api/agent/chat")
def api_agent_chat(req: ChatRequest):
    logger.info(f"收到對話請求: user_id={req.user_id}, message_length={len(req.message)}")
    coord = _get_coordinator(req.user_id)
    try:
        result = run_agent_turn(
            user_id=req.user_id,
            user_message=req.message,
            coord=coord,
            thread_id=req.thread_id,
            tenant_id=req.tenant_id,
        )
        logger.info(f"對話完成: user_id={req.user_id}, thread_id={result.get('graph_meta', {}).get('checkpoint_thread_id')}")
    except Exception as exc:
        logger.exception(f"Agent 執行失敗: {exc}")
        raise HTTPException(status_code=500, detail=f"agent_failed:{exc}") from exc

    final = str(result.get("final_answer", "")).strip()
    try:
        persist_interaction_turn(coord, req.message, final, get_ollama_client())
    except Exception as exc:
        logger.warning(f"記憶寫入失敗: {exc}")
        result["memory_persist_error"] = str(exc)
    return result


@app.post("/api/private_kb/index_text")
def api_index_private_kb(req: IndexTextRequest):
    """將文本灌入私有向量庫（供斷網/搜尋降級路徑使用）。"""
    n = ingest_private_kb(req.user_id, req.text)
    return {"ingested_chunks": n}


@app.post("/api/private_kb/index_directory")
def api_index_private_directory(req: IndexDirectoryRequest):
    """批次掃描私有文件目錄並增量入庫（斷網降級知識來源）。"""
    return index_private_docs_directory(
        req.user_id,
        root_dir=req.root_dir,
        extensions=tuple(req.extensions),
    )


@app.get("/api/agent/checkpoint_state")
def api_checkpoint_state(thread_id: str):
    """除錯：讀取 LangGraph checkpoint 最新狀態（需 thread_id，與 chat 回傳 graph_meta 對齊）。"""
    return get_checkpoint_state(thread_id)


@app.get("/api/agent/checkpoint_history")
def api_checkpoint_history(thread_id: str, limit: int = 20):
    """除錯：列出 checkpoint 快照序列（批次 7：持久化 SQLite 時特別有用）。"""
    return list_checkpoint_history(thread_id=thread_id, limit=limit)


@app.post("/api/memory/decay")
def api_memory_decay(req: DecayRequest):
    """
    手動觸發長時記憶衰減與歸檔（便於除錯「遺忘曲線」）。
    """
    coord = _get_coordinator(req.user_id)
    lm = coord.long
    if lm is None:
        raise HTTPException(status_code=500, detail="long_memory_missing")
    decayed, archived = lm.decay_and_archive(
        decay_factor=req.decay_factor,
        archive_threshold=req.archive_threshold,
    )
    return {"decayed": decayed, "archived": archived}


@app.get("/api/memory/long_debug")
def api_long_debug(user_id: str = "demo", include_archived: bool = False):
    """除錯：檢視長時記憶條目與分數。"""
    coord = _get_coordinator(user_id)
    lm = coord.long
    if lm is None:
        raise HTTPException(status_code=500, detail="long_memory_missing")
    items = lm.list_items_debug()
    if not include_archived:
        items = [x for x in items if not x.get("archived")]
    return {"user_id": user_id, "items": items}


@app.get("/api/sandbox/exec_history")
def api_exec_history(n: int = 30):
    """除錯：檢視計算沙箱審計尾端。"""
    from tools.calculator import get_exec_audit_tail

    return {"history": get_exec_audit_tail(n)}
