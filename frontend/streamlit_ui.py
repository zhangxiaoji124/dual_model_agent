"""
Streamlit 互動控制台：呼叫 FastAPI 後端，展示路由決策、校驗與工具審計資訊。

啟動：
  streamlit run frontend/streamlit_ui.py
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

DEFAULT_API = os.getenv("AGENT_API_BASE", "http://127.0.0.1:8000").rstrip("/")


st.set_page_config(page_title="DualModel Agent Console", layout="wide")
st.title("DualModel Lifecycle AI Agent — 控制台")

api_base = st.sidebar.text_input("API Base", value=DEFAULT_API)
user_id = st.sidebar.text_input("user_id（記憶隔離）", value="demo")
thread_id = st.sidebar.text_input(
    "thread_id（可選，LangGraph checkpoint）",
    value="",
    help="留空則每次對話自動新建 thread；固定值可配合 /api/agent/checkpoint_state 回放除錯。",
)
tenant_id = st.sidebar.text_input(
    "tenant_id（可選，批次9 多租戶前綴）",
    value="",
    help="非空時 checkpoint thread 會帶租戶前綴；回放除錯須與當初一致。亦可設 .env 的 CHECKPOINT_TENANT_ID。",
)
st.sidebar.markdown("---")
st.sidebar.caption("先啟動後端：`uvicorn main:app --reload`")

if st.sidebar.button("健康檢查"):
    try:
        r = httpx.get(f"{api_base}/health", timeout=5.0)
        st.sidebar.json(r.json())
    except Exception as exc:  # noqa: BLE001
        st.sidebar.error(str(exc))

if st.sidebar.button("預熱 Chroma（首次可能數分鐘）"):
    try:
        with st.spinner("下載/載入嵌入模型中，請勿關閉…"):
            r = httpx.get(f"{api_base}/api/warmup", timeout=600.0)
            r.raise_for_status()
        st.sidebar.success("預熱完成")
        st.sidebar.json(r.json())
    except Exception as exc:  # noqa: BLE001
        st.sidebar.error(str(exc))

msg = st.text_area("輸入訊息", height=160)
run = st.button("送出對話", type="primary")

col_a, col_b = st.columns(2)

if run:
    if not msg.strip():
        st.warning("請輸入內容")
    else:
        try:
            with st.spinner("執行 LangGraph 工作流..."):
                payload = {"user_id": user_id, "message": msg.strip()}
                if thread_id.strip():
                    payload["thread_id"] = thread_id.strip()
                if tenant_id.strip():
                    payload["tenant_id"] = tenant_id.strip()
                r = httpx.post(
                    f"{api_base}/api/agent/chat",
                    json=payload,
                    timeout=300.0,
                )
                r.raise_for_status()
                data = r.json()
            with col_a:
                st.subheader("最終回答")
                st.write(data.get("final_answer", ""))
            with col_b:
                st.subheader("圖狀態（除錯）")
                st.json({k: v for k, v in data.items() if k != "final_answer"})
        except Exception as exc:  # noqa: BLE001
            st.error(f"呼叫失敗：{exc}")

st.markdown("---")
st.subheader("私有知識庫：目錄批次索引（PRIVATE_DOCS_DIR）")
if st.button("掃描 PRIVATE_DOCS_DIR 並入庫"):
    try:
        r = httpx.post(
            f"{api_base}/api/private_kb/index_directory",
            json={"user_id": user_id},
            timeout=300.0,
        )
        r.raise_for_status()
        st.success(r.json())
    except Exception as exc:  # noqa: BLE001
        st.error(str(exc))

st.subheader("私有知識庫增量寫入（降級檢索用）")
kb_text = st.text_area("要索引的文本", height=120, key="kb")
if st.button("寫入私有 KB"):
    try:
        r = httpx.post(
            f"{api_base}/api/private_kb/index_text",
            json={"user_id": user_id, "text": kb_text},
            timeout=60.0,
        )
        r.raise_for_status()
        st.success(r.json())
    except Exception as exc:  # noqa: BLE001
        st.error(str(exc))

st.subheader("LangGraph checkpoint 除錯")
ct = st.text_input("要查詢的 thread_id（從 chat 回傳 graph_meta.checkpoint_thread_id 複製）", value="")
if st.button("讀取 checkpoint_state"):
    if not ct.strip():
        st.warning("請輸入 thread_id")
    else:
        try:
            r = httpx.get(
                f"{api_base}/api/agent/checkpoint_state",
                params={"thread_id": ct.strip()},
                timeout=30.0,
            )
            r.raise_for_status()
            st.json(r.json())
        except Exception as exc:  # noqa: BLE001
            st.error(str(exc))

if st.button("讀取 checkpoint_history（序列）"):
    if not ct.strip():
        st.warning("請輸入 thread_id")
    else:
        try:
            r = httpx.get(
                f"{api_base}/api/agent/checkpoint_history",
                params={"thread_id": ct.strip(), "limit": 25},
                timeout=30.0,
            )
            r.raise_for_status()
            st.json(r.json())
        except Exception as exc:  # noqa: BLE001
            st.error(str(exc))

st.subheader("長時記憶除錯")
c1, c2 = st.columns(2)
with c1:
    if st.button("檢視 long_debug"):
        r = httpx.get(f"{api_base}/api/memory/long_debug", params={"user_id": user_id}, timeout=30.0)
        st.json(r.json())
with c2:
    df = st.number_input("decay_factor", value=0.92)
    at = st.number_input("archive_threshold", value=0.35)
    if st.button("觸發 decay_and_archive"):
        r = httpx.post(
            f"{api_base}/api/memory/decay",
            json={"user_id": user_id, "decay_factor": float(df), "archive_threshold": float(at)},
            timeout=30.0,
        )
        st.json(r.json())
