# DualModel Lifecycle AI Agent — 分階段建置進度

## 已完成

- [x] 批次 1：目錄骨架、`.env`、`requirements.txt`、`README.md`、`start.sh`、`start.ps1`、`main.py` 雛形
- [x] 批次 2：`llm/*`、`core/router_scheduler.py`
- [x] 批次 3：`memory/*`、`rag/*`、`sandbox/*`
- [x] 批次 4：`tools/*`、`core/reflection.py`、`core/agent_graph.py`
- [x] 批次 5：`main.py` API 掛載、`frontend/streamlit_ui.py`、README 答辯章節補齊
- [x] 批次 6：`PRIVATE_DOCS_DIR` 批次索引 pipeline、Memory/InMemory checkpoint、`thread_id`、checkpoint API、Streamlit、`llm/__init__.py`
- [x] 批次 7：SQLite 持久化 checkpoint、`checkpoint_history`、Ollama JSON 路由（`ollama`/`hybrid`）、`langgraph-checkpoint-sqlite`
- [x] 批次 8：**Postgres checkpoint**（`PostgresSaver` + `POSTGRES_CHECKPOINT_URI` + `CHECKPOINT_BACKEND=postgres|auto`）；**sklearn 離線路由**（`core/router_ml.py` + `ROUTER_MODE=sklearn|hybrid_ml`）；依賴 `langgraph-checkpoint-postgres`、`scikit-learn`
- [x] 批次 9：**ONNX 路由**（`core/router_onnx.py` + `scripts/export_router_onnx.py` + `ROUTER_MODE=onnx|hybrid_onnx` + `ROUTER_ONNX_PATH`）；**checkpoint 多租戶前綴**（`tenant_id` 請求欄位 / `CHECKPOINT_TENANT_ID` 環境變數）；依賴 `onnxruntime`、`skl2onnx`、`onnx`

## 可選後續增強（非必需）

- [ ] checkpoint 欄位級加密與 Postgres schema-per-tenant 自動遷移

## 備註

- 未裝 Postgres 或未設 `POSTGRES_CHECKPOINT_URI` 時，`auto` 會自動走 SQLite / 記憶體。
- `sklearn` 首次呼叫會訓練小型 LogisticRegression（毫秒級），並按 `cloud_threshold` 快取一份模型。
