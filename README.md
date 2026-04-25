# DualModel Lifecycle AI Agent

異構雙模型動態調度 + 生命週期分層記憶 + 沙箱安全智能體（FastAPI + 自訂 LangGraph + Streamlit）。

## 創新點（面試 / 答辯可用）

1. **異構雙 LLM 調度（`core/router_scheduler.py`）**  
   以可解釋的複雜度特徵（長度、結構、關鍵詞、符號密度等）估算分數，動態在 **Ollama 本地** 與 **OpenAI 相容雲端** 之間切換；規劃階段預設本地降本，極高複雜度可升級雲端規劃。

2. **生命週期分層記憶（`memory/`）**  
   - **短時**：滑動窗口 + 觸發式對話壓縮（本地模型輸出 JSON 摘要）。  
   - **中時**：切片 + 內容雜湊去重後 **增量 upsert** 到 Chroma（非「整段重灌」式 RAG）。  
   - **長時**：重要度分數 + 週期性 decay + 低分歸檔（仍落盤，可除錯）。  
   - **會話隔離**：`user_id` 維度在向量 metadata 與 JSON 檔案層面隔離。

3. **安全沙箱工程化（`sandbox/`）**  
   - **檔案**：`realpath` + `relative_to` 白名單根目錄。  
   - **執行**：AST 白名單 + 受限 builtins + `math.*` 受限呼叫 + 審計 log。  
   - **網路雙模**：搜尋工具失敗或離線時，執行節點協議要求改走 `private_kb` 向量檢索。

4. **自訂 LangGraph（`core/agent_graph.py`）**  
   手寫節點：`plan → execute → validate →(retry)→ reflect → replan → execute`；不使用高階 Agent 封裝。執行節點內嵌「工具 JSON 協議」閉環。

5. **批次 6：Checkpoint + 私有文件 pipeline**  
   - **Checkpoint**：若環境提供 `MemorySaver` / `InMemorySaver`，圖會 `compile(checkpointer=...)`；每次對話預設自動分配 `thread_id`，並在回傳 `graph_meta` 暴露，便於 `/api/agent/checkpoint_state` 回放除錯。  
   - **私有文件批次索引**：`rag/incremental_emb.py` 的 `index_private_docs_directory()` 掃描 `PRIVATE_DOCS_DIR` 下的 `.md/.txt/.rst`，以 `source=private_kb:<相對路徑>` 寫入向量庫並沿用切片去重策略。

6. **批次 7：SQLite 持久化 checkpoint + Ollama 微分類路由**  
   - **SQLite**：`CHECKPOINT_BACKEND=auto` 時優先 `SqliteSaver` 寫入 `LANGGRAPH_SQLITE_PATH`（跨重啟保留）；服務關閉時透過 FastAPI `lifespan` 關閉連線。  
   - **路由**：`ROUTER_MODE=ollama|hybrid` 時由本地模型輸出 JSON 做 `local/cloud` 判別（`hybrid` 與啟發式分數融合），失敗自動回退啟發式。

7. **批次 8：Postgres checkpoint + sklearn 離線路由**  
   - **Postgres**：設定 `POSTGRES_CHECKPOINT_URI` 且 `CHECKPOINT_BACKEND=auto` 時優先 `PostgresSaver`（適合雲上託管 DB）；關閉服務時 `__exit__` 釋放連線。  
   - **sklearn**：`core/router_ml.py` 以啟發式自舉標註訓練 `LogisticRegression`；`ROUTER_MODE=sklearn` 零 LLM 路由成本，`hybrid_ml` 為啟發式與 ML 分數融合。

8. **批次 9：ONNX 路由 + checkpoint 多租戶前綴**  
   - **ONNX**：`python scripts/export_router_onnx.py` 匯出與 sklearn 同結構之分類器；`ROUTER_ONNX_PATH` + `ROUTER_MODE=onnx` 以 ONNXRuntime 推論（`hybrid_onnx` 與啟發式融合）；`GET /health` 回傳 `router_onnx` 狀態。  
   - **多租戶**：對話請求可帶 `tenant_id`（或 `.env` 的 `CHECKPOINT_TENANT_ID`），LangGraph `thread_id` 會帶 sanitize 後租戶前綴，降低不同租戶 checkpoint 碰撞風險（回放時須與當初一致）。

## 目錄結構（強制對齊）

```
dual_model_agent/
├── main.py
├── core/
├── memory/
├── rag/
├── sandbox/
├── llm/
├── tools/
├── frontend/
├── .env
├── requirements.txt
├── README.md
├── start.sh
└── start.ps1
```

## 環境需求

- Python 3.10+  
- Ollama（本機）  
-（可選）OpenAI / DeepSeek 等相容供應商的 `OPENAI_API_KEY`

## 安裝

```bash
cd dual_model_agent
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

## Ollama 部署建議

1. 安裝並啟動 Ollama 服務（預設 `http://127.0.0.1:11434`）。  
2. 拉模型（與 `.env` 對齊）：

```bash
ollama pull llama3.2
```

3. 用 `GET /health` 確認 `ollama.ok` 為 `true`。若為 `false`，請看回傳的 `ollama.detail`（已內建繁中排查說明）。

### 首次對話很慢或逾時（Chroma 下載嵌入模型）

預設會在第一次用到向量庫時下載約 **80MB** 的 ONNX 模型，可能長達數分鐘。請在第一次對話**之前**任選其一：

- 呼叫 **`GET /api/warmup`**（建議），待回傳 `chroma.ok` 後再聊天。  
- 或在 `.env` 設 **`WARMUP_ON_STARTUP=true`**，讓服務啟動時自動預熱（首次啟動會較久）。

### Ollama 顯示 502 / 連線失敗

- **502 Bad Gateway**：多為 Ollama 未啟動、URL 指錯，或 VPN/系統代理攔截 `localhost`。請確認 `OLLAMA_BASE_URL` 為 `http://127.0.0.1:11434`，並在終端執行 `ollama serve` 或從系統匣啟動 Ollama。  
- **Connection refused**：本機未監聽 11434，請安裝 [Ollama](https://ollama.com) 並啟動後再試。

### Python 3.14+ 與 LangChain 警告

若出現 Pydantic V1 不相容警告，建議使用 **Python 3.10～3.12** 執行本專案以獲得最佳相容性。

## 啟動後端

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Windows 也可：

```powershell
.\start.ps1
```

## 啟動前端（Streamlit）

```bash
streamlit run frontend/streamlit_ui.py
```

## 雙模型切換測試步驟

1. **僅本地**：清空或不設定 `OPENAI_API_KEY`，送簡單問答（例如「現在幾點」）→ 觀察 `route_decision.target` 多為 `local`。  
2. **啟用雲端校驗 / 反思 / 重規劃**：設定 `OPENAI_API_KEY` 與 `CLOUD_LLM_*`，送高複雜度題（例如要求嚴格證明/架構推演）→ 觀察 `route_decision` 可能升級 `cloud`，且 `validate` 節點會優先走雲端 JSON 校驗。  
3. **對照實驗**：同一題在「有/無雲端」下比較 `validation_ok` 與 `final_answer` 品質與延遲。

## 新增自訂工具（教程）

1. 在 `tools/` 新增 `my_tool.py` 實作 `tool_my_xxx(...) -> str`。  
2. 在 `core/agent_graph.py` 的 `_tool_dispatch()` 增加分支映射。  
3. 更新執行節點 system prompt 的「允許工具」清單（同檔 `_execute_with_tools`）。  
4. （可選）在 `frontend/streamlit_ui.py` 增加快捷測試按鈕。

## 記憶遺忘機制除錯方法

1. 先透過對話產生長時記錄（長回覆更容易觸發弱固化）。  
2. `GET /api/memory/long_debug?user_id=demo` 檢視 `score/archived`。  
3. 反覆呼叫 `POST /api/memory/decay` 觀察 `decayed/archived` 計數變化。  
4. 調整 `decay_factor`、`archive_threshold` 做靈敏度實驗並記錄曲線（答辯素材）。

## 分步運行指南（從零到可 demo）

1. **本地部署**：安裝 Python、Ollama、（可選）雲端 API Key。  
2. **啟動後端**：`uvicorn main:app --reload`。  
3. **啟動前端**：`streamlit run frontend/streamlit_ui.py`。  
4. **雙模測試**：依上一節「雙模型切換測試步驟」。  
5. **記憶效果測試**：連續多輪對話後，用 `long_debug` + `decay` API 或 Streamlit 面板觀察中/長時層行為；並用「私有 KB 寫入」測斷網降級檢索。  
6. **私有目錄入庫**：在 `PRIVATE_DOCS_DIR`（預設 `./data/private_docs`）放入文件後，呼叫 `POST /api/private_kb/index_directory` 或 Streamlit 的「掃描入庫」按鈕。

## 私有文件批次索引（PRIVATE_DOCS_DIR）

1. 在 `.env` 設定 `PRIVATE_DOCS_DIR`（或使用預設路徑）。  
2. 將 `.md/.txt/.rst` 放入該目錄（可含子目錄）。  
3. 呼叫 `POST /api/private_kb/index_directory`（JSON 可帶 `root_dir` 覆寫，但仍建議維持在受控資料夾內）。  
4. 觸發斷網/搜尋降級後，執行節點可改走 `private_kb` 檢索驗證命中片段。

## LangGraph Checkpoint 除錯

1. `GET /health` 會回傳 `checkpoint.enabled`、`checkpoint.kind`、`checkpoint.backend`、`checkpoint.sqlite_path`、`checkpoint.postgres_uri_configured` 與 `router_mode`。  
2. `POST /api/agent/chat` 回應內含 `graph_meta.checkpoint_thread_id`（若未手動傳 `thread_id`）。  
3. `GET /api/agent/checkpoint_state?thread_id=...` 讀取最新 checkpoint values/next（用於答辯展示「狀態可觀測」）。  
4. `GET /api/agent/checkpoint_history?thread_id=...&limit=20` 讀取快照序列（依 LangGraph 版本可能 `supported=false`）。

## 路由模式（ROUTER_MODE）

- `heuristic`：純啟發式（預設，零額外推理成本）。  
- `ollama`：本地模型 JSON 分類，失敗回退啟發式。  
- `hybrid`：融合 `0.5*啟發式 + 0.5*LLM complexity` 再過門檻。  
- `sklearn`：離線 LogisticRegression（見 `core/router_ml.py`），失敗回退啟發式。  
- `hybrid_ml`：融合 `0.5*啟發式 + 0.5*sklearn complexity`。  
- `onnx`：ONNXRuntime 推論（見 `core/router_onnx.py`），需 `ROUTER_ONNX_PATH`，失敗回退啟發式。  
- `hybrid_onnx`：融合 `0.5*啟發式 + 0.5*onnx complexity`。

### ONNX 路由匯出（批次 9）

```bash
pip install -r requirements.txt   # 已含 onnxruntime、skl2onnx
python scripts/export_router_onnx.py --out ./data/router_cloud_logreg.onnx
```

於 `.env` 設定 `ROUTER_ONNX_PATH=./data/router_cloud_logreg.onnx` 與 `ROUTER_MODE=onnx`（或 `hybrid_onnx`）。

## Checkpoint 後端（CHECKPOINT_BACKEND）

- `auto`：有 `POSTGRES_CHECKPOINT_URI` 則 Postgres → 否則 SQLite → 否則記憶體。  
- `postgres` / `sqlite` / `memory` / `off`：強制指定。

## API 一覽

- `GET /api/warmup`：預熱 Chroma 嵌入模型並回報 Ollama 狀態（建議首次對話前呼叫）。  
- `POST /api/agent/chat`：主對話（可選 `thread_id`、`tenant_id` 批次9 多租戶前綴）。  
- `GET /api/agent/checkpoint_state`：讀取指定 `thread_id` 的最新 checkpoint。  
- `GET /api/agent/checkpoint_history`：列出 checkpoint 快照序列。  
- `POST /api/private_kb/index_text`：私有向量庫增量寫入。  
- `POST /api/private_kb/index_directory`：掃描 `PRIVATE_DOCS_DIR` 批次入庫。  
- `POST /api/memory/decay`：長時記憶衰減/歸檔。  
- `GET /api/memory/long_debug`：長時記憶除錯。  
- `GET /api/sandbox/exec_history`：計算沙箱審計。

## 授權

本專案為教學/答辯示例程式碼，請自行確認第三方模型與搜尋服務的使用條款。
