# DualModel Lifecycle AI Agent

异构双模型动态调度 + 生命周期分层记忆 + 沙箱安全智能体（FastAPI + 自定义 LangGraph + Streamlit）。

## 创新点（面试 / 答辩可用）

1. **异构双 LLM 调度（`core/router_scheduler.py`）**  
   以可解释的复杂度特征（长度、结构、关键词、符号密度等）估算分数，动态在 **Ollama 本地** 与 **OpenAI 兼容云端** 之间切换；规划阶段预设本地降本，极高复杂度可升级云端规划。

2. **生命周期分层记忆（`memory/`）**  
   - **短时**：滑动窗口 + 触发式对话压缩（本地模型输出 JSON 摘要）。  
   - **中时**：切片 + 内容哈希去重后 **增量 upsert** 到 Chroma（非"整段重灌"式 RAG）。  
   - **长时**：重要度分数 + 周期性 decay + 低分归档（仍落盘，可除错）。  
   - **会话隔离**：`user_id` 维度在向量 metadata 与 JSON 文件层面隔离。

3. **安全沙箱工程化（`sandbox/`）**  
   - **文件**：`realpath` + `relative_to` 白名单根目录。  
   - **执行**：AST 白名单 + 受限 builtins + `math.*` 受限调用 + 审计 log。  
   - **网络双模**：搜索工具失败或离线时，执行节点协议要求改走 `private_kb` 向量检索。

4. **自定义 LangGraph（`core/agent_graph.py`）**  
   手写节点：`plan → execute → validate →(retry)→ reflect → replan → execute`；不使用高阶 Agent 封装。执行节点内嵌"工具 JSON 协议"闭环。

5. **批次 6：Checkpoint + 私有文件 pipeline**  
   - **Checkpoint**：若环境提供 `MemorySaver` / `InMemorySaver`，图会 `compile(checkpointer=...)`；每次对话预设自动分配 `thread_id`，并在回传 `graph_meta` 暴露，便于 `/api/agent/checkpoint_state` 回放除错。  
   - **私有文件批次索引**：`rag/incremental_emb.py` 的 `index_private_docs_directory()` 扫描 `PRIVATE_DOCS_DIR` 下的 `.md/.txt/.rst`，以 `source=private_kb:<相对路径>` 写入向量库并沿用切片去重策略。

6. **批次 7：SQLite 持久化 checkpoint + Ollama 微分类路由**  
   - **SQLite**：`CHECKPOINT_BACKEND=auto` 时优先 `SqliteSaver` 写入 `LANGGRAPH_SQLITE_PATH`（跨重启保留）；服务关闭时通过 FastAPI `lifespan` 关闭连接。  
   - **路由**：`ROUTER_MODE=ollama|hybrid` 时由本地模型输出 JSON 做 `local/cloud` 判别（`hybrid` 与启发式分数融合），失败自动回退启发式。

7. **批次 8：Postgres checkpoint + sklearn 离线路由**  
   - **Postgres**：设置 `POSTGRES_CHECKPOINT_URI` 且 `CHECKPOINT_BACKEND=auto` 时优先 `PostgresSaver`（适合云上托管 DB）；关闭服务时 `__exit__` 释放连接。  
   - **sklearn**：`core/router_ml.py` 以启发式自举标注训练 `LogisticRegression`；`ROUTER_MODE=sklearn` 零 LLM 路由成本，`hybrid_ml` 为启发式与 ML 分数融合。

8. **批次 9：ONNX 路由 + checkpoint 多租户前缀**  
   - **ONNX**：`python scripts/export_router_onnx.py` 导出与 sklearn 同结构之分类器；`ROUTER_ONNX_PATH` + `ROUTER_MODE=onnx` 以 ONNXRuntime 推理（`hybrid_onnx` 与启发式融合）；`GET /health` 回传 `router_onnx` 状态。  
   - **多租户**：对话请求可带 `tenant_id`（或 `.env` 的 `CHECKPOINT_TENANT_ID`），LangGraph `thread_id` 会带 sanitize 后租户前缀，降低不同租户 checkpoint 碰撞风险（回放时须与当初一致）。

## 目录结构（强制对齐）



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

## 环境需求

- Python 3.10+  
- Ollama（本机）  
- （可选）OpenAI / DeepSeek 等兼容供应商的 `OPENAI_API_KEY`

## 安装

```bash
cd dual_model_agent
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

## Ollama 部署建议

1. 安装并启动 Ollama 服务（默认 `http://127.0.0.1:11434`）。  
2. 拉模型（与 `.env` 对齐）：


```bash
ollama pull llama3.2
```

3. 用 `GET /health` 确认 `ollama.ok` 为 `true`。若为 `false`，请看回传的 `ollama.detail`（已内置繁体排查说明）。

### 首次对话很慢或超时（Chroma 下载嵌入模型）

默认会在第一次用到向量库时下载约 **80MB** 的 ONNX 模型，可能长达数分钟。请在第一次对话**之前**任选其一：

- 呼叫 **`GET /api/warmup`**（建议），待回传 `chroma.ok` 后再聊天。  
- 或在 `.env` 设 **`WARMUP_ON_STARTUP=true`**，让服务启动时自动预热（首次启动会较久）。

### Ollama 显示 502 / 连接失败

- **502 Bad Gateway**：多为 Ollama 未启动、URL 指错，或 VPN/系统代理拦截 `localhost`。请确认 `OLLAMA_BASE_URL` 为 `http://127.0.0.1:11434`，并在终端执行 `ollama serve` 或从系统托盘启动 Ollama。  
- **Connection refused**：本机未监听 11434，请安装 [Ollama](https://ollama.com) 并启动后再试。

### Python 3.14+ 与 LangChain 警告

若出现 Pydantic V1 不兼容警告，建议使用 **Python 3.10～3.12** 执行本项目以获得最佳兼容性。

## 启动后端



```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Windows 也可：

```powershell
.\start.ps1
```

## 启动前端（Streamlit）


```bash
streamlit run frontend/streamlit_ui.py
```

## 双模型切换测试步骤

1. **仅本地**：清空或不设置 `OPENAI_API_KEY`，送简单问答（例如"现在几点"）→ 观察 `route_decision.target` 多为 `local`。  
2. **启用云端校验 / 反思 / 重规划**：设置 `OPENAI_API_KEY` 与 `CLOUD_LLM_*`，送高复杂度题（例如要求严格证明/架构推演）→ 观察 `route_decision` 可能升级 `cloud`，且 `validate` 节点会优先走云端 JSON 校验。  
3. **对照实验**：同一题在"有/无云端"下比较 `validation_ok` 与 `final_answer` 品质与延迟。

## 新增自定义工具（教程）

1. 在 `tools/` 新增 `my_tool.py` 实现 `tool_my_xxx(...) -> str`。  
2. 在 `core/agent_graph.py` 的 `_tool_dispatch()` 增加分支映射。  
3. 更新执行节点 system prompt 的"允许工具"清单（同档 `_execute_with_tools`）。  
4. （可选）在 `frontend/streamlit_ui.py` 增加快捷测试按钮。

## 记忆遗忘机制除错方法

1. 先通过对话产生长时记录（长回复更容易触发弱固化）。  
2. `GET /api/memory/long_debug?user_id=demo` 检视 `score/archived`。  
3. 反复呼叫 `POST /api/memory/decay` 观察 `decayed/archived` 计数变化。  
4. 调整 `decay_factor`、`archive_threshold` 做灵敏度实验并记录曲线（答辩素材）。

## 分步运行指南（从零到可 demo）

1. **本地部署**：安装 Python、Ollama、（可选）云端 API Key。  
2. **启动后端**：`uvicorn main:app --reload`。  
3. **启动前端**：`streamlit run frontend/streamlit_ui.py`。  
4. **双模测试**：依上一节"双模型切换测试步骤"。  
5. **记忆效果测试**：连续多轮对话后，用 `long_debug` + `decay` API 或 Streamlit 面板观察中/长时层行为；并用"私有 KB 写入"测断网降级检索。  
6. **私有目录入库**：在 `PRIVATE_DOCS_DIR`（默认 `./data/private_docs`）放入文件后，呼叫 `POST /api/private_kb/index_directory` 或 Streamlit 的"扫描入库"按钮。

## 私有文件批次索引（PRIVATE_DOCS_DIR）

1. 在 `.env` 设置 `PRIVATE_DOCS_DIR`（或使用默认路径）。  
2. 将 `.md/.txt/.rst` 放入该目录（可含子目录）。  
3. 呼叫 `POST /api/private_kb/index_directory`（JSON 可带 `root_dir` 覆盖，但仍建议维持在受控文件夹内）。  
4. 触发断网/搜索降级后，执行节点可改走 `private_kb` 检索验证命中片段。

## LangGraph Checkpoint 除错

1. `GET /health` 会回传 `checkpoint.enabled`、`checkpoint.kind`、`checkpoint.backend`、`checkpoint.sqlite_path`、`checkpoint.postgres_uri_configured` 与 `router_mode`。  
2. `POST /api/agent/chat` 响应内含 `graph_meta.checkpoint_thread_id`（若未手动传 `thread_id`）。  
3. `GET /api/agent/checkpoint_state?thread_id=...` 读取最新 checkpoint values/next（用于答辩展示"状态可观测"）。  
4. `GET /api/agent/checkpoint_history?thread_id=...&limit=20` 读取快照序列（依 LangGraph 版本可能 `supported=false`）。

## 路由模式（ROUTER_MODE）

- `heuristic`：纯启发式（默认，零额外推理成本）。  
- `ollama`：本地模型 JSON 分类，失败回退启发式。  
- `hybrid`：融合 `0.5*启发式 + 0.5*LLM complexity` 再过门槛。  
- `sklearn`：离线 LogisticRegression（见 `core/router_ml.py`），失败回退启发式。  
- `hybrid_ml`：融合 `0.5*启发式 + 0.5*sklearn complexity`。  
- `onnx`：ONNXRuntime 推理（见 `core/router_onnx.py`），需 `ROUTER_ONNX_PATH`，失败回退启发式。  
- `hybrid_onnx`：融合 `0.5*启发式 + 0.5*onnx complexity`。

### ONNX 路由导出（批次 9）



```bash
pip install -r requirements.txt   # 已含 onnxruntime、skl2onnx
python scripts/export_router_onnx.py --out ./data/router_cloud_logreg.onnx
```

于 `.env` 设置 `ROUTER_ONNX_PATH=./data/router_cloud_logreg.onnx` 与 `ROUTER_MODE=onnx`（或 `hybrid_onnx`）。

## Checkpoint 后端（CHECKPOINT_BACKEND）

- `auto`：有 `POSTGRES_CHECKPOINT_URI` 则 Postgres → 否则 SQLite → 否则内存。  
- `postgres` / `sqlite` / `memory` / `off`：强制指定。

## API 一览

- `GET /api/warmup`：预热 Chroma 嵌入模型并回报 Ollama 状态（建议首次对话前呼叫）。  
- `POST /api/agent/chat`：主对话（可选 `thread_id`、`tenant_id` 批次9 多租户前缀）。  
- `GET /api/agent/checkpoint_state`：读取指定 `thread_id` 的最新 checkpoint。  
- `GET /api/agent/checkpoint_history`：列出 checkpoint 快照序列。  
- `POST /api/private_kb/index_text`：私有向量库增量写入。  
- `POST /api/private_kb/index_directory`：扫描 `PRIVATE_DOCS_DIR` 批次入库。  
- `POST /api/memory/decay`：长时记忆衰减/归档。  
- `GET /api/memory/long_debug`：长时记忆除错。  
- `GET /api/sandbox/exec_history`：计算沙箱审计。

## 授权

本项目为教学/答辩示例代码，请自行确认第三方模型与搜索服务的使用条款。
