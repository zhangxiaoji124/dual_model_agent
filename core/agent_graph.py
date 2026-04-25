"""
【核心創新】自訂 LangGraph 工作流（不使用高階 Agent 封裝）

節點鏈路：規劃(plan) → 執行(execute) → 校驗(validate) →（條件）反思(reflect) → 重規劃(replan) → 回到執行

說明：
- 每個節點皆為純 Python 函式，方便答辯逐行講解。
- 執行節點內含「工具 JSON 協議」與最多 N 輪的工具閉環（仍屬單一圖節點，不是現成 ReAct 封裝）。
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from contextvars import ContextVar
from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, StateGraph

try:
    from langgraph.graph import START
except Exception:  # noqa: BLE001
    # 舊版相容：LangGraph 以內部字串作為起始節點 id
    START = "__start__"

from core.reflection import reflect_failure, replan, validate_answer
from core.router_scheduler import DualModelRouter, RouteTarget, is_trivial_chitchat
from llm.llm_factory import get_cloud_client, get_ollama_client
from memory.memory_utils import MemoryCoordinator
from tools.calculator import tool_calculator, tool_current_time
from tools.doc_reader import tool_private_kb_search, tool_read_sandbox_file
from tools.search import tool_web_search


MAX_REPLANS = 3
MAX_TOOL_ROUNDS = 5
logger = logging.getLogger(__name__)

# 不可放入 checkpoint state（msgpack 無法序列化自訂物件）；僅在單次 invoke 期間有效。
_memory_coordinator_ctx: ContextVar[MemoryCoordinator | None] = ContextVar(
    "memory_coordinator", default=None
)

# 【批次 7】SQLite checkpointer 連線（行程結束時由 shutdown_checkpoint_resources 關閉）
_SQLITE_CONN: Any | None = None
# 【批次 8】Postgres checkpointer context（需 __exit__ 釋放連線池）
_POSTGRES_CM: Any | None = None


def shutdown_checkpoint_resources() -> None:
    """關閉 Postgres / SQLite checkpoint 資源。"""
    global _SQLITE_CONN, _POSTGRES_CM
    if _POSTGRES_CM is not None:
        try:
            _POSTGRES_CM.__exit__(None, None, None)
        except Exception:  # noqa: BLE001
            pass
        finally:
            _POSTGRES_CM = None
    if _SQLITE_CONN is not None:
        try:
            _SQLITE_CONN.close()
        finally:
            _SQLITE_CONN = None


def _try_postgres_checkpointer() -> tuple[Any, str] | None:
    """
    【批次 8】雲上/本機 Postgres 持久化 checkpoint（多副本部署時建議外部託管 DB）。

    需設定 `POSTGRES_CHECKPOINT_URI`；並安裝 `langgraph-checkpoint-postgres`。
    """
    global _POSTGRES_CM
    uri = os.getenv("POSTGRES_CHECKPOINT_URI", "").strip()
    if not uri:
        return None
    PostgresSaver = None  # type: ignore[assignment]
    try:
        from langgraph.checkpoint.postgres import PostgresSaver as _PS  # type: ignore

        PostgresSaver = _PS
    except Exception:  # noqa: BLE001
        try:
            from langgraph_checkpoint_postgres import PostgresSaver as _PS2  # type: ignore

            PostgresSaver = _PS2
        except Exception:  # noqa: BLE001
            return None
    try:
        cm = PostgresSaver.from_conn_string(uri)
        saver = cm.__enter__()
        if hasattr(saver, "setup"):
            saver.setup()
        _POSTGRES_CM = cm
        host_hint = uri.split("@")[-1] if "@" in uri else "postgres"
        return saver, f"PostgresSaver:{host_hint}"
    except Exception:  # noqa: BLE001
        _POSTGRES_CM = None
        return None


def _try_sqlite_checkpointer() -> tuple[Any, str] | None:
    """
    【批次 7】持久化 checkpoint：優先使用 LangGraph SqliteSaver（跨重啟可回放）。

    匯入路徑會隨發行版變動：先嘗試內建模組，再嘗試獨立套件 `langgraph-checkpoint-sqlite`。
    """
    global _SQLITE_CONN
    SqliteSaver = None  # type: ignore[assignment]
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver as _SqliteSaver  # type: ignore

        SqliteSaver = _SqliteSaver
    except Exception:  # noqa: BLE001
        try:
            from langgraph_checkpoint_sqlite import SqliteSaver as _SqliteSaver2  # type: ignore

            SqliteSaver = _SqliteSaver2
        except Exception:  # noqa: BLE001
            return None

    import sqlite3
    from pathlib import Path

    try:
        path = os.getenv("LANGGRAPH_SQLITE_PATH", "./data/langgraph_checkpoint.sqlite").strip()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, check_same_thread=False)
        _SQLITE_CONN = conn
        saver = SqliteSaver(conn)
        abs_path = str(Path(path).resolve())
        return saver, f"SqliteSaver:{abs_path}"
    except Exception:  # noqa: BLE001
        _SQLITE_CONN = None
        return None


def _try_memory_checkpointer() -> tuple[Any, str] | None:
    try:
        from langgraph.checkpoint.memory import MemorySaver

        return MemorySaver(), "MemorySaver"
    except Exception:  # noqa: BLE001
        pass
    try:
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver(), "InMemorySaver"
    except Exception:  # noqa: BLE001
        pass
    return None


def _make_checkpointer() -> tuple[Any, str]:
    """
    【批次 6/7/8：Checkpointer】

    - `CHECKPOINT_BACKEND=auto`：若設定 `POSTGRES_CHECKPOINT_URI` 則優先 Postgres；否則 SQLite；再失敗則記憶體 saver。
    - `CHECKPOINT_BACKEND=postgres|sqlite|memory|off`：強制模式。
    """
    backend = os.getenv("CHECKPOINT_BACKEND", "auto").strip().lower()
    if backend in ("off", "none", "false", "disabled"):
        return None, "none"

    if backend == "postgres":
        got = _try_postgres_checkpointer()
        return got if got else (None, "postgres_unavailable")

    if backend == "sqlite":
        got = _try_sqlite_checkpointer()
        return got if got else (None, "sqlite_unavailable")

    if backend == "memory":
        got = _try_memory_checkpointer()
        return got if got else (None, "memory_unavailable")

    # auto（預設）
    if os.getenv("POSTGRES_CHECKPOINT_URI", "").strip():
        got_pg = _try_postgres_checkpointer()
        if got_pg:
            return got_pg
    got_sqlite = _try_sqlite_checkpointer()
    if got_sqlite:
        return got_sqlite
    got_mem = _try_memory_checkpointer()
    if got_mem:
        return got_mem
    return None, "none"


class AgentState(TypedDict, total=False):
    user_id: str
    user_message: str
    route_decision: Dict[str, Any]
    memory_context: str
    plan: str
    execution_log: str
    candidate_answer: str
    validation_ok: bool
    validation_feedback: str
    reflection: str
    iteration: int
    final_answer: str


def _deterministic_chitchat_reply(user_message: str) -> str:
    """
    純寒暄不經小模型生成，避免記憶／校驗節點把舊話題（如 1+1）又寫回 final。
    """
    t = (user_message or "").strip()
    tl = t.lower()
    if "謝謝" in t or "感謝" in t or "thanks" in tl or "thank you" in tl:
        return "不客氣，很高興能幫上忙！若還有其他問題，隨時告訴我。"
    if "早安" in t or "早上好" in t:
        return "早安！祝你有美好的一天，有需要協助儘管說。"
    if "晚安" in t:
        return "晚安，祝您休息愉快！"
    if "再見" in t or "拜拜" in t or "bye" in tl:
        return "再見！有需要隨時回來找我。"
    if (
        "你好" in t
        or "您好" in t
        or "hello" in tl
        or tl == "hi"
        or tl.startswith("hi ")
        or "哈囉" in t
        or "哈罗" in t
    ):
        return "你好！我是你的 AI 助理，有什麼我可以幫你的嗎？"
    return "你好！有什麼我可以幫你的嗎？"


def _parse_json_obj(text: str) -> Dict[str, Any]:
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


def _tool_dispatch(user_id: str, name: str, args: Dict[str, Any]) -> str:
    n = (name or "").strip()
    if n == "web_search":
        return tool_web_search(str(args.get("q", "")))
    if n == "calculator":
        return tool_calculator(str(args.get("expr", args.get("expression", ""))))
    if n == "read_file":
        return tool_read_sandbox_file(str(args.get("path", "")))
    if n == "private_kb":
        return tool_private_kb_search(user_id, str(args.get("q", "")))
    if n == "time":
        return tool_current_time()
    return f"[工具錯誤] 未知工具：{n}"


def _execute_with_tools(*, user_id: str, user_message: str, plan: str, memory_context: str) -> tuple[str, str]:
    """
    回傳 (execution_log, candidate_answer)
    """
    ollama = get_ollama_client()
    if is_trivial_chitchat(user_message):
        system = (
            "你是執行節點（繁體中文）。此輪為簡短問候、致謝或寒暄。"
            "請嚴格輸出 JSON（不要 Markdown），且只能使用：{\"final\":\"給使用者的回覆\"}，"
            "不得列出 tools。"
            "final 必須只回應『本次』使用者訊息本身；"
            "禁止重述記憶裡與本次訊息無關的舊話題、舊題目或舊答案。"
        )
        try:
            raw = ollama.chat(
                [
                    {"role": "system", "content": system},
                    {
                        "role": "user",
                        "content": f"本次使用者訊息：{user_message}\n（以下僅供語氣參考，勿當成要回答的題目）\n{memory_context}",
                    },
                ],
                temperature=0.25,
                format_json=True,
            )
            obj = _parse_json_obj(raw)
            final = str(obj.get("final", "")).strip()
            if not final:
                final = "你好！有什麼我可以幫你的嗎？"
            return "[chitchat_direct] final", final
        except Exception as exc:
            logger.error(f"Chitchat 處理失敗: {exc}")
            return "[chitchat_error]", "抱歉，處理您的訊息時出現錯誤，請重試。"

    system = (
        "你是執行節點（繁體中文）。你必須嚴格輸出 JSON（不要 Markdown）。\n"
        "允許工具：web_search, calculator, read_file, private_kb, time。\n"
        "輸出格式二選一：\n"
        "1) {\"tools\":[{\"name\":\"web_search\",\"args\":{\"q\":\"...\"}}]}\n"
        "2) {\"final\":\"給使用者的最終回答\"}\n"
        "規則：\n"
        "- 若 web_search 回傳包含 [OFFLINE_DEGRADED]，下一輪必須改用 private_kb。\n"
        "- read_file 僅能讀沙箱相對路徑。\n"
        "- 若不需要工具，直接用 final。\n"
        f"使用者原始訊息：{user_message}\n"
        f"已批准計畫：{plan}\n"
        f"記憶上下文：{memory_context}\n"
    )
    logs: List[str] = []
    messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
    last_final = ""

    for round_idx in range(MAX_TOOL_ROUNDS):
        try:
            raw = ollama.chat(messages + [{"role": "user", "content": f"第{round_idx+1}輪：請輸出 JSON。"}], temperature=0.2, format_json=True)
            obj = _parse_json_obj(raw)
            if "final" in obj and str(obj.get("final", "")).strip():
                last_final = str(obj["final"]).strip()
                logs.append(f"[round={round_idx+1}] final")
                break
            tools = obj.get("tools")
            if not isinstance(tools, list) or not tools:
                logs.append(f"[round={round_idx+1}] invalid_json:{raw[:500]}")
                last_final = "（執行節點未能產生有效 JSON，請重試。）"
                break
            obs_lines: List[str] = []
            for spec in tools:
                if not isinstance(spec, dict):
                    continue
                name = str(spec.get("name", ""))
                args = spec.get("args") if isinstance(spec.get("args"), dict) else {}
                try:
                    out = _tool_dispatch(user_id, name, args)
                except Exception as tool_exc:
                    logger.error(f"工具 {name} 執行失敗: {tool_exc}")
                    out = f"[工具錯誤] {name} 執行異常: {str(tool_exc)[:200]}"
                obs_lines.append(f"tool={name} args={args} => {out}")
                logs.append(f"[round={round_idx+1}] {name}")
            observation = "\n".join(obs_lines)
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": "工具輸出如下，請繼續（仍只允許 JSON）：\n" + observation})
        except Exception as round_exc:
            logger.error(f"第 {round_idx+1} 輪執行失敗: {round_exc}")
            logs.append(f"[round={round_idx+1}] error:{str(round_exc)[:200]}")
            last_final = "（執行過程中出現錯誤，請重試。）"
            break

    if not last_final:
        last_final = "（執行節點未得到 final，已達工具輪上限。）"
    return "\n".join(logs), last_final


def build_compiled_graph() -> tuple[Any, bool, str]:
    ollama = get_ollama_client()
    cloud = get_cloud_client()
    router = DualModelRouter()

    def plan_node(state: AgentState) -> AgentState:
        user = state["user_message"]
        coord = _memory_coordinator_ctx.get()
        if coord is None:
            raise RuntimeError("memory coordinator 未設定（僅應在 run_agent_turn 內呼叫圖）")
        rd = router.route_planning(user)
        if is_trivial_chitchat(user):
            return {
                "plan": "（寒暄）以繁體中文簡短、友善回應使用者。",
                "route_decision": rd.to_dict(),
                "memory_context": "",
            }
        mem = coord.build_context_block(user)
        plan_prompt = (
            "你是規劃節點（繁體中文）。請閱讀使用者訊息與記憶上下文，輸出可執行的分步計畫（條列，例如 1. 2. 3.）。"
            "不要直接呼叫工具；只要規劃。"
            "禁止原樣複製「使用者訊息：」或「記憶上下文：」等提示詞外殼；不要重複貼上整段記憶當作計畫。"
            "若僅為簡短問候或致謝，計畫寫：以繁體中文友善、簡短回應使用者即可。"
        )
        messages = [
            {"role": "system", "content": plan_prompt},
            {"role": "user", "content": f"使用者訊息：{user}\n\n記憶上下文：\n{mem}"},
        ]
        if rd.target == RouteTarget.CLOUD and cloud:
            plan = cloud.chat(messages, temperature=0.25)
        else:
            plan = ollama.chat(messages, temperature=0.2)
        return {
            "plan": plan.strip(),
            "route_decision": rd.to_dict(),
            "memory_context": mem,
        }

    def execute_node(state: AgentState) -> AgentState:
        log, cand = _execute_with_tools(
            user_id=state["user_id"],
            user_message=state["user_message"],
            plan=state.get("plan", ""),
            memory_context=state.get("memory_context", ""),
        )
        prior = state.get("execution_log", "")
        merged = (prior + "\n" if prior else "") + log
        return {"execution_log": merged.strip(), "candidate_answer": cand}

    def validate_node(state: AgentState) -> AgentState:
        log = str(state.get("execution_log", ""))
        if is_trivial_chitchat(state["user_message"]) and log.startswith("[chitchat_direct]"):
            return {
                "validation_ok": True,
                "validation_feedback": "（寒暄直達，略過 LLM 校驗）",
            }
        ok, fb = validate_answer(
            cloud=cloud,
            ollama=ollama,
            user_message=state["user_message"],
            plan=state.get("plan", ""),
            execution_log=log,
            candidate_answer=state.get("candidate_answer", ""),
        )
        return {"validation_ok": ok, "validation_feedback": fb}

    def reflect_node(state: AgentState) -> AgentState:
        text = reflect_failure(
            cloud=cloud,
            ollama=ollama,
            user_message=state["user_message"],
            plan=state.get("plan", ""),
            execution_log=state.get("execution_log", ""),
            validation_feedback=state.get("validation_feedback", ""),
        )
        return {"reflection": text.strip()}

    def replan_node(state: AgentState) -> AgentState:
        new_plan = replan(
            cloud=cloud,
            ollama=ollama,
            user_message=state["user_message"],
            old_plan=state.get("plan", ""),
            reflection=state.get("reflection", ""),
        )
        it = int(state.get("iteration", 0)) + 1
        return {"plan": new_plan, "iteration": it, "execution_log": state.get("execution_log", "") + f"\n[replan#{it}]"}

    def route_after_validate(state: AgentState) -> str:
        if state.get("validation_ok"):
            return "ok"
        if int(state.get("iteration", 0)) >= MAX_REPLANS:
            return "ok"
        return "retry"

    def finalize_node(state: AgentState) -> AgentState:
        ans = state.get("candidate_answer", "")
        if state.get("validation_ok"):
            return {"final_answer": ans}
        fb = state.get("validation_feedback", "")
        return {"final_answer": f"{ans}\n\n（校驗未通過；已達重試上限）\n校驗意見：{fb}"}

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan_node)
    graph.add_node("execute", execute_node)
    graph.add_node("validate", validate_node)
    graph.add_node("reflect", reflect_node)
    graph.add_node("replan", replan_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "execute")
    graph.add_edge("execute", "validate")
    graph.add_conditional_edges(
        "validate",
        route_after_validate,
        {"ok": "finalize", "retry": "reflect"},
    )
    graph.add_edge("reflect", "replan")
    graph.add_edge("replan", "execute")
    graph.add_edge("finalize", END)

    cp, cp_name = _make_checkpointer()
    if cp is not None:
        return graph.compile(checkpointer=cp), True, cp_name
    return graph.compile(), False, cp_name


_GRAPH, _USE_CHECKPOINTER, _CHECKPOINTER_KIND = build_compiled_graph()


def get_checkpoint_runtime_info() -> Dict[str, Any]:
    """後端健康檢查用：回報 checkpointer 是否啟用與實作類型。"""
    return {
        "enabled": bool(_USE_CHECKPOINTER),
        "kind": _CHECKPOINTER_KIND,
        "backend": os.getenv("CHECKPOINT_BACKEND", "auto").strip(),
        "sqlite_path": os.getenv("LANGGRAPH_SQLITE_PATH", "./data/langgraph_checkpoint.sqlite").strip(),
        "postgres_uri_configured": bool(os.getenv("POSTGRES_CHECKPOINT_URI", "").strip()),
    }


def get_checkpoint_state(thread_id: str) -> Dict[str, Any]:
    """
    讀取指定 thread_id 的最新 checkpoint 狀態（若未啟用 checkpointer 則回傳 enabled=false）。
    """
    tid = (thread_id or "").strip() or "default"
    if not _USE_CHECKPOINTER:
        return {"enabled": False, "kind": _CHECKPOINTER_KIND, "thread_id": tid}
    cfg = {"configurable": {"thread_id": tid}}
    snap = _GRAPH.get_state(cfg)  # type: ignore[union-attr]
    values = dict(snap.values)
    public_values = {k: v for k, v in values.items() if not str(k).startswith("_")}
    nxt = getattr(snap, "next", None)
    return {
        "enabled": True,
        "kind": _CHECKPOINTER_KIND,
        "thread_id": tid,
        "next": list(nxt) if nxt else [],
        "values": public_values,
    }


def list_checkpoint_history(thread_id: str, limit: int = 20) -> Dict[str, Any]:
    """
    【批次 7】列出指定 thread 的 checkpoint 快照序列（若 LangGraph 版本不支援則 supported=false）。
    """
    tid = (thread_id or "").strip() or "default"
    if not _USE_CHECKPOINTER:
        return {"enabled": False, "thread_id": tid, "items": []}
    hist_fn = getattr(_GRAPH, "get_state_history", None)
    if not callable(hist_fn):
        return {"enabled": True, "thread_id": tid, "supported": False, "items": []}
    cfg = {"configurable": {"thread_id": tid}}
    try:
        hist = list(hist_fn(cfg, limit=limit))
    except TypeError:
        try:
            hist = list(hist_fn(cfg))[:limit]
        except Exception as exc:  # noqa: BLE001
            return {
                "enabled": True,
                "thread_id": tid,
                "supported": False,
                "error": str(exc),
                "items": [],
            }
    except Exception as exc:  # noqa: BLE001
        return {"enabled": True, "thread_id": tid, "supported": True, "error": str(exc), "items": []}

    items: List[Dict[str, Any]] = []
    for snap in hist:
        cfg_snap = getattr(snap, "config", None)
        conf = {}
        if isinstance(cfg_snap, dict):
            conf = cfg_snap.get("configurable", {}) or {}
            if not isinstance(conf, dict):
                conf = {}
        vals = dict(getattr(snap, "values", {}) or {})
        pub = {k: v for k, v in vals.items() if not str(k).startswith("_")}
        nxt = getattr(snap, "next", None)
        items.append(
            {
                "checkpoint_id": conf.get("checkpoint_id"),
                "next": list(nxt) if nxt else [],
                "values": pub,
            }
        )
    return {"enabled": True, "thread_id": tid, "supported": True, "items": items}


def _checkpoint_thread_id(
    *,
    user_id: str,
    thread_id: str | None,
    tenant_id: str | None,
) -> str:
    """
    【批次 9】多租戶隔離：在 thread_id 前加上 sanitize 後的 tenant 前綴，避免不同租戶 checkpoint 碰撞。
    """
    base = thread_id.strip() if thread_id else f"{user_id}:{uuid.uuid4().hex}"
    env_tenant = os.getenv("CHECKPOINT_TENANT_ID", "").strip()
    t = (tenant_id or env_tenant or "").strip()
    if not t:
        return base
    safe = re.sub(r"[^a-zA-Z0-9_.-]", "_", t)[:64].strip("_") or "tenant"
    return f"{safe}:{base}"


def run_agent_turn(
    *,
    user_id: str,
    user_message: str,
    coord: MemoryCoordinator,
    thread_id: str | None = None,
    tenant_id: str | None = None,
) -> Dict[str, Any]:
    logger.debug(f"開始執行回合: user_id={user_id}, thread_id={thread_id}")
    tid = _checkpoint_thread_id(user_id=user_id, thread_id=thread_id, tenant_id=tenant_id)
    initial: AgentState = {
        "user_id": user_id,
        "user_message": user_message,
        "iteration": 0,
    }
    token = _memory_coordinator_ctx.set(coord)
    try:
        if _USE_CHECKPOINTER:
            result = _GRAPH.invoke(initial, config={"configurable": {"thread_id": tid}})
        else:
            result = _GRAPH.invoke(initial)
        logger.debug(f"回合執行完成: user_id={user_id}")
    except Exception as exc:
        logger.exception(f"圖執行失敗: user_id={user_id}, error={exc}")
        raise
    finally:
        _memory_coordinator_ctx.reset(token)
    public = {k: v for k, v in result.items() if not str(k).startswith("_")}
    public["graph_meta"] = {
        "checkpoint_enabled": bool(_USE_CHECKPOINTER),
        "checkpoint_thread_id": tid,
        "checkpoint_kind": _CHECKPOINTER_KIND,
    }
    return public
