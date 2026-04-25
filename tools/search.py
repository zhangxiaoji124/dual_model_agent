"""
【內建工具】網頁搜尋 + 網路雙模降級

策略：
- 優先使用 SEARCH_ENGINE_ENDPOINT（若配置為自架搜尋代理）。
- 否則嘗試 DuckDuckGo（無 API Key 情境）。
- 任何失敗回傳 OFFLINE_DEGRADED 標記，上層 Agent 可切換私有知識庫檢索。
"""

from __future__ import annotations

import os
from typing import List
from urllib.parse import quote_plus

import httpx


def _search_via_endpoint(query: str) -> str:
    endpoint = (os.getenv("SEARCH_ENGINE_ENDPOINT") or "").strip()
    if not endpoint:
        return ""
    api_key = (os.getenv("SEARCH_API_KEY") or "").strip()
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    q = quote_plus(query)
    if "{" in endpoint:
        url = endpoint.format(q=q, query=query)
    else:
        sep = "&" if "?" in endpoint else "?"
        url = f"{endpoint}{sep}q={q}"
    with httpx.Client(timeout=15.0, follow_redirects=True) as client:
        resp = client.get(url, headers=headers)
        resp.raise_for_status()
        return resp.text[:8000]


def _search_via_ddgs(query: str) -> str:
    try:
        from duckduckgo_search import DDGS  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"duckduckgo_search 不可用：{exc}") from exc

    results: List[str] = []
    with DDGS() as ddgs:
        for item in ddgs.text(query, max_results=5):
            title = item.get("title", "")
            href = item.get("href", "")
            body = item.get("body", "")
            results.append(f"- {title}\n  {href}\n  {body}")
    if not results:
        return ""
    return "\n".join(results)


def tool_web_search(query: str) -> str:
    q = (query or "").strip()
    if not q:
        return "[搜尋] 空查詢"
    try:
        if os.getenv("SEARCH_ENGINE_ENDPOINT"):
            text = _search_via_endpoint(q)
            if text.strip():
                return f"[搜尋-代理]\n{text}"
        text = _search_via_ddgs(q)
        if text.strip():
            return f"[搜尋-DDG]\n{text}"
        return "[OFFLINE_DEGRADED] 未取得搜尋結果，請改用本地私有知識庫。"
    except Exception as exc:  # noqa: BLE001
        return (
            f"[OFFLINE_DEGRADED] 搜尋失敗：{type(exc).__name__}:{exc}。"
            f"請改用 tools/doc_reader 與 RAG 檢索。"
        )
