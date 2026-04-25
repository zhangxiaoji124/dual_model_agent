"""
【創新支線】LLM 工廠：集中載入環境變數並建立雙端客戶端。

設計重點：
- 單例式延遲建立，避免在 import 階段因缺 Key 直接崩潰（雲端可為空，於校驗節點再判斷）。
- 與路由調度器搭配：本地負責高頻低成本路徑，雲端負責低頻高品質路徑。
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional, Tuple

from dotenv import load_dotenv

from llm.cloud_llm_client import CloudLLMClient
from llm.ollama_client import OllamaClient

load_dotenv()


@lru_cache(maxsize=1)
def get_ollama_client() -> OllamaClient:
    base = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    model = os.getenv("OLLAMA_MODEL", "llama3.2")
    return OllamaClient(base_url=base, model=model)


def get_cloud_client() -> Optional[CloudLLMClient]:
    """
    若未配置 OPENAI_API_KEY，回傳 None：上層應降級（僅本地推理 / 跳過雲端節點）。
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    base_url = os.getenv("CLOUD_LLM_BASE_URL", "https://api.openai.com/v1").strip()
    model = os.getenv("CLOUD_LLM_MODEL", "gpt-4o-mini").strip()
    return CloudLLMClient(api_key=api_key, base_url=base_url, model=model)


def llm_health_probe() -> Tuple[bool, str]:
    """
    快速檢查 Ollama 是否存活（/api/tags）。

    對常見錯誤附可操作的繁中提示，方便排查 502 / 連線被拒。
    """
    import httpx

    base = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    try:
        with httpx.Client(timeout=8.0) as c:
            r = c.get(f"{base}/api/tags")
            r.raise_for_status()
        return True, "ollama_ok"
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if code == 502:
            return (
                False,
                "ollama_502: 上游回傳 Bad Gateway。請確認本機已啟動 Ollama（工作列或 `ollama serve`），"
                "且 OLLAMA_BASE_URL 指向正確埠（預設 http://127.0.0.1:11434），"
                "並檢查是否被 VPN/代理改寫了 localhost。",
            )
        if code == 404:
            return False, "ollama_404: URL 可能錯誤，應為 .../api/tags 所在之根位址（勿多餘路徑）。"
        return False, f"ollama_http_{code}:{exc}"
    except httpx.ConnectError as exc:
        return (
            False,
            "ollama_connect_refused: 無法連線。請安裝並啟動 Ollama，於終端執行 `ollama serve` 或從開始選單啟動；"
            "防火牆若擋 11434 請放行。",
        )
    except httpx.TimeoutException:
        return False, "ollama_timeout: 連線逾時，請確認 Ollama 服務已啟動且未卡死。"
    except Exception as exc:  # noqa: BLE001
        return False, f"ollama_unreachable:{exc}"
