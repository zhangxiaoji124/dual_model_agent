"""
【安全沙箱：檔案】目錄白名單 + 真實路徑解析，禁止越權讀寫。

創新點：
- 任何路徑先 resolve，再檢查是否位於 SANDBOX_ROOT 樹內。
- 對 Windows 磁碟路徑與大小寫不敏感情境下仍採用 commonpath 檢查。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple


class FileSandboxError(PermissionError):
    pass


class FileSandbox:
    def __init__(self, root: str) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _validate(self, path: Path) -> Path:
        target = path.resolve()
        try:
            target.relative_to(self.root)
        except ValueError as exc:
            raise FileSandboxError(f"路徑越權：{target} 不在沙箱根目錄 {self.root} 內") from exc
        return target

    def safe_join(self, rel: str) -> Path:
        """
        將相對路徑限制在沙箱內；禁止以 .. 跳出。
        """
        rel = (rel or "").replace("\\", "/").lstrip("/")
        candidate = (self.root / rel).resolve()
        return self._validate(candidate)

    def read_text(self, rel: str, *, max_bytes: int = 512_000) -> str:
        p = self.safe_join(rel)
        if not p.is_file():
            raise FileSandboxError(f"不是檔案或不存在：{p}")
        data = p.read_bytes()
        if len(data) > max_bytes:
            data = data[:max_bytes]
        return data.decode("utf-8", errors="replace")

    def write_text(self, rel: str, content: str) -> None:
        p = self.safe_join(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    def exists(self, rel: str) -> bool:
        try:
            return self.safe_join(rel).exists()
        except FileSandboxError:
            return False


def get_file_sandbox_from_env() -> FileSandbox:
    root = os.getenv("SANDBOX_ROOT", "./data/sandbox_workspace")
    return FileSandbox(root)
