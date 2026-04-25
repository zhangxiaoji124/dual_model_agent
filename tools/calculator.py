"""
【內建工具】計算器：走執行沙箱，避免 eval 注入。
"""

from __future__ import annotations

from sandbox.exec_sandbox import ExecSandbox

_EXEC = ExecSandbox()


def tool_calculator(expression: str) -> str:
    expr = (expression or "").strip()
    if not expr:
        return "[計算器] 空表達式"
    record = _EXEC.eval_expression(expr)
    if not record.ok:
        return f"[計算器] 執行失敗：{record.error}"
    return f"[計算器] {expr} = {record.result}"


def get_exec_audit_tail(n: int = 20) -> list:
    return _EXEC.history[-n:]


def tool_current_time() -> str:
    """【內建工具】本地時間（ISO8601）。"""
    from datetime import datetime

    return f"[時間] {datetime.now().isoformat(timespec='seconds')}"
