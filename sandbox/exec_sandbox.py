"""
【安全沙箱：程式執行】AST 白名單 + 受限 builtins + 全鏈路日誌

注意：
- 預設禁止 import / 檔案 IO / subprocess / 動態 eval 等。
- 允許純算術表達式與受限的 math.* 呼叫（屬性鏈嚴格白名單）。
"""

from __future__ import annotations

import ast
import math
import operator
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Set


class ExecSandboxError(ValueError):
    pass


_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARY = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_BUILTINS = {
    "abs": abs,
    "min": min,
    "max": max,
    "sum": sum,
    "round": round,
    "len": len,
    "pow": pow,
}

_ALLOWED_MATH_FUNCS: Set[str] = {
    "sqrt",
    "sin",
    "cos",
    "tan",
    "log",
    "log10",
    "exp",
    "floor",
    "ceil",
    "fabs",
    "gcd",
    "isfinite",
    "isnan",
}

_ALLOWED_MATH_CONSTS: Set[str] = {"pi", "e", "tau", "inf", "nan"}


@dataclass
class ExecRecord:
    ok: bool
    result: Any
    logs: List[str] = field(default_factory=list)
    error: str = ""


class ExecSandbox:
    def __init__(self) -> None:
        self.history: List[Dict[str, Any]] = []

    def _audit(self, record: ExecRecord, *, code: str, elapsed_ms: float) -> None:
        entry = {
            "ok": record.ok,
            "code": code,
            "elapsed_ms": elapsed_ms,
            "logs": list(record.logs),
            "error": record.error,
            "result_repr": repr(record.result) if record.ok else None,
        }
        self.history.append(entry)
        if len(self.history) > 200:
            self.history = self.history[-200:]

    def _validate_ast(self, tree: ast.AST) -> None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                raise ExecSandboxError("禁止 import")
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                raise ExecSandboxError("禁止定義函式")
            if isinstance(node, ast.Subscript):
                raise ExecSandboxError("禁止下標存取（避免容器逃逸）")
            if isinstance(node, ast.Call):
                self._validate_call(node)

    def _validate_call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name):
            if node.func.id in {"eval", "exec", "open", "__import__"}:
                raise ExecSandboxError(f"禁止呼叫：{node.func.id}")
            if node.func.id not in _SAFE_BUILTINS:
                raise ExecSandboxError(f"不允許的函式呼叫：{node.func.id}")
            return
        if isinstance(node.func, ast.Attribute):
            if not isinstance(node.func.value, ast.Name) or node.func.value.id != "math":
                raise ExecSandboxError("僅允許 math.* 呼叫")
            if node.func.attr not in _ALLOWED_MATH_FUNCS:
                raise ExecSandboxError(f"不允許的 math 呼叫：{node.func.attr}")
            return
        raise ExecSandboxError("不允許的呼叫目標")

    def eval_expression(self, code: str) -> ExecRecord:
        t0 = time.perf_counter()
        record = ExecRecord(ok=False, result=None, logs=[])
        code = (code or "").strip()
        if not code:
            record.error = "empty_code"
            self._audit(record, code=code, elapsed_ms=(time.perf_counter() - t0) * 1000)
            return record
        try:
            tree = ast.parse(code, mode="eval")
            self._validate_ast(tree)
            result = self._eval_node(tree.body)  # type: ignore[arg-type]
            record.ok = True
            record.result = result
            record.logs.append("eval_ok")
        except Exception as exc:  # noqa: BLE001
            record.error = f"{type(exc).__name__}:{exc}"
            record.logs.append("eval_failed")
        elapsed = (time.perf_counter() - t0) * 1000
        self._audit(record, code=code, elapsed_ms=elapsed)
        return record

    def _eval_node(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool, type(None))):
                return node.value
            raise ExecSandboxError("不支援的常數型別")
        if isinstance(node, ast.BinOp):
            op = _ALLOWED_BINOPS.get(type(node.op))
            if not op:
                raise ExecSandboxError("不支援的二元運算")
            return op(self._eval_node(node.left), self._eval_node(node.right))
        if isinstance(node, ast.UnaryOp):
            op = _ALLOWED_UNARY.get(type(node.op))
            if not op:
                raise ExecSandboxError("不支援的一元運算")
            return op(self._eval_node(node.operand))
        if isinstance(node, ast.Tuple):
            return tuple(self._eval_node(x) for x in node.elts)
        if isinstance(node, ast.List):
            return [self._eval_node(x) for x in node.elts]
        if isinstance(node, ast.Name):
            if node.id == "math":
                return math
            if node.id in _SAFE_BUILTINS:
                return _SAFE_BUILTINS[node.id]
            raise ExecSandboxError(f"不允許的自由變數：{node.id}")
        if isinstance(node, ast.Attribute):
            base = self._eval_node(node.value)
            if base is math and (node.attr in _ALLOWED_MATH_FUNCS or node.attr in _ALLOWED_MATH_CONSTS):
                return getattr(math, node.attr)
            raise ExecSandboxError("不允許的屬性讀取")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fn = _SAFE_BUILTINS.get(node.func.id)
                if not callable(fn):
                    raise ExecSandboxError("不允許的呼叫")
                args = [self._eval_node(a) for a in node.args]
                return fn(*args)
            if isinstance(node.func, ast.Attribute):
                func_obj = self._eval_node(node.func)
                if not callable(func_obj):
                    raise ExecSandboxError("呼叫目標不可呼叫")
                args = [self._eval_node(a) for a in node.args]
                return func_obj(*args)
        raise ExecSandboxError(f"不支援的語法節點：{type(node).__name__}")
