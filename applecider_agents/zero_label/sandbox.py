"""Deterministic AST sandbox for executing LLM-synthesised Python scoring functions."""

from __future__ import annotations

import ast
import math
import re
import signal
import threading
from collections.abc import Callable, Sequence
from typing import Any

_SAFE_BUILTINS: dict[str, Any] = {
    "math": math,
    "min": min,
    "max": max,
    "abs": abs,
    "len": len,
    "sum": sum,
    "float": float,
    "int": int,
    "bool": bool,
    "str": str,
    "any": any,
    "all": all,
    "sorted": sorted,
    "range": range,
    "round": round,
    "isinstance": isinstance,
    "list": list,
    "dict": dict,
    "tuple": tuple,
    "set": set,
    "enumerate": enumerate,
    "zip": zip,
    "map": map,
    "filter": filter,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
    "ZeroDivisionError": ZeroDivisionError,
    "OverflowError": OverflowError,
}

_DISALLOWED_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.With,
    ast.AsyncWith,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Delete,
)

_DISALLOWED_NAMES = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "globals",
        "locals",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "input",
        "print",
        "vars",
        "dir",
        "type",
        "object",
        "super",
        "__import__",
    }
)


class SandboxTimeoutError(TimeoutError):
    """Raised when a sandboxed scoring function exceeds its wall-clock budget."""


def extract_python_code(text: str) -> str | None:
    """Extract the first fenced Python code block (or raw ``def score`` body) from model text."""
    if not text:
        return None
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    if "def score(" in text:
        return text[text.index("def score(") :].strip()
    return None


def compile_scoring_program(src: str) -> Callable[[dict[str, Any]], float]:
    """Validate Python source via ``ast.parse`` and return the sandboxed ``score(f)`` callable."""
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, _DISALLOWED_NODES):
            raise ValueError(f"statement not allowed: {type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"underscore attribute not allowed: {node.attr}")
        if isinstance(node, ast.Name) and (
            node.id.startswith("__") or node.id in _DISALLOWED_NAMES
        ):
            raise ValueError(f"name not allowed: {node.id}")

    ns: dict[str, Any] = {"__builtins__": {}, **_SAFE_BUILTINS}
    exec(compile(tree, "<zero_label_program>", "exec"), ns)  # noqa: S102
    fn = ns.get("score")
    if not callable(fn):
        raise ValueError("program must define a callable function named `score(f)`")
    return fn


def run_scoring_program(
    src: str,
    feature_rows: Sequence[dict[str, Any]],
    *,
    timeout_s: int = 30,
    max_error_frac: float = 0.2,
    error_fill: float = -1e9,
) -> tuple[list[float] | None, str | None]:
    """Execute a sandboxed ``score(f)`` program over feature dicts.

    Returns ``(scores, error_summary)``. If compilation fails, times out, or
    more than ``max_error_frac`` of rows raise exceptions, returns ``(None, reason)``.
    """
    try:
        fn = compile_scoring_program(src)
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"[:300]

    use_alarm = (
        timeout_s > 0
        and hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    )
    prev_handler = None
    if use_alarm:

        def _on_alarm(_signum, _frame):
            raise SandboxTimeoutError(f"scoring program exceeded {timeout_s}s timeout")

        prev_handler = signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(int(timeout_s))

    out: list[float] = []
    n_err = 0
    first_err: str | None = None
    try:
        for row in feature_rows:
            try:
                val = float(fn(dict(row)))
                if not math.isfinite(val):
                    raise ValueError("score is not finite")
            except SandboxTimeoutError:
                raise
            except Exception as exc:
                val = float(error_fill)
                n_err += 1
                if first_err is None:
                    first_err = f"{type(exc).__name__}: {exc}"[:200]
            out.append(val)
    except SandboxTimeoutError as exc:
        return None, str(exc)
    finally:
        if use_alarm:
            signal.alarm(0)
            if prev_handler is not None:
                signal.signal(signal.SIGALRM, prev_handler)

    if feature_rows and (n_err / len(feature_rows)) > max_error_frac:
        return (
            None,
            f"program failed on {n_err}/{len(feature_rows)} objects; first error: {first_err}",
        )
    msg = (
        f"raised on {n_err}/{len(feature_rows)} objects (filled {error_fill}); first error: {first_err}"
        if n_err
        else None
    )
    return out, msg
