"""Tool-use loop against any OpenAI-compatible chat endpoint (vLLM, llama.cpp, Ollama, Gemini API,
or any hosted OpenAI-compatible service). Selected with APPLECIDER_AGENTS_PROVIDER=openai and
APPLECIDER_AGENTS_BASE_URL; the Anthropic loop in `loop.py` stays the default. Standard library only.

Handles Gemini 4 / thinking-model specifics automatically when pointed at the Gemini OpenAI endpoint:
- Raises default max_tokens to 16384 (since max_tokens includes thought tokens on Gemini 4).
- Maps APPLECIDER_AGENTS_EFFORT to `reasoning_effort` (`low`/`medium`/`high`) so structured tool calls
  do not exhaust output budget on over-thinking.
- Preserves `extra_content` (`thought_signature`) on assistant messages across multi-turn tool calls."""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request

from . import config as C

SUBMIT = "submit_report"
_RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}
_INVALID_JSON_ESCAPE_RE = re.compile(r'(?<!\\)\\(?!["\\/bfnrtu])')


def _parse_json_lenient(raw: str) -> dict:
    """Parse LLM tool-call JSON, recovering single-escaped LaTeX backslashes (e.g. \\pm, \\_)."""
    text = (raw or "{}").strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        sanitized = _INVALID_JSON_ESCAPE_RE.sub(r"\\\\", text)
        parsed = json.loads(sanitized)
    if not isinstance(parsed, dict):
        raise json.JSONDecodeError("expected JSON object", text, 0)
    return parsed


def _is_gemini() -> bool:
    return "generativelanguage.googleapis.com" in (C.BASE_URL or "") or str(C.MODEL or "").startswith("gemini-")


def _post(path: str, payload: dict) -> dict:
    headers = {"Content-Type": "application/json"}
    key = C.API_KEY
    if key:
        headers["Authorization"] = f"Bearer {key}"
    url = C.BASE_URL.rstrip("/") + path
    body = json.dumps(payload).encode()
    max_retries = max(0, int(getattr(C, "REQUEST_RETRIES", 3)))
    backoff_s = max(0.0, float(getattr(C, "RETRY_BACKOFF_S", 1.5)))
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=C.REQUEST_TIMEOUT) as r:
                return json.load(r)
        except urllib.error.HTTPError as exc:
            if exc.code not in _RETRYABLE_HTTP_CODES or attempt >= max_retries:
                raise
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            delay = backoff_s * (2**attempt)
            if retry_after is not None:
                try:
                    delay = max(delay, float(retry_after))
                except ValueError:
                    pass
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError):
            if attempt >= max_retries:
                raise
            time.sleep(backoff_s * (2**attempt))
    raise RuntimeError("unreachable retry loop exit")


def _function(name, description, schema):
    return dict(type="function", function=dict(name=name, description=description, parameters=schema))


def run(system: str, user: str, tools, report_cls, max_iterations: int | None = None):
    """Returns (report, record): record holds the tool calls, token counts and the model that served each turn."""
    if not C.BASE_URL:
        raise RuntimeError("APPLECIDER_AGENTS_BASE_URL must be set for the openai provider")
    by_name = {t.name: t for t in tools}
    specs = [_function(t.name, t.description, t.input_schema) for t in tools]
    specs.append(_function(SUBMIT, "Return the final Report. Call this once, after the tools, with every field filled.",
                           report_cls.model_json_schema()))
    messages = [dict(role="system", content=system + f"\n\nWhen you are done, call the {SUBMIT} function with the Report; do not answer in plain text."),
                dict(role="user", content=user)]
    calls, usage, served, retries = [], dict(input=0, output=0), [], 0
    limit = max_iterations or C.MAX_ITERATIONS
    gemini_mode = _is_gemini()
    max_tok = getattr(C, "MAX_TOKENS", None) or (16384 if gemini_mode else 4096)
    for turn in range(limit + 2):
        payload = dict(model=C.MODEL, messages=messages, tools=specs, temperature=C.TEMPERATURE, max_tokens=max_tok)
        if gemini_mode and getattr(C, "EFFORT", None) in ("minimal", "low", "medium", "high", "xhigh"):
            payload["reasoning_effort"] = C.EFFORT
        payload["tool_choice"] = "auto" if turn < limit else dict(type="function", function=dict(name=SUBMIT))
        out = _post("/chat/completions", payload)
        u = out.get("usage") or {}
        usage["input"] += u.get("prompt_tokens", 0); usage["output"] += u.get("completion_tokens", 0)
        served.append(out.get("model"))
        msg = out["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []
        ast_msg = dict(role="assistant", content=msg.get("content") or "")
        if tool_calls:
            ast_msg["tool_calls"] = tool_calls
        if "extra_content" in msg:
            ast_msg["extra_content"] = msg["extra_content"]
        messages.append(ast_msg)
        if not tool_calls:
            messages.append(dict(role="user", content=f"Call the {SUBMIT} function with the Report now."))
            continue
        for tc in tool_calls:
            name = tc["function"]["name"]
            try:
                args = _parse_json_lenient(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError as e:
                args, result = {}, dict(error=f"arguments are not valid JSON: {e}")
            else:
                result = None
            if name == SUBMIT and result is None:
                try:
                    report = report_cls.model_validate(args)
                    return report, dict(tool_calls=calls, usage=usage, served_by=sorted({s for s in served if s}), turns=turn + 1, report_retries=retries)
                except Exception as e:  # noqa: BLE001 - returned to the model
                    retries += 1; result = dict(error=f"Report failed validation: {str(e)[:800]}")
                    if retries > 2:
                        raise RuntimeError(f"no valid Report after {retries} attempts: {str(e)[:300]}") from e
            elif result is None:
                calls.append(dict(tool=name, input=args))
                result = by_name[name].call(args) if name in by_name else dict(error=f"unknown tool {name}")
            messages.append(dict(role="tool", tool_call_id=tc.get("id"), content=json.dumps(result, default=str)))
    raise RuntimeError(f"no Report after {limit + 2} turns")
