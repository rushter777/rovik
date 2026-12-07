#!/usr/bin/env python3
"""Rovik proxy — the local-first model routing switch.

OpenAI-compatible /v1/chat/completions endpoint that routes per request:

    request comes in
      └─ judge latest user task with Laya (sidecar :8777)
            ├─ difficulty flag (p_hard >= 0.8) → ESCALATE / passthrough-harness
            │   to the session model (GLM 5.3 via OpenRouter)
            └─ routine (including simple tool calls) → LOCAL / local-harness:
                the 35B MoE answers (llama-server :8081), free

Every answer is tagged so the human always knows who answered:
    [🟢 LOCAL · 35B-A3B]   or   [⚡ ESCALATED · GLM 5.3]
Every decision is logged to data/proxy_log.jsonl (ROVIK_LOG_DIR to override).

Fail-safe matrix:
    - Judge unavailable / timeout -> ROVIK_FALLBACK_ROUTE (default 'local', or 'escalate').
    - Local upstream error          -> escalate to frontier (rule='local-failed-escalate').
    - Frontier upstream error       -> deliberate FAIL-LOUD (HTTP 502 / SSE error event
      with upstream status, body, and non-secret key-source diagnostics; never silently
      downgrades an escalated request to local or masks auth misconfigurations).

Env:
    ROVIK_PROXY_HOST            (default 127.0.0.1)
    ROVIK_PROXY_PORT            (default 8788)
    ROVIK_LOCAL_URL             (default http://127.0.0.1:8081/v1/chat/completions)
    ROVIK_LOCAL_MODEL           (default local-35b)
    ROVIK_JUDGE_URL             (default http://127.0.0.1:8777/predict; falls back to LAYA_SIDECAR_URL)
    LAYA_JUDGE_TIMEOUT_S        (default 10 — judge HTTP timeout in seconds)
    ROVIK_ESC_URL               (default https://openrouter.ai/api/v1/chat/completions)
    ROVIK_ESC_MODEL             (default z-ai/glm-5.3 — swap frontier providers without code changes)
    ROVIK_ESC_KEYNAME           (default OPENROUTER_API_KEY — env var holding the key)
    ROVIK_ENV_FILE              (default ~/.hermes/.env — fallback env file if key not in os.environ)
    ROVIK_FALLBACK_ROUTE        (default local — 'local' or 'escalate' when judge fails)
    ROVIK_LOG_DIR               (default <repo>/data)
    ROVIK_TAG_LOCAL             (default '[🟢 LOCAL · 35B-A3B]')
    ROVIK_TAG_ESC               (default '[⚡ ESCALATED · GLM 5.3]')
    ROVIK_FRONTIER_PRICE_PER_MTOK (default 3.0)
    LAYA_THRESH_HARD            (default 0.8)
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import copy
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from rovik import config as rovik_config  # noqa: E402

try:
    from serving import hook as laya_hook
except ImportError:
    sys.path.insert(0, _HERE)
    import hook as laya_hook

PROXY_PORT = int(os.environ.get("ROVIK_PROXY_PORT", "8788"))
PROXY_HOST = os.environ.get("ROVIK_PROXY_HOST", "127.0.0.1")
LOCAL_URL = os.environ.get("ROVIK_LOCAL_URL", "http://127.0.0.1:8081/v1/chat/completions")
LOCAL_MODEL = os.environ.get("ROVIK_LOCAL_MODEL", "local-35b")
JUDGE_URL = os.environ.get("ROVIK_JUDGE_URL") or os.environ.get(
    "LAYA_SIDECAR_URL", "http://127.0.0.1:8777/predict"
)
ESC_KEYNAME = os.environ.get("ROVIK_ESC_KEYNAME", "OPENROUTER_API_KEY")
ENV_FILE = os.environ.get("ROVIK_ENV_FILE", "~/.hermes/.env")
# Frontier endpoint — swap providers without touching code (OpenRouter by default).
ESC_URL = os.environ.get(
    "ROVIK_ESC_URL", "https://openrouter.ai/api/v1/chat/completions"
)
THRESH = float(os.environ.get("LAYA_THRESH_HARD", "0.8"))
FALLBACK_ROUTE = os.environ.get(
    "ROVIK_FALLBACK_ROUTE", os.environ.get("FALLBACK_ROUTE", "local")
).strip().lower()
if FALLBACK_ROUTE not in ("local", "escalate"):
    FALLBACK_ROUTE = "local"

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
LOG_DIR = os.environ.get("ROVIK_LOG_DIR", os.path.join(REPO_ROOT, "data"))
LOG_FILE = os.path.join(LOG_DIR, "proxy_log.jsonl")
# Tags are user-facing receipts, fully configurable. Defaults describe THIS
# machine's stack; override per deployment (icons-only works too, e.g.
# ROVIK_TAG_LOCAL="🟢"). History-stripping recognizes any bracketed
# 🟢/⚡ tag regardless of exact text, so old tags never poison context.
TAG_LOCAL = os.environ.get("ROVIK_TAG_LOCAL", "[🟢 LOCAL · 35B-A3B]")
TAG_ESC = os.environ.get("ROVIK_TAG_ESC", "[⚡ ESCALATED · GLM 5.3]")

# Frontier (cloud) calls are OPT-IN. With ROVIK_ESC_ENABLED unset/0 (default),
# no request ever leaves for the frontier endpoint: hard prompts, judge
# failures, and local-model failures all fail loud and local instead of
# touching the paid tier. Set ROVIK_ESC_ENABLED=1 to allow escalation.
ESC_ENABLED = os.environ.get("ROVIK_ESC_ENABLED", "0").strip().lower() in (
    "1", "true", "yes", "on",
)
# Prompt excerpts in proxy_log.jsonl are OFF by default; decisions stay
# attributable via the truncated sha256 without storing user text.
LOG_TASK_TEXT = os.environ.get("ROVIK_LOG_TASK_TEXT", "0").strip().lower() in (
    "1", "true", "yes", "on",
)
# Reject request bodies above this many MB before any routing work.
MAX_BODY_BYTES = int(
    float(os.environ.get("ROVIK_MAX_BODY_MB", "16")) * 1024 * 1024
)


class _BodyTooLarge(Exception):
    """Request body exceeded MAX_BODY_BYTES while being read."""


async def _read_payload(request):
    """Read the JSON payload, enforcing the byte cap on actual bytes received.

    Content-Length is checked early in chat() for cheap rejection, but a
    missing or lying header must not bypass the limit: when the request
    exposes a body stream, we count bytes as they arrive and refuse to
    buffer (or parse) more than MAX_BODY_BYTES. Test stubs without a
    stream fall back to request.json().
    """
    stream = getattr(request, "stream", None)
    if callable(stream):
        buf = bytearray()
        async for chunk in stream():
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8", "replace")
            buf.extend(chunk)
            if len(buf) > MAX_BODY_BYTES:
                raise _BodyTooLarge(len(buf))
        if buf:
            try:
                return json.loads(bytes(buf))
            except ValueError:
                return await request.json()
    return await request.json()

ESC_FAILURE_POLICY = "fail-loud"


class UpstreamHTTPError(RuntimeError):
    """Upstream HTTP error carrying status code and sanitized upstream error body."""

    def __init__(self, status: int, message: str, body: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.body = body


def _read_http_error_body(exc: urllib.error.HTTPError, limit: int = 500) -> str:
    """Safely extract and compact an HTTPError response body up to *limit* chars."""
    try:
        raw = exc.read()
    except Exception:
        return ""
    if not raw:
        return ""
    if isinstance(raw, (bytes, bytearray)):
        text = raw.decode("utf-8", "replace")
    else:
        text = str(raw)
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _auth_key_hint(key_info: dict | None) -> str:
    """Return non-secret key-source context for 401/403 escalation errors."""
    if not key_info:
        return ""
    key_name = key_info.get("key_name") or ESC_KEYNAME
    if key_info.get("conflict"):
        return f" [key {key_name} loaded from env; differs from {key_info.get('env_file')}]"
    return f" [key {key_name} source: {key_info.get('source', 'unknown')}]"


def _format_http_error(
    exc: urllib.error.HTTPError,
    *,
    key_info: dict | None = None,
    body: str | None = None,
) -> str:
    """Format HTTP status, reason, upstream response body, and auth key source."""
    err_body = _read_http_error_body(exc) if body is None else body
    msg = f"HTTP Error {exc.code}: {exc.reason}"
    if err_body:
        msg = f"{msg} — {err_body}"
    if exc.code in (401, 403) and key_info:
        msg = f"{msg}{_auth_key_hint(key_info)}"
    return msg


def _esc_key_info() -> dict:
    """Resolve frontier key source using current module globals ESC_KEYNAME / ENV_FILE."""
    return rovik_config.diagnose_key_source(ESC_KEYNAME, ENV_FILE)


def _esc_headers():
    """Read ESC_KEYNAME from os.environ first, falling back to ROVIK_ENV_FILE. Never printed."""
    headers = {"Content-Type": "application/json"}
    api_key = _esc_key_info()["value"]
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _collect_startup_diagnostics() -> tuple[dict, list[str]]:
    """Summarize frontier key source (never secret value) and active env override warnings."""
    info = _esc_key_info()
    key_summary = {
        "name": info["key_name"],
        "source": info["source"],
        "env_file": info["env_file"],
        "conflict": info["conflict"],
    }
    warnings_list: list[str] = []
    if info["warning"]:
        warnings_list.append(info["warning"])

    seen_keys: set[str] = set()
    for item in rovik_config.detect_env_overrides():
        k = item["key"]
        if not (k.startswith("ROVIK_") or k.startswith("LAYA_")):
            continue
        seen_keys.add(k)
        warnings_list.append(item["warning"])

    if rovik_config.LOADED_CONFIG_PATH:
        for k, (env_val, file_val) in rovik_config.ENV_OVERRIDES.items():
            if k in seen_keys or not (k.startswith("ROVIK_") or k.startswith("LAYA_")):
                continue
            if rovik_config.is_secret_key(k):
                warnings_list.append(
                    f"{k} in process environment overrides a different value in "
                    f"{rovik_config.LOADED_CONFIG_PATH} (values redacted)."
                )
            else:
                warnings_list.append(
                    f"{k} in process environment ({env_val!r}) overrides "
                    f"{rovik_config.LOADED_CONFIG_PATH} ({file_val!r})"
                )
    return key_summary, warnings_list


def log_startup_diagnostics(stream=None) -> list[str]:
    """Log frontier key source and env-override warnings at startup (never prints key values)."""
    out = sys.stderr if stream is None else stream
    key_summary, warnings_list = _collect_startup_diagnostics()
    src_detail = key_summary["source"]
    if src_detail == "env-file" and key_summary["env_file"]:
        src_detail = f"env-file ({key_summary['env_file']})"
    print(f"[rovik-proxy] Frontier key {key_summary['name']}: source={src_detail}", file=out)
    for warn in warnings_list:
        print(f"[rovik-proxy] WARNING: {warn}", file=out)
    if hasattr(out, "flush"):
        out.flush()
    return warnings_list


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Emit key-source and environment override diagnostics on proxy startup."""
    log_startup_diagnostics()
    yield


app = FastAPI(title="Rovik Proxy", lifespan=lifespan)


def _post(url, payload, headers, timeout_s=300):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as exc:
        try:
            body = _read_http_error_body(exc)
            msg = _format_http_error(exc, body=body)
            code = exc.code
        finally:
            try:
                exc.close()
            except Exception:
                pass
        raise UpstreamHTTPError(code, msg, body=body) from exc


def _latest_user_text(messages):
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str) and c.strip():
                return c
            if isinstance(c, list):  # multimodal: take text parts
                txt = " ".join(p.get("text", "") for p in c
                               if isinstance(p, dict) and p.get("type") == "text")
                if txt.strip():
                    return txt
    return ""


def _strip_tags_from_history(payload):
    """Remove Rovik tags from assistant messages before they go upstream.

    Tags are for the human, not the model: if tagged history reaches the
    model it (a) imitates the tag (double-tagging) and (b) speculates about
    a 'routing layer' it cannot see. Returns a new payload with clean
    assistant content; other messages untouched.
    """
    # any bracketed or bare route-icon tag, plus exact configured tags
    tag_line = re.compile(r"^\s*(?:\[(?:🟢|⚡)[^\]]*\]|(?:🟢|⚡))\s*$")
    configured = {t.strip() for t in (TAG_LOCAL, TAG_ESC) if t and t.strip()}
    msgs = payload.get("messages")
    if not msgs:
        return payload
    changed = False
    clean = []
    for m in msgs:
        if isinstance(m, dict) and m.get("role") == "assistant" \
                and isinstance(m.get("content"), str):
            c = m["content"]
            # strip any tag line (configured, renamed, or imitated)
            lines = [
                ln for ln in c.split("\n")
                if not tag_line.match(ln) and ln.strip() not in configured
            ]
            new_c = "\n".join(lines)
            if new_c != c:
                m = dict(m)
                m["content"] = new_c
                changed = True
        clean.append(m)
    if not changed:
        return payload
    out = dict(payload)
    out["messages"] = clean
    return out


def _needs_harness(payload):
    """True if the request involves agent/Hermes tool machinery → pass through."""
    if payload.get("tools") or payload.get("functions") or payload.get("tool_choice"):
        return True
    for m in payload.get("messages") or []:
        if not isinstance(m, dict):
            continue
        if m.get("role") in ("tool", "function"):
            return True
        if m.get("tool_calls") or m.get("function_call"):
            return True
        if isinstance(m.get("content"), list):
            for p in m["content"]:
                if isinstance(p, dict) and p.get("type") in ("tool_use", "tool_result"):
                    return True
    return False


def _thread_decision_id(payload, decision_id):
    """Inject *decision_id* into plain chat payloads so downstream workers can echo it back.

    Skipped for tool/harness traffic (`_needs_harness`) because prepending a foreign
    system stanza mid-agent-loop destabilizes tool-using sessions.
    """
    if _needs_harness(payload):
        return
    msgs = copy.deepcopy(payload.get("messages") or [])
    stanza = f"ROUTING DECISION ID: {decision_id} - include this id in any follow-up metadata."
    # Insert at position 0 so it's the first context the model sees.
    msgs.insert(0, {"role": "system", "content": stanza})
    payload["messages"] = msgs


def _apply_route_tag(resp, tag):
    """Prepend *tag* to non-streaming assistant text only when genuine text is present.

    Leaves tool-call replies and null/empty/whitespace content unmodified so agent
    harnesses never receive fabricated assistant text.
    """
    if not tag or not isinstance(resp, dict):
        return
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        return
    if msg.get("tool_calls") or msg.get("function_call"):
        return
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        msg["content"] = f"{tag}\n{content}"


def _should_tag_delta(delta) -> bool:
    """Return True only when *delta* carries genuine assistant text and no tool calls."""
    if not isinstance(delta, dict):
        return False
    if delta.get("tool_calls") or delta.get("function_call"):
        return False
    content = delta.get("content")
    return isinstance(content, str) and bool(content.strip())


def _judge(task_text):
    """Ask Laya via the proven hook client. Returns (p_hard, flag, source)."""
    j = laya_hook.apply(laya_hook.judge(task_text, sidecar_url=JUDGE_URL))
    return j.get("p_hard"), bool(j.get("difficulty_flag")), j.get("source", "laya")


def _decide_route(
    has_harness: bool,
    p_hard,
    flag: bool,
    source: str,
    fallback_route: str | None = None,
) -> tuple[str, str, str | None]:
    """Choose (decision, tag, rule) from judge output and fallback policy."""
    fb = (FALLBACK_ROUTE if fallback_route is None else fallback_route).strip().lower()
    if fb not in ("local", "escalate"):
        fb = "local"
    judge_failed = source in ("fallback", "judge-failed")
    if judge_failed:
        if fb == "escalate":
            return (
                "passthrough-harness" if has_harness else "escalate",
                TAG_ESC,
                "judge-failed-escalate",
            )
        return (
            "local-harness" if has_harness else "local",
            TAG_LOCAL,
            "judge-failed-local",
        )
    if flag:
        return ("passthrough-harness" if has_harness else "escalate", TAG_ESC, None)
    return ("local-harness" if has_harness else "local", TAG_LOCAL, None)


def _attach_fallback_metadata(
    resp,
    *,
    decision_id: str,
    decision: str,
    rule: str | None,
    fallback_reason: str | None,
) -> dict | None:
    """Attach non-intrusive fallback metadata to non-streaming replies when fail-safe fired.

    Leaves normal (non-fallback) replies completely untouched so tool-call responses
    remain byte-faithful. When fail-safe fires (e.g. judge timeout -> local), records
    the reason plus whether the fallback model returned empty content (e.g. at max_tokens).
    """
    if not rule or not isinstance(resp, dict):
        return None
    choices = resp.get("choices")
    choice0 = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    msg = choice0.get("message") if isinstance(choice0.get("message"), dict) else {}
    content = msg.get("content")
    has_tools = bool(msg.get("tool_calls") or msg.get("function_call"))
    empty_reply = (not has_tools) and (not isinstance(content, str) or not content.strip())
    meta = {
        "decision_id": decision_id,
        "decision": decision,
        "fallback": True,
        "rule": rule,
        "fallback_reason": fallback_reason or rule,
        "empty_reply": empty_reply,
        "finish_reason": choice0.get("finish_reason"),
    }
    resp["rovik"] = meta
    return meta


def _reply_headers(
    decision_id: str,
    rule: str | None = None,
    fallback_reason: str | None = None,
) -> dict[str, str]:
    headers = {"X-Rovik-Decision-Id": decision_id}
    if rule:
        headers["X-Rovik-Route-Rule"] = rule
        headers["X-Rovik-Fallback-Reason"] = fallback_reason or rule
    return headers


def _log(rec):
    try:
        os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass  # logging must never break the chat


@app.get("/health")
def health():
    key_summary, warnings_list = _collect_startup_diagnostics()
    return {
        "ok": True,
        "proxy": "rovik",
        "local": LOCAL_URL,
        "judge": JUDGE_URL,
        "judge_timeout_s": laya_hook.get_judge_timeout_s(),
        "fallback_route": FALLBACK_ROUTE,
        "esc_enabled": ESC_ENABLED,
        "esc_failure_policy": ESC_FAILURE_POLICY,
        "esc_key": key_summary,
        "warnings": warnings_list,
    }


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": "rovik-proxy", "object": "model",
            "created": int(time.time()), "owned_by": "rovik"}]}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    # Cheap body cap before any routing work (headers may be absent on stubs).
    headers = getattr(request, "headers", None)
    clen = None
    if headers is not None:
        try:
            clen = int(headers.get("content-length", "") or 0)
        except (TypeError, ValueError):
            clen = None
    if clen and clen > MAX_BODY_BYTES:
        return JSONResponse(
            {"error": {
                "message": f"rovik proxy: request body {clen} bytes exceeds the "
                           f"{MAX_BODY_BYTES}-byte limit (ROVIK_MAX_BODY_MB)",
                "type": "proxy_error"}},
            status_code=413)
    try:
        payload = await _read_payload(request)
    except _BodyTooLarge as e:
        return JSONResponse(
            {"error": {
                "message": f"rovik proxy: request body exceeded the "
                           f"{MAX_BODY_BYTES}-byte limit (ROVIK_MAX_BODY_MB) "
                           f"while reading {e.args[0]} bytes",
                "type": "proxy_error"}},
            status_code=413)
    messages = payload.get("messages") or []
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # Outcome-capture key — minted at routing time, threaded downstream.
    decision_id = uuid.uuid4().hex[:12]
    task_text_raw = _latest_user_text(messages)
    rec["decision_id"] = decision_id
    rec["task_text_hash"] = hashlib.sha256(task_text_raw.encode()).hexdigest()[:16]

    try:
        # 0. Route decision
        has_harness = _needs_harness(payload)
        task = task_text_raw
        if LOG_TASK_TEXT:
            rec["task"] = task[:200]
        laya_hook.clear_last_error()
        try:
            p_hard, flag, source = _judge(task)
        except Exception:
            p_hard, flag, source = None, False, "judge-failed"
        rec["p_hard"], rec["source"] = p_hard, source
        decision, tag, rule = _decide_route(has_harness, p_hard, flag, source)
        rec["decision"] = decision
        rec["routed_to"] = "local" if decision in ("local", "local-harness") else "frontier"
        fallback_reason = None
        if rule:
            rec["rule"] = rule
            if rule in ("judge-failed-local", "judge-failed-escalate"):
                hook_err = laya_hook.last_error()
                fallback_reason = hook_err if hook_err else rule
                rec["fallback_reason"] = fallback_reason

        # Frontier is opt-in: hard prompts / judge-escalation never reach a
        # cloud endpoint unless ROVIK_ESC_ENABLED=1.
        if decision in ("escalate", "passthrough-harness") and not ESC_ENABLED:
            rec["rule"] = "frontier-disabled"
            rec["routed_to"] = "blocked"
            _log(rec)
            return JSONResponse(
                {"error": {
                    "message": "rovik proxy: frontier escalation is disabled "
                               "(ROVIK_ESC_ENABLED=0); this request was not sent "
                               "to the frontier route (judge and local-model URLs "
                               "still receive what they are configured to)",
                    "type": "proxy_error"}},
                status_code=503)

        # 1. Route (local + local-harness both go to tier 1, tools forwarded byte-faithful)
        upstream = None
        esc_key_info = None
        if decision in ("local", "local-harness"):
            try:
                local_payload = _strip_tags_from_history(dict(payload))
                local_payload["model"] = LOCAL_MODEL
                local_payload.pop("chat_template_kwargs", None)  # llama-server args differ
                if not has_harness:
                    _thread_decision_id(local_payload, decision_id)
                if not payload.get("stream"):
                    resp = _post(LOCAL_URL, local_payload,
                                 {"Content-Type": "application/json"}, 600)
                    _apply_route_tag(resp, tag)
                    meta = _attach_fallback_metadata(
                        resp,
                        decision_id=decision_id,
                        decision=decision,
                        rule=rule,
                        fallback_reason=fallback_reason,
                    )
                    if meta and meta["empty_reply"]:
                        rec["empty_reply"] = True
                    if isinstance(resp.get("usage"), dict):
                        rec["usage"] = resp["usage"]
                    rec["upstream"] = ["local", LOCAL_URL]
                    rec["answered_by"] = LOCAL_MODEL
                    _log(rec)
                    return JSONResponse(
                        resp,
                        headers=_reply_headers(decision_id, rule, fallback_reason),
                    )
                # streaming: fall through to SSE relay with local upstream
                upstream = ("local", LOCAL_URL, local_payload,
                            {"Content-Type": "application/json"})
                rec["answered_by"] = LOCAL_MODEL
            except Exception as e:
                rec["local_error"] = str(e)[:120]
                if not ESC_ENABLED:
                    # Local failed AND frontier is disabled: fail loud and local.
                    rec["rule"] = "local-failed-frontier-disabled"
                    rec["routed_to"] = "blocked"
                    _log(rec)
                    return JSONResponse(
                        {"error": {
                            "message": f"rovik proxy: local model failed "
                                       f"({str(e)[:120]}) and frontier escalation "
                                       f"is disabled (ROVIK_ESC_ENABLED=0); nothing "
                                       f"was sent to the frontier route",
                            "type": "proxy_error"}},
                        status_code=503)
                rule = "local-failed-escalate"
                fallback_reason = "local-failed-escalate"
                rec["rule"] = rule
                rec["fallback_reason"] = fallback_reason
                upstream = None
                decision = "passthrough-harness" if has_harness else "escalate"
                rec["decision"] = decision
                rec["routed_to"] = "frontier"
                tag = TAG_ESC

        # 2. Escalation / pass-through: the session model, unchanged
        if upstream is None:
            esc_payload = _strip_tags_from_history(dict(payload))
            esc_payload["model"] = os.environ.get("ROVIK_ESC_MODEL", "z-ai/glm-5.3")
            esc_payload.pop("chat_template_kwargs", None)  # llama-server-specific
            if not has_harness:
                _thread_decision_id(esc_payload, decision_id)
            esc_key_info = _esc_key_info()
            upstream = ("esc", ESC_URL, esc_payload, _esc_headers())
            rec["answered_by"] = "session-model"

        kind, up_url, up_payload, up_headers = upstream
        rec["upstream"] = [kind, up_url]
        if payload.get("stream") and kind == "esc" and not has_harness:
            up_payload["stream_options"] = {
                **(up_payload.get("stream_options") or {}),
                "include_usage": True,
            }

        # 3a. Streaming request → SSE relay (tool-call deltas verbatim; tag genuine text only)
        if payload.get("stream"):

            def sse_relay():
                try:
                    req = urllib.request.Request(
                        up_url, data=json.dumps(up_payload).encode(),
                        headers=up_headers)
                    with urllib.request.urlopen(req, timeout=600) as r:
                        tag_sent = False
                        saw_tool_calls = False
                        for line in r:
                            s = line.decode("utf-8", "replace")
                            if s.startswith("data:"):
                                prefix = "data: " if s.startswith("data: ") else "data:"
                                body = s[len(prefix):].strip()
                                if body and body != "[DONE]":
                                    try:
                                        j = json.loads(body)
                                        if isinstance(j, dict):
                                            if isinstance(j.get("usage"), dict):
                                                rec["usage"] = j["usage"]
                                            choices = j.get("choices")
                                            choice0 = (
                                                choices[0]
                                                if isinstance(choices, list) and choices and isinstance(choices[0], dict)
                                                else {}
                                            )
                                            d = choice0.get("delta")
                                            if isinstance(d, dict):
                                                if d.get("tool_calls") or d.get("function_call"):
                                                    saw_tool_calls = True
                                                elif not saw_tool_calls and not tag_sent and tag and _should_tag_delta(d):
                                                    eol = "\r\n" if s.endswith("\r\n") else ("\n" if s.endswith("\n") else "")
                                                    d["content"] = f"{tag}\n{d['content']}"
                                                    tag_sent = True
                                                    s = prefix + json.dumps(j, ensure_ascii=False) + eol
                                    except ValueError:
                                        pass
                            yield s
                except urllib.error.HTTPError as exc:
                    try:
                        msg = _format_http_error(exc, key_info=esc_key_info if kind == "esc" else None)
                    finally:
                        try:
                            exc.close()
                        except Exception:
                            pass
                    rec["error"] = msg[:500]
                    err = json.dumps({"error": {"message": f"rovik relay failure: {msg}",
                                                "type": "proxy_error"}})
                    yield f"data: {err}\n\n"
                    yield "data: [DONE]\n\n"
                except Exception as e:
                    rec["error"] = str(e)[:500]
                    err = json.dumps({"error": {"message": f"rovik relay failure: {e}",
                                                "type": "proxy_error"}})
                    yield f"data: {err}\n\n"
                    yield "data: [DONE]\n\n"
                finally:
                    _log(rec)  # logged at stream end so token usage is included

            return StreamingResponse(sse_relay(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache",
                                              "X-Accel-Buffering": "no",
                                              **_reply_headers(decision_id, rule, fallback_reason)})

        # 3b. Non-streaming escalation
        try:
            resp = _post(up_url, up_payload, up_headers, 600)
        except UpstreamHTTPError as exc:
            msg = str(exc)
            if kind == "esc" and exc.status in (401, 403):
                msg = f"{msg}{_auth_key_hint(esc_key_info)}"
            raise UpstreamHTTPError(exc.status, msg, body=exc.body) from exc
        except urllib.error.HTTPError as exc:
            try:
                body = _read_http_error_body(exc)
                msg = _format_http_error(exc, key_info=esc_key_info if kind == "esc" else None, body=body)
                code = exc.code
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
            raise UpstreamHTTPError(code, msg, body=body) from exc

        _apply_route_tag(resp, tag)
        meta = _attach_fallback_metadata(
            resp,
            decision_id=decision_id,
            decision=decision,
            rule=rule,
            fallback_reason=fallback_reason,
        )
        if meta and meta["empty_reply"]:
            rec["empty_reply"] = True
        if isinstance(resp.get("usage"), dict):
            rec["usage"] = resp["usage"]
        _log(rec)
        return JSONResponse(resp, headers=_reply_headers(decision_id, rule, fallback_reason))

    except Exception as e:
        # Deliberate fail-loud on escalation/upstream failures (HTTP 502) so auth or provider errors surface cleanly.
        rec["error"] = str(e)[:500]
        _log(rec)
        return JSONResponse({"error": {"message": f"rovik proxy failure: {e}"}},
                            status_code=502)


def _read_log():
    recs = []
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    recs.append(json.loads(line))
                except ValueError:
                    pass
    except FileNotFoundError:
        pass
    return recs


# Frontier price used for savings estimates: blended $ per 1M tokens you
# would have paid if every request went to the escalation model.
PRICE_PER_MTOK = float(os.environ.get("ROVIK_FRONTIER_PRICE_PER_MTOK", "3.0"))


@app.get("/stats")
def stats():
    recs = _read_log()
    routed = [r for r in recs if r.get("decision")]
    local = [r for r in routed if r.get("decision") in ("local", "local-harness")]
    esc = [r for r in routed if r.get("decision") in ("escalate", "passthrough-harness")]

    def _tok(rs, keys=("prompt_tokens", "completion_tokens")):
        n = 0
        for r in rs:
            u = r.get("usage") or {}
            n += sum(int(u.get(k) or 0) for k in keys)
        return n

    local_tok = _tok(local)
    esc_tok = _tok(esc)
    savings = local_tok / 1_000_000 * PRICE_PER_MTOK

    return {
        "decisions_total": len(routed),
        "local_count": len(local),
        "escalated_count": len(esc),
        "local_tokens": local_tok,
        "escalated_tokens": esc_tok,
        "savings_usd_est": round(savings, 4),
        "price_per_mtok_assumed": PRICE_PER_MTOK,
        "basis": "savings = tokens answered locally x frontier price; usage captured from upstream responses",
        # Belt-and-suspenders: old logs written before the excerpt default
        # may still carry a "task" field — never surface it in public stats.
        "recent": [
            {k: v for k, v in r.items() if k not in ("task",)}
            for r in routed[-10:]
        ],
    }


@app.get("/")
def dashboard():
    page = os.path.join(HERE, "dashboard.html")
    if os.path.exists(page):
        with open(page, "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    return HTMLResponse("<h1>Rovik</h1><p>proxy is running; dashboard.html not found</p>")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=PROXY_HOST, port=PROXY_PORT)
