"""Stdlib-only unit tests for serving/proxy.py."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
import unittest.mock
import urllib.error

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def _install_fastapi_stub():
    """Install minimal fastapi stubs only if fastapi is not installed."""
    injected = []
    if importlib.util.find_spec("fastapi") is not None:
        return injected

    fastapi_mod = types.ModuleType("fastapi")
    responses_mod = types.ModuleType("fastapi.responses")

    class _FastAPI:
        def __init__(self, *args, **kwargs):
            self.lifespan = kwargs.get("lifespan")

        def get(self, path):
            return lambda fn: fn

        def post(self, path):
            return lambda fn: fn

    class _Request:
        pass

    class _Response:
        def __init__(self, content=None, status_code=200, **kwargs):
            self.content = content
            self.status_code = status_code
            self.headers = {k.lower(): v for k, v in (kwargs.get("headers") or {}).items()}
            if isinstance(content, str):
                self.body = content.encode("utf-8")
            elif isinstance(content, (bytes, bytearray)):
                self.body = bytes(content)
            else:
                self.body = b""

    class _JSONResponse(_Response):
        def __init__(self, content=None, status_code=200, **kwargs):
            super().__init__(content=content, status_code=status_code, **kwargs)
            self.body = json.dumps(content).encode("utf-8")

    fastapi_mod.FastAPI = _FastAPI
    fastapi_mod.Request = _Request
    responses_mod.HTMLResponse = _Response
    responses_mod.JSONResponse = _JSONResponse
    responses_mod.StreamingResponse = _Response

    sys.modules["fastapi"] = fastapi_mod
    sys.modules["fastapi.responses"] = responses_mod
    injected.extend(["fastapi", "fastapi.responses"])
    return injected


_STUBBED_MODULES = []


def setUpModule():
    global _STUBBED_MODULES, proxy
    _STUBBED_MODULES = _install_fastapi_stub()
    from serving import proxy as _proxy
    proxy = _proxy


def tearDownModule():
    if "serving.proxy" in sys.modules and _STUBBED_MODULES:
        sys.modules.pop("serving.proxy", None)
    for name in _STUBBED_MODULES:
        sys.modules.pop(name, None)


class _FakeRequest:
    def __init__(self, payload):
        self._payload = payload

    async def json(self):
        return self._payload


async def _consume_streaming(resp):
    if hasattr(resp, "body_iterator"):
        chunks = []
        async for part in resp.body_iterator:
            chunks.append(part.decode("utf-8", "replace") if isinstance(part, bytes) else str(part))
        return "".join(chunks)
    return "".join(resp.content)


class TestEscHeaders(unittest.TestCase):
    def test_env_precedence_over_env_file(self):
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
            tf.write('OPENROUTER_API_KEY="from-file"\n')
            env_path = tf.name
        try:
            with unittest.mock.patch.dict(
                os.environ, {"OPENROUTER_API_KEY": "from-env"}, clear=False
            ), unittest.mock.patch.object(proxy, "ENV_FILE", env_path), \
                    unittest.mock.patch.object(proxy, "ESC_KEYNAME", "OPENROUTER_API_KEY"):
                headers = proxy._esc_headers()
            self.assertEqual(headers.get("Authorization"), "Bearer from-env")
        finally:
            os.unlink(env_path)

    def test_env_file_fallback_parses_export_and_quotes(self):
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
            tf.write("# comment line\n\nexport OPENROUTER_API_KEY='quoted-secret'\n")
            env_path = tf.name
        try:
            env_without_key = {k: v for k, v in os.environ.items() if k != "OPENROUTER_API_KEY"}
            with unittest.mock.patch.dict(os.environ, env_without_key, clear=True), \
                    unittest.mock.patch.object(proxy, "ENV_FILE", env_path), \
                    unittest.mock.patch.object(proxy, "ESC_KEYNAME", "OPENROUTER_API_KEY"):
                headers = proxy._esc_headers()
            self.assertEqual(headers.get("Authorization"), "Bearer quoted-secret")
        finally:
            os.unlink(env_path)

    def test_missing_key_omits_authorization(self):
        env_without_key = {k: v for k, v in os.environ.items() if k != "OPENROUTER_API_KEY"}
        with unittest.mock.patch.dict(os.environ, env_without_key, clear=True), \
                unittest.mock.patch.object(proxy, "ENV_FILE", "/nonexistent/.env.rovik"), \
                unittest.mock.patch.object(proxy, "ESC_KEYNAME", "OPENROUTER_API_KEY"):
            headers = proxy._esc_headers()
        self.assertNotIn("Authorization", headers)

    def test_startup_diagnostics_logs_source_conflict_and_env_overrides(self):
        import io as _io

        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = os.path.join(tmpdir, ".hermes.env")
            cfg_file = os.path.join(tmpdir, "rovik.env")
            with open(env_file, "w", encoding="utf-8") as f:
                f.write("OPENROUTER_API_KEY=sk-good-file-secret\n")
            with open(cfg_file, "w", encoding="utf-8") as f:
                f.write("ROVIK_LOCAL_MODEL=from-cfg\n")

            buf = _io.StringIO()
            env_vals = {
                "OPENROUTER_API_KEY": "sk-stale-env-secret",
                "ROVIK_LOCAL_MODEL": "from-shell-env",
            }
            with unittest.mock.patch.dict(os.environ, env_vals, clear=True), \
                    unittest.mock.patch.object(proxy, "ENV_FILE", env_file), \
                    unittest.mock.patch.object(proxy, "ESC_KEYNAME", "OPENROUTER_API_KEY"), \
                    unittest.mock.patch.object(proxy.rovik_config, "LOADED_CONFIG_PATH", cfg_file), \
                    unittest.mock.patch.object(proxy.rovik_config, "ENV_OVERRIDES", {}):
                warns = proxy.log_startup_diagnostics(stream=buf)

            text = buf.getvalue()
            self.assertIn("source=env", text)
            self.assertIn("OPENROUTER_API_KEY in shell environment overrides", text)
            self.assertIn("ROVIK_LOCAL_MODEL in process environment", text)
            self.assertGreaterEqual(len(warns), 2)
            self.assertNotIn("sk-stale-env-secret", text)
            self.assertNotIn("sk-good-file-secret", text)


class TestStripTags(unittest.TestCase):
    def test_strips_bracketed_bare_and_custom_tags_only_from_assistant(self):
        payload = {
            "messages": [
                {"role": "system", "content": "[🟢 LOCAL · 35B-A3B]\nkeep system"},
                {"role": "user", "content": "🟢\nCUSTOM_LOCAL\nkeep user"},
                {
                    "role": "assistant",
                    "content": "[🟢 LOCAL · 35B-A3B]\n🟢\n⚡\n[⚡ ESCALATED]\nCUSTOM_LOCAL\nCUSTOM_ESC\nActual reply",
                },
            ]
        }
        with unittest.mock.patch.object(proxy, "TAG_LOCAL", "CUSTOM_LOCAL"), \
                unittest.mock.patch.object(proxy, "TAG_ESC", "CUSTOM_ESC"):
            cleaned = proxy._strip_tags_from_history(payload)
        self.assertEqual(cleaned["messages"][0]["content"], "[🟢 LOCAL · 35B-A3B]\nkeep system")
        self.assertEqual(cleaned["messages"][1]["content"], "🟢\nCUSTOM_LOCAL\nkeep user")
        self.assertEqual(cleaned["messages"][2]["content"], "Actual reply")


class TestRouting(unittest.TestCase):
    def test_decide_route_normal_and_harness(self):
        self.assertEqual(proxy._decide_route(False, 0.1, False, "laya"), ("local", proxy.TAG_LOCAL, None))
        self.assertEqual(proxy._decide_route(False, 0.9, True, "laya"), ("escalate", proxy.TAG_ESC, None))
        self.assertEqual(proxy._decide_route(True, 0.1, False, "laya"), ("local-harness", proxy.TAG_LOCAL, None))
        self.assertEqual(proxy._decide_route(True, 0.9, True, "laya"), ("passthrough-harness", proxy.TAG_ESC, None))

    def test_decide_route_judge_failure_respects_fallback_route(self):
        for src in ("fallback", "judge-failed"):
            self.assertEqual(
                proxy._decide_route(False, None, False, src, fallback_route="local"),
                ("local", proxy.TAG_LOCAL, "judge-failed-local"),
            )
            self.assertEqual(
                proxy._decide_route(True, None, False, src, fallback_route="local"),
                ("local-harness", proxy.TAG_LOCAL, "judge-failed-local"),
            )
            self.assertEqual(
                proxy._decide_route(False, None, False, src, fallback_route="escalate"),
                ("escalate", proxy.TAG_ESC, "judge-failed-escalate"),
            )
            self.assertEqual(
                proxy._decide_route(True, None, False, src, fallback_route="escalate"),
                ("passthrough-harness", proxy.TAG_ESC, "judge-failed-escalate"),
            )

    def test_judge_forwards_judge_url(self):
        with unittest.mock.patch.object(proxy, "JUDGE_URL", "http://127.0.0.1:9999/predict"), \
                unittest.mock.patch.object(proxy.laya_hook, "judge", return_value=None) as m_judge:
            p_hard, flag, source = proxy._judge("check disk space")
        m_judge.assert_called_once_with("check disk space", sidecar_url="http://127.0.0.1:9999/predict")
        self.assertIsNone(p_hard)
        self.assertFalse(flag)
        self.assertEqual(source, "fallback")

    def test_chat_famous_but_simple_prompt_below_cutoff_stays_local(self):
        posted_urls = []
        logged_recs = []

        def fake_judge(_task, sidecar_url=None):
            return {
                "tools_file": {"type": "noul", "noul": 0.04},
                "tools_terminal": {"type": "noul", "noul": 0.02},
                "tools_web": {"type": "noul", "noul": 0.12},
                "needs_verification": {"type": "noul", "noul": 0.15},
                "difficulty": {"probabilities": {"0": 0.72, "1": 0.18, "2": 0.06, "3": 0.03, "4": 0.01}},
            }

        def fake_post(url, payload, headers, timeout_s=300):
            posted_urls.append(url)
            return {
                "id": "chatcmpl-riemann",
                "choices": [{"message": {"role": "assistant", "content": "The Riemann hypothesis concerns zeros of zeta(s)."}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 15},
            }

        req = _FakeRequest({
            "messages": [{"role": "user", "content": "Explain the Riemann hypothesis in two sentences."}],
            "stream": False,
        })
        with unittest.mock.patch.object(proxy.laya_hook, "judge", side_effect=fake_judge), \
                unittest.mock.patch.object(proxy, "_post", side_effect=fake_post), \
                unittest.mock.patch.object(proxy, "_log", side_effect=logged_recs.append):
            resp = asyncio.run(proxy.chat(req))

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(posted_urls, [proxy.LOCAL_URL])
        body = json.loads(resp.body.decode("utf-8"))
        self.assertNotIn("error", body)
        self.assertTrue(body["choices"][0]["message"]["content"].startswith(proxy.TAG_LOCAL))
        self.assertEqual(logged_recs[0]["decision"], "local")
        self.assertEqual(logged_recs[0]["routed_to"], "local")
        self.assertAlmostEqual(logged_recs[0]["p_hard"], 0.28, places=4)

    def test_chat_judge_down_falls_back_to_local_with_zero_client_error(self):
        for mode in ("returns_none", "raises"):
            posted_urls = []
            logged_recs = []

            def fake_post(url, payload, headers, timeout_s=300):
                posted_urls.append(url)
                return {
                    "id": "chatcmpl-fallback",
                    "choices": [{"message": {"role": "assistant", "content": "Local answer"}}],
                }

            req = _FakeRequest({"messages": [{"role": "user", "content": "Summarize this paragraph"}], "stream": False})
            if mode == "returns_none":
                patch_judge = unittest.mock.patch.object(proxy.laya_hook, "judge", return_value=None)
            else:
                patch_judge = unittest.mock.patch.object(proxy, "_judge", side_effect=RuntimeError("sidecar down"))

            with patch_judge, \
                    unittest.mock.patch.object(proxy, "FALLBACK_ROUTE", "local"), \
                    unittest.mock.patch.object(proxy, "_post", side_effect=fake_post), \
                    unittest.mock.patch.object(proxy, "_log", side_effect=logged_recs.append):
                resp = asyncio.run(proxy.chat(req))

            self.assertEqual(resp.status_code, 200)
            self.assertEqual(posted_urls, [proxy.LOCAL_URL])
            body = json.loads(resp.body.decode("utf-8"))
            self.assertNotIn("error", body)
            self.assertTrue(body["choices"][0]["message"]["content"].startswith(proxy.TAG_LOCAL))
            self.assertEqual(logged_recs[0]["rule"], "judge-failed-local")

    def test_chat_local_error_falls_back_to_escalation(self):
        posted_urls = []
        logged_recs = []

        def fake_post(url, payload, headers, timeout_s=300):
            posted_urls.append(url)
            if url == proxy.LOCAL_URL:
                raise ConnectionError("local server down")
            return {
                "id": "chatcmpl-1",
                "choices": [{"message": {"role": "assistant", "content": "Recovered via frontier"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }

        req = _FakeRequest({"messages": [{"role": "user", "content": "Say hello"}], "stream": False})
        with unittest.mock.patch.object(proxy, "ESC_ENABLED", True), \
                unittest.mock.patch.object(proxy, "_judge", return_value=(0.1, False, "laya")), \
                unittest.mock.patch.object(proxy, "_post", side_effect=fake_post), \
                unittest.mock.patch.object(proxy, "_log", side_effect=logged_recs.append), \
                unittest.mock.patch.object(proxy, "_esc_headers", return_value={"Content-Type": "application/json"}):
            resp = asyncio.run(proxy.chat(req))

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(posted_urls, [proxy.LOCAL_URL, proxy.ESC_URL])
        body = json.loads(resp.body.decode("utf-8"))
        self.assertTrue(body["choices"][0]["message"]["content"].startswith(proxy.TAG_ESC))
        self.assertEqual(len(logged_recs), 1)
        rec = logged_recs[0]
        self.assertEqual(rec["decision"], "escalate")
        self.assertEqual(rec["routed_to"], "frontier")
        self.assertEqual(rec["rule"], "local-failed-escalate")
        self.assertEqual(rec["upstream"], ["esc", proxy.ESC_URL])

    def test_chat_hard_prompt_blocked_when_esc_disabled(self):
        posted_urls = []
        egress_urls = []
        logged_recs = []

        def fake_post(url, payload, headers, timeout_s=300):
            posted_urls.append(url)
            return {"choices": [{"message": {"content": "should not happen"}}]}

        def spy_urlopen(req, timeout=600):
            # Fail-closed transport spy: record every direct urlopen and
            # refuse to do real network work inside the test.
            egress_urls.append(req.full_url)
            raise ConnectionError("no network in tests")

        # ESC_ENABLED defaults to False (ROVIK_ESC_ENABLED unset → opt-out).
        self.assertFalse(proxy.ESC_ENABLED)
        req = _FakeRequest({"messages": [{"role": "user", "content": "Design distributed consensus"}], "stream": False})
        with unittest.mock.patch.object(proxy, "_judge", return_value=(0.95, True, "laya")), \
                unittest.mock.patch.object(proxy, "_post", side_effect=fake_post), \
                unittest.mock.patch.object(proxy.urllib.request, "urlopen", side_effect=spy_urlopen), \
                unittest.mock.patch.object(proxy, "_log", side_effect=logged_recs.append):
            resp = asyncio.run(proxy.chat(req))

        self.assertEqual(resp.status_code, 503)
        self.assertEqual(posted_urls, [])  # nothing sent anywhere
        self.assertNotIn(proxy.ESC_URL, egress_urls)  # no direct transport egress either
        body = json.loads(resp.body.decode("utf-8"))
        self.assertIn("ROVIK_ESC_ENABLED=0", body["error"]["message"])
        self.assertEqual(logged_recs[0]["rule"], "frontier-disabled")
        self.assertEqual(logged_recs[0]["routed_to"], "blocked")

    def test_chat_streaming_hard_prompt_blocked_when_esc_disabled(self):
        # A streaming hard prompt must 503 BEFORE any SSE relay starts —
        # consume the response while the transport spy is active.
        egress_urls = []
        logged_recs = []

        def spy_urlopen(req, timeout=600):
            egress_urls.append(req.full_url)
            raise ConnectionError("no network in tests")

        self.assertFalse(proxy.ESC_ENABLED)
        req = _FakeRequest({"messages": [{"role": "user", "content": "Design distributed consensus"}], "stream": True})
        with unittest.mock.patch.object(proxy, "_judge", return_value=(0.95, True, "laya")), \
                unittest.mock.patch.object(proxy.urllib.request, "urlopen", side_effect=spy_urlopen), \
                unittest.mock.patch.object(proxy, "_log", side_effect=logged_recs.append):
            resp = asyncio.run(proxy.chat(req))

        self.assertEqual(resp.status_code, 503)
        self.assertEqual(egress_urls, [])  # no transport egress at all
        self.assertIn("ROVIK_ESC_ENABLED=0", json.loads(resp.body.decode("utf-8"))["error"]["message"])

    def test_chat_local_error_blocked_when_esc_disabled(self):
        posted_urls = []
        egress_urls = []
        logged_recs = []

        def fake_post(url, payload, headers, timeout_s=300):
            posted_urls.append(url)
            raise ConnectionError("local server down")

        def spy_urlopen(req, timeout=600):
            egress_urls.append(req.full_url)
            raise ConnectionError("no network in tests")

        self.assertFalse(proxy.ESC_ENABLED)
        req = _FakeRequest({"messages": [{"role": "user", "content": "Say hello"}], "stream": False})
        with unittest.mock.patch.object(proxy, "_judge", return_value=(0.1, False, "laya")), \
                unittest.mock.patch.object(proxy, "_post", side_effect=fake_post), \
                unittest.mock.patch.object(proxy.urllib.request, "urlopen", side_effect=spy_urlopen), \
                unittest.mock.patch.object(proxy, "_log", side_effect=logged_recs.append):
            resp = asyncio.run(proxy.chat(req))

        self.assertEqual(resp.status_code, 503)
        self.assertEqual(posted_urls, [proxy.LOCAL_URL])  # local tried, frontier never
        self.assertNotIn(proxy.ESC_URL, egress_urls)
        body = json.loads(resp.body.decode("utf-8"))
        self.assertIn("ROVIK_ESC_ENABLED=0", body["error"]["message"])
        self.assertIn("local server down", body["error"]["message"])
        self.assertEqual(logged_recs[0]["rule"], "local-failed-frontier-disabled")
        self.assertEqual(logged_recs[0]["routed_to"], "blocked")

    def test_body_cap_rejects_oversized_content_length_header(self):
        class _HdrRequest:
            def __init__(self, headers):
                self.headers = headers

            async def json(self):
                raise AssertionError("body should never be read past the header check")

        req = _HdrRequest({"content-length": str(1024 * 1024 * 1024)})
        with unittest.mock.patch.object(proxy, "MAX_BODY_BYTES", 1024):
            resp = asyncio.run(proxy.chat(req))
        self.assertEqual(resp.status_code, 413)
        body = json.loads(resp.body.decode("utf-8"))
        self.assertIn("exceeds", body["error"]["message"])

    def test_body_cap_counts_actual_bytes_without_content_length(self):
        # No Content-Length header → the cap must still bind on real bytes.
        payload = {"messages": [{"role": "user", "content": "hi"}]}
        raw = json.dumps(payload).encode()

        class _StreamRequest:
            headers = {}

            async def json(self):
                raise AssertionError("stub with a stream should not need json()")

            async def stream(self):
                # 4KB of padding + payload: far over the patched 64-byte cap.
                yield b"x" * 4096
                yield raw

            def __init__(self):
                pass

        req = _StreamRequest()
        with unittest.mock.patch.object(proxy, "MAX_BODY_BYTES", 64):
            resp = asyncio.run(proxy.chat(req))
        self.assertEqual(resp.status_code, 413)
        body = json.loads(resp.body.decode("utf-8"))
        self.assertIn("ROVIK_MAX_BODY_MB", body["error"]["message"])

    def test_stats_never_exposes_task_excerpts(self):
        recs = [{"decision": "local", "task": "SECRET user text", "p_hard": 0.1},
                {"decision": "escalate", "p_hard": 0.9}]
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".jsonl", delete=False) as tf:
            for r in recs:
                tf.write(json.dumps(r) + "\n")
            log_path = tf.name
        try:
            with unittest.mock.patch.object(proxy, "LOG_FILE", log_path):
                out = proxy.stats()
        finally:
            os.unlink(log_path)
        for r in out["recent"]:
            self.assertNotIn("task", r)
            self.assertNotIn("SECRET", json.dumps(r))

    def test_chat_frontier_401_fails_loudly_with_upstream_body_and_key_hint(self):
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
            tf.write('OPENROUTER_API_KEY="sk-good-file-secret"\n')
            env_path = tf.name
        logged_recs = []

        def fake_urlopen(req, timeout=300):
            raise urllib.error.HTTPError(
                proxy.ESC_URL,
                401,
                "Unauthorized",
                {},
                io.BytesIO(b'{"error":{"message":"User not found.","code":401}}'),
            )

        try:
            req = _FakeRequest({"messages": [{"role": "user", "content": "Design distributed consensus"}], "stream": False})
            with unittest.mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-sta...cret"}, clear=True), \
                    unittest.mock.patch.object(proxy, "ESC_ENABLED", True), \
                    unittest.mock.patch.object(proxy, "ENV_FILE", env_path), \
                    unittest.mock.patch.object(proxy, "ESC_KEYNAME", "OPENROUTER_API_KEY"), \
                    unittest.mock.patch.object(proxy, "_judge", return_value=(0.95, True, "laya")), \
                    unittest.mock.patch.object(proxy.urllib.request, "urlopen", side_effect=fake_urlopen), \
                    unittest.mock.patch.object(proxy, "_log", side_effect=logged_recs.append):
                resp = asyncio.run(proxy.chat(req))
        finally:
            os.unlink(env_path)

        self.assertEqual(resp.status_code, 502)
        body = json.loads(resp.body.decode("utf-8"))
        msg = body["error"]["message"]
        self.assertIn("HTTP Error 401: Unauthorized", msg)
        self.assertIn("User not found.", msg)
        self.assertIn("loaded from env; differs from", msg)
        self.assertNotIn("sk-stale-env-secret", msg)
        self.assertNotIn("sk-good-file-secret", msg)
        self.assertEqual(logged_recs[0]["upstream"], ["esc", proxy.ESC_URL])
        self.assertIn("User not found.", logged_recs[0]["error"])

    def test_chat_frontier_timeout_fails_loudly(self):
        posted_urls = []
        logged_recs = []

        def fake_post(url, payload, headers, timeout_s=300):
            posted_urls.append(url)
            raise TimeoutError("frontier timed out")

        req = _FakeRequest({"messages": [{"role": "user", "content": "Hard multi-step refactor"}], "stream": False})
        with unittest.mock.patch.object(proxy, "ESC_ENABLED", True), \
                unittest.mock.patch.object(proxy, "_judge", return_value=(0.95, True, "laya")), \
                unittest.mock.patch.object(proxy, "_post", side_effect=fake_post), \
                unittest.mock.patch.object(proxy, "_log", side_effect=logged_recs.append), \
                unittest.mock.patch.object(proxy, "_esc_headers", return_value={"Content-Type": "application/json"}):
            resp = asyncio.run(proxy.chat(req))

        self.assertEqual(resp.status_code, 502)
        self.assertEqual(posted_urls, [proxy.ESC_URL])
        body = json.loads(resp.body.decode("utf-8"))
        self.assertIn("frontier timed out", body["error"]["message"])
        self.assertIn("frontier timed out", logged_recs[0]["error"])

    def test_chat_streaming_frontier_401_emits_upstream_body_in_sse_error(self):
        logged_recs = []

        def fake_urlopen(req, timeout=600):
            raise urllib.error.HTTPError(
                proxy.ESC_URL,
                401,
                "Unauthorized",
                {},
                io.BytesIO(b'{"error":{"message":"User not found."}}'),
            )

        req = _FakeRequest({"messages": [{"role": "user", "content": "Hard streaming task"}], "stream": True})
        with unittest.mock.patch.dict(os.environ, {}, clear=True), \
                unittest.mock.patch.object(proxy, "ESC_ENABLED", True), \
                unittest.mock.patch.object(proxy, "ENV_FILE", "/nonexistent/.env"), \
                unittest.mock.patch.object(proxy, "_judge", return_value=(0.95, True, "laya")), \
                unittest.mock.patch.object(proxy.urllib.request, "urlopen", side_effect=fake_urlopen), \
                unittest.mock.patch.object(proxy, "_log", side_effect=logged_recs.append):
            resp = asyncio.run(proxy.chat(req))
            stream_out = asyncio.run(_consume_streaming(resp))

        self.assertIn("User not found.", stream_out)
        self.assertIn("source: missing", stream_out)
        self.assertIn("data: [DONE]", stream_out)
        self.assertEqual(len(logged_recs), 1)
        self.assertIn("User not found.", logged_recs[0]["error"])

    def test_slow_sidecar_within_configured_timeout_gets_verdict_not_fallback(self):
        import time as _time

        posted_urls = []
        logged_recs = []

        class _SlowJudgeResp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return json.dumps(
                    {
                        "answers": {
                            "tools_file": {"type": "noul", "noul": 0.1},
                            "tools_terminal": {"type": "noul", "noul": 0.2},
                            "tools_web": {"type": "noul", "noul": 0.1},
                            "needs_verification": {"type": "noul", "noul": 0.9},
                            "difficulty": {"probabilities": {"0": 0.06, "1": 0.94}},
                        }
                    }
                ).encode("utf-8")

        def delayed_judge_urlopen(req, timeout=None):
            delay_s = 0.12
            if timeout is not None and float(timeout) < delay_s:
                _time.sleep(float(timeout))
                raise TimeoutError("judge timed out")
            _time.sleep(delay_s)
            return _SlowJudgeResp()

        def fake_post(url, payload, headers, timeout_s=300):
            posted_urls.append(url)
            return {
                "id": "chatcmpl-esc-slow",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Root cause found."}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            }

        req = _FakeRequest({"messages": [{"role": "user", "content": "Diagnose 503 outage"}], "stream": False})
        with unittest.mock.patch.dict(os.environ, {"LAYA_JUDGE_TIMEOUT_S": "0.5"}, clear=False), \
                unittest.mock.patch.object(proxy, "ESC_ENABLED", True), \
                unittest.mock.patch.object(proxy.laya_hook.urllib.request, "urlopen", side_effect=delayed_judge_urlopen), \
                unittest.mock.patch.object(proxy, "_post", side_effect=fake_post), \
                unittest.mock.patch.object(proxy, "_esc_headers", return_value={"Content-Type": "application/json"}), \
                unittest.mock.patch.object(proxy, "_log", side_effect=logged_recs.append):
            resp = asyncio.run(proxy.chat(req))

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(posted_urls, [proxy.ESC_URL])
        body = json.loads(resp.body.decode("utf-8"))
        self.assertNotIn("rovik", body)
        self.assertTrue(body["choices"][0]["message"]["content"].startswith(proxy.TAG_ESC))
        self.assertEqual(logged_recs[0]["decision"], "escalate")
        self.assertEqual(logged_recs[0]["source"], "laya")
        self.assertAlmostEqual(logged_recs[0]["p_hard"], 0.94, places=4)

    def test_slow_sidecar_exceeding_timeout_records_fallback_metadata_on_empty_local_reply(self):
        import time as _time

        posted_urls = []
        logged_recs = []

        def timing_out_judge_urlopen(req, timeout=None):
            delay_s = 0.12
            if timeout is not None and float(timeout) < delay_s:
                _time.sleep(float(timeout))
                raise TimeoutError("judge timed out")
            raise AssertionError(f"Expected timeout < {delay_s}, got {timeout}")

        def fake_post(url, payload, headers, timeout_s=300):
            posted_urls.append(url)
            return {
                "id": "chatcmpl-empty-fallback",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 96},
            }

        req = _FakeRequest({"messages": [{"role": "user", "content": "Diagnose 503 outage"}], "stream": False})
        with unittest.mock.patch.dict(os.environ, {"LAYA_JUDGE_TIMEOUT_S": "0.05"}, clear=False), \
                unittest.mock.patch.object(proxy, "FALLBACK_ROUTE", "local"), \
                unittest.mock.patch.object(proxy.laya_hook.urllib.request, "urlopen", side_effect=timing_out_judge_urlopen), \
                unittest.mock.patch.object(proxy, "_post", side_effect=fake_post), \
                unittest.mock.patch.object(proxy, "_log", side_effect=logged_recs.append):
            resp = asyncio.run(proxy.chat(req))

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(posted_urls, [proxy.LOCAL_URL])
        body = json.loads(resp.body.decode("utf-8"))
        self.assertEqual(body["choices"][0]["message"]["content"], "")
        self.assertEqual(body["rovik"]["fallback"], True)
        self.assertEqual(body["rovik"]["rule"], "judge-failed-local")
        self.assertEqual(body["rovik"]["fallback_reason"], "judge-timeout")
        self.assertTrue(body["rovik"]["empty_reply"])
        self.assertEqual(body["rovik"]["finish_reason"], "length")
        self.assertEqual(resp.headers.get("x-rovik-route-rule"), "judge-failed-local")
        self.assertEqual(resp.headers.get("x-rovik-fallback-reason"), "judge-timeout")
        self.assertEqual(logged_recs[0]["rule"], "judge-failed-local")
        self.assertEqual(logged_recs[0]["fallback_reason"], "judge-timeout")
        self.assertTrue(logged_recs[0]["empty_reply"])


class _FakeSSEStream:
    """Minimal context-manager mock for urllib.request.urlopen returning raw SSE byte lines."""

    def __init__(self, lines):
        self._lines = list(lines)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __iter__(self):
        return iter(self._lines)


def _agent_turn_payload(*, stream: bool) -> dict:
    """Realistic multi-turn Hermes/OpenAI agent request (system + user + tool_call + tool result)."""
    return {
        "model": "rovik-proxy",
        "temperature": 0.2,
        "stream": stream,
        "tool_choice": "auto",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a workspace file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "You are a concise coding agent."},
            {"role": "user", "content": "Inspect serving/proxy.py and check routes."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"serving/proxy.py"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "read_file",
                "content": "def health(): return {'ok': True}",
            },
        ],
    }


class TestAgentLoopToolCallIntegrity(unittest.TestCase):
    def test_thread_decision_id_skips_harness_but_keeps_plain_chat(self):
        plain = {"messages": [{"role": "user", "content": "What is 2+2?"}]}
        proxy._thread_decision_id(plain, "abc123def456")
        self.assertEqual(len(plain["messages"]), 2)
        self.assertEqual(plain["messages"][0]["role"], "system")
        self.assertIn("ROUTING DECISION ID: abc123def456", plain["messages"][0]["content"])
        self.assertNotIn("\u2014", plain["messages"][0]["content"])

        harness_variants = [
            {"tools": [{"type": "function", "function": {"name": "ls"}}], "messages": [{"role": "user", "content": "ls"}]},
            {"functions": [{"name": "ls"}], "messages": [{"role": "user", "content": "ls"}]},
            {"tool_choice": "auto", "messages": [{"role": "user", "content": "ls"}]},
            {"messages": [{"role": "user", "content": "x"}, {"role": "tool", "content": "ok"}]},
            {"messages": [{"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]}]},
            {"messages": [{"role": "user", "content": [{"type": "tool_result", "content": "ok"}]}]},
        ]
        for variant in harness_variants:
            original_msgs = json.loads(json.dumps(variant["messages"]))
            proxy._thread_decision_id(variant, "abc123def456")
            self.assertEqual(variant["messages"], original_msgs)

    def test_non_stream_agent_turn_request_byte_faithful_and_null_tool_reply_unmodified(self):
        cases = (
            ("local-harness", (0.2, False, "laya"), proxy.LOCAL_URL, proxy.LOCAL_MODEL),
            ("passthrough-harness", (0.9, True, "laya"), proxy.ESC_URL, "z-ai/glm-5.3"),
        )
        for expected_decision, judge_tuple, expected_url, expected_model in cases:
            with self.subTest(decision=expected_decision):
                captured_requests = []
                logged_recs = []
                upstream_reply = {
                    "id": "chatcmpl-tc1",
                    "object": "chat.completion",
                    "model": "gemma4:12b",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_2",
                                        "type": "function",
                                        "function": {"name": "run_shell", "arguments": '{"cmd":"pytest"}'},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 12},
                }

                def fake_post(url, payload, headers, timeout_s=300):
                    captured_requests.append((url, json.loads(json.dumps(payload))))
                    return json.loads(json.dumps(upstream_reply))

                client_payload = _agent_turn_payload(stream=False)
                expected_outbound = json.loads(json.dumps(client_payload))
                expected_outbound["model"] = expected_model

                req = _FakeRequest(json.loads(json.dumps(client_payload)))
                with unittest.mock.patch.object(proxy, "ESC_ENABLED", True), \
                        unittest.mock.patch.object(proxy, "_judge", return_value=judge_tuple), \
                        unittest.mock.patch.object(proxy, "_post", side_effect=fake_post), \
                        unittest.mock.patch.object(proxy, "_esc_headers", return_value={"Content-Type": "application/json"}), \
                        unittest.mock.patch.object(proxy, "_log", side_effect=logged_recs.append):
                    resp = asyncio.run(proxy.chat(req))

                self.assertEqual(resp.status_code, 200)
                self.assertEqual(len(captured_requests), 1)
                self.assertEqual(captured_requests[0][0], expected_url)
                self.assertEqual(captured_requests[0][1], expected_outbound)
                self.assertEqual(json.loads(resp.body.decode("utf-8")), upstream_reply)
                self.assertEqual(logged_recs[0]["decision"], expected_decision)
                self.assertEqual(resp.headers.get("x-rovik-decision-id"), logged_recs[0]["decision_id"])

    def test_streaming_ollama_tool_call_deltas_pass_through_byte_exact(self):
        raw_sse_lines = [
            b'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","model":"gemma4:12b","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n',
            b"\n",
            b'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","model":"gemma4:12b","choices":[{"index":0,"delta":{"content":"   "},"finish_reason":null}]}\n',
            b"\n",
            b'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","model":"gemma4:12b","choices":[{"index":0,"delta":{"role":"assistant","content":null,"tool_calls":[{"index":0,"id":"call_abc","type":"function","function":{"name":"read_file","arguments":""}}]},"finish_reason":null}]}\n',
            b"\n",
            b'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","model":"gemma4:12b","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\\"path\\":\\"serving/proxy.py\\"}"}}]},"finish_reason":null}]}\n',
            b"\n",
            b'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","model":"gemma4:12b","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":40,"completion_tokens":15}}\n',
            b"\n",
            b"data: [DONE]\n",
            b"\n",
        ]
        expected_sse = "".join(line.decode("utf-8") for line in raw_sse_lines)

        cases = (
            ("local-harness", (0.2, False, "laya"), proxy.LOCAL_URL, proxy.LOCAL_MODEL),
            ("passthrough-harness", (0.9, True, "laya"), proxy.ESC_URL, "z-ai/glm-5.3"),
        )
        for expected_decision, judge_tuple, expected_url, expected_model in cases:
            with self.subTest(decision=expected_decision):
                captured_requests = []
                logged_recs = []

                def fake_urlopen(req, timeout=600):
                    captured_requests.append((req.full_url, json.loads(req.data.decode("utf-8"))))
                    return _FakeSSEStream(raw_sse_lines)

                client_payload = _agent_turn_payload(stream=True)
                expected_outbound = json.loads(json.dumps(client_payload))
                expected_outbound["model"] = expected_model

                req = _FakeRequest(json.loads(json.dumps(client_payload)))
                with unittest.mock.patch.object(proxy, "ESC_ENABLED", True), \
                        unittest.mock.patch.object(proxy, "_judge", return_value=judge_tuple), \
                        unittest.mock.patch.object(proxy.urllib.request, "urlopen", side_effect=fake_urlopen), \
                        unittest.mock.patch.object(proxy, "_esc_headers", return_value={"Content-Type": "application/json"}), \
                        unittest.mock.patch.object(proxy, "_log", side_effect=logged_recs.append):
                    resp = asyncio.run(proxy.chat(req))
                    stream_out = asyncio.run(_consume_streaming(resp))

                self.assertEqual(len(captured_requests), 1)
                self.assertEqual(captured_requests[0][0], expected_url)
                self.assertEqual(captured_requests[0][1], expected_outbound)
                self.assertEqual(stream_out, expected_sse)
                self.assertEqual(logged_recs[0]["decision"], expected_decision)
                self.assertEqual(logged_recs[0]["usage"], {"prompt_tokens": 40, "completion_tokens": 15})
                self.assertEqual(resp.headers.get("x-rovik-decision-id"), logged_recs[0]["decision_id"])

    def test_streaming_mixed_tool_call_and_text_chunk_passes_untouched_and_text_only_tags_cleanly(self):
        # Case A: stream carrying tool_calls alongside delta.content passes through untouched without tags
        mixed_lines = [
            b'data: {"id":"chatcmpl-mix","choices":[{"index":0,"delta":{"content":"running tool","tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"ls","arguments":"{}"}}]}}]}\n',
            b"\n",
            b'data: {"id":"chatcmpl-mix","choices":[{"index":0,"delta":{"content":" done"}}]}\n',
            b"\n",
            b"data: [DONE]\n",
            b"\n",
        ]
        expected_mixed = "".join(line.decode("utf-8") for line in mixed_lines)
        req_mixed = _FakeRequest(_agent_turn_payload(stream=True))
        with unittest.mock.patch.object(proxy, "_judge", return_value=(0.2, False, "laya")), \
                unittest.mock.patch.object(proxy.urllib.request, "urlopen", return_value=_FakeSSEStream(mixed_lines)), \
                unittest.mock.patch.object(proxy, "_log"):
            resp_mixed = asyncio.run(proxy.chat(req_mixed))
            out_mixed = asyncio.run(_consume_streaming(resp_mixed))
        self.assertEqual(out_mixed, expected_mixed)
        self.assertNotIn(proxy.TAG_LOCAL, out_mixed)

        # Case B: agent turn ending in genuine text tags first non-whitespace delta without triple-newline corruption
        text_lines = [
            b'data: {"id":"chatcmpl-txt","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}\n',
            b"\n",
            b'data: {"id":"chatcmpl-txt","choices":[{"index":0,"delta":{"content":"\\n"}}]}\n',
            b"\n",
            b'data: {"id":"chatcmpl-txt","choices":[{"index":0,"delta":{"content":"Fixed the race condition "}}]}\n',
            b"\n",
            b'data: {"id":"chatcmpl-txt","choices":[{"index":0,"delta":{"content":"in worker.py."}}]}\n',
            b"\n",
            b"data: [DONE]\n",
            b"\n",
        ]
        captured = []

        def fake_urlopen(req, timeout=600):
            captured.append(json.loads(req.data.decode("utf-8")))
            return _FakeSSEStream(text_lines)

        client_payload = _agent_turn_payload(stream=True)
        expected_outbound = json.loads(json.dumps(client_payload))
        expected_outbound["model"] = proxy.LOCAL_MODEL

        req_txt = _FakeRequest(json.loads(json.dumps(client_payload)))
        with unittest.mock.patch.object(proxy, "_judge", return_value=(0.2, False, "laya")), \
                unittest.mock.patch.object(proxy.urllib.request, "urlopen", side_effect=fake_urlopen), \
                unittest.mock.patch.object(proxy, "_log"):
            resp_txt = asyncio.run(proxy.chat(req_txt))
            out_txt = asyncio.run(_consume_streaming(resp_txt))

        self.assertEqual(captured[0], expected_outbound)
        self.assertNotIn("\n\n\n", out_txt)
        events = [blk for blk in out_txt.strip().split("\n\n") if blk]
        parsed_chunks = [json.loads(ev[6:]) for ev in events if ev != "data: [DONE]"]
        self.assertEqual(parsed_chunks[0]["choices"][0]["delta"]["content"], "")
        self.assertEqual(parsed_chunks[1]["choices"][0]["delta"]["content"], "\n")
        self.assertEqual(
            parsed_chunks[2]["choices"][0]["delta"]["content"],
            f"{proxy.TAG_LOCAL}\nFixed the race condition ",
        )
        self.assertEqual(parsed_chunks[3]["choices"][0]["delta"]["content"], "in worker.py.")

    def test_non_stream_empty_or_whitespace_content_never_fabricates_tag_while_real_text_tags(self):
        for route_kind, judge_tuple, expected_tag in (
            ("local", (0.1, False, "laya"), proxy.TAG_LOCAL),
            ("esc", (0.95, True, "laya"), proxy.TAG_ESC),
        ):
            for raw_content, expected_content in (
                (None, None),
                ("", ""),
                ("  \n ", "  \n "),
                ("Done.", f"{expected_tag}\nDone."),
            ):
                with self.subTest(route=route_kind, content=raw_content):
                    upstream = {
                        "id": "chatcmpl-c",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": raw_content}}],
                    }
                    req = _FakeRequest({"messages": [{"role": "user", "content": "hi"}], "stream": False})
                    with unittest.mock.patch.object(proxy, "ESC_ENABLED", True), \
                            unittest.mock.patch.object(proxy, "_judge", return_value=judge_tuple), \
                            unittest.mock.patch.object(proxy, "_post", return_value=upstream), \
                            unittest.mock.patch.object(proxy, "_esc_headers", return_value={"Content-Type": "application/json"}), \
                            unittest.mock.patch.object(proxy, "_log"):
                        resp = asyncio.run(proxy.chat(req))
                    body = json.loads(resp.body.decode("utf-8"))
                    self.assertEqual(body["choices"][0]["message"]["content"], expected_content)


class TestLogPaths(unittest.TestCase):
    def test_default_and_override_log_file(self):
        expected_default = os.path.join(_PROJECT_ROOT, "data", "proxy_log.jsonl")
        env_no_dir = {k: v for k, v in os.environ.items() if k != "ROVIK_LOG_DIR"}
        try:
            with unittest.mock.patch.dict(os.environ, env_no_dir, clear=True):
                reloaded = importlib.reload(proxy)
                self.assertEqual(reloaded.LOG_FILE, expected_default)
            with tempfile.TemporaryDirectory() as tmpdir:
                with unittest.mock.patch.dict(os.environ, {"ROVIK_LOG_DIR": tmpdir}, clear=False):
                    reloaded = importlib.reload(proxy)
                    self.assertEqual(reloaded.LOG_FILE, os.path.join(tmpdir, "proxy_log.jsonl"))
        finally:
            importlib.reload(proxy)


class TestEndpoints(unittest.TestCase):
    def test_health_and_dashboard_html(self):
        health = proxy.health()
        self.assertTrue(health["ok"])
        self.assertEqual(health["proxy"], "rovik")
        self.assertIn("fallback_route", health)
        self.assertIn("judge_timeout_s", health)
        self.assertGreater(health["judge_timeout_s"], 0)
        self.assertIn("esc_enabled", health)
        self.assertEqual(health["esc_failure_policy"], "fail-loud")
        self.assertIn("esc_key", health)
        self.assertNotIn("value", health["esc_key"])
        self.assertIsInstance(health["warnings"], list)

        resp = proxy.dashboard()
        self.assertEqual(resp.status_code, 200)
        html = resp.body.decode("utf-8") if isinstance(getattr(resp, "body", None), (bytes, bytearray)) else resp.content
        self.assertIn("ROVIK", html)
        self.assertIn('<meta name="color-scheme"', html)
        self.assertIn('role="region"', html)
        self.assertIn("@container", html)
        self.assertIn("forced-colors", html)


if __name__ == "__main__":
    unittest.main()
