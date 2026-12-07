# Rovik in Docker

**Status: third-party verified on Linux/Docker** - verified on a real Linux/Docker host (container build, health, `1.79s` startup judge latency probe, local routing and frontier escalation with GPT-6 Luna, Hermes agent tool-call loop, and the full 87-test unit suite in-container). The macOS Apple Silicon (MLX) path is the author's daily driver; the MLX fast path is macOS-only, while Docker runs the CPU/PyTorch `laya` backend.

## Why Docker, and why ONE container

The base package (`fastapi`, `uvicorn`, `pydantic`) is pure Python, so a
container makes Rovik run anywhere Docker runs — including a Windows laptop
with zero code changes to the routing layer. The `rovik start/stop/status`
lifecycle manager (lsof/ps/SIGTERM pidfiles) also runs unmodified inside
Linux, so we use it: **one container runs the whole managed lifecycle**, with
sidecar (:8777) and proxy (:8788) as children of `docker-entrypoint.sh`.

Single-container is deliberate:

- the repo's **loopback defaults become correct** — the judge URL
  (`http://127.0.0.1:8777/predict`) just works, no cross-container networking;
- no `depends_on`, no service-name DNS for the proxy→sidecar hop;
- only the proxy is published; the sidecar never leaves container loopback.

## Shape

```
docker compose up -d          # builds rovik:latest

rovik (one container)
  ├─ python -m rovik sidecar   (Laya CPU backend, 127.0.0.1:8777)
  └─ python -m rovik proxy     (0.0.0.0:8788, published)
```

Agent harnesses on the same docker network use `http://rovik:8788/v1`.
Harness containers *outside* this compose file need to join the network
(`ROVIK_NETWORK`) or use the published host port.

## Non-negotiables (the traps)

1. **`ROVIK_PROXY_HOST=0.0.0.0`** — a loopback bind inside a container is
   unreachable from every other container and from the host. Symptom: instant
   `connection refused`. The **sidecar** stays on `127.0.0.1`: only the proxy
   (same container) talks to it.
2. **`ROVIK_SKIP_PREFLIGHT=1`** — `rovik start` preflights the local LLM and
   checkpoint, which is boot-order fragile against sibling containers (Ollama
   may still be restarting). Skip it; `ROVIK_FALLBACK_ROUTE=local` makes
   routing fail loud and free instead.
3. **CPU torch before `.[train]`** — `pip install --index-url
   https://download.pytorch.org/whl/cpu torch` FIRST, or pip resolves the CUDA
   build and the image balloons by gigabytes the CPU can never use.
4. **`laya` (CPU backend), never `.[mlx]` off Apple Silicon** — MLX does not
   build on Linux/Windows. `laya>=0.5.5` is verified on PyPI (0.5.6, Apache-2.0,
   Python ≥3.10).
5. **`lsof` + `procps` in the image** — python:3.11-slim lacks them and rovik
   degrades silently: `stop` still works (real pids, SIGTERM) but port-conflict
   detection and `--force-port` are dead. `apt-get install` lights them up.
6. **`ROVIK_FALLBACK_ROUTE=local`** (default, set it explicitly anyway) — a
   *judge* failure routes local instead of escalating.
7. **`ROVIK_ESC_ENABLED=0` — frontier calls are opt-in (default off)** —
   hard prompts and local-model failures fail loud and local (HTTP 503)
   instead of touching the paid tier. A *judge* outage routes by
   `ROVIK_FALLBACK_ROUTE` (default local — a local answer, not 503). This
   is a frontier-route switch, not an outbound firewall: the judge and
   local-model URLs receive whatever they are configured to receive. Opt
   in from the shell (`ROVIK_ESC_ENABLED=1 docker compose up -d`) — the
   stock Compose literal does not read `env_file` for this key.
8. **Lower `LAYA_THRESH_HARD` for small local models** — 0.5–0.6 for a 7B,
   per the main README §Three Model Roles; 0.8 is for a 35B.
9. **Secrets stay out of the image** — keys arrive via runtime env /
   `env_file` (`rovik.docker.env`, gitignored, `required: false`); nothing is
   baked into a layer, no key is ever committed.
10. **Copy `pipeline/`** — `rovik train/eval/sweep` imports it at runtime.
11. **Host publishing is loopback-only** — `127.0.0.1:${ROVIK_PORT}`; the
   proxy has no auth of its own, so LAN exposure means putting an
   authenticated TLS gateway in front, not just re-publishing on 0.0.0.0.
   Prompt excerpts are also off by default (`ROVIK_LOG_TASK_TEXT=1` to
   enable) — logs keep only a truncated hash of the latest user message.

## First boot

`docker-entrypoint.sh` checks `LAYA_MODEL_PATH`; if the mounted volume has no
checkpoint yet, it builds the documented synthetic toy checkpoint (README
"1-minute smoke run": `generate.py` → train → eval) so the container is fully
self-contained. Bring your own trained checkpoint by dropping it into the
`rovik-checkpoints` volume and pointing `LAYA_MODEL_PATH` at it.

## Runtime notes (verified behavior)

- **Checkpoint format under the CPU backend.** Local `LAYA_MODEL_PATH`
  checkpoint directories produced by `pipeline/train_rlcd.py` (including first
  boot's synthetic toy checkpoint) load and serve as-is under the Linux CPU
  `laya` backend, though clamped-temperature warnings still apply so
  per-deployment threshold sweeps are mandatory (see
  [calibration-evidence.md](calibration-evidence.md)).
- **`rovik start` wait & startup latency probe** - `docker-entrypoint.sh`
  runs `python -m rovik start --skip-preflight --timeout "${ROVIK_START_TIMEOUT:-90}"`
  so `rovik start` waits for the in-container sidecar and proxy `/health`
  endpoints, runs the startup judge latency probe, and logs `Judge probe: ...`
  (and any timeout warnings) to `docker logs rovik` without blocking on
  external siblings.
- Preflight skip also skips checkpoint sanity checks - run
  `python -m rovik config` inside the container if you want the look.

## Verified findings (Windows build 2026-11-28 + Linux E2E validation 2026-12)

1. A third-party Windows Docker Desktop build (i7-13700 / RTX 3060) surfaced three setup fixes now baked into the recipe:
   - **`.dockerignore` must NOT exclude `data/`** - the entrypoint needs `data/synthetic/` for the first-boot toy checkpoint, and `COPY data ./data` fails if excluded. Keep only live runtime artifacts out.
   - **`pipeline/train_rlcd.py` must guard `torch.mps.empty_cache()`** behind `torch.backends.mps.is_available()` for CPU-only backends.
   - **`/app/checkpoints` must exist and be `rovik`-owned in the image** so Docker initializes the named volume writable by uid 1000.
2. Subsequent third-party validation on a real Linux/Docker host confirmed the full stack on `1e3df1e`: startup latency probe logged (`Judge probe: 1.79s`), local and frontier routing both succeeded with clean `proxy_log.jsonl` receipts (`decision_id=6bdc0e09f1b5`), Hermes tool loops passed end-to-end, and all 87 unit tests passed inside the Linux CPU image.

Also confirmed environmental, no code change: host port 8788 may conflict
(`ROVIK_PORT=18788` worked), and a stale same-name container blocks
`docker compose up -d` until removed.

## Running the unit test suite in-container

`tests/` is intentionally not baked into the runtime Docker image. Keep two pitfalls in mind when running the suite inside the container:

1. **Avoid `docker compose run` while the service is up:** if your Compose setup assigns a fixed service IP (for example `10.254.254.3` on a custom Docker network), `docker compose run` collides on that static IPv4 address while the main `rovik` container is running. Either `exec` into the running container or stop it before using `docker compose run`.
2. **Clear Compose runtime env vars:** settings injected for the live container (`ROVIK_ESC_ENABLED`, `ROVIK_LOCAL_URL`, `LAYA_THRESH_HARD`, `LAYA_JUDGE_TIMEOUT_S`, etc.) leak into test expectations unless you run `unittest` under a clean environment (`env -i`).

Copy `tests/` to a temporary path inside the running container, run with a stripped environment, and remove the temp directory afterward (all 87 tests should pass):

```bash
docker cp ./tests rovik:/tmp/rovik-tests
docker compose exec -T rovik env -i \
  PATH=/usr/local/bin:/usr/bin:/bin \
  HOME=/home/rovik \
  PYTHONPATH=/app \
  python3 -m unittest discover -s /tmp/rovik-tests -p "test_*.py" -v
docker compose exec -T rovik rm -rf /tmp/rovik-tests
```

If you prefer a one-off container, stop the service first (`docker compose stop rovik`) and mount `./tests` read-only with the same `env -i` wrapper.

## Smoke test (post-deploy check)

```bash
docker compose build
docker compose up -d
docker compose exec rovik python -m rovik status || true
curl -s http://localhost:8788/ | head        # dashboard
curl -s http://localhost:8788/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"rovik","messages":[{"role":"user","content":"hi"}]}'
docker compose logs rovik | tail -50
```

Expect the LOCAL tag on trivial prompts and **HTTP 503 (frontier disabled)
on hard prompts** unless you opt in with `ROVIK_ESC_ENABLED=1` in the shell.
The dashboard at `/` shows route mix, savings, and per-decision p_hard.

## Windows notes

Docker Desktop on Windows runs all of this on WSL2 with no code changes.
There is nothing Mac-specific in the container: CPU torch, `laya` CPU backend,
pure-Python proxy. A local LLM on the Windows host is reached with
`ROVIK_LOCAL_URL=http://host.docker.internal:<port>/...` (Docker Desktop
defines that name natively); a GPU (6GB-class) stays with the host LLM, never
inside this container.