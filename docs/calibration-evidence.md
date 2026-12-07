# Checkpoint Calibration & Latency Evidence (Third-Party CPU Validation)

*Observed on `feat/docker-hardening` (`b9afadb`), 2026-12-05 (JST), in an independent CPU Docker deployment (`laya` CPU backend + Ollama `gemma4:12b` local tier + `openai/gpt-6-luna` escalation tier).*

## 1. Observed `p_hard` Distribution (Threshold = `0.7`)

Direct sidecar `/predict` measurements on a cold/clamped-temperature checkpoint running under `laya` (CPU) produced the following scores:

| Prompt | `p_hard` | Classification vs. `0.7` | Assessment |
|---|---:|---|---|
| `What is 1+1? Answer only with the number.` | `0.6518` | Below threshold → local | True negative |
| `What is the capital of France?` | `0.6198` | Below threshold → local | True negative |
| `What day comes after Monday?` | `0.6814` | Below threshold → local | Borderline (`0.0186` below cutoff) |
| `Say hello.` | `0.7001` | Above threshold → escalate | False positive (trivial greeting) |
| `What is 2 + 2? Reply with only the number.` | `0.7342` | Above threshold → escalate | False positive (trivial arithmetic) |
| Multi-step HTTP 503 diagnosis and remediation task | `0.9393` | Above threshold → escalate | True positive (~2.3s CPU inference) |

Meanwhile, `rovik status` reported `laya` startup `RuntimeWarning`s that checkpoint temperature values were outside the calibrated range and clamped (`choice:11+` and `temperature[2]`).

## 2. Why This Matters (Mandatory Rules for Deployers)

1. **Checkpoint probabilities are environment- and corpus-sensitive.** Baseline `p_hard` values shift across checkpoints (toy synthetic vs. real user history), inference backends (`laya` CPU PyTorch vs. `laya-mlx` Metal), and tokenization/quantization setups. Notice trivial prompts clustered at `0.62`–`0.73` rather than near `0.1`.
2. **Clamped-temperature buckets are uncalibrated.** When `rovik status` surfaces a temperature-clamping `RuntimeWarning`, treat `p_hard` strictly as an ordering/ranking signal, **not** a calibrated literal probability.
3. **Default thresholds (`0.8`, `0.55`, `0.7`) are placeholders — run `rovik sweep` per deployment.** Always sweep `LAYA_THRESH_HARD` against your own labeled eval split (`rovik sweep checkpoints/<your-ckpt> data/eval.jsonl`) and your actual Tier 1 local model before relying on automatic escalation decisions.
4. **Account for CPU sidecar latency (`LAYA_JUDGE_TIMEOUT_S`).** In the same validation run, the multi-step HTTP 503 diagnosis prompt scored `0.9393` directly on `/predict`, taking ~**2.3s** on CPU — exceeding the old hardcoded `2s` hook timeout. Live proxy traffic fell back silently to `judge-failed-local` (and returned empty content when Tier 1 hit `max_tokens=96`).
   - `LAYA_JUDGE_TIMEOUT_S` now defaults to `10` seconds (configurable via env / `rovik.env`).
   - `rovik start` measures one real `/predict` round-trip at boot and warns whenever measured latency reaches or approaches `LAYA_JUDGE_TIMEOUT_S`.
   - When a fallback fires on non-streaming requests, the proxy attaches `rovik.fallback_reason` (and `X-Rovik-Fallback-Reason` headers on both streaming and non-streaming responses) so an empty fail-safe local reply is distinguishable from a clean Tier 1 response.
