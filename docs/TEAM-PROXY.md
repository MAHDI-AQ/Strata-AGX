# Strata-AGX 3-Peer Equal-Teamwork Proxy (`agx_team_proxy.py`)

`tools/agx_team_proxy.py` is a zero-dependency (Python stdlib only) OpenAI-compatible HTTP proxy that turns any local or remote OpenAI chat endpoint into a **3-peer equal-teamwork** reasoning service.

Every request sent to `<model>-team3` (or with header `X-AGX-Team: 3`) runs:

1. **Round 1 — 3 parallel blind drafts:** Three equal peers solve the problem independently under distinct cognitive lenses (First-Principles Formalizer at `temperature=0.2`, Edge-Case Skeptic at `temperature=0.6`, and Executable-Verification Engineer at `temperature=0.6`). All three share the same prompt prefix so upstream KV prefix caching hits cleanly.
2. **Round 2 — Anonymous peer critique & revision:** Each peer reads its own draft alongside the other two anonymized, shuffled peer drafts (`[Candidate X]`, `[Candidate Y]`, with `<think>` blocks stripped and zero peer identifiers), checks for defects, and produces a revised final answer.
3. **Deterministic zero-judge consensus:** Selects the final answer without a boss/leader model, reports agreement (`3-0`, `2-1`, `1-1-1`, or degraded counts), and attaches full token and wall-clock telemetry under `agx_team`.

If a peer fails or times out, the proxy degrades cleanly to 2-peer or 1-peer execution and records the warning in `agx_team.warnings`.

---

## Quick Start

```bash
# Point at a local Strata-AGX server
python tools/agx_team_proxy.py \
  --upstream-url http://127.0.0.1:8096/v1 \
  --host 127.0.0.1 \
  --port 18090
```

For HTTPS upstreams requiring a token or custom CA certificate:

```bash
export AGX_API_KEY="<your-api-key>"
python tools/agx_team_proxy.py \
  --upstream-url https://<host>:18443/v1 \
  --ca-cert /path/to/ca.pem \
  --host 127.0.0.1 \
  --port 18090
```

The API key is read from the incoming `Authorization` header or the environment variable named by `--api-key-env` (default: `AGX_API_KEY`). Keys are never logged or persisted.

### Endpoints

| Endpoint | Behavior |
|---|---|
| `GET /health` | Readiness status, redacted upstream URL, peer/round count. |
| `GET /v1/models` | Returns all upstream models plus `<id>-team3` aliases. |
| `POST /v1/chat/completions` | Runs 3-peer teamwork when `model` ends with `-team3`, header `X-AGX-Team: 3` is set, or `--default-team` is enabled. All other requests pass straight through (JSON or SSE). |

Pass `X-AGX-Team: 1` on any request to bypass teamwork when `--default-team` is enabled.

---

## Hardware Sizing

| Machine Setup | Recommended Use | Notes |
|---|---|---|
| High-concurrency multi-GPU server (`c=24`) | Up to **8 parallel 3-peer teams** simultaneously | Each team uses 3 concurrent slots per round; shared prompt prefixes keep KV overhead low. |
| Dual RTX 3090 workstation | **1–2 parallel 3-peer teams** | Keep total active requests within the server's configured concurrency slots (`--upstream-url http://127.0.0.1:8096/v1`). |

---

## Client Configuration Examples

### OpenCode / Hermes (OpenAI-compatible provider)

```json
{
  "provider": {
    "strata-team": {
      "baseURL": "http://127.0.0.1:18090/v1",
      "apiKey": "local-unused",
      "models": {
        "qwen4-35b-a3b-team3": { "name": "Qwen4-35B-A3B (3-Peer Team)" },
        "qwen4-35b-a3b": { "name": "Qwen4-35B-A3B (Direct)" }
      }
    }
  }
}
```

Use `--default-team` if a client cannot pick a `-team3` model alias directly.

### Cursor

1. Open **Settings → Models → OpenAI API Key**.
2. Set **Override OpenAI Base URL** to `http://127.0.0.1:18090/v1`.
3. Add the model ID `<upstream-model>-team3` (or start the proxy with `--default-team`).

### Quick `curl` Smoke Test

```bash
curl -s http://127.0.0.1:18090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<upstream-model>-team3",
    "messages": [{"role": "user", "content": "Prove that sqrt(2) is irrational."}]
  }'
```

---

## Cost & Latency Tradeoff

3-peer equal teamwork is meant for hard math, debugging, and design questions where accuracy matters more than minimum latency:

| Metric | Single Call (`1x`) | 3-Peer Team (`2 rounds`) |
|---|---|---|
| Upstream requests | 1 | 6 (3 Round 1 + 3 Round 2) |
| Output tokens | `1×` | `~7×` (Round 1 drafts + Round 2 critiques/revisions) |
| Wall-clock latency | `1×` | `~2.5×` (parallel within each round) |

The response includes exact counts in `agx_team` (`total_prompt_tokens`, `total_completion_tokens`, `wall_ms`, `agreement`, `selection_method`, `degraded`, `warnings`). Standard OpenAI `usage` reports the total tokens consumed across all peer calls.

For direct chat or quick edits, omit `-team3` (or pass `X-AGX-Team: 1`) so the proxy passes the request straight through at `1×` cost.
