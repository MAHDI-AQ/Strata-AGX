# Strata-AGX Client-Side 3-Peer Teamwork & Reverse-Proxy Guide

> **Note:** No standalone `agx_team_proxy.py` script is bundled in this repository. This page documents how to place a standard TLS reverse proxy in front of `terminal/serve/server.py` (`strata serve`) and how to orchestrate a **3-peer equal-teamwork** workflow from any OpenAI-compatible client against a running Strata-AGX endpoint.

---

## 1. Starting a Local Strata-AGX Server

Start from one of the sanitized `v0.2.43-agx` `Q4_K_S` reference configs (replace `<path-to-model>` and `<path-to-spill-dir>` with your local paths):

```bash
# 4x RTX 4090 (Ada sm_89, 24 x 262K static Q4_0 KV)
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 terminal/serve/server.py \
  --engine strata \
  --config configs/qwen4-35b-a3b-q4ks-4x4090.json \
  --host 127.0.0.1 \
  --port 8080

# 2x RTX 3090 (Ampere sm_86, 285 W/GPU PSU-safe cap, 12 x 262K static Q4_0 KV)
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 terminal/serve/server.py \
  --engine strata \
  --config configs/qwen4-35b-a3b-q4ks-2x3090.json \
  --host 127.0.0.1 \
  --port 8080
```

Verify readiness and cache headers before exposing the server to clients:

```bash
python3 tools/agx_wizard.py --verify-server http://127.0.0.1:8080
```

---

## 2. TLS Reverse Proxy (`https://localhost:8443`)

Keep `terminal/serve/server.py` bound to `127.0.0.1:8080` and terminate TLS (plus API key authentication) in a standard reverse proxy such as Caddy or nginx on `https://localhost:8443`.

### Caddy Example (`Caddyfile`)

```caddyfile
localhost:8443 {
    tls internal
    reverse_proxy 127.0.0.1:8080 {
        flush_interval -1
    }
}
```

### nginx Example

```nginx
server {
    listen 127.0.0.1:8443 ssl;
    server_name localhost;

    ssl_certificate     /etc/ssl/certs/local-cert.pem;
    ssl_certificate_key /etc/ssl/private/local-key.pem;

    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_set_header Host $host;
        proxy_buffering off;
        proxy_read_timeout 600s;
    }
}
```

`flush_interval -1` (Caddy) and `proxy_buffering off` (nginx) ensure SSE token streaming reaches clients without buffering delays.

---

## 3. Running a 3-Peer Equal-Teamwork Pattern Over OpenAI Chat API

Because Strata-AGX serves a standard `/v1/chat/completions` endpoint with shared prefix caching (`X-Strata-Session-Id`), coding agents or small client scripts can run a **2-round, 3-peer equal-teamwork** loop directly against `https://localhost:8443/v1` (or `http://127.0.0.1:8080/v1`):

1. **Round 1 — 3 parallel blind drafts:** Send three concurrent `POST /v1/chat/completions` requests sharing the same system/problem prefix (for example: First-Principles Formalizer at `temperature=0.2`, Edge-Case Skeptic at `temperature=0.6`, and Verification Engineer at `temperature=0.6`). Shared prefixes hit the KV prefix cache cleanly.
2. **Round 2 — Anonymous peer critique & revision:** Strip `<think>` blocks and peer labels, shuffle the other two drafts as `[Candidate X]` and `[Candidate Y]`, and ask each peer in parallel to check defects and produce a revised final answer.
3. **Consensus selection:** Select the majority answer deterministically (`3-0`, `2-1`) without a separate judge model, or surface all candidates on a `1-1-1` split.

### Quick `curl` Smoke Test

```bash
curl -sS https://localhost:8443/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Strata-Session-Id: teamwork-demo-1" \
  -d '{
    "model": "Qwen4-35B-A3B-Q4_K_S",
    "messages": [{"role": "user", "content": "Prove that sqrt(2) is irrational."}],
    "temperature": 0.2
  }'
```

---

## 4. Hardware Sizing & Cost/Latency Tradeoff

| Machine Setup | Recommended Concurrency | Notes |
| --- | --- | --- |
| `4× RTX 4090` (`24 × 262K` slots) | Up to **8 parallel 3-peer teams** | Each team uses 3 concurrent slots per round; shared prefixes minimize prefill recompute. |
| `2× RTX 3090` (`12 × 262K` slots) | Up to **4 parallel 3-peer teams** | Stay within `--batch 12` to avoid queueing behind heavy cold prefills. |

| Metric | Single Call (`1×`) | 3-Peer Team (`2 rounds`) |
| --- | --- | --- |
| Upstream requests | `1` | `6` (`3` Round 1 + `3` Round 2) |
| Output tokens | `1×` | `~6–7×` (Round 1 drafts + Round 2 critiques/revisions) |
| Wall-clock latency | `1×` | `~2.5×` (parallel within each round) |

Use single calls for routine edits and reserve 3-peer teamwork for hard math, debugging, and design questions where accuracy outweighs latency and token budget. For client configuration templates (OpenCode, Hermes, Cursor, Cline, Continue, Roo Code, Anthropic SDK), see [`clients/README.md`](../../clients/README.md).
