# Coding-Agent Client Templates for Strata-AGX

Drop-in client configurations pre-wired for local `Strata-AGX` serving (`http://127.0.0.1:8080`), low tool-calling temperature (`0.0–0.2`), and `X-Strata-Session-Id` prefix-cache affinity.

| File | Client | API Mode |
| :--- | :--- | :--- |
| [`cline.json`](cline.json) | Cline | OpenAI-compatible (`/v1`) |
| [`roo-code.json`](roo-code.json) | Roo Code | OpenAI-compatible (`/v1`) |
| [`opencode.json`](opencode.json) | OpenCode | OpenAI-compatible (`/v1`) |
| [`cursor.json`](cursor.json) | Cursor | OpenAI-compatible (`/v1`) |
| [`continue.yaml`](continue.yaml) | Continue | OpenAI-compatible (`/v1`) |
| [`hermes.yaml`](hermes.yaml) | Hermes | OpenAI-compatible (`/v1`) |
| [`anthropic-sdk.py`](anthropic-sdk.py) | Anthropic Python SDK | Anthropic Messages (`/v1/messages`) |

Verify live health and tool calling before connecting your agent:

```sh
python3 tools/agx_wizard.py --verify-server http://127.0.0.1:8080
```

## Configuration Notes

- **Model ID:** Replace `Qwen4-35B-A3B-IQ3_XXS` with the exact `id` returned by `GET /v1/models` (for example `Qwen4-35B-A3B-Q4_K_S` when serving the `Q4_K_S` daily-production configs).
- **Context Window:** Templates default to `262144` (`262K`), matching the `2× RTX 3090` and `4× RTX 4090` `Q4_K_S` configs. On single-GPU (`1×3090` / `1×4090`, `--max-context 131072`) configs, lower `contextWindow` / `contextLength` / `context_length` / `limit.context` to `131072`.
- **Vision (`supportsImages`):** `cline.json` and `roo-code.json` default `"supportsImages": false` because turnkey `recipes/community/<rig>/config-*.json` files start text-only. Flip `"supportsImages": true` only when launching Strata with `--vision` and a `vision` block (such as `configs/qwen4-35b-a3b-q4ks-4x4090.json` or the flat `recipes/community/*.json` configs).
- **API Key:** Loopback `server.py` accepts any placeholder key (such as `"local-strata"`). When connecting through Docker Compose (`API_KEY`) or a LAN gateway, replace `"local-strata"` with your configured key.
