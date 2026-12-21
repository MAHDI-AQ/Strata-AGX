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

Verify live tool calling and cache headers before connecting your agent:

```sh
python3 tools/agx_wizard.py --verify-server http://127.0.0.1:8080
```
