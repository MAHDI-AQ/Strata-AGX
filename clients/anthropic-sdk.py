#!/usr/bin/env python3
"""Anthropic Messages API example targeting a local Strata-AGX server."""
from __future__ import annotations

import os

from anthropic import Anthropic

client = Anthropic(
    base_url=os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8080"),
    api_key=os.environ.get("STRATA_API_KEY", "local-strata"),
    default_headers={"X-Strata-Session-Id": "anthropic-sdk-session-1"},
)

message = client.messages.create(
    model="Qwen4-35B-A3B-IQ3_XXS",
    max_tokens=512,
    temperature=0.0,
    messages=[{"role": "user", "content": "Write a 3-line Python quicksort."}],
)
print(message.content[0].text)
