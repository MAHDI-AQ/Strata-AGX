#!/usr/bin/env python3
"""Strata HTTP Metrics Prometheus Exporter (zero NVML calls, session-lease KV labels)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import urllib.request

UPSTREAM_ENDPOINTS = (
    "http://127.0.0.1:8096/metrics",
    "http://127.0.0.1:40125/metrics",
)


def fetch_upstream_metrics() -> tuple[bool, dict]:
    for url in UPSTREAM_ENDPOINTS:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                raw = resp.read().decode("utf-8")
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return True, parsed
        except Exception:
            continue
    return False, {}


def render_prometheus_metrics(data: dict | None = None) -> str:
    if data is None:
        scrape_ok, payload = fetch_upstream_metrics()
    else:
        scrape_ok, payload = (bool(data), data)

    totals = payload.get("totals", {}) if isinstance(payload.get("totals"), dict) else {}
    req_total = int(totals.get("requests", 0) or 0)
    req_failed = 0
    requests_list = payload.get("requests", [])
    if isinstance(requests_list, list):
        for item in requests_list:
            if isinstance(item, dict) and item.get("finish") == "error":
                req_failed += 1

    kv_pool = payload.get("kv_pool") if isinstance(payload.get("kv_pool"), dict) else {}
    engine = payload.get("engine") if isinstance(payload.get("engine"), dict) else {}
    live = payload.get("live") if isinstance(payload.get("live"), dict) else {}
    conv_cache = payload.get("conversation_cache") if isinstance(payload.get("conversation_cache"), dict) else {}
    session_tiers = payload.get("session_tiers") if isinstance(payload.get("session_tiers"), dict) else {}
    hardware = payload.get("hardware") if isinstance(payload.get("hardware"), dict) else {}

    l1_tot = int(kv_pool.get("l1_total_tokens") or engine.get("kv_resident") or 0)
    if "l1_active_tokens" in kv_pool and kv_pool.get("l1_active_tokens") is not None:
        l1_act = int(kv_pool.get("l1_active_tokens") or 0)
    else:
        slots = live.get("slots") if isinstance(live.get("slots"), list) else []
        held_sum = sum(
            int(s.get("held_tokens", 0) or 0) for s in slots if isinstance(s, dict)
        )
        l1_act = min(held_sum, l1_tot) if l1_tot > 0 else held_sum

    live_queued = int(live.get("queued", 0) or 0)
    live_waiting = int(live.get("waiting", 0) or 0)
    live_admitting = int(live.get("admitting", 0) or 0)
    live_running = int(live.get("running", 0) or 0)

    cc_evictions = int(conv_cache.get("evictions", 0) or 0)
    cc_parks = int(conv_cache.get("parks", 0) or 0)
    cc_restores = int(conv_cache.get("restores", 0) or 0)

    tier_vram = int(session_tiers.get("vram", 0) or 0)
    tier_ram = int(session_tiers.get("ram", 0) or 0)
    tier_nvme = int(session_tiers.get("nvme", 0) or 0)

    gpu_free_lines: list[str] = []
    gpu_free_vals: list[float] = []
    gpus = hardware.get("gpus") if isinstance(hardware.get("gpus"), list) else []
    for g in gpus:
        if not isinstance(g, dict):
            continue
        idx = g.get("index")
        mem_tot = g.get("mem_total")
        mem_used = g.get("mem_used")
        if idx is not None and mem_tot is not None and mem_used is not None:
            free_mib = max(0.0, (float(mem_tot) - float(mem_used)) / (1024.0 * 1024.0))
            gpu_free_vals.append(free_mib)
            gpu_free_lines.append(f'strata_engine_vram_free_mib{{gpu="{int(idx)}"}} {free_mib:.1f}')

    engine_vram_free = engine.get("vram_free_mib")
    if engine_vram_free is not None:
        vram_free_min = float(engine_vram_free)
    elif gpu_free_vals:
        vram_free_min = min(gpu_free_vals)
    else:
        vram_free_min = 0.0

    lines = [
        "# HELP strata_requests_total Total requests processed by Strata",
        "# TYPE strata_requests_total counter",
        f"strata_requests_total {req_total}",
        "# HELP strata_requests_failed_total Total failed requests in Strata",
        "# TYPE strata_requests_failed_total counter",
        f"strata_requests_failed_total {req_failed}",
        "# HELP strata_kv_l1_active_tokens Active resident KV tokens across session-lease slots",
        "# TYPE strata_kv_l1_active_tokens gauge",
        f"strata_kv_l1_active_tokens {l1_act}",
        "# HELP strata_kv_l1_total_tokens Total resident KV token capacity across session-lease slots",
        "# TYPE strata_kv_l1_total_tokens gauge",
        f"strata_kv_l1_total_tokens {l1_tot}",
        "# HELP strata_exporter_scrape_ok Whether upstream :8096/metrics scrape succeeded (1=ok, 0=fail)",
        "# TYPE strata_exporter_scrape_ok gauge",
        f"strata_exporter_scrape_ok {1 if scrape_ok else 0}",
        "# HELP strata_live_queued Queued requests in Strata admission queue",
        "# TYPE strata_live_queued gauge",
        f"strata_live_queued {live_queued}",
        "# HELP strata_live_waiting Waiting requests in Strata scheduler",
        "# TYPE strata_live_waiting gauge",
        f"strata_live_waiting {live_waiting}",
        "# HELP strata_live_admitting Admitting requests in Strata prefill/hydration",
        "# TYPE strata_live_admitting gauge",
        f"strata_live_admitting {live_admitting}",
        "# HELP strata_live_running Running requests in Strata slots",
        "# TYPE strata_live_running gauge",
        f"strata_live_running {live_running}",
        "# HELP strata_engine_vram_free_min_mib Minimum engine-reported VRAM free across GPUs (MiB)",
        "# TYPE strata_engine_vram_free_min_mib gauge",
        f"strata_engine_vram_free_min_mib {vram_free_min:.1f}",
    ]
    if gpu_free_lines:
        lines.extend([
            "# HELP strata_engine_vram_free_mib Per-GPU VRAM free reported by engine metrics (MiB)",
            "# TYPE strata_engine_vram_free_mib gauge",
            *gpu_free_lines,
        ])
    lines.extend([
        "# HELP strata_conv_cache_evictions_total Total Tier-2 conversation cache evictions",
        "# TYPE strata_conv_cache_evictions_total counter",
        f"strata_conv_cache_evictions_total {cc_evictions}",
        "# HELP strata_conv_cache_parks_total Total Tier-2 conversation cache parks",
        "# TYPE strata_conv_cache_parks_total counter",
        f"strata_conv_cache_parks_total {cc_parks}",
        "# HELP strata_conv_cache_restores_total Total Tier-2 conversation cache restores",
        "# TYPE strata_conv_cache_restores_total counter",
        f"strata_conv_cache_restores_total {cc_restores}",
        "# HELP strata_session_tier_count Active sessions per storage tier",
        "# TYPE strata_session_tier_count gauge",
        f'strata_session_tier_count{{tier="vram"}} {tier_vram}',
        f'strata_session_tier_count{{tier="ram"}} {tier_ram}',
        f'strata_session_tier_count{{tier="nvme"}} {tier_nvme}',
    ])
    return "\n".join(lines) + "\n"


class MetricsHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/metrics":
            body = render_prometheus_metrics()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.end_headers()
            self.wfile.write(body.encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format: str, *args) -> None:
        pass


if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", 9407), MetricsHandler)
    server.serve_forever()
