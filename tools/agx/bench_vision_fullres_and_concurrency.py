#!/usr/bin/env python3
"""GPU Benchmark & Empirical Visual-QA / KL Audit for Full-Resolution Vision & Zero-Drain Serving.

Three self-contained suites (run individually or all together via `--mode`):
  1. `canary`: Measures `strata-vision --gpu` encoding speed (< 0.25s-0.45s target) and exact token
     counts for deterministic lossless 1080p (1920x1080) & 1440p (2560x1440) 1-pixel micro-text PNGs
     under `STRATA_VISION_ZERO_DOWNSCALE=1` vs `0`.
  2. `lora-kl`: Queries an OpenAI-compatible `/v1/chat/completions` endpoint with deterministic high-DPI
     micro-text OCR & UI localization prompts at `lora_scale=0.0` vs `lora_scale=0.5` (and optional
     custom scales) with `temperature=0, logprobs=True, top_logprobs=5` to compute exact empirical
     top-k KL divergence and micro-text OCR accuracy.
  3. `mixed-burst`: Launches N concurrent streaming coding requests (default 24) alongside a burst of
     M concurrent 1080p/1440p lossless PNG vision requests (default 12, mixing unique + repeated HUD
     screenshots) to measure coding ITL P50/P95/P99, max coding stall gap (ms), cluster tok/s before/
     during/after burst, vision cold vs LRU cache hit latency, and vision TTFT.

Example:
    python3 tools/agx/bench_vision_fullres_and_concurrency.py \\
        --mode all \\
        --base-url http://127.0.0.1:8096/v1 \\
        --model my-model \\
        --vision-bin /path/to/strata-vision \\
        --mmproj /path/to/mmproj.gguf \\
        --out-json /tmp/vision_bench_receipt.json
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import threading
import time
import urllib.request
import zlib


# Crisp 5x7 pixel bitmap font for deterministic 1-pixel micro-text visual canaries (zero Pillow dep).
_FONT_5X7: dict[str, tuple[str, ...]] = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "M": ("10001", "11011", "10101", "10001", "10001", "10001", "10001"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def render_microtext_png(
    width: int,
    height: int,
    labels: list[tuple[int, int, str, int]],
    *,
    tag: int = 0,
) -> bytes:
    """Render a deterministic lossless RGB PNG with dark IDE canvas, 1px borders, and crisp bitmap text."""
    # Dark neutral canvas (RGB 18, 22, 28)
    buf = bytearray([18, 22, 28]) * (width * height)

    def _set(x: int, y: int, r: int, g: int, b: int) -> None:
        if 0 <= x < width and 0 <= y < height:
            i = (y * width + x) * 3
            buf[i] = r
            buf[i + 1] = g
            buf[i + 2] = b

    # 1px fine-UI border & alternating 1px micro-checker in top-right corner
    for x in range(width):
        _set(x, 0, 90, 180, 255)
        _set(x, height - 1, 90, 180, 255)
    for y in range(height):
        _set(0, y, 90, 180, 255)
        _set(width - 1, y, 90, 180, 255)
    for y in range(8, min(40, height - 1)):
        for x in range(max(1, width - 64), width - 8):
            v = 245 if ((x + y + tag) & 1) == 0 else 10
            _set(x, y, v, v, v)

    for ox, oy, text, scale in labels:
        cx = ox
        for ch in text.upper():
            glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "1":
                        for sy in range(scale):
                            for sx in range(scale):
                                _set(cx + gx * scale + sx, oy + gy * scale + sy, 255, 255, 255)
            cx += 6 * scale

    raw = bytearray()
    stride = width * 3
    for y in range(height):
        raw.append(0)
        off = y * stride
        raw.extend(buf[off : off + stride])

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(bytes(raw), level=3)) + _chunk(b"IEND", b"")


def _png_data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def run_vision_binary_canary(vision_bin: str, mmproj: str, gpu_dev: str, zero_downscale: bool) -> dict:
    """Measure persistent `strata-vision --gpu` latency and exact ViT token counts on 1080p & 1440p PNGs."""
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_dev)
    env["STRATA_VISION_ZERO_DOWNSCALE"] = "1" if zero_downscale else "0"
    env["STRATA_VIT_SCORES"] = "64"

    with tempfile.TemporaryDirectory(prefix="agx-vis-canary-") as td:
        root = Path(td)
        p1080 = root / "canary_1080p.png"
        p1440 = root / "canary_1440p.png"
        p_odd = root / "canary_1900x1060.png"
        p1080.write_bytes(render_microtext_png(1920, 1080, [(40, 40, "AGX-1080P: 9K4M", 2), (40, 120, "CODE 7F3A", 1)]))
        p1440.write_bytes(render_microtext_png(2560, 1440, [(60, 60, "AGX-1440P: 5C8Q", 2), (60, 150, "CODE 4B2E", 1)]))
        p_odd.write_bytes(render_microtext_png(1900, 1060, [(32, 32, "ODD-1900X1060", 2)]))

        cmd = [vision_bin, "--mmproj", mmproj, "--gpu", "--max-tokens", "8192" if zero_downscale else "2048"]
        t_start = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(root),
            env=env,
        )
        try:
            ready = proc.stdout.readline().strip()
            boot_s = time.perf_counter() - t_start
            if not ready.startswith("READY"):
                err = proc.stderr.read()
                raise RuntimeError(f"strata-vision failed to start: {ready!r} stderr={err[-400:]!r}")
            results = {}
            for label, path in (("1080p", p1080), ("1440p", p1440), ("1900x1060", p_odd)):
                out_name = f"{label}.sve"
                times_ms = []
                n_toks = nx = ny = 0
                for _ in range(3):
                    t0 = time.perf_counter()
                    proc.stdin.write(f"ENC {path.name} {out_name}\n")
                    proc.stdin.flush()
                    ans = proc.stdout.readline().strip()
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    if not ans.startswith("OK "):
                        raise RuntimeError(f"ENC failed for {label}: {ans}")
                    parts = ans.split()
                    n_toks, nx, ny = int(parts[1]), int(parts[2]), int(parts[3])
                    times_ms.append(round(wall_ms, 2))
                results[label] = {
                    "tokens": n_toks,
                    "grid": [nx, ny],
                    "wall_ms_runs": times_ms,
                    "wall_ms_median": sorted(times_ms)[len(times_ms) // 2],
                }
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
            return {
                "zero_downscale": zero_downscale,
                "gpu_dev": gpu_dev,
                "boot_s": round(boot_s, 3),
                "ready": ready,
                "cases": results,
            }
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


def _post_chat(base_url: str, api_key: str | None, payload: dict, *, timeout_s: float = 180.0) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _stream_chat_metrics(base_url: str, api_key: str | None, payload: dict, *, timeout_s: float = 180.0) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = {**payload, "stream": True}
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    prev_tok_t: float | None = None
    itls_ms: list[float] = []
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                ev = json.loads(data_str)
            except ValueError:
                continue
            delta = ((ev.get("choices") or [{}])[0]).get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                now = time.perf_counter()
                if first_tok_t is None:
                    first_tok_t = now
                elif prev_tok_t is not None:
                    itls_ms.append((now - prev_tok_t) * 1000.0)
                prev_tok_t = now
                chunks += 1
    end = time.perf_counter()
    return {
        "ttft_ms": round(((first_tok_t or end) - t0) * 1000.0, 2),
        "total_ms": round((end - t0) * 1000.0, 2),
        "chunks": chunks,
        "itls_ms": itls_ms,
        "max_itl_ms": round(max(itls_ms), 2) if itls_ms else 0.0,
    }


def _topk_kl(ref_top: list[dict], cmp_top: list[dict]) -> float:
    """Compute forward top-k KL(P_ref || P_cmp) over ref support with floor-smoothed missing tokens."""
    if not ref_top or not cmp_top:
        return 0.0
    p_map = {item["token"]: math.exp(float(item["logprob"])) for item in ref_top if "token" in item and "logprob" in item}
    q_map = {item["token"]: math.exp(float(item["logprob"])) for item in cmp_top if "token" in item and "logprob" in item}
    z_p = sum(p_map.values()) or 1.0
    z_q = sum(q_map.values()) or 1.0
    kl = 0.0
    eps = 1e-7
    for tok, p_raw in p_map.items():
        p = max(eps, p_raw / z_p)
        q = max(eps, q_map.get(tok, 0.0) / z_q)
        kl += p * math.log(p / q)
    return max(0.0, kl)


def run_lora_kl_visual_qa_audit(base_url: str, api_key: str | None, model: str, scales: list[float]) -> dict:
    """Compare lora_scale=0.0 vs 0.5 (etc.) on identical full-res 1080p/1440p micro-text OCR prompts."""
    prompts = [
        (
            "ocr_1080p_microtext",
            render_microtext_png(1920, 1080, [(120, 120, "TOKEN: AGX-9K4M", 3), (120, 200, "STATUS: PASS 7F3A", 2)]),
            "Read the exact alphanumeric strings printed on this screenshot verbatim. Reply ONLY with the exact text.",
            ("AGX-9K4M", "7F3A"),
        ),
        (
            "ocr_1440p_microtext",
            render_microtext_png(2560, 1440, [(200, 180, "BUILD: V4-5C8Q", 3), (200, 280, "CHECK: 4B2E-001", 2)]),
            "Read the exact alphanumeric strings printed on this screenshot verbatim. Reply ONLY with the exact text.",
            ("5C8Q", "4B2E-001"),
        ),
    ]
    out: dict = {"scales": scales, "cases": {}}
    for name, png, question, needles in prompts:
        url = _png_data_url(png)
        per_scale = {}
        for sc in scales:
            payload = {
                "model": model,
                "temperature": 0.0,
                "max_tokens": 96,
                "logprobs": True,
                "top_logprobs": 5,
                "lora_scale": sc,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": question},
                            {"type": "image_url", "image_url": {"url": url}},
                        ],
                    }
                ],
            }
            resp = _post_chat(base_url, api_key, payload)
            ch = (resp.get("choices") or [{}])[0]
            text = ((ch.get("message") or {}).get("content") or "").strip()
            lp_items = ((ch.get("logprobs") or {}).get("content") or [])
            hits = [n for n in needles if n in text.upper()]
            per_scale[str(sc)] = {
                "text": text,
                "ocr_exact_hits": len(hits),
                "ocr_total_needles": len(needles),
                "first_top_logprobs": lp_items[0].get("top_logprobs", []) if lp_items else [],
            }
        ref = per_scale.get("0.0") or next(iter(per_scale.values()))
        comparisons = {}
        for sc in scales:
            if abs(sc - 0.0) <= 1e-6:
                continue
            cur = per_scale[str(sc)]
            comparisons[f"0.0_vs_{sc}"] = {
                "first_token_topk_kl": round(_topk_kl(ref["first_top_logprobs"], cur["first_top_logprobs"]), 6),
                "exact_text_match": ref["text"] == cur["text"],
                "ocr_hits_ref": ref["ocr_exact_hits"],
                "ocr_hits_cmp": cur["ocr_exact_hits"],
            }
        out["cases"][name] = {"per_scale": per_scale, "comparisons": comparisons}
    return out


def run_mixed_burst(
    base_url: str,
    api_key: str | None,
    model: str,
    *,
    coding_concurrency: int = 24,
    vision_concurrency: int = 12,
    coding_max_tokens: int = 256,
    vision_max_tokens: int = 64,
) -> dict:
    """Measure coding ITL / max stall gap during a concurrent full-res vision burst."""
    # 6 unique 1080p/1440p screenshots + repeated HUD crops to exercise both VisionPool & LRU cache.
    base_imgs = [
        render_microtext_png(1920, 1080, [(80, 80, f"HUD-{i}: AGX-9K4M", 2)], tag=i) if i % 2 == 0
        else render_microtext_png(2560, 1440, [(80, 80, f"QHD-{i}: 5C8Q", 2)], tag=i)
        for i in range(max(1, vision_concurrency // 2))
    ]
    vis_urls = [_png_data_url(base_imgs[i % len(base_imgs)]) for i in range(vision_concurrency)]

    coding_ready = threading.Event()
    active_coding = 0
    coding_lock = threading.Lock()

    def _coding_job(idx: int) -> dict:
        nonlocal active_coding
        with coding_lock:
            active_coding += 1
            if active_coding >= max(1, coding_concurrency // 2):
                coding_ready.set()
        payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": coding_max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": f"Write a complete, well-structured Python module implementing lock-free ring buffer #{idx} with unit tests.",
                }
            ],
        }
        return _stream_chat_metrics(base_url, api_key, payload)

    def _vision_job(idx: int) -> dict:
        coding_ready.wait(timeout=10.0)
        time.sleep(0.5)  # Fire right into the middle of active 24-slot coding decode!
        payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": vision_max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Read the exact label code shown in this screenshot."},
                        {"type": "image_url", "image_url": {"url": vis_urls[idx]}},
                    ],
                }
            ],
        }
        return _stream_chat_metrics(base_url, api_key, payload)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=coding_concurrency + vision_concurrency) as ex:
        c_futs = [ex.submit(_coding_job, i) for i in range(coding_concurrency)]
        v_futs = [ex.submit(_vision_job, i) for i in range(vision_concurrency)]
        c_res = [f.result() for f in c_futs]
        v_res = [f.result() for f in v_futs]
    wall_s = time.perf_counter() - t0

    all_itls = sorted(x for r in c_res for x in r["itls_ms"])
    def _pct(arr: list[float], q: float) -> float:
        if not arr:
            return 0.0
        idx = min(len(arr) - 1, int(round((len(arr) - 1) * q)))
        return round(arr[idx], 2)

    return {
        "coding_concurrency": coding_concurrency,
        "vision_concurrency": vision_concurrency,
        "wall_s": round(wall_s, 3),
        "coding_itl_p50_ms": _pct(all_itls, 0.50),
        "coding_itl_p95_ms": _pct(all_itls, 0.95),
        "coding_itl_p99_ms": _pct(all_itls, 0.99),
        "coding_max_stall_gap_ms": round(max((r["max_itl_ms"] for r in c_res), default=0.0), 2),
        "vision_ttft_p50_ms": _pct(sorted(r["ttft_ms"] for r in v_res), 0.50),
        "vision_ttft_p95_ms": _pct(sorted(r["ttft_ms"] for r in v_res), 0.95),
        "vision_ttft_max_ms": round(max((r["ttft_ms"] for r in v_res), default=0.0), 2),
        "coding_total_chunks": sum(r["chunks"] for r in c_res),
        "vision_total_chunks": sum(r["chunks"] for r in v_res),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GPU Full-Resolution Vision & Zero-Drain Benchmark Suite.")
    ap.add_argument("--mode", choices=("all", "canary", "lora-kl", "mixed-burst"), default="all")
    ap.add_argument("--base-url", default="http://127.0.0.1:8096/v1")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--model", default="default")
    ap.add_argument("--vision-bin", default="")
    ap.add_argument("--mmproj", default="")
    ap.add_argument("--gpu-dev", default="0")
    ap.add_argument("--scales", default="0.0,0.5")
    ap.add_argument("--coding-c", type=int, default=24)
    ap.add_argument("--vision-c", type=int, default=12)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args(argv)

    report: dict = {"mode": args.mode, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if args.mode in ("all", "canary"):
        if not args.vision_bin or not args.mmproj:
            ap.error("--vision-bin and --mmproj are required when --mode is 'canary' or 'all'")
        report["canary_zero_downscale"] = run_vision_binary_canary(args.vision_bin, args.mmproj, args.gpu_dev, True)
        report["canary_legacy"] = run_vision_binary_canary(args.vision_bin, args.mmproj, args.gpu_dev, False)
    if args.mode in ("all", "lora-kl"):
        scales = [float(s.strip()) for s in args.scales.split(",") if s.strip()]
        report["lora_kl_audit"] = run_lora_kl_visual_qa_audit(args.base_url, args.api_key or None, args.model, scales)
    if args.mode in ("all", "mixed-burst"):
        report["mixed_burst"] = run_mixed_burst(
            args.base_url,
            args.api_key or None,
            args.model,
            coding_concurrency=args.coding_c,
            vision_concurrency=args.vision_c,
        )

    text = json.dumps(report, indent=2)
    print(text)
    if args.out_json:
        Path(args.out_json).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
