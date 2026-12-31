#!/usr/bin/env python3
"""1-command Vanilla (STRATA_Q4_OPT=0) vs Strata-AGX A/B verifier.

Runs identical cold-prefill and decode probes against a config on your own GPU(s),
checks greedy output prefix parity, optionally samples nvidia-smi power draw, and
prints a GitHub/Markdown-ready comparison table. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def make_prompt(target_tokens: int, seed: int = 7) -> str:
    rng = random.Random(seed)
    vocab = (
        "river stone market lantern copper winter garden signal harbor needle orbit "
        "velvet canyon ember ledger quartz meadow anchor violet thunder"
    ).split()
    words = max(32, int(target_tokens * 0.72))
    body = " ".join(rng.choice(vocab) for _ in range(words))
    return f"Summarize the following word list in three short sentences:\n{body}"


def _post_chat(port: int, prompt: str, max_tokens: int, timeout_s: float = 600.0) -> dict[str, Any]:
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Strata-Session-Id": f"ab-verify-{max_tokens}-{len(prompt)}"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    data["_elapsed_s"] = elapsed_s
    return data


def _wait_ready(port: int, proc: subprocess.Popen[Any], timeout_s: float = 900.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                if resp.status == 200:
                    _post_chat(port, "Reply with OK.", 8, timeout_s=60.0)
                    return
        except (urllib.error.URLError, OSError, TimeoutError):
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Server on port {port} did not become ready within {timeout_s}s")


def _sample_gpu_watts() -> float | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        vals = [float(line.strip()) for line in proc.stdout.splitlines() if line.strip()]
        return sum(vals) if vals else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


VANILLA_SAFE_MINIMAL_ENV: dict[str, str] = {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "STRATA_Q4_OPT": "0",
    "STRATA_RTX30_Q4": "0",
    "STRATA_DEFAULTS": "026",
}


def build_vanilla_env() -> dict[str, str]:
    """Return a clean safe-minimal environment with zero leaked Strata-AGX flags."""
    return dict(VANILLA_SAFE_MINIMAL_ENV)


def _run_arm(
    base_cfg: dict[str, Any],
    arm_name: str,
    env_override: dict[str, str],
    port: int,
    contexts: list[int],
    decode_tokens: int,
    rounds: int,
    *,
    replace_env: bool = False,
) -> dict[str, Any]:
    prefill_samples: dict[int, list[float]] = {c: [] for c in contexts}
    decode_samples: list[float] = []
    watt_samples: list[float] = []
    greedy_texts: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        cfg = dict(base_cfg)
        cfg["port"] = port
        cfg["host"] = "127.0.0.1"
        cfg["log"] = str(Path(tmp) / f"ab_{arm_name}.log")
        if replace_env:
            cfg_env = dict(env_override)
        else:
            cfg_env = dict(cfg.get("env") or {})
            cfg_env.update(env_override)
        cfg["env"] = cfg_env
        cfg_path = Path(tmp) / f"ab_{arm_name}.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        penv = {k: v for k, v in os.environ.items() if not (replace_env and k.startswith("STRATA_"))}
        penv.update(env_override)
        penv["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

        stderr_path = Path(tmp) / f"ab_{arm_name}.stderr.log"
        with stderr_path.open("wb") as stderr_fh:
            proc = subprocess.Popen(
                [sys.executable, "terminal/serve/server.py", "--engine", "strata", "--port", str(port), "--config", str(cfg_path)],
                env=penv,
                stdout=subprocess.DEVNULL,
                stderr=stderr_fh,
            )
        try:
            _wait_ready(port, proc)
            for rnd in range(rounds):
                # Greedy decode probe
                resp = _post_chat(
                    port,
                    "Write a concise Python function to binary-search a sorted list, with docstring.",
                    decode_tokens,
                )
                timings = resp.get("timings") or {}
                pred_tps = timings.get("predicted_per_second")
                if pred_tps:
                    decode_samples.append(float(pred_tps))
                else:
                    out_tok = (resp.get("usage") or {}).get("completion_tokens") or 0
                    if out_tok > 0:
                        decode_samples.append(out_tok / resp["_elapsed_s"])
                if rnd == 0:
                    msg = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content", "")
                    greedy_texts.append(msg[:120])
                w = _sample_gpu_watts()
                if w is not None:
                    watt_samples.append(w)

                # Cold prefill probes
                for ctx in contexts:
                    p_resp = _post_chat(port, make_prompt(ctx, seed=100 + rnd), 16)
                    p_timings = p_resp.get("timings") or {}
                    prompt_tps = p_timings.get("prompt_per_second")
                    if prompt_tps:
                        prefill_samples[ctx].append(float(prompt_tps))
                    else:
                        in_tok = (p_resp.get("usage") or {}).get("prompt_tokens") or 0
                        if in_tok > 0:
                            prefill_samples[ctx].append(in_tok / p_resp["_elapsed_s"])
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)

    dec_med = statistics.median(decode_samples) if decode_samples else 0.0
    watts_med = statistics.median(watt_samples) if watt_samples else None
    tok_per_j = (dec_med / watts_med) if (watts_med and watts_med > 0) else None
    return {
        "arm": arm_name,
        "decode_tok_s": round(dec_med, 2),
        "prefill_tok_s": {
            str(c): round(statistics.median(vals), 1) if vals else 0.0
            for c, vals in prefill_samples.items()
        },
        "avg_watts": round(watts_med, 1) if watts_med is not None else None,
        "tok_per_j": round(tok_per_j, 3) if tok_per_j is not None else None,
        "greedy_prefix": greedy_texts[0] if greedy_texts else "",
    }


def render_markdown(vanilla: dict[str, Any], agx: dict[str, Any], contexts: list[int]) -> str:
    parity = "MATCH" if vanilla["greedy_prefix"] == agx["greedy_prefix"] else "DIFF (inspect)"
    lines = [
        "| Metric | Vanilla (`STRATA_Q4_OPT=0`) | Strata-AGX | Speedup |",
        "| :--- | ---: | ---: | ---: |",
    ]
    v_dec, a_dec = vanilla["decode_tok_s"], agx["decode_tok_s"]
    sp_dec = f"{(a_dec / v_dec):.2f}x" if v_dec > 0 else "—"
    lines.append(f"| Decode (`c=1`, tok/s) | {v_dec:,.2f} | {a_dec:,.2f} | **{sp_dec}** |")
    for c in contexts:
        k = str(c)
        vp = vanilla["prefill_tok_s"].get(k, 0.0)
        ap = agx["prefill_tok_s"].get(k, 0.0)
        sp = f"{(ap / vp):.2f}x" if vp > 0 else "—"
        label = f"{c // 1024}K" if c >= 1024 else str(c)
        lines.append(f"| Cold Prefill `{label}` (tok/s) | {vp:,.1f} | {ap:,.1f} | **{sp}** |")
    if vanilla["tok_per_j"] and agx["tok_per_j"]:
        lines.append(
            f"| Efficiency (tok/J) | {vanilla['tok_per_j']:.3f} ({vanilla['avg_watts']} W) | "
            f"{agx['tok_per_j']:.3f} ({agx['avg_watts']} W) | "
            f"**{(agx['tok_per_j'] / vanilla['tok_per_j']):.2f}x** |"
        )
    lines.append(f"| Greedy Prefix Parity | Reference | {parity} | — |")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Back-to-back Vanilla vs Strata-AGX A/B verifier.")
    ap.add_argument("--config", required=True, type=Path, help="Path to a Strata-AGX config JSON.")
    ap.add_argument("--contexts", default="4096,16384,65536", help="Comma-separated cold prefill prompt token counts.")
    ap.add_argument("--decode-tokens", type=int, default=256, help="Decode tokens per probe.")
    ap.add_argument("--rounds", type=int, default=2, help="Measurement rounds per arm.")
    ap.add_argument("--port", type=int, default=8091, help="Temporary localhost port.")
    ap.add_argument("--dry-run", action="store_true", help="Print execution plan without launching the server.")
    ap.add_argument("--json", action="store_true", help="Emit JSON output.")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.config.is_file():
        print(f"error: config not found: {args.config}", file=sys.stderr)
        return 2
    contexts = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
    base_cfg = json.loads(args.config.read_text(encoding="utf-8"))

    if args.dry_run:
        plan = {
            "config": args.config.as_posix(),
            "port": args.port,
            "contexts": contexts,
            "decode_tokens": args.decode_tokens,
            "rounds": args.rounds,
            "arms": [
                {"name": "vanilla", "replace_env": True, "env": build_vanilla_env()},
                {"name": "agx", "replace_env": False, "env": {"STRATA_Q4_OPT": "1"}},
            ],
        }
        if args.json:
            print(json.dumps(plan, indent=2))
        else:
            print(f"A/B dry-run plan for {args.config}:")
            print("  Arms     : vanilla (STRATA_Q4_OPT=0, disables default-on CUDA q4_lite fast path) vs agx (config env)")
            print(f"  Engine   : --engine strata --port {args.port}")
            print(f"  Contexts : {contexts} | decode={args.decode_tokens} tok | rounds={args.rounds}")
        return 0

    vanilla = _run_arm(
        base_cfg,
        "vanilla",
        build_vanilla_env(),
        args.port,
        contexts,
        args.decode_tokens,
        args.rounds,
        replace_env=True,
    )
    agx = _run_arm(base_cfg, "agx", {"STRATA_Q4_OPT": "1"}, args.port, contexts, args.decode_tokens, args.rounds)
    if args.json:
        print(json.dumps({"vanilla": vanilla, "agx": agx, "parity_match": vanilla["greedy_prefix"] == agx["greedy_prefix"]}, indent=2))
    else:
        print(render_markdown(vanilla, agx, contexts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
