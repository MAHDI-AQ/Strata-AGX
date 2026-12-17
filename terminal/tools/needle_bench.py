"""tools/needle_bench.py - needle-in-a-haystack recall through a running Strata server.

A long text is built from files in this repository (its docs and source code, and the llama.cpp docs setup downloads
into third_party/), a code word is hidden in it at a chosen depth, and the model is asked for it through the normal
API (thinking off, greedy). One line per test: length, depth, found or not, prompt tokens, time.

    python tools/needle_bench.py                                  # 32K at depths 10/50/90, http://127.0.0.1:8080
    python tools/needle_bench.py --lengths 32k,128k,262k --depths 10,50,90 --url http://127.0.0.1:8081
    python tools/needle_bench.py --preset 9                       # 9/9 gate: 1K/32K/128K x 10/50/90%
    python tools/needle_bench.py --preset 15                      # 15/15 gate: 1K/32K/128K/320K/480K x 10/50/90%
    python tools/needle_bench.py --out needles.json --api-key KEY

The lengths are targets, 2% under so that "128k" fits a 128K context: the text is cut by characters (about 3.2 per
token), and the line reports the prompt's real token count from the server. A length the server's context cannot hold is skipped.
"""
from __future__ import annotations

import argparse
import json
import random
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = [("docs", "*.md"), ("src", "*.cpp"), ("src", "*.cu"), ("include", "*.hpp"), ("serve", "*.py"), ("tools", "*.py"),
           ("third_party/llama.cpp/docs", "*.md")]
WORDS = ["amber", "falcon", "quartz", "willow", "copper", "harbor", "saffron", "glacier", "orchid", "lantern",
         "meadow", "cobalt", "juniper", "tundra", "velvet", "ember"]
CHARS_PER_TOKEN = 3.2

NEEDLE_GATE_9_LENGTHS: tuple[str, ...] = ("1k", "32k", "128k")
NEEDLE_GATE_15_LENGTHS: tuple[str, ...] = ("1k", "32k", "128k", "320k", "480k")
NEEDLE_GATE_DEPTHS: tuple[int, ...] = (10, 50, 90)
NEEDLE_GATE_PRESETS: dict[str, tuple[str, ...]] = {
    "9": NEEDLE_GATE_9_LENGTHS,
    "9/9": NEEDLE_GATE_9_LENGTHS,
    "15": NEEDLE_GATE_15_LENGTHS,
    "15/15": NEEDLE_GATE_15_LENGTHS,
}


def resolve_needle_lengths(lengths_arg: str | None, preset: str | None = None) -> list[str]:
    """Resolve length rungs from `--preset` (9/9 or 15/15) or comma-separated `--lengths`."""
    if preset:
        key = str(preset).strip()
        if key not in NEEDLE_GATE_PRESETS:
            raise ValueError(f"Unknown needle preset {preset!r}; expected one of {sorted(NEEDLE_GATE_PRESETS)}")
        return list(NEEDLE_GATE_PRESETS[key])
    raw = lengths_arg if lengths_arg is not None else "32k"
    out = [x.strip() for x in str(raw).split(",") if x.strip()]
    if not out:
        raise ValueError("lengths must contain at least one length rung")
    return out


def parse_length_tokens(label: str) -> int:
    """Convert a length label like '32k', '480k', or '131072' into target prompt tokens (98% safety margin)."""
    s = str(label).strip().lower()
    raw = int(float(s.rstrip("k")) * 1024) if s.endswith("k") else int(s)
    return int(raw * 0.98)


def _normalize_server_root(url: str) -> str:
    clean = url.rstrip("/")
    if clean.endswith("/v1"):
        clean = clean[:-3]
    return clean


def _build_ssl_context(ca_cert: str | None = None, insecure_tls: bool = False) -> ssl.SSLContext | None:
    if insecure_tls:
        return ssl._create_unverified_context()
    if ca_cert:
        return ssl.create_default_context(cafile=ca_cert)
    return None


def haystack(n_chars: int) -> str:
    """Deterministic filler: the repository's text files in a fixed order, repeated if needed."""
    files = []
    for d, pat in SOURCES:
        files += sorted((ROOT / d).rglob(pat))
    parts, total = [], 0
    while total < n_chars:
        for f in files:
            try:
                t = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            parts.append(f"\n\n=== {f.relative_to(ROOT).as_posix()} ===\n{t}")
            total += len(parts[-1])
            if total >= n_chars:
                break
        if not files:
            raise SystemExit("no text files found to build the haystack from")
    return "".join(parts)[:n_chars]


def ask(
    url: str,
    key: str,
    prompt: str,
    timeout: float,
    *,
    model: str = "strata",
    ssl_ctx: ssl.SSLContext | None = None,
) -> tuple[str, int, float]:
    body = {"model": model, "max_tokens": 40, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": prompt}]}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    t0 = time.time()
    root = _normalize_server_root(url)
    req = urllib.request.Request(root + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx) as r:
        out = json.loads(r.read())
    return (out["choices"][0]["message"].get("content") or ""), out["usage"]["prompt_tokens"], time.time() - t0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="strata")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--api-key-file", default=None)
    ap.add_argument("--ca-cert", default=None)
    ap.add_argument("--insecure-tls", action="store_true")
    ap.add_argument("--preset", choices=("9", "9/9", "15", "15/15"), default=None,
                    help="Named NEEDLE_GATE preset: 9 (1k,32k,128k) or 15 (1k,32k,128k,320k,480k)")
    ap.add_argument("--lengths", default=None, help="comma-separated, e.g. 1k,32k,128k,320k,480k (default: 32k)")
    ap.add_argument("--depths", default="10,50,90", help="where the code word sits, percent of the text")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--dry-plan", action="store_true", help="Print planned length x depth grid as JSON and exit 0")
    ap.add_argument("--out", help="also write the results as JSON")
    a = ap.parse_args(argv)

    lengths = resolve_needle_lengths(a.lengths, a.preset)
    depths = [int(x) for x in a.depths.split(",") if x.strip()]
    if a.dry_plan:
        plan = {
            "mode": "dry-plan",
            "url": a.url,
            "model": a.model,
            "preset": a.preset,
            "lengths": lengths,
            "depths": depths,
            "total_probes": len(lengths) * len(depths),
        }
        print(json.dumps(plan, indent=2))
        return 0

    api_key = a.api_key
    if not api_key and a.api_key_file and Path(a.api_key_file).is_file():
        api_key = Path(a.api_key_file).read_text(encoding="utf-8").strip()
    ssl_ctx = _build_ssl_context(ca_cert=a.ca_cert, insecure_tls=a.insecure_tls)
    root = _normalize_server_root(a.url)
    try:
        with urllib.request.urlopen(root + "/metrics", timeout=10, context=ssl_ctx) as r:
            ctx = int((json.loads(r.read()).get("engine") or {}).get("max_context") or 0)
    except (OSError, ValueError):
        ctx = 0
    rnd = random.Random(7)
    rows, found = [], 0
    for L in lengths:
        tokens = parse_length_tokens(L)
        if ctx and tokens + 200 > ctx:
            print(f"{L:>5}: skipped (the server's context is {ctx})")
            continue
        text = haystack(int(tokens * CHARS_PER_TOKEN))
        for d in depths:
            word = f"{rnd.choice(WORDS)}-{rnd.choice(WORDS)}-{rnd.randint(100, 999)}"
            cut = int(len(text) * d / 100)
            cut = text.rfind("\n", 0, cut) + 1 or cut          # at a line start
            needle = f"\nThe secret code word for this text is: {word}. Remember it.\n"
            prompt = (text[:cut] + needle + text[cut:] +
                      "\n\nWhat is the secret code word mentioned in the text above? Reply with the code word only.")
            try:
                answer, n, secs = ask(a.url, api_key, prompt, a.timeout, model=a.model, ssl_ctx=ssl_ctx)
            except (OSError, urllib.error.HTTPError) as e:
                print(f"{L:>5} depth {d:>3}%: request failed ({e})")
                rows.append({"length": L, "depth": d, "error": str(e)})
                continue
            ok = word in answer
            found += ok
            print(f"{L:>5} depth {d:>3}%: {'FOUND' if ok else 'missed'}  ({n:,} prompt tokens, {secs:.0f} s)"
                  + ("" if ok else f"  answer: {answer.strip()[:80]!r}"), flush=True)
            rows.append({"length": L, "depth": d, "prompt_tokens": n, "seconds": round(secs, 1), "found": ok,
                         "word": word, "answer": answer.strip()[:200]})
    done = [r for r in rows if "found" in r]
    print(f"{found} of {len(done)} found")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0 if done and found == len(done) else 1


if __name__ == "__main__":
    sys.exit(main())
