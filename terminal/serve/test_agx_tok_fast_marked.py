"""Exhaustive 100% bit-identical parity, concurrency, and speedup tests for `serve.agx.tok_fast_marked`."""
from __future__ import annotations

import array
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
import os
import pathlib
import random
import select
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

_SERVE_DIR = pathlib.Path(__file__).resolve().parent
_TERM_DIR = _SERVE_DIR.parent
for _p in (str(_TERM_DIR), str(_TERM_DIR / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import strata_tokenizer as ST  # noqa: E402
from serve.agx import tok_fast_marked as TFM  # noqa: E402
from serve.server_parts.engines import ByteTokenizer  # noqa: E402


def _make_mini_bpe_tokenizer(*, pre: str = "qwen4", normalizer: str | None = None) -> ST.Tokenizer:
    """Build a realistic self-contained byte-level BPE Tokenizer with merges, control (type 3), and user-defined (type 4) specials."""
    b2u = ST.BYTE_TO_UNICODE
    tokens: list[str] = [b2u[b] for b in range(256)]
    token_types: list[int] = [1] * 256
    merges: list[str] = []

    def _add_merge(a: str, b: str) -> str:
        joined = a + b
        if joined not in tokens:
            tokens.append(joined)
            token_types.append(1)
        merges.append(f"{a} {b}")
        return joined

    def _map(s: str) -> list[str]:
        return [b2u[x] for x in s.encode("utf-8")]

    # Common code / prose / whitespace / Arabic / UTF-8 merges
    words = [
        "def", " return", " function", " class", " import", " const", " value", " prompt",
        "    ", "  ", "\n\n", "the", " the", " and", " for", " with", " self", " tool",
        "json", "schema", "مرحبا", "العالم", "你好", "世界", "🚀", "e\u0301", "é",
    ]
    for w in words:
        syms = _map(w)
        while len(syms) > 1:
            merged = _add_merge(syms[0], syms[1])
            syms = [merged] + syms[2:]

    control_specials = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "<|im_start|>system",  # deliberately overlapping prefix to stress longest-first matching!
    ]
    user_defined_specials = [
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ]
    special_ids: dict[str, int] = {}
    for s in control_specials:
        special_ids[s] = len(tokens)
        tokens.append(s)
        token_types.append(3)
    for s in user_defined_specials:
        special_ids[s] = len(tokens)
        tokens.append(s)
        token_types.append(4)

    return ST.Tokenizer(tokens, merges, token_types, pre=pre, special_ids=special_ids, normalizer=normalizer)


def _hung_worker_encode_plain(chunk: str) -> array.array:
    """Top-level picklable worker stub simulating a hung worker process for timeout tests."""
    time.sleep(30.0)
    return array.array("i")


def _hung_worker_encode_plain_batch(chunks: list[str]) -> list[array.array]:
    """Top-level picklable batch worker stub simulating a hung worker process for timeout tests."""
    time.sleep(30.0)
    return [array.array("i") for _ in chunks]


def _sample_chat_turn(idx: int, *, body_lines: int = 8) -> str:
    lines: list[str] = []
    for j in range(body_lines):
        kind = j % 3
        if kind == 0:
            lines.append(f"def compute_tile_{idx}_{j}(x_val: int, scale: float) -> float:")
        elif kind == 1:
            lines.append(f"    # Arabic: مرحبا بالعالم {idx}-{j} | CJK: 你好世界 | Emoji: 🚀🔥 | Combining: e\u0301")
        else:
            lines.append(f"    return (x_val * scale) + {j}.25  # quoted </think> and <|im_start|> text")
    body = "\n".join(lines)
    return (
        f"<|im_start|>user\nTurn {idx} payload:\n{body}\n"
        f"<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n"
        f"<|im_start|>assistant\n<think>\nInspecting turn {idx}...\n</think>\n"
        f'<tool_call>{{"name":"run_check","args":{{"idx":{idx}}}}}</tool_call><|im_end|>\n'
    )


class TestFastMarkedTokenizer(unittest.TestCase):
    def test_1_default_off_opt_in_contract(self):
        tok = _make_mini_bpe_tokenizer(pre="qwen4")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_FAST_MARKED_TOK", None)
            self.assertFalse(TFM.fast_marked_tok_enabled())
            self.assertIs(TFM.maybe_wrap_fast_marked_tokenizer(tok), tok)

        with mock.patch.dict(os.environ, {"STRATA_FAST_MARKED_TOK": "1"}, clear=False):
            self.assertTrue(TFM.fast_marked_tok_enabled())
            wrapped = TFM.maybe_wrap_fast_marked_tokenizer(tok, workers=0)
            self.assertIsInstance(wrapped, TFM.FastMarkedTokenizerProxy)
            wrapped.close()

    def test_2_fail_closed_on_mocks_and_unsafe_added_token_flags(self):
        bt = ByteTokenizer()
        self.assertFalse(TFM.supports_fast_marked(bt))
        proxy = TFM.FastMarkedTokenizerProxy(bt, workers=0)
        try:
            text = "<|im_start|>user\nhello<|im_end|>"
            self.assertEqual(
                proxy.encode_marked(text, parse_special=True),
                bt.encode_marked(text, parse_special=True),
            )
        finally:
            proxy.close()

        tok = _make_mini_bpe_tokenizer(pre="qwen4")
        tok.added_tokens_decoder = {999: {"lstrip": True, "rstrip": False, "single_word": False, "normalized": False}}
        self.assertFalse(TFM.supports_fast_marked(tok))

    def test_3_sync_barrier_split_exact_invariants_across_all_pretokenizers(self):
        # Verify every pre-tokenizer kind: supported ones split cleanly with 0 diff; unsupported stay intact.
        for pre in ("qwen4", "qwen35", "qwen2", "o200k", "ling32", "deepseek3", "nemochonk"):
            norm = "nfc" if pre == "ling32" else None
            tok = _make_mini_bpe_tokenizer(pre=pre, normalizer=norm)
            kind = ST.pre_tokenizer_kind(pre)

            lines = []
            for i in range(600):
                lines.append(
                    f"AlphaLine_{i} = 'can\\'t won\\'t' + 1234567890 + \"...\\r\\n\"  # e\u0301 مرحبا 你好 🚀"
                )
                if i % 7 == 0:
                    lines.append("   \t  ")
                if i % 11 == 0:
                    lines.append("...///")
                if i % 13 == 0:
                    lines.append("a\u0301b\u0302")
            big_text = "\n".join(lines) + "\n"

            chunks = TFM.split_sync_barrier_chunks(big_text, pre_kind=kind, min_chars=4096, target_chunks=6)
            self.assertEqual("".join(chunks), big_text)
            if kind in ("qwen35", "qwen2", "o200k", "ling32"):
                self.assertGreaterEqual(len(chunks), 2, f"expected sync-barrier split for {pre}")
                ref_ids = tok.encode(big_text, parse_special=False)
                chunk_ids: list[int] = []
                for ch in chunks:
                    chunk_ids.extend(tok._encode_plain(ch))
                self.assertEqual(chunk_ids, ref_ids, f"token drift on sync-barrier split for pre={pre}")
            else:
                self.assertEqual(len(chunks), 1, f"pre={pre} must never intra-segment split")

        # Minified single-line blob with zero newlines must NEVER split arbitrarily.
        minified = '{"k":"' + ("abc123_" * 4000) + '"}'
        self.assertEqual(
            TFM.split_sync_barrier_chunks(minified, pre_kind="qwen35", min_chars=4096, target_chunks=4),
            [minified],
        )

    def test_4_exhaustive_bit_identical_fuzz_with_plain_spans_unicode_and_specials(self):
        rng = random.Random(20261225)
        alphabet_pieces = [
            "Hello, world!",
            "def foo(bar_123):\n    return bar_123\n",
            "   leading and trailing   \r\n\r\n",
            "مرحبا بالعالم — اختبار عربي مع أرقام ١٢٣٤٥\n",
            "你好，世界！テスト文字列\n",
            "emoji 🚀🔥🇺🇸👨‍👩‍👧‍👦 end\n",
            "combining e\u0301 a\u0308 n\u0303\n",
            "<|im_start|>",
            "<|im_start|>system",
            "<|im_end|>",
            "<|vision_start|><|image_pad|><|vision_end|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<|im_star",  # partial near-miss
            "don't won't I've we're they'll\n",
            "12345678901234567890\n",
            "\x00\x01\x09\x0b\x7f",
        ]

        for pre, norm in (("qwen4", None), ("ling32", "nfc"), ("o200k", None), ("deepseek3", None)):
            tok = _make_mini_bpe_tokenizer(pre=pre, normalizer=norm)
            proxy = TFM.FastMarkedTokenizerProxy(tok, workers=0, split_min_chars=4096)
            try:
                for case_i in range(250):
                    n_parts = rng.randint(1, 20)
                    text = "".join(rng.choice(alphabet_pieces) for _ in range(n_parts))
                    # Generate unsorted + overlapping plain spans covering quoted tags (#537).
                    plain_spans: list[tuple[int, int]] = []
                    if text and case_i % 2 == 0:
                        for _ in range(rng.randint(1, 5)):
                            a = rng.randint(0, len(text))
                            b = rng.randint(a, min(len(text), a + 24))
                            if b > a:
                                plain_spans.append((a, b))
                    for parse_sp in (False, True):
                        ref_ids, ref_marks = tok.encode_marked(text, parse_special=parse_sp, plain=plain_spans)
                        got_ids, got_marks = proxy.encode_marked(text, parse_special=parse_sp, plain=plain_spans)
                        self.assertEqual(got_ids, ref_ids, f"id mismatch pre={pre} case={case_i} ps={parse_sp}")
                        self.assertEqual(got_marks, ref_marks, f"marks mismatch pre={pre} case={case_i} ps={parse_sp}")

                        got_arr, got_marks2 = proxy.encode_marked_array(
                            text, parse_special=parse_sp, plain=plain_spans
                        )
                        self.assertIsInstance(got_arr, array.array)
                        self.assertEqual(got_arr.tolist(), ref_ids)
                        self.assertEqual(got_marks2, ref_marks)
                        self.assertEqual(proxy.encode(text, parse_special=parse_sp, plain=plain_spans), ref_ids)

                # Non-sequence generator `plain` iterable must also match stock semantics.
                t_plain = "<|im_start|>user\nquoted </think> and <|im_end|> real<|im_end|>"
                spans = [(23, 31), (36, 46)]
                self.assertEqual(
                    proxy.encode_marked(t_plain, parse_special=True, plain=iter(spans)),
                    tok.encode_marked(t_plain, parse_special=True, plain=iter(spans)),
                )
            finally:
                proxy.close()

    def test_5_prompt_encoder_and_dynamic_reload_isolation(self):
        tok1 = _make_mini_bpe_tokenizer(pre="qwen4")
        tok2 = _make_mini_bpe_tokenizer(pre="qwen2")
        proxy1 = TFM.FastMarkedTokenizerProxy(tok1, workers=0)
        proxy2 = TFM.FastMarkedTokenizerProxy(tok2, workers=0)
        try:
            self.assertNotEqual(proxy1.fingerprint, proxy2.fingerprint)
            ref_pe = ST.PromptEncoder(tok1, keep=4)
            fast_pe = ST.PromptEncoder(proxy1, keep=4)

            history = ""
            for turn in range(12):
                history += _sample_chat_turn(turn, body_lines=6)
                # Include store=False count probe between turns.
                probe_txt = history + "<|im_start|>assistant\n"
                self.assertEqual(
                    fast_pe.encode(probe_txt, store=False),
                    ref_pe.encode(probe_txt, store=False),
                )
                self.assertEqual(fast_pe.last_reused, ref_pe.last_reused)
                self.assertEqual(
                    fast_pe.encode(probe_txt, store=True),
                    ref_pe.encode(probe_txt, store=True),
                )

            stats = proxy1.cache_stats()
            self.assertGreater(stats["hits"], 0)
            proxy1.clear_caches()
            self.assertEqual(proxy1.cache_stats()["entries"], 0)
        finally:
            proxy1.close()
            proxy2.close()

    def test_6_concurrent_multithread_and_prefork_parity_and_speedup(self):
        tok = _make_mini_bpe_tokenizer(pre="qwen4")
        # Build a ~64K-char multi-turn coding payload (exercises both segment LRU and giant sync-barrier chunks).
        base_turns = [_sample_chat_turn(i, body_lines=24) for i in range(12)]
        giant_file = "\n".join(
            f"FunctionName_{i}(arg_a, arg_b) -> result_{i}  # Arabic مرحبا {i}"
            for i in range(1200)
        ) + "\n"
        full_prompt = "".join(base_turns) + "<|im_start|>user\n" + giant_file + "<|im_end|>\n<|im_start|>assistant\n"

        ref_ids, ref_marks = tok.encode_marked(full_prompt, parse_special=True)
        n_workers = 4 if "forkserver" in multiprocessing.get_all_start_methods() else 0
        proxy = TFM.FastMarkedTokenizerProxy(tok, workers=n_workers, split_min_chars=8192)
        try:
            if n_workers > 0:
                self.assertEqual(proxy.worker_count, n_workers)
                self.assertEqual(proxy.pool_start_method, "forkserver")
            # Cold run (exercises parallel sync-barrier chunks on POSIX forkserver)
            got_ids_cold, got_marks_cold = proxy.encode_marked(full_prompt, parse_special=True)
            self.assertEqual(got_ids_cold, ref_ids)
            self.assertEqual(got_marks_cold, ref_marks)

            # Warm mutated-turn run (mid-prompt edit that breaks pure-prefix caches, hits segment LRU!)
            edited_prompt = (
                "<|im_start|>system\nSession B header changed<|im_end|>\n"
                + "".join(base_turns)
                + "<|im_start|>user\n"
                + giant_file
                + "<|im_end|>\n<|im_start|>assistant\n"
            )
            ref_edit_ids, ref_edit_marks = tok.encode_marked(edited_prompt, parse_special=True)

            t0 = time.perf_counter()
            stock_ids, _ = tok.encode_marked(edited_prompt, parse_special=True)
            stock_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(stock_ids, ref_edit_ids)

            t1 = time.perf_counter()
            fast_ids, fast_marks = proxy.encode_marked(edited_prompt, parse_special=True)
            fast_ms = (time.perf_counter() - t1) * 1000.0
            self.assertEqual(fast_ids, ref_edit_ids)
            self.assertEqual(fast_marks, ref_edit_marks)
            # Warm segment-LRU hit on branched prompt must be dramatically faster than stock!
            self.assertLess(fast_ms, stock_ms * 0.5 + 1.0, f"expected speedup: fast={fast_ms:.2f}ms stock={stock_ms:.2f}ms")

            # Concurrent 8-thread stress test with distinct suffixes + shared body
            variants = [edited_prompt + f"suffix_{k}\n" for k in range(8)]
            expected = [tok.encode_marked(v, parse_special=True) for v in variants]
            with ThreadPoolExecutor(max_workers=8) as ex:
                got_all = list(ex.map(lambda s: proxy.encode_marked(s, parse_special=True), variants))
            for k in range(8):
                self.assertEqual(got_all[k], expected[k], f"concurrent thread {k} mismatch")
        finally:
            proxy.close()

    def test_7_pipe_eof_zero_fd_leak_and_multithreaded_safety(self):
        """Open O_CLOEXEC pipe + live background thread -> start pool -> close w_fd -> immediate EOF."""
        tok = _make_mini_bpe_tokenizer(pre="qwen4")
        stop_ev = threading.Event()
        bg = threading.Thread(target=lambda: stop_ev.wait(10.0), daemon=True)
        bg.start()
        self.assertGreater(threading.active_count(), 1)

        r_fd, w_fd = os.pipe()
        proxy = None
        try:
            self.assertFalse(os.get_inheritable(w_fd))
            proxy = TFM.FastMarkedTokenizerProxy(
                tok, workers=2, offload_min_chars=0, split_min_chars=4096
            )
            expected_method = (
                "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
            )
            self.assertEqual(proxy.worker_count, 2)
            self.assertEqual(proxy.pool_start_method, expected_method)
            self.assertNotEqual(proxy.pool_start_method, "fork")

            # Actively exercise the live worker pool before checking pipe EOF.
            payload = _sample_chat_turn(0, body_lines=40) + "\n".join(
                f"LineItem_{i} = {i} * 2  # مرحبا" for i in range(300)
            )
            ref_ids, ref_marks = tok.encode_marked(payload, parse_special=True)
            got_ids, got_marks = proxy.encode_marked(payload, parse_special=True)
            self.assertEqual(got_ids, ref_ids)
            self.assertEqual(got_marks, ref_marks)

            # Close parent write end while the worker pool is STILL ALIVE.
            # If any worker inherited w_fd (as raw os.fork() leaks), os.read(r_fd, 1) will block!
            os.close(w_fd)
            w_fd = -1

            if os.name != "nt":
                rlist, _, _ = select.select([r_fd], [], [], 0.5)
                self.assertTrue(rlist, "pipe read end did not become readable within 0.5s (FD leaked!)")
                eof = os.read(r_fd, 1)
                self.assertEqual(eof, b"", f"expected immediate EOF, got {eof!r}")
            else:
                result_box: list[bytes] = []

                def _reader() -> None:
                    result_box.append(os.read(r_fd, 1))

                rt = threading.Thread(target=_reader, daemon=True)
                rt.start()
                rt.join(timeout=0.5)
                self.assertFalse(rt.is_alive(), "pipe read blocked on Windows (handle leaked!)")
                self.assertEqual(result_box, [b""])

            # Snapshot worker handles and verify close() leaves zero lingering worker processes.
            worker_procs = list(getattr(proxy._pool, "_processes", {}).values())
            self.assertGreaterEqual(len(worker_procs), 1)
            proxy.close()
            self.assertEqual(proxy.worker_count, 0)
            self.assertIsNone(proxy._pool)
            for p in worker_procs:
                self.assertFalse(p.is_alive(), f"orphan worker pid={p.pid} survived close()")
        finally:
            if proxy is not None:
                proxy.close()
            if w_fd >= 0:
                os.close(w_fd)
            os.close(r_fd)
            stop_ev.set()
            bg.join(timeout=2.0)

    def test_8_hung_worker_timeout_and_broken_pool_fallback(self):
        """Verify bounded timeout + BrokenProcessPool tear down broken pool and return bit-exact tokens."""
        tok = _make_mini_bpe_tokenizer(pre="qwen4")
        sample1 = _sample_chat_turn(1, body_lines=16)
        sample2 = _sample_chat_turn(2, body_lines=16)
        ref1 = tok.encode_marked(sample1, parse_special=True)
        ref2 = tok.encode_marked(sample2, parse_special=True)

        # Resolve importable reference so both pytest and direct script execution pickle cleanly.
        from serve import test_agx_tok_fast_marked as self_mod

        # (A) Real hung worker hitting bounded pool_timeout_s -> teardown + local fallback.
        proxy = TFM.FastMarkedTokenizerProxy(
            tok, workers=1, offload_min_chars=0, pool_timeout_s=0.2
        )
        try:
            self.assertEqual(proxy.worker_count, 1)
            worker_procs = list(getattr(proxy._pool, "_processes", {}).values())
            with (
                mock.patch.object(TFM, "_fast_worker_encode_plain", self_mod._hung_worker_encode_plain),
                mock.patch.object(
                    TFM, "_fast_worker_encode_plain_batch", self_mod._hung_worker_encode_plain_batch
                ),
            ):
                t0 = time.monotonic()
                got1 = proxy.encode_marked(sample1, parse_special=True)
                elapsed = time.monotonic() - t0
            self.assertEqual(got1, ref1)
            self.assertGreaterEqual(elapsed, 0.15, f"expected real timeout wait >= 0.15s, got {elapsed:.3f}s")
            self.assertLess(elapsed, 4.0, f"timeout fallback took too long: {elapsed:.2f}s")
            self.assertEqual(proxy.worker_count, 0)
            self.assertIsNone(proxy._pool)
            for p in worker_procs:
                self.assertFalse(p.is_alive(), f"hung worker pid={p.pid} was not terminated on timeout")
            # Subsequent uncached call continues seamlessly via _encode_plain_local.
            self.assertEqual(proxy.encode_marked(sample2, parse_special=True), ref2)
        finally:
            proxy.close()

        # (B) Abruptly killed worker -> BrokenProcessPool -> teardown + local fallback.
        proxy2 = TFM.FastMarkedTokenizerProxy(
            tok, workers=1, offload_min_chars=0, pool_timeout_s=5.0
        )
        try:
            self.assertEqual(proxy2.worker_count, 1)
            for p in list(getattr(proxy2._pool, "_processes", {}).values()):
                p.kill()
                p.join(timeout=2.0)
            got2 = proxy2.encode_marked(sample2, parse_special=True)
            self.assertEqual(got2, ref2)
            self.assertEqual(proxy2.worker_count, 0)
            self.assertIsNone(proxy2._pool)
            self.assertEqual(proxy2.encode_marked(sample1, parse_special=True), ref1)
        finally:
            proxy2.close()

    def test_9_worker_pool_bit_exact_across_all_pretokenizers(self):
        """Verify serialized worker init reproduces exact BPE across qwen4, ling32 (NFC), o200k, deepseek3, nemochonk."""
        sample = _sample_chat_turn(7, body_lines=20)
        for pre, norm in (
            ("qwen4", None),
            ("ling32", "nfc"),
            ("o200k", None),
            ("deepseek3", None),
            ("nemochonk", None),
        ):
            tok = _make_mini_bpe_tokenizer(pre=pre, normalizer=norm)
            ref = tok.encode_marked(sample, parse_special=True)
            proxy = TFM.FastMarkedTokenizerProxy(
                tok, workers=2, offload_min_chars=0, split_min_chars=4096
            )
            try:
                self.assertEqual(proxy.worker_count, 2, f"pool failed to start for pre={pre}")
                got = proxy.encode_marked(sample, parse_special=True)
                self.assertEqual(got, ref, f"worker-pool mismatch for pre={pre}")
            finally:
                proxy.close()

    def test_10_cold_process_pipe_eof_and_atexit_zero_orphans(self):
        """Fresh child with no warm forkserver: open pipe + thread -> start pool -> EOF + atexit zero orphans."""
        child_code = (
            "import os, select, sys, threading\n"
            f"sys.path.insert(0, {str(_TERM_DIR)!r})\n"
            f"sys.path.insert(0, {str(_TERM_DIR / 'tools')!r})\n"
            "from serve.agx import tok_fast_marked as TFM\n"
            "from serve.test_agx_tok_fast_marked import _make_mini_bpe_tokenizer, _sample_chat_turn\n"
            "stop_ev = threading.Event()\n"
            "bg = threading.Thread(target=lambda: stop_ev.wait(10.0), daemon=True)\n"
            "bg.start()\n"
            "assert threading.active_count() > 1\n"
            "r_fd, w_fd = os.pipe()\n"
            "assert not os.get_inheritable(w_fd)\n"
            "tok = _make_mini_bpe_tokenizer(pre='qwen4')\n"
            "proxy = TFM.FastMarkedTokenizerProxy(tok, workers=2, offload_min_chars=0)\n"
            "assert proxy.worker_count == 2\n"
            "assert proxy.pool_start_method in ('forkserver', 'spawn')\n"
            "payload = _sample_chat_turn(3, body_lines=20)\n"
            "assert proxy.encode_marked(payload, parse_special=True) == tok.encode_marked(payload, parse_special=True)\n"
            "os.close(w_fd)\n"
            "if os.name != 'nt':\n"
            "    rlist, _, _ = select.select([r_fd], [], [], 0.5)\n"
            "    assert rlist, 'cold forkserver leaked w_fd'\n"
            "    assert os.read(r_fd, 1) == b''\n"
            "else:\n"
            "    assert os.read(r_fd, 1) == b''\n"
            "os.close(r_fd)\n"
            "pids = [p.pid for p in getattr(proxy._pool, '_processes', {}).values() if p.pid]\n"
            "print('WORKER_PIDS=' + ','.join(str(x) for x in pids), flush=True)\n"
            "stop_ev.set()\n"
            "bg.join(timeout=1.0)\n"
            "# Intentionally skip proxy.close() so atexit cleanup is verified end-to-end.\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", child_code],
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"cold child failed rc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}",
        )
        pid_line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("WORKER_PIDS=")), "")
        self.assertTrue(pid_line, f"missing WORKER_PIDS line in stdout={proc.stdout!r}")
        pids = [int(x) for x in pid_line.split("=", 1)[1].split(",") if x.strip()]
        self.assertGreaterEqual(len(pids), 1)

        def _pid_alive(pid: int) -> bool:
            if os.name != "nt":
                try:
                    os.kill(pid, 0)
                    return True
                except ProcessLookupError:
                    return False
                except PermissionError:
                    return True
            import ctypes

            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(0x1000, False, int(pid))
            if not h:
                return False
            try:
                code = ctypes.c_ulong(0)
                if k32.GetExitCodeProcess(h, ctypes.byref(code)):
                    return code.value == 259  # STILL_ACTIVE
                return False
            finally:
                k32.CloseHandle(h)

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and any(_pid_alive(pid) for pid in pids):
            time.sleep(0.05)
        still_alive = [pid for pid in pids if _pid_alive(pid)]
        self.assertEqual(still_alive, [], f"orphan worker PIDs survived atexit: {still_alive}")

    def test_11_cpp_bpe_fail_closed_guards_and_special_token_presplit(self):
        """P0 tokenizer rule: C++ PackBpeCodec fails closed on nfc=True / unsupported pre and never sees special tokens."""
        tok_nfc = _make_mini_bpe_tokenizer(pre="qwen4", normalizer="nfc")
        self.assertIsNone(TFM._CppPackBpeBackend.try_create(tok_nfc))

        for bad_pre in ("o200k", "deepseek3", "nemochonk"):
            tok_other = _make_mini_bpe_tokenizer(pre=bad_pre)
            self.assertIsNone(TFM._CppPackBpeBackend.try_create(tok_other))

        tok_q4 = _make_mini_bpe_tokenizer(pre="qwen4")
        with mock.patch.dict(os.environ, {"STRATA_BPE_LIB": "/nonexistent/path/libstrata_bpe.so"}, clear=False):
            self.assertIsNone(TFM._CppPackBpeBackend.try_create(tok_q4))

        # Verify special-token partitioning always runs BEFORE plain encoding even when C++ backend is active.
        special_prompt = (
            "<|im_start|>system\nYou are helpful.<|im_end|>\n"
            "<|im_start|>user\n<|vision_start|>Image caption 🚀 café<|im_end|>\n"
            "<|im_start|>assistant\n<think>plan</think><tool_call>{\"name\":\"read\"}</tool_call>"
        )
        proxy = TFM.FastMarkedTokenizerProxy(tok_q4, workers=0)
        try:
            got_ids, got_marks = proxy.encode_marked(special_prompt, parse_special=True)
            ref_ids, ref_marks = tok_q4.encode_marked(special_prompt, parse_special=True)
            self.assertEqual(got_ids, ref_ids)
            self.assertEqual(got_marks, ref_marks)
        finally:
            proxy.close()


if __name__ == "__main__":
    unittest.main()
