"""Comprehensive offline tests & micro-benchmarks for Strata-AGX Zero-GIL SHM IPC & Fast SSE:
  1. Zero-GIL Lock-Free SPSC Shared-Memory Token Ring (`STRATA_SHM_TOKEN_RING=1`, default=0):
     - C++ <-> Python cross-language SHM ring parity (POSIX `shm_open` + `futex`, AND `memfd` + `eventfd`).
     - Multi-slot (24 interleaved slots) zero-drop wrap-around & backpressure verification.
     - `ShmTokenPumpBridge` strict `BDONE` causal barrier (zero token overtaking) & stale-slot drop.
     - Fail-closed fallback on Windows / `default=0` / bad ABI / `shm_open` failure -> `memfd`.
     - Zero `/dev/shm` leak verification on `unlink()`, `close()`, and process exit.
  2. Zero-Alloc Pre-Compiled Fast SSE Framing & Micro-Batch Coalescing (`STRATA_SSE_FAST_BATCH=1`, default=0):
     - Exact OpenAI SSE JSON schema (and byte-for-byte hot-path) equivalence across ASCII, Unicode,
       control/JSON escapes, `<think>` `reasoning_content`, streamed/full `tool_calls`, `usage`,
       `stream_options.include_usage` split, `timings`, `logprobs`, `finish_reason`, `/v1/completions`,
       keepalives, and `[DONE]`.
     - Burst coalescing (`FastSseBatchWriter`) proving zero TTFT delay and single-write coalescing.
     - End-to-end live HTTP SSE test via `serve.server.serve` (`STRATA_SSE_FAST_BATCH=0` vs `=1`).
     - CPU/token benchmark proving `>= 4x` lower Python CPU/token vs baseline `json.dumps`.
"""
from __future__ import annotations

import io
import json
import math
import os
import queue
import struct
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock
import urllib.request
from pathlib import Path

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve.agx import ipc_zerocopy, sse_fast  # noqa: E402
from serve.agx.ipc_zerocopy import (  # noqa: E402
    SHM_FLAG_FLUSH_HINT,
    SHM_FLAG_HAS_LOGPROB,
    SHM_FLAG_TOKEN,
    SHM_HEAD_OFFSET,
    SHM_HEADER_BYTES,
    SHM_MAGIC,
    SHM_RECORD_BYTES,
    SHM_RECORD_STRUCT,
    SHM_TAIL_OFFSET,
    SHM_VERSION,
    ShmTokenPumpBridge,
    ShmTokenRing,
    _BarrierSlotQueueProxy,
    sanitize_shm_ring_capacity,
    shm_token_ring_enabled,
    shm_token_ring_supported,
)
from serve.agx.sse_fast import (  # noqa: E402
    SSE_DONE_BYTES,
    SSE_KEEPALIVE_BYTES,
    FastSseBatchWriter,
    FastSseFramer,
    sse_fast_batch_enabled,
    write_openai_sse_stream,
)
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402


def _expected_cpp_tok_id(idx: int) -> int:
    return 1000 + ((idx * 2654435761) & 0x3FFFF)


def _expected_cpp_flags(idx: int, total: int) -> int:
    f = SHM_FLAG_TOKEN
    if (idx % 7) == 0:
        f |= SHM_FLAG_HAS_LOGPROB
    if ((idx + 1) % 4) == 0 or (idx + 1) == total:
        f |= SHM_FLAG_FLUSH_HINT
    return f


def _expected_cpp_logprob(idx: int, flags: int) -> float:
    if (flags & SHM_FLAG_HAS_LOGPROB) == 0:
        return 0.0
    return struct.unpack("<f", struct.pack("<f", -0.125 * float((idx % 31) + 1)))[0]


def _find_cpp_test_binary() -> Path | None:
    env_bin = os.environ.get("STRATA_SHM_RING_CPP_TEST_BIN", "").strip()
    candidates = [
        Path(env_bin) if env_bin else None,
        SERVE_DIR.parents[1] / "engine" / "build" / "agx_shm_token_ring_test",
    ]
    for p in candidates:
        if p is not None and p.is_file() and os.access(p, os.X_OK):
            return p
    return None


def _parse_sse_wire(raw: bytes) -> tuple[list[dict], int, bool]:
    """Parse raw SSE wire bytes into (parsed_json_events, keepalive_count, saw_done)."""
    events: list[dict] = []
    keepalives = 0
    saw_done = False
    text = raw.decode("utf-8")
    for block in text.split("\n\n"):
        if not block:
            continue
        if block.startswith(":"):
            keepalives += 1
            continue
        for line in block.splitlines():
            if line.startswith("data: "):
                payload = line[6:]
                if payload == "[DONE]":
                    saw_done = True
                else:
                    events.append(json.loads(payload))
    return events, keepalives, saw_done


class _CountingWriter:
    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.write_calls = 0
        self.flush_calls = 0

    def write(self, data: bytes) -> int:
        self.write_calls += 1
        self.chunks.append(bytes(data))
        return len(data)

    def flush(self) -> None:
        self.flush_calls += 1

    def getvalue(self) -> bytes:
        return b"".join(self.chunks)


class TestDefaultOffAndFallbacks(unittest.TestCase):
    def test_defaults_are_off(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_SHM_TOKEN_RING", None)
            os.environ.pop("STRATA_SSE_FAST_BATCH", None)
            self.assertFalse(shm_token_ring_enabled())
            self.assertFalse(sse_fast_batch_enabled())

        with mock.patch.dict(os.environ, {"STRATA_SHM_TOKEN_RING": "0", "STRATA_SSE_FAST_BATCH": "0"}):
            self.assertFalse(shm_token_ring_enabled())
            self.assertFalse(sse_fast_batch_enabled())

        with mock.patch.dict(os.environ, {"STRATA_SHM_TOKEN_RING": "1", "STRATA_SSE_FAST_BATCH": "1"}):
            self.assertTrue(shm_token_ring_enabled())
            self.assertTrue(sse_fast_batch_enabled())

    def test_windows_fail_closed_fallback(self):
        with mock.patch.object(ipc_zerocopy.sys, "platform", "win32"):
            self.assertFalse(shm_token_ring_supported())
            self.assertIsNone(ShmTokenRing.try_create(1024))
            with self.assertRaises(OSError):
                ShmTokenRing.create(1024)

    def test_abi_constants_match_cpp(self):
        self.assertEqual(SHM_RECORD_BYTES, 24)
        self.assertEqual(SHM_RECORD_STRUCT.size, 24)
        self.assertEqual(SHM_HEADER_BYTES, 256)
        self.assertEqual(SHM_HEAD_OFFSET, 64)
        self.assertEqual(SHM_TAIL_OFFSET, 128)
        self.assertEqual(SHM_MAGIC, 0x47525453)
        self.assertEqual(SHM_VERSION, 1)
        self.assertEqual(sanitize_shm_ring_capacity(0), 65536)
        self.assertEqual(sanitize_shm_ring_capacity(10), 64)
        self.assertEqual(sanitize_shm_ring_capacity(1000), 1024)


@unittest.skipUnless(shm_token_ring_supported(), "POSIX SHM / memfd tests require Linux/POSIX")
class TestShmTokenRingPosix(unittest.TestCase):
    def test_python_multislot_50k_wraparound_and_zero_leak(self):
        total = 50_000
        slots = 24
        ring = ShmTokenRing.create(1024, backend="shm", use_eventfd=True)
        shm_path = Path("/dev/shm" + ring.shm_name)
        self.assertTrue(shm_path.exists())
        prod = ShmTokenRing.attach(name=ring.shm_name, event_fd=ring.event_fd, as_producer=True)
        self.assertTrue(ring.unlink())
        self.assertFalse(shm_path.exists(), "/dev/shm entry must vanish immediately after unlink")

        prod_err: list[Exception] = []

        def producer_fn():
            try:
                batch = []
                for i in range(total):
                    fl = _expected_cpp_flags(i, total)
                    batch.append((i % slots, _expected_cpp_tok_id(i), fl, _expected_cpp_logprob(i, fl), 0))
                    if len(batch) == 64:
                        pushed = prod.push_batch(batch)
                        if pushed != len(batch):
                            raise RuntimeError(f"short push {pushed} != {len(batch)}")
                        batch.clear()
                if batch:
                    pushed = prod.push_batch(batch)
                    if pushed != len(batch):
                        raise RuntimeError(f"short push {pushed} != {len(batch)}")
            except Exception as exc:  # noqa: BLE001
                prod_err.append(exc)
            finally:
                prod.mark_producer_closed()
                prod.close()

        t0 = time.perf_counter()
        thr = threading.Thread(target=producer_fn)
        thr.start()

        seen = 0
        per_slot = [0] * slots
        while seen < total:
            batch = ring.drain_batch_wait(512, spin_iters=64, timeout_ms=20.0)
            if not batch:
                if ring.producer_closed and ring.available == 0:
                    break
                continue
            for slot_id, tok_id, flags, lp, seq_no in batch:
                exp_fl = _expected_cpp_flags(seen, total)
                self.assertEqual(slot_id, seen % slots)
                self.assertEqual(tok_id, _expected_cpp_tok_id(seen))
                self.assertEqual(flags, exp_fl)
                self.assertEqual(lp, _expected_cpp_logprob(seen, exp_fl))
                self.assertEqual(seq_no, seen + 1)
                per_slot[slot_id] += 1
                seen += 1

        thr.join(timeout=10.0)
        elapsed = time.perf_counter() - t0
        ring.close()

        self.assertEqual(prod_err, [])
        self.assertEqual(seen, total)
        self.assertEqual(sum(per_slot), total)
        self.assertFalse(shm_path.exists())
        print(f"[BENCH] Python SPSC SHM ring (50k tokens, 24 slots, cap=1024): {total / elapsed / 1e6:.2f} M tok/s")

    def test_memfd_fallback_when_shm_open_fails(self):
        with mock.patch.object(ipc_zerocopy, "_posix_shm_open", side_effect=PermissionError("simulated /dev/shm EACCES")):
            ring = ShmTokenRing.create(512, backend="auto", use_eventfd=True)
        try:
            self.assertEqual(ring.backend, "memfd")
            self.assertEqual(ring.shm_name, "")
            prod = ShmTokenRing.attach(fd=ring.shm_fd, event_fd=ring.event_fd, as_producer=True, take_fd_ownership=False)
            try:
                # Push in chunks < capacity (512) with concurrent drain to verify wrap-around over 1,000 tokens.
                drained = []
                for start in range(0, 1000, 250):
                    for i in range(start, start + 250):
                        self.assertTrue(prod.push(i % 24, 2000 + i, SHM_FLAG_TOKEN))
                    while len(drained) < start + 250:
                        b = ring.drain_batch(256)
                        if not b:
                            break
                        drained.extend(b)
                self.assertEqual(len(drained), 1000)
                self.assertEqual(drained[-1][1], 2999)
                self.assertEqual(drained[-1][4], 1000)
            finally:
                prod.close()
        finally:
            ring.close()

    def test_validation_rejects_bad_name_and_corrupt_header(self):
        with self.assertRaises(ValueError):
            ShmTokenRing.attach(name="no_leading_slash")
        with self.assertRaises(ValueError):
            ShmTokenRing.attach(name="/nested/path/traversal")
        with self.assertRaises(OSError):
            ShmTokenRing.attach(name="/strata_agx_nonexistent_test_ring")

        # Corrupt magic fails closed without leaking FD or /dev/shm.
        ring = ShmTokenRing.create(128, backend="shm", use_eventfd=False)
        shm_name = ring.shm_name
        try:
            assert ring._mm is not None
            ring._mm[0:4] = b"BAD!"
            with self.assertRaises(ValueError):
                ShmTokenRing.attach(name=shm_name)
        finally:
            ring.close()
        self.assertFalse(Path("/dev/shm" + shm_name).exists())

    def test_pump_bridge_bdone_causal_barrier_and_stale_drop(self):
        ring = ShmTokenRing.create(1024, backend="shm", use_eventfd=True)
        prod = ShmTokenRing.attach(name=ring.shm_name, event_fd=ring.event_fd, as_producer=True)
        ring.unlink()
        try:
            slot_q: list[queue.Queue] = [queue.Queue() for _ in range(4)]
            slot_busy = [True, True, False, True]  # slot 2 is idle -> stale frames dropped
            bridge = ShmTokenPumpBridge(ring, slot_q, slot_busy)
            for idx in range(4):
                slot_q[idx] = _BarrierSlotQueueProxy(slot_q[idx], bridge)

            # Push tokens into SHM BEFORE BDONE arrives on stdout pipe (do NOT start background thread yet
            # so we explicitly prove _BarrierSlotQueueProxy.put("BDONE ...") forces synchronous SHM drain!).
            for step in range(50):
                for b in range(4):
                    self.assertTrue(prod.push(b, 1000 + b * 100 + step, SHM_FLAG_TOKEN))
            # Now simulate stdout _pump pushing BDONE for slot 0..3.
            for b in (0, 1, 3):
                slot_q[b].put(f"BDONE {b} 50 stop 12.3\n")

            for b in (0, 1, 3):
                items = []
                while not slot_q[b].empty():
                    items.append(slot_q[b].get_nowait())
                self.assertEqual(len(items), 51)
                for step in range(50):
                    self.assertEqual(items[step], f"BT {b} {1000 + b * 100 + step}\n")
                self.assertTrue(items[-1].startswith(f"BDONE {b} "), "BDONE must arrive strictly AFTER all SHM BT tokens")

            self.assertEqual(bridge.stale_dropped, 50)
            self.assertTrue(slot_q[2].empty())
            bridge.stop(close_ring=False)
        finally:
            prod.close()
            ring.close()

    def test_pump_bridge_concurrent_run_and_drain_now_zero_token_loss(self):
        """Concurrent `_run()` + `drain_now()` / `BDONE` barrier must never drop trailing tokens."""
        ring = ShmTokenRing.create(1024, backend="shm", use_eventfd=True)
        prod = ShmTokenRing.attach(name=ring.shm_name, event_fd=ring.event_fd, as_producer=True)
        ring.unlink()
        try:
            n_slots = 4
            n_rounds = 120
            toks_per_round = 12
            slot_q: list[Any] = [queue.Queue() for _ in range(n_slots)]
            slot_busy = [False] * n_slots
            bridge = ShmTokenPumpBridge(ring, slot_q, slot_busy)
            for idx in range(n_slots):
                slot_q[idx] = _BarrierSlotQueueProxy(slot_q[idx], bridge)
            bridge.start()

            for rnd in range(n_rounds):
                for b in range(n_slots):
                    slot_busy[b] = True
                base = rnd * 1000
                for step in range(toks_per_round):
                    for b in range(n_slots):
                        self.assertTrue(prod.push(b, base + b * 100 + step, SHM_FLAG_TOKEN))
                # Immediately trigger BDONE barrier & mark slot idle while `_run()` is actively spinning/draining!
                for b in range(n_slots):
                    slot_q[b].put(f"BDONE {b} {toks_per_round} stop 1.0\n")
                    slot_busy[b] = False

                for b in range(n_slots):
                    got = []
                    while not slot_q[b].empty():
                        got.append(slot_q[b].get_nowait())
                    self.assertEqual(
                        len(got),
                        toks_per_round + 1,
                        f"round={rnd} slot={b}: expected {toks_per_round} BT + 1 BDONE, got {len(got)}",
                    )
                    for step in range(toks_per_round):
                        self.assertEqual(got[step], f"BT {b} {base + b * 100 + step}\n")
                    self.assertTrue(got[-1].startswith(f"BDONE {b} "))

            self.assertEqual(bridge.stale_dropped, 0, "concurrent _run() + drain_now() must have 0 stale drops")
            self.assertEqual(bridge.tokens_dispatched, n_rounds * n_slots * toks_per_round)
            bridge.stop(close_ring=False)
        finally:
            prod.close()
            ring.close()

    def test_cross_language_cpp_to_python_posix_shm_and_futex_parity(self):
        cpp_bin = _find_cpp_test_binary()
        if cpp_bin is None:
            self.skipTest("compiled C++ agx_shm_token_ring_test binary not found")

        total = 50_000
        slots = 24
        ring = ShmTokenRing.create(2048, backend="shm", use_eventfd=False)
        shm_path = Path("/dev/shm" + ring.shm_name)
        env = os.environ.copy()
        env.update(ring.child_env_overrides())
        env["CUDA_VISIBLE_DEVICES"] = ""

        proc = subprocess.Popen(
            [
                str(cpp_bin),
                "--bridge-producer",
                "--env",
                "--count",
                str(total),
                "--slots",
                str(slots),
                "--pause-every",
                "12500",
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        seen = 0
        t0 = time.perf_counter()
        try:
            while seen < total:
                batch = ring.drain_batch_wait(1024, spin_iters=32, timeout_ms=50.0)
                if not batch:
                    if ring.producer_closed and ring.available == 0:
                        break
                    if proc.poll() is not None and ring.available == 0:
                        break
                    continue
                if seen == 0:
                    # Producer attached and wrote: unlink /dev/shm immediately to verify live mapping survival!
                    ring.unlink()
                    self.assertFalse(shm_path.exists())
                for slot_id, tok_id, flags, lp, seq_no in batch:
                    exp_fl = _expected_cpp_flags(seen, total)
                    self.assertEqual(slot_id, seen % slots)
                    self.assertEqual(tok_id, _expected_cpp_tok_id(seen))
                    self.assertEqual(flags, exp_fl)
                    self.assertEqual(lp, _expected_cpp_logprob(seen, exp_fl))
                    self.assertEqual(seq_no, seen + 1)
                    seen += 1
            out, err = proc.communicate(timeout=15.0)
            elapsed = time.perf_counter() - t0
            stats = ring.stats()
        finally:
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            ring.close()

        self.assertEqual(proc.returncode, 0, f"C++ bridge producer failed: stdout={out!r} stderr={err!r}")
        self.assertEqual(seen, total)
        self.assertFalse(shm_path.exists(), "/dev/shm must have 0 leaks after cross-language test")
        self.assertGreater(int(stats["producer_wake_count"]), 0, "adaptive futex wake must trigger during pauses")
        print(
            f"[BENCH] Cross-language C++ -> Python POSIX SHM+futex ({total} tok, {slots} slots): "
            f"{total / elapsed / 1e6:.2f} M tok/s, wakes={stats['producer_wake_count']}"
        )

    def test_cross_language_cpp_to_python_memfd_and_eventfd_parity(self):
        cpp_bin = _find_cpp_test_binary()
        if cpp_bin is None:
            self.skipTest("compiled C++ agx_shm_token_ring_test binary not found")

        total = 25_000
        slots = 24
        ring = ShmTokenRing.create(1024, backend="memfd", use_eventfd=True, inheritable_fds=True)
        self.assertEqual(ring.backend, "memfd")
        self.assertEqual(ring.shm_name, "")
        self.assertGreaterEqual(ring.event_fd, 0)

        env = os.environ.copy()
        env.update(ring.child_env_overrides())
        env["CUDA_VISIBLE_DEVICES"] = ""

        proc = subprocess.Popen(
            [
                str(cpp_bin),
                "--bridge-producer",
                "--env",
                "--count",
                str(total),
                "--slots",
                str(slots),
                "--pause-every",
                "6250",
            ],
            env=env,
            pass_fds=ring.pass_fds(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        seen = 0
        try:
            while seen < total:
                batch = ring.drain_batch_wait(1024, spin_iters=16, timeout_ms=50.0)
                if not batch:
                    if ring.producer_closed and ring.available == 0:
                        break
                    if proc.poll() is not None and ring.available == 0:
                        break
                    continue
                for slot_id, tok_id, flags, lp, seq_no in batch:
                    exp_fl = _expected_cpp_flags(seen, total)
                    self.assertEqual(slot_id, seen % slots)
                    self.assertEqual(tok_id, _expected_cpp_tok_id(seen))
                    self.assertEqual(flags, exp_fl)
                    self.assertEqual(lp, _expected_cpp_logprob(seen, exp_fl))
                    self.assertEqual(seq_no, seen + 1)
                    seen += 1
            out, err = proc.communicate(timeout=15.0)
            stats = ring.stats()
        finally:
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            ring.close()

        self.assertEqual(proc.returncode, 0, f"C++ memfd producer failed: stdout={out!r} stderr={err!r}")
        self.assertEqual(seen, total)
        self.assertGreater(int(stats["producer_wake_count"]), 0, "adaptive eventfd wake must trigger during pauses")

    def test_benchmark_shm_ring_vs_text_pipe_parsing(self):
        """Compare Python SHM batch memoryview drain vs baseline stdout pipe line-parsing (`BT <slot> <tok>`)."""
        n_tokens = 100_000
        slots = 24
        ring = ShmTokenRing.create(131072, backend="shm", use_eventfd=False)
        prod = ShmTokenRing.attach(name=ring.shm_name, as_producer=True)
        ring.unlink()
        try:
            recs = [(i % slots, 1000 + (i & 0x3FFF), SHM_FLAG_TOKEN, 0.0, i + 1) for i in range(n_tokens)]
            self.assertEqual(prod.push_batch(recs), n_tokens)
            t_shm0 = time.perf_counter()
            drained = 0
            while drained < n_tokens:
                b = ring.drain_batch(4096)
                if not b:
                    break
                drained += len(b)
            t_shm = max(time.perf_counter() - t_shm0, 1e-9)
            self.assertEqual(drained, n_tokens)

            # Baseline: equivalent OS pipe text-line stream ("BT <slot> <tok>\n") parsed in Python.
            r_fd, w_fd = os.pipe()
            pipe_blob = "".join(f"BT {i % slots} {1000 + (i & 0x3FFF)}\n" for i in range(n_tokens)).encode("utf-8")

            def _pipe_writer() -> None:
                try:
                    mv = memoryview(pipe_blob)
                    off = 0
                    while off < len(mv):
                        off += os.write(w_fd, mv[off : off + 65536])
                finally:
                    os.close(w_fd)

            wt = threading.Thread(target=_pipe_writer)
            wt.start()
            t_pipe0 = time.perf_counter()
            parsed = 0
            with os.fdopen(r_fd, "r", encoding="utf-8", buffering=65536) as stream:
                for line in stream:
                    if line.startswith(("BT ", "BDONE ")):
                        f = line.split()
                        _b = int(f[1])
                        _tok = int(f[2])
                        parsed += 1
            t_pipe = max(time.perf_counter() - t_pipe0, 1e-9)
            wt.join(timeout=10.0)
            self.assertEqual(parsed, n_tokens)

            speedup = t_pipe / t_shm
            print(
                f"[BENCH] Python token IPC consumer ({n_tokens} tokens, {slots} slots): "
                f"os_pipe={t_pipe * 1e6 / n_tokens:.3f} us/tok ({n_tokens / t_pipe / 1e6:.2f} M tok/s), "
                f"shm_ring_drain={t_shm * 1e6 / n_tokens:.3f} us/tok ({n_tokens / t_shm / 1e6:.2f} M tok/s, {speedup:.2f}x faster)"
            )
            self.assertGreaterEqual(speedup, 2.5, f"Expected >= 2.5x faster Python IPC drain vs OS pipe, got {speedup:.2f}x")
        finally:
            prod.close()
            ring.close()


class TestFastSseFramingAndBatching(unittest.TestCase):
    def test_exact_openai_json_and_byte_equivalence_all_edge_cases(self):
        cid = 'chatcmpl-agx-"test"/01'
        created = 1798123456
        model = 'qwen4-35b/a3b "agx" 🚀'
        framer = FastSseFramer(cid, created, model)

        def ref_frame(chunk: dict) -> bytes:
            return b"data: " + json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n\n"

        # 1. Role open chunk
        role_chunk = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
        }
        self.assertEqual(framer.role_chunk_bytes(), ref_frame(role_chunk))
        self.assertEqual(framer.format_chunk(role_chunk), ref_frame(role_chunk))

        # 2. Content & reasoning deltas across ASCII, escapes, control chars, Unicode, CJK, Arabic, emoji
        edge_strings = [
            "",
            "hello world",
            'quote "inside" and \\backslash\\ and /slash/',
            "line1\nline2\r\n\ttab\b\f\x00\x01\x1f",
            '{"nested": "json", "path": "C:\\\\dir\\\\file.txt"}',
            "中文测试 — 日本語 — 한국어",
            "مرحبا بالعالم — نص عربي",
            "rocket 🚀 brain 🧠 flags 🏁 math ∑∫≠≤≥",
            "line-sep\u2028para-sep\u2029",
            "</think><tool_call>{\"name\":\"get_weather\"}</tool_call>",
        ]
        for s in edge_strings:
            c_chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": s}, "finish_reason": None}],
            }
            self.assertEqual(framer.format_content_delta(s), ref_frame(c_chunk))
            self.assertEqual(framer.format_chunk(c_chunk), ref_frame(c_chunk))
            self.assertEqual(json.loads(framer.format_content_delta(s)[6:-2]), c_chunk)

            r_chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"reasoning_content": s}, "finish_reason": None}],
            }
            self.assertEqual(framer.format_reasoning_delta(s), ref_frame(r_chunk))
            self.assertEqual(framer.format_chunk(r_chunk), ref_frame(r_chunk))

        # 3. Streamed tool calls (tool_start + tool_args across multiple tool indices) & full tool_call
        for idx in (0, 1, 2):
            ts_chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": idx,
                                    "id": f"call_{idx}_abc",
                                    "type": "function",
                                    "function": {"name": "read_file", "arguments": ""},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
            self.assertEqual(framer.format_tool_start(idx, f"call_{idx}_abc", "read_file"), ref_frame(ts_chunk))
            self.assertEqual(framer.format_chunk(ts_chunk), ref_frame(ts_chunk))

            arg_piece = '{"path": "/tmp/a\\"b\\nc.py", "note": "🚀"}'
            ta_chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [{"index": idx, "function": {"arguments": arg_piece}}]},
                        "finish_reason": None,
                    }
                ],
            }
            self.assertEqual(framer.format_tool_args_delta(idx, arg_piece), ref_frame(ta_chunk))
            self.assertEqual(framer.format_chunk(ta_chunk), ref_frame(ta_chunk))

            full_args = {"path": "/tmp/demo.py", "encoding": "utf-8", "emoji": "🧪"}
            tf_chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": idx,
                                    "id": f"call_full_{idx}",
                                    "type": "function",
                                    "function": {
                                        "name": "write_file",
                                        "arguments": json.dumps(full_args, ensure_ascii=False),
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
            self.assertEqual(
                framer.format_tool_call_full(idx, f"call_full_{idx}", "write_file", full_args),
                ref_frame(tf_chunk),
            )

        # 4. Finish reason + usage (combined AND split_usage for stream_options.include_usage=True) + timings + logprobs
        usage = {
            "prompt_tokens": 128,
            "completion_tokens": 42,
            "total_tokens": 170,
            "prompt_tokens_details": {"cached_tokens": 64},
            "completion_tokens_details": {"reasoning_tokens": 12},
            "service_tier": "default",
        }
        fin_chunk = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            "usage": usage,
            "timings": {"predicted_per_second": 148.5},
        }
        self.assertEqual(
            framer.format_finish_chunk("tool_calls", usage=usage, timings={"predicted_per_second": 148.5}),
            ref_frame(fin_chunk),
        )
        split_raw = framer.format_chunk(fin_chunk, split_usage=True)
        evts, ka, done = _parse_sse_wire(split_raw)
        self.assertEqual(ka, 0)
        self.assertFalse(done)
        self.assertEqual(len(evts), 2)
        self.assertNotIn("usage", evts[0])
        self.assertEqual(evts[0]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(evts[1]["choices"], [])
        self.assertEqual(evts[1]["usage"], usage)

        # Logprobs chunk must fall back cleanly to exact JSON schema
        lp_chunk = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "Hi"},
                    "finish_reason": None,
                    "logprobs": {"content": [{"token": "Hi", "logprob": -0.05, "bytes": [72, 105], "top_logprobs": []}]},
                }
            ],
        }
        self.assertEqual(framer.format_chunk(lp_chunk), ref_frame(lp_chunk))

        # 5. /v1/completions text_completion chunk
        tc_framer = FastSseFramer("cmpl-123", created, model, obj="text_completion")
        tc_chunk = {
            "id": "cmpl-123",
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{"text": 'abc\n"def"🚀', "index": 0, "logprobs": None, "finish_reason": None}],
        }
        self.assertEqual(tc_framer.format_text_completion_delta('abc\n"def"🚀'), ref_frame(tc_chunk))
        self.assertEqual(tc_framer.format_chunk(tc_chunk), ref_frame(tc_chunk))

        # 6. Keepalive & DONE
        self.assertEqual(framer.format_chunk(None), SSE_KEEPALIVE_BYTES)
        self.assertEqual(SSE_DONE_BYTES, b"data: [DONE]\n\n")

    def test_micro_batch_coalescing_zero_ttft_and_single_write(self):
        fake_now = [100.0]
        w = _CountingWriter()
        framer = FastSseFramer("chatcmpl-batch", 1798000000, "qwen4")
        bw = FastSseBatchWriter(w, batch_window_ms=1.5, max_frames=8, max_bytes=8192, clock=lambda: fake_now[0])

        # Frame 0 (first frame): MUST flush immediately -> 0 ms TTFT penalty!
        bw.write_frame(framer.role_chunk_bytes())
        self.assertEqual(w.write_calls, 1)

        # Next 8 burst tokens arrive within 0.2 ms -> coalesced into ONE write syscall!
        for i in range(8):
            fake_now[0] += 0.00002  # 20 us apart
            bw.write_frame(framer.format_content_delta(f"tok{i}"))
        self.assertEqual(w.write_calls, 2, "8 burst tokens must coalesce into 1 write syscall")

        # Next 2 tokens arrive 2.0 ms apart -> window expiry flushes on token 2
        fake_now[0] += 0.0001
        bw.write_frame(framer.format_content_delta("slowA"))
        self.assertEqual(w.write_calls, 2)
        fake_now[0] += 0.0020  # 2.0 ms > 1.5 ms window
        bw.write_frame(framer.format_content_delta("slowB"))
        self.assertEqual(w.write_calls, 3)

        # Trailing finish + DONE coalesced cleanly
        bw.write_frame(framer.format_finish_chunk("stop"), flush_now=False)
        bw.write_done()
        self.assertEqual(w.write_calls, 4)

        evts, ka, saw_done = _parse_sse_wire(w.getvalue())
        self.assertEqual(ka, 0)
        self.assertTrue(saw_done)
        self.assertEqual(len(evts), 12)  # role + 8 + 2 + finish
        content = "".join(e["choices"][0]["delta"].get("content", "") for e in evts)
        self.assertEqual(content, "".join(f"tok{i}" for i in range(8)) + "slowAslowB")
        self.assertEqual(evts[-1]["choices"][0]["finish_reason"], "stop")

    def test_idle_flush_timer_flushes_slow_single_token_promptly(self):
        """A single slow token buffered in FastSseBatchWriter must flush promptly on the idle timer."""
        flushed_ev = threading.Event()

        class _SignalWriter(_CountingWriter):
            def flush(self) -> None:
                super().flush()
                if self.write_calls >= 2:
                    flushed_ev.set()

        w = _SignalWriter()
        framer = FastSseFramer("chatcmpl-idle", 1798000000, "qwen4")
        bw = FastSseBatchWriter(w, batch_window_ms=5.0, max_frames=16, max_bytes=8192)
        try:
            # First frame flushes immediately (TTFT=0).
            bw.write_frame(framer.role_chunk_bytes())
            self.assertEqual(w.write_calls, 1)

            # Single slow token arrives, then producer pauses (no second token, no EOS).
            bw.write_frame(framer.format_content_delta("slow_only"))
            # Idle flush timer MUST flush it automatically well within 200 ms.
            self.assertTrue(flushed_ev.wait(timeout=0.5), "slow buffered SSE token stalled without idle flush")
            self.assertGreaterEqual(w.write_calls, 2)
            evts, _ka, _done = _parse_sse_wire(w.getvalue())
            self.assertEqual(len(evts), 2)
            self.assertEqual(evts[1]["choices"][0]["delta"]["content"], "slow_only")
        finally:
            bw.close()

    def test_e2e_http_sse_equivalence_default_off_vs_fast_batch_on(self):
        tok = ByteTokenizer()
        reply = 'Check "quotes" & 🚀</think>\nFinal answer: 42 — 中文!'
        eng = MockEngine(tok, reply, max_context=8192)
        svc = Service(eng, tok, ChatTemplate(TERMINAL_DIR / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        port = httpd.server_address[1]
        try:
            def run_stream(path: str, body: dict, fast_flag: str) -> tuple[list[dict], bool]:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with mock.patch.dict(os.environ, {"STRATA_SSE_FAST_BATCH": fast_flag, "STRATA_SSE_BATCH_MS": "1.5"}):
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        self.assertEqual(resp.status, 200)
                        raw = resp.read()
                evts, _ka, saw_done = _parse_sse_wire(raw)
                return evts, saw_done

            def norm(evts: list[dict]) -> list[dict]:
                out = []
                for e in evts:
                    c = dict(e)
                    c["id"] = "NORM"
                    c["created"] = 0
                    c.pop("timings", None)
                    out.append(c)
                return out

            for include_usage in (False, True):
                body = {
                    "model": svc.model,
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                }
                if include_usage:
                    body["stream_options"] = {"include_usage": True}
                ev_off, done_off = run_stream("/v1/chat/completions", body, "0")
                ev_on, done_on = run_stream("/v1/chat/completions", body, "1")
                self.assertTrue(done_off)
                self.assertTrue(done_on)
                self.assertEqual(norm(ev_on), norm(ev_off))

            # Also test /v1/completions text_completion streaming parity.
            cmpl_body = {"model": svc.model, "prompt": "hi", "stream": True, "stream_options": {"include_usage": True}}
            ev_off, done_off = run_stream("/v1/completions", cmpl_body, "0")
            ev_on, done_on = run_stream("/v1/completions", cmpl_body, "1")
            self.assertTrue(done_off)
            self.assertTrue(done_on)
            self.assertEqual(norm(ev_on), norm(ev_off))
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_benchmark_fast_sse_at_least_4x_lower_python_cpu_per_token(self):
        """Benchmark proving FastSseFramer uses >= 4x lower Python CPU/token vs baseline `json.dumps`."""
        n_tokens = 100_000
        cid = "chatcmpl-bench-0123456789abcdef"
        created = 1798123456
        model = "qwen4-35b-a3b-ud-q4kxl"
        vocab = [
            " the",
            " quick",
            ' "quoted"',
            "\\nline",
            " function",
            " return",
            " 🚀",
            " 中文",
            " value",
            ": 42",
        ]
        tokens = [vocab[i % len(vocab)] for i in range(n_tokens)]

        # Warmup
        framer = FastSseFramer(cid, created, model)
        for s in vocab:
            _ = framer.format_content_delta(s)
            _ = b"data: " + json.dumps(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": s}, "finish_reason": None}],
                },
                ensure_ascii=False,
            ).encode("utf-8") + b"\n\n"

        # Baseline: per-token dict construction + json.dumps(..., ensure_ascii=False).encode()
        w_base0, c_base0 = time.perf_counter(), time.process_time()
        base_bytes = 0
        for s in tokens:
            chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": s}, "finish_reason": None}],
            }
            frame = b"data: " + json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n\n"
            base_bytes += len(frame)
        w_base = max(time.perf_counter() - w_base0, 1e-9)
        c_base = max(time.process_time() - c_base0, 1e-9)

        # Fast path A: pre-compiled template + encode_basestring delta only (zero dict allocation)
        w_fast0, c_fast0 = time.perf_counter(), time.process_time()
        fast_bytes = 0
        fmt_delta = framer.format_content_delta
        for s in tokens:
            frame = fmt_delta(s)
            fast_bytes += len(frame)
        w_fast = max(time.perf_counter() - w_fast0, 1e-9)
        c_fast = max(time.process_time() - c_fast0, 1e-9)

        # Fast path B: drop-in format_chunk over pre-built chunk dicts (comparing serialization only vs json.dumps)
        prebuilt = [
            {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": s}, "finish_reason": None}],
            }
            for s in tokens
        ]
        w_ser_base0 = time.perf_counter()
        ser_base_bytes = 0
        for c in prebuilt:
            ser_base_bytes += len(b"data: " + json.dumps(c, ensure_ascii=False).encode("utf-8") + b"\n\n")
        w_ser_base = max(time.perf_counter() - w_ser_base0, 1e-9)

        w_ser_fast0 = time.perf_counter()
        ser_fast_bytes = 0
        fmt_chunk = framer.format_chunk
        for c in prebuilt:
            ser_fast_bytes += len(fmt_chunk(c))
        w_ser_fast = max(time.perf_counter() - w_ser_fast0, 1e-9)

        self.assertEqual(fast_bytes, base_bytes)
        self.assertEqual(ser_fast_bytes, ser_base_bytes)

        speedup_wall = w_base / w_fast
        speedup_cpu = c_base / c_fast
        speedup_dict = w_ser_base / w_ser_fast
        print(
            f"[BENCH] SSE CPU/token ({n_tokens} tokens): "
            f"baseline={w_base * 1e6 / n_tokens:.3f} us/tok (cpu {c_base * 1e6 / n_tokens:.3f} us/tok), "
            f"fast_direct={w_fast * 1e6 / n_tokens:.3f} us/tok (cpu {c_fast * 1e6 / n_tokens:.3f} us/tok, "
            f"{speedup_wall:.2f}x wall / {speedup_cpu:.2f}x cpu), "
            f"fast_chunk={w_ser_fast * 1e6 / n_tokens:.3f} us/tok ({speedup_dict:.2f}x vs json.dumps)"
        )
        self.assertGreaterEqual(
            speedup_wall,
            4.0,
            f"Expected >= 4.0x lower Python time/token vs json.dumps, got {speedup_wall:.2f}x",
        )
        self.assertGreaterEqual(
            speedup_cpu,
            4.0,
            f"Expected >= 4.0x lower Python CPU/token vs json.dumps, got {speedup_cpu:.2f}x",
        )


if __name__ == "__main__":
    unittest.main()
