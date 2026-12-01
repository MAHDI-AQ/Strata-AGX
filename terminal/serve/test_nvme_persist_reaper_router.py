"""Unit tests for NVMe v2 persistence routing, 7-day TTL/watermark reaper, unified session router, and base-prefix cloning."""
from __future__ import annotations

import array
import fcntl
import hashlib
import io
import json
import os
import queue
import struct
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import nvme_session_streamer  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.nvme_reaper import (  # noqa: E402
    NvmeReaper,
    STRSESS_V2_FOOTER_BYTES,
    STRSESS_V2_HEADER_BYTES,
    STRSESS_V2_MAGIC,
    STRSESS_V2_VERSION,
    base_path,
    normalize_nvme_key,
    session_hash64,
    session_path,
    tokens_hash64,
    tokens_prefix64_hash64,
)
from serve.server import ByteTokenizer, Service, SessionLeaseRegistry, StrataEngine, serve  # noqa: E402
from serve.session_router import (  # noqa: E402
    BasePrefixSingleflight,
    ResponseLineageStore,
    canonicalize_tools,
    clear_router_caches,
    extract_base_prefix,
    record_turn_lineage,
    resolve_and_acquire_session,
)
from serve.test_slots import FakeEngine, FakeProc  # noqa: E402


def _hex_key(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _make_v2_file(path: str, size: int, mtime: float) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        if size > 0:
            f.truncate(size)
    os.utime(path, (mtime, mtime))


class TestNvmeReaper(unittest.TestCase):
    def test_startup_scandir_under_200ms_across_1000_files_and_orphan_sweep(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reaper = NvmeReaper(root_dir=tmp, pid_alive_fn=lambda pid: pid == 12345)
            reaper.ensure_dirs()
            now = time.time()
            # Populate 1,000 session files across shards + 50 base files
            for i in range(1000):
                k = _hex_key(f"sess-{i}")
                _make_v2_file(session_path(tmp, k), 4096, now - 10)
            for i in range(50):
                bk = _hex_key(f"base-{i}")
                _make_v2_file(base_path(tmp, bk), 4096, now - 10)
            # Dead-PID tmp orphan + live-PID tmp file
            dead_tmp = os.path.join(tmp, "tmp", "999999_1_1.tmp")
            live_tmp = os.path.join(tmp, "tmp", "12345_1_2.tmp")
            _make_v2_file(dead_tmp, 128, now)
            _make_v2_file(live_tmp, 128, now)

            swept = reaper.sweep_tmp_orphans(now=now)
            entries, total_bytes = reaper.scan_catalog()

            self.assertEqual(swept, 1)
            self.assertFalse(os.path.exists(dead_tmp))
            self.assertTrue(os.path.exists(live_tmp))
            self.assertEqual(len(entries), 1050)
            self.assertEqual(total_bytes, 1050 * 4096)
            self.assertLess(reaper.last_scan_ms, 200.0)

    def test_ttl_168h_and_watermark_lru_sessions_before_bases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            now = 1_700_000_000.0
            # Cap: high=1000, low=600, min_free=100
            reaper = NvmeReaper(
                root_dir=tmp,
                ttl_sec=604800,
                high_bytes=1000,
                low_bytes=600,
                min_free_bytes=100,
                touch_min_interval_sec=60.0,
            )
            reaper.ensure_dirs()
            k_expired = _hex_key("expired-169h")
            k_sess_old = _hex_key("sess-old")
            k_sess_new = _hex_key("sess-new")
            k_base_oldest = _hex_key("base-oldest")
            k_pinned = _hex_key("pinned-expired")

            _make_v2_file(session_path(tmp, k_expired), 300, now - 608400)   # 169h -> TTL reap
            _make_v2_file(session_path(tmp, k_pinned), 300, now - 608400)    # 169h but pinned -> keep
            _make_v2_file(session_path(tmp, k_sess_old), 300, now - 3600)    # LRU candidate 1 (session)
            _make_v2_file(session_path(tmp, k_sess_new), 300, now - 60)      # newer session -> keep
            _make_v2_file(base_path(tmp, k_base_oldest), 300, now - 7200)    # older than sess_old, but base -> keep

            sv_ok = SimpleNamespace(f_bavail=10000, f_frsize=4096)
            stats = reaper.run_reap_pass(
                active_keys=[k_pinned],
                now=now,
                statvfs_fn=lambda _p: sv_ok,
            )
            self.assertEqual(stats["reaped_ttl"], 1)
            self.assertEqual(stats["reaped_lru"], 2)
            self.assertFalse(os.path.exists(session_path(tmp, k_expired)))
            self.assertFalse(os.path.exists(session_path(tmp, k_sess_old)))
            self.assertFalse(os.path.exists(session_path(tmp, k_sess_new)))
            self.assertTrue(os.path.exists(session_path(tmp, k_pinned)))
            # Even though k_base_oldest is older than k_sess_new, sessions are evicted before bases
            self.assertTrue(os.path.exists(base_path(tmp, k_base_oldest)))

    def test_statvfs_emergency_floor_eviction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            now = 1_700_000_000.0
            reaper = NvmeReaper(
                root_dir=tmp,
                ttl_sec=604800,
                high_bytes=10_000_000,
                low_bytes=10_000_000,
                min_free_bytes=1000,
            )
            k1 = _hex_key("floor-1")
            k2 = _hex_key("floor-2")
            _make_v2_file(session_path(tmp, k1), 600, now - 200)
            _make_v2_file(session_path(tmp, k2), 600, now - 100)

            sv_low = SimpleNamespace(f_bavail=1, f_frsize=500)  # 500 < 1000 floor
            stats = reaper.run_reap_pass(now=now, statvfs_fn=lambda _p: sv_low)
            self.assertEqual(stats["reaped_lru"], 1)
            self.assertFalse(os.path.exists(session_path(tmp, k1)))
            self.assertTrue(os.path.exists(session_path(tmp, k2)))

    def test_noatime_mtime_touch_throttled_and_flock_inode_race_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reaper = NvmeReaper(
                root_dir=tmp,
                ttl_sec=604800,
                high_bytes=100,
                low_bytes=50,
                min_free_bytes=0,
                touch_min_interval_sec=60.0,
            )
            k_touch = _hex_key("touch-me")
            p_touch = session_path(tmp, k_touch)
            old_ts = time.time() - 5000.0
            _make_v2_file(p_touch, 200, old_ts)

            # First touch updates mtime; second within 60s is throttled
            self.assertTrue(reaper.touch_key(k_touch, now=1000.0))
            self.assertGreater(os.stat(p_touch).st_mtime, old_ts + 1000.0)
            self.assertFalse(reaper.touch_key(k_touch, now=1030.0))
            self.assertTrue(reaper.touch_key(k_touch, now=1061.0))

            # Active reader holding LOCK_SH prevents reaper unlink
            k_locked = _hex_key("locked-reader")
            p_locked = session_path(tmp, k_locked)
            _make_v2_file(p_locked, 200, time.time() - 700000.0)
            fd = os.open(p_locked, os.O_RDONLY)
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                sv_ok = SimpleNamespace(f_bavail=100000, f_frsize=4096)
                stats = reaper.run_reap_pass(statvfs_fn=lambda _p: sv_ok)
                self.assertEqual(stats["reaped_ttl"], 0)
                self.assertTrue(os.path.exists(p_locked))
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)

            # Inode mismatch between open fd and path aborts unlink cleanly
            k_swap = _hex_key("inode-swap")
            p_swap = session_path(tmp, k_swap)
            _make_v2_file(p_swap, 200, time.time() - 700000.0)
            entries, _ = reaper.scan_catalog()
            entry = next(e for e in entries if e.key == k_swap)
            # Simulate writer renameat replacing target path with a new inode
            new_tmp = os.path.join(tmp, "tmp", "writer.tmp")
            _make_v2_file(new_tmp, 250, time.time())
            new_ino = os.stat(new_tmp).st_ino
            # Keep old fd open? No: verify _safe_unlink detects mismatch if path replaced during open
            real_open = os.open
            swapped = {"done": False}

            def racing_open(path, flags, mode=0o777, *args, **kwargs):
                res = real_open(path, flags, mode, *args, **kwargs)
                if path == p_swap and not swapped["done"]:
                    swapped["done"] = True
                    os.replace(new_tmp, p_swap)
                return res

            with mock.patch("serve.nvme_reaper.os.open", side_effect=racing_open):
                self.assertFalse(reaper._safe_unlink(entry))
            self.assertTrue(os.path.exists(p_swap))
            self.assertEqual(os.stat(p_swap).st_ino, new_ino)


class TestNvmePersistAndPreAdmit(unittest.TestCase):
    def test_gdn_constant_fixed_and_stub_disabled_under_persist(self) -> None:
        hdr = nvme_session_streamer.pack_header("s1", 4096, num_tokens=10)
        json_len = int.from_bytes(hdr[16:20], "little")
        meta = json.loads(hdr[20 : 20 + json_len].decode("utf-8"))
        self.assertEqual(meta["gdn_bytes"], 117669888)

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "1"}):
                res = nvme_session_streamer.write_session_checkpoint("s1", payload_buf=None, payload_size=2 * 1024 * 1024)
                self.assertEqual(res["status"], "disabled_v2_cpp_owned")
                self.assertEqual(res["bytes_written"], 0)
                self.assertIsNone(nvme_session_streamer.prefetch_async("s1"))

                reg = SessionLeaseRegistry(cache_dir=tmp)
                reg.acquire("s1", slot=0, held_count=100, token_ids=[1, 2, 3])
                reg.demote_to_nvme("s1")
                self.assertEqual(reg.get_lease("s1")["tier"], "nvme")
                self.assertEqual(os.listdir(tmp), [])

    def test_pump_routes_nvme_replies_and_two_phase_pre_admit_outside_ctl(self) -> None:
        eng = StrataEngine.__new__(StrataEngine)
        eng.batch = 2
        eng.slot_busy = [False, False]
        eng.slot_held = [[], []]
        eng.slot_used = [0.0, 0.0]
        eng.slot_group = [0, 0]
        eng.slot_groups = 1
        eng.slot_order = [0, 1]
        eng.slot_q = [queue.Queue(), queue.Queue()]
        eng.slot_live = [None, None]
        eng.slot_claims = set()
        eng.slot_releasing = set()
        eng.slot_cv = threading.Condition()
        eng.ctl = threading.Lock()
        eng.wlock = threading.Lock()
        eng.ctl_epoch = 0
        eng.waiting = 0
        eng.arrivals = []
        eng.wait_lens = []
        eng.gen = 1
        eng.ended = False
        eng.lines = queue.Queue()
        eng.nvme_lines = queue.Queue()
        eng._nvme_cmd_lock = threading.Lock()
        eng.session_leases = SessionLeaseRegistry()
        eng.alive = lambda: True

        # Verify _pump isolates NVME replies from self.lines
        stdout_lines = [
            "HIT_RAM 512\n",
            "QUEUED req1\n",
            "PENDING\n",
            "READY 1024\n",
            "MISS\n",
            "FAILED bad_crc\n",
            "NVME_CACHE_STATUS ram_slots=1 ram_bytes=1024 ram_cap=4096 evictions=1 evicted_keys=abc\n",
            "NVME_FLUSH_ALL OK queued=2\n",
            "T 42\n",
            "DONE 1 10 1.0 1.0 stop\n",
        ]
        eng.proc = SimpleNamespace(stdout=iter(stdout_lines), poll=lambda: None, stdin=io.StringIO())
        eng._pump()

        ctl_got = []
        while not eng.lines.empty():
            x = eng.lines.get_nowait()
            if x is not None:
                ctl_got.append(x.strip())
        self.assertEqual(ctl_got, ["T 42", "DONE 1 10 1.0 1.0 stop"])

        nvme_got = []
        while not eng.nvme_lines.empty():
            x = eng.nvme_lines.get_nowait()
            if x is not None:
                nvme_got.append(x.strip())
        self.assertEqual(len(nvme_got), 8)

        # Verify 2-phase pre-admit polling without NVME_CACHE_STATUS on hot path
        skey = _hex_key("sess-alpha")
        eng.session_leases.acquire("sess-alpha", slot=0, session_key=skey)
        eng.session_leases.demote_to_ram("sess-alpha")

        sent_cmds: list[str] = []

        def fake_send(cmd: str) -> None:
            sent_cmds.append(cmd)
            if cmd.startswith("NVME_HYDRATE_START "):
                req_id = cmd.split()[1]
                eng.nvme_lines.put(f"QUEUED {req_id}\n")
            elif cmd.startswith("NVME_HYDRATE_POLL "):
                poll_count = sum(1 for c in sent_cmds if c.startswith("NVME_HYDRATE_POLL "))
                eng.nvme_lines.put("PENDING\n" if poll_count == 1 else "READY 512\n")

        eng._send = fake_send
        cancel = threading.Event()
        setattr(cancel, "_strata_session_id", "sess-alpha")
        setattr(cancel, "_strata_nvme_key", skey)
        prompt_600 = list(range(600))

        with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "1"}):
            # Assert ctl is NOT locked during _pre_admit_nvme
            with mock.patch.object(eng, "ctl", eng.ctl):
                eng._pre_admit_nvme(prompt_600, cancel)
                self.assertFalse(eng.ctl.locked())

        self.assertEqual(getattr(cancel, "_strata_nvme_hydrated_tokens", 0), 512)
        self.assertFalse(any(c.startswith("NVME_CACHE_STATUS") for c in sent_cmds))
        hydrate_cmd = next(c for c in sent_cmds if c.startswith("NVME_HYDRATE_START "))
        self.assertIn("prompt_len=600", hydrate_cmd)
        self.assertIn(f"expect_prefix_hash={tokens_prefix64_hash64(prompt_600)}", hydrate_cmd)
        self.assertEqual(sum(1 for c in sent_cmds if c.startswith("NVME_HYDRATE_POLL ")), 2)

        # Verify nvme_cache_status(force=True) still syncs C++ RAM evictions into SessionLeaseRegistry
        def fake_status_send(cmd: str) -> None:
            if cmd == "NVME_CACHE_STATUS":
                eng.nvme_lines.put(
                    f"NVME_CACHE_STATUS ram_slots=0 ram_bytes=0 ram_cap=4096 evictions=1 evicted_keys={skey}\n"
                )

        eng._send = fake_status_send
        with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "1"}):
            st = eng.nvme_cache_status(force=True)
        self.assertIsNotNone(st)
        self.assertEqual(eng.session_leases.get_lease("sess-alpha")["tier"], "nvme")

    @staticmethod
    def _write_mock_strsess_v2(path: str, tokens: list[int]) -> tuple[int, int]:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        total_bytes = STRSESS_V2_HEADER_BYTES + STRSESS_V2_FOOTER_BYTES
        hdr = bytearray(STRSESS_V2_HEADER_BYTES)
        hdr[0:8] = STRSESS_V2_MAGIC
        struct.pack_into("<II", hdr, 8, STRSESS_V2_VERSION, STRSESS_V2_HEADER_BYTES)
        struct.pack_into("<Q", hdr, 40, len(tokens))
        struct.pack_into("<Q", hdr, 64, total_bytes)
        tok_h64 = tokens_hash64(tokens)
        p64 = tokens_prefix64_hash64(tokens)
        struct.pack_into("<Q", hdr, 184, tok_h64)
        struct.pack_into("<Q", hdr, 224, p64)
        hdr_hash = session_hash64(hdr, 0)
        struct.pack_into("<Q", hdr, 248, hdr_hash)
        with open(path, "wb") as f:
            f.write(hdr)
            f.write(b"\x00" * STRSESS_V2_FOOTER_BYTES)
        return p64, tok_h64

    def test_pre_admit_guard_short_prompt_vram_match_and_four_predicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng = StrataEngine.__new__(StrataEngine)
            eng.batch = 2
            eng.slot_busy = [False, False]
            eng.slot_held = [[], []]
            eng.ctl = threading.Lock()
            eng.wlock = threading.Lock()
            eng.nvme_lines = queue.Queue()
            eng._nvme_cmd_lock = threading.Lock()
            eng.TURN_ID = 248045
            eng.session_leases = SessionLeaseRegistry(cache_dir=tmp)
            eng.nvme_reaper = NvmeReaper(root_dir=tmp)
            eng.alive = lambda: True

            sent_cmds: list[str] = []

            def fake_send(cmd: str) -> None:
                sent_cmds.append(cmd)
                if cmd.startswith(("NVME_HYDRATE_START ", "NVME_CLONE_BASE ")):
                    eng.nvme_lines.put(f"QUEUED {cmd.split()[1]}\n")
                elif cmd.startswith("NVME_HYDRATE_POLL "):
                    eng.nvme_lines.put("READY 600\n")

            eng._send = fake_send

            skey = _hex_key("guard-sess")
            with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "1"}):
                # 1) Short prompt (< 512, e.g. bin=30) -> 0 IPC commands
                c_short = threading.Event()
                setattr(c_short, "_strata_session_id", "guard-sess")
                setattr(c_short, "_strata_nvme_key", skey)
                eng._pre_admit_nvme(list(range(30)), c_short)
                self.assertEqual(sent_cmds, [])

                # 2) VRAM match -> 0 IPC commands (no NVME_CACHE_STATUS)
                prompt_600 = list(range(600))
                eng.session_leases.acquire("guard-sess", slot=0, held_count=600, token_ids=prompt_600, session_key=skey)
                eng.slot_held[0] = list(prompt_600)
                c_vram = threading.Event()
                setattr(c_vram, "_strata_session_id", "guard-sess")
                setattr(c_vram, "_strata_nvme_key", skey)
                eng._pre_admit_nvme(prompt_600 + [777], c_vram)
                self.assertEqual(sent_cmds, [])

                # Demote to RAM so slot_held no longer owns VRAM; test disk v2 header 4-predicate guard
                eng.session_leases.demote_to_ram("guard-sess")
                sess_file = session_path(tmp, skey)
                stored_700 = list(range(700))
                self._write_mock_strsess_v2(sess_file, stored_700)

                # 3a) nvme_seq (700) > len(prompt) (600) -> skip hydrate (0 IPC)
                c_too_long = threading.Event()
                setattr(c_too_long, "_strata_session_id", "guard-sess")
                setattr(c_too_long, "_strata_nvme_key", skey)
                eng._pre_admit_nvme(list(range(600)), c_too_long)
                self.assertEqual(sent_cmds, [])

                # 3b) prefix64 mismatch -> skip hydrate (0 IPC)
                c_bad_pfx = threading.Event()
                setattr(c_bad_pfx, "_strata_session_id", "guard-sess")
                setattr(c_bad_pfx, "_strata_nvme_key", skey)
                eng._pre_admit_nvme([9999] + list(range(1, 750)), c_bad_pfx)
                self.assertEqual(sent_cmds, [])

                # 3c) Exact match (len 750 >= nvme_seq 700, prefix64 + token_hash64 match) -> exact IPC framing
                stored_600 = list(range(600))
                p64, h64 = self._write_mock_strsess_v2(sess_file, stored_600)
                c_ok = threading.Event()
                setattr(c_ok, "_strata_session_id", "guard-sess")
                setattr(c_ok, "_strata_nvme_key", skey)
                prompt_650 = list(range(650))
                eng._pre_admit_nvme(prompt_650, c_ok)
                self.assertTrue(any(c.startswith("NVME_HYDRATE_START ") for c in sent_cmds))
                start_cmd = next(c for c in sent_cmds if c.startswith("NVME_HYDRATE_START "))
                self.assertIn("prompt_len=650", start_cmd)
                self.assertIn(f"expect_prefix_hash={p64}", start_cmd)
                self.assertIn(f"expect_hash64={h64}", start_cmd)

    def test_release_no_demote_nvme_and_close_sends_nvme_flush_all(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "1", "STRATA_NVME_DEBUG": "0"}):
                reg = SessionLeaseRegistry(cache_dir=tmp)
                reg.acquire("s1", slot=0, held_count=100, token_ids=[1, 2, 3])
                out_buf = io.StringIO()
                with mock.patch("sys.stdout", out_buf):
                    lease = reg.release("s1")
                self.assertIsNotNone(lease)
                self.assertEqual(lease["tier"], "ram")
                self.assertIsNone(lease["slot"])
                self.assertEqual(out_buf.getvalue(), "")
                self.assertEqual(os.listdir(tmp), [])

            # StrataEngine.close() sends STOP, NVME_FLUSH_ALL, then QUIT when STRATA_NVME_PERSIST=1
            eng = StrataEngine.__new__(StrataEngine)
            eng.wlock = threading.Lock()
            eng.lines = queue.Queue()
            eng.nvme_lines = queue.Queue()
            eng._nvme_cmd_lock = threading.Lock()
            eng.pump = None
            eng.ended = False
            eng.closing = False
            eng.last_err = None
            eng.log = None
            eng.progress = None
            eng.last = {}
            eng.progress_ms = 0
            eng.reused = 0
            eng.alive = lambda: True

            stdin_writes: list[str] = []

            class _FakeStdin:
                def write(self, data: str) -> int:
                    stdin_writes.append(data)
                    return len(data)

                def flush(self) -> None:
                    pass

                def close(self) -> None:
                    pass

            class _FakeProc:
                def __init__(self) -> None:
                    self.stdin = _FakeStdin()
                    self.stdout = io.StringIO()
                    self._exited = False

                def poll(self):
                    return 0 if self._exited else None

                def wait(self, timeout=None):
                    self._exited = True
                    return 0

            eng.proc = _FakeProc()
            flushed_cmds: list[str] = []

            def fake_send(cmd: str) -> None:
                flushed_cmds.append(cmd)
                if cmd == "NVME_FLUSH_ALL":
                    eng.nvme_lines.put("NVME_FLUSH_ALL OK queued=1\n")

            eng._send = fake_send
            with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "1"}):
                eng.close()

            self.assertEqual(flushed_cmds, ["NVME_FLUSH_ALL"])
            self.assertEqual(stdin_writes, ["STOP\n", "QUIT\n"])


class TestUnifiedRouterHashV2AndBaseClone(unittest.TestCase):
    def _make_svc(self, tmp: str) -> tuple[Service, FakeEngine]:
        tok = ByteTokenizer()
        eng = FakeEngine()
        eng.batch = 0
        eng.model_path = "mock-model"
        tpl = ChatTemplate(Path(__file__).parent / "chat_template.jinja")
        svc = Service(eng, tok, tpl, model_name="qwen-test")
        svc.nvme_reaper.root_dir = tmp
        svc.lineage_store = ResponseLineageStore(root_dir=tmp)
        eng.nvme_reaper = svc.nvme_reaper
        eng.base_singleflight = svc.base_singleflight
        return svc, eng

    def test_hash_v2_8way_turn1_zero_collision_and_turn2_hit_across_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc, _ = self._make_svc(tmp)
            with mock.patch.dict(
                os.environ,
                {"STRATA_SESSION_HASH_V2": "1", "STRATA_UNIFIED_SESSION_LEASE": "1"},
            ):
                msgs_t1 = [
                    {"role": "system", "content": "You are a concise assistant."},
                    {"role": "user", "content": "hi"},
                ]
                seen_keys = set()
                first_res = None
                for _ in range(8):
                    res = resolve_and_acquire_session(
                        svc, {}, {}, "openai",
                        messages=msgs_t1, tools=None, kwargs={},
                        lineage_store=svc.lineage_store,
                    )
                    self.assertTrue(res.is_turn1)
                    self.assertEqual(len(res.session_key), 64)
                    seen_keys.add(res.session_key)
                    if first_res is None:
                        first_res = res
                self.assertEqual(len(seen_keys), 8)

                # Post-turn alias registration for client 0
                prompt_t1 = svc.encode_prompt(msgs_t1, None, {})
                asst_msg = {"role": "assistant", "content": "Hello! How can I help?"}
                record_turn_lineage(
                    svc, {}, first_res,
                    messages=msgs_t1, tools=None, kwargs={},
                    prompt_tokens=prompt_t1,
                    generated_tokens=[10, 11, 12],
                    assistant_message=asst_msg,
                    lineage_store=svc.lineage_store,
                )

                # Simulate server restart: brand new ResponseLineageStore pointing to same SQLite WAL
                svc.lineage_store.close()
                svc2, _ = self._make_svc(tmp)
                msgs_t2 = msgs_t1 + [asst_msg, {"role": "user", "content": "Tell me more"}]
                res2 = resolve_and_acquire_session(
                    svc2, {}, {}, "openai",
                    messages=msgs_t2, tools=None, kwargs={},
                    lineage_store=svc2.lineage_store,
                )
                self.assertEqual(res2.source, "hash_v2_alias")
                self.assertEqual(res2.session_key, first_res.session_key)

                # Different tenant must NOT hit the alias
                res_other = resolve_and_acquire_session(
                    svc2, {"X-Tenant-Id": "tenant-b"}, {}, "openai",
                    messages=msgs_t2, tools=None, kwargs={},
                    lineage_store=svc2.lineage_store,
                )
                self.assertNotEqual(res_other.session_key, first_res.session_key)
                svc2.lineage_store.close()

    def test_unified_endpoints_openai_responses_lineage_and_anthropic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tok = ByteTokenizer()
            eng = FakeEngine()
            eng.batch = 2
            eng.slot_order = [0, 1]
            eng.slot_group = [0, 0]
            eng.slot_groups = 1
            eng.slot_gs = 0
            eng.slot_q = [queue.Queue(), queue.Queue()]
            eng.slot_busy = [False, False]
            eng.slot_claims = set()
            eng.slot_releasing = set()
            eng._orphan_seen = {}
            eng.slot_held = [[], []]
            eng.slot_held_crc = [None, None]
            eng.slot_used = [0.0, 0.0]
            eng.slot_live = [None, None]
            eng.slot_cv = threading.Condition()
            eng.ctl = threading.Lock()
            eng.wlock = threading.Lock()
            eng.ctl_epoch = 0
            eng.waiting = 0
            eng.admitting = 0
            eng.wait_lens = []
            eng.arrivals = []
            eng.nvme_lines = queue.Queue()
            eng._nvme_cmd_lock = threading.Lock()
            eng.gen = 1
            eng.last = None
            eng.progress = None
            eng.log = None
            eng._ctl_erred = False
            eng._ctl_mode = None
            eng._ctl_result = None
            eng._yielded = None
            eng.session_leases = SessionLeaseRegistry(cache_dir=tmp)
            sent_wire: list[str] = []

            class _BatchProc(FakeProc):
                def write(self_p, s):
                    self_p.sent.append(s)
                    line = s.strip()
                    sent_wire.append(line)
                    if line == "NVME_CACHE_STATUS":
                        eng.nvme_lines.put("NVME_CACHE_STATUS ram_slots=0 ram_bytes=0 ram_cap=4096 evictions=0 evicted_keys=none\n")
                    elif line.startswith(("NVME_HYDRATE_START ", "NVME_CLONE_BASE ")):
                        eng.nvme_lines.put("MISS\n")
                    elif line.startswith("BGEN "):
                        parts = line.split()
                        slot = int(parts[1])
                        tok_id = tok.encode("ok")[0]
                        eng.lines.put("DONE 1 10 1.0 1.0 stop 0 0 0\n")
                        eng.lines.put(f"BADM {slot} 1\n")
                        eng.slot_q[slot].put(f"BT {slot} {tok_id}\n")
                        eng.slot_q[slot].put(f"BDONE {slot} 1 stop\n")

            eng.proc = _BatchProc(eng)
            tpl = ChatTemplate(Path(__file__).parent / "chat_template.jinja")
            svc = Service(eng, tok, tpl, model_name="qwen-test")
            svc.nvme_reaper.root_dir = tmp
            svc.lineage_store = ResponseLineageStore(root_dir=tmp)

            with mock.patch.dict(
                os.environ,
                {
                    "STRATA_UNIFIED_SESSION_LEASE": "1",
                    "STRATA_NVME_PERSIST": "1",
                    "STRATA_PARALLEL_SOLO": "0",
                },
            ):
                httpd = serve(svc, port=0)
                base = f"http://127.0.0.1:{httpd.server_address[1]}"
                try:
                    def post(path: str, payload: dict, headers: dict | None = None) -> dict:
                        hdrs = {"Content-Type": "application/json", **(headers or {})}
                        req = urllib.request.Request(
                            base + path,
                            data=json.dumps(payload).encode("utf-8"),
                            headers=hdrs,
                            method="POST",
                        )
                        with urllib.request.urlopen(req, timeout=10) as resp:
                            return json.loads(resp.read().decode("utf-8"))

                    # 1. /v1/responses Turn 1 -> persists response_id -> Turn 2 via previous_response_id
                    r1 = post("/v1/responses", {"model": "qwen-test", "instructions": "Be brief", "input": "Hello"})
                    resp_id = r1["id"]
                    row1 = svc.lineage_store.get_response(resp_id)
                    self.assertIsNotNone(row1)

                    r2 = post(
                        "/v1/responses",
                        {"model": "qwen-test", "previous_response_id": resp_id, "input": "Follow up"},
                    )
                    self.assertEqual(r2["previous_response_id"], resp_id)
                    row2 = svc.lineage_store.get_response(r2["id"])
                    self.assertIsNotNone(row2)
                    self.assertEqual(row2["session_key"], row1["session_key"])

                    # 2. /v1/messages parses _session_<uuid> from metadata.user_id & acquires lease
                    a_res = post(
                        "/v1/messages",
                        {
                            "model": "qwen-test",
                            "max_tokens": 16,
                            "messages": [{"role": "user", "content": "hi"}],
                            "metadata": {"user_id": "user_abc_account_1_session_550e8400-e29b-41d4-a716-446655440000"},
                        },
                    )
                    self.assertEqual(a_res["type"], "message")
                    expected_anth_key = normalize_nvme_key("session_550e8400-e29b-41d4-a716-446655440000")
                    self.assertIn(expected_anth_key, svc.session_leases.active_nvme_keys())

                    # 3. /v1/chat/completions acquires lease cleanly & passes nvme_key= on wire
                    o_res = post(
                        "/v1/chat/completions",
                        {"model": "qwen-test", "messages": [{"role": "user", "content": "hi"}]},
                        headers={"X-Strata-Session-Id": "openai-sess-42"},
                    )
                    self.assertIn("choices", o_res)
                    o_key = normalize_nvme_key("openai-sess-42")
                    self.assertIn(o_key, svc.session_leases.active_nvme_keys())
                    self.assertTrue(any(f"nvme_key={o_key}" in w for w in sent_wire))
                finally:
                    httpd.shutdown()
                    httpd.server_close()
                    svc.lineage_store.close()

    def test_base_prefix_clone_canonical_tools_and_singleflight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tok = ByteTokenizer()
            eng = FakeEngine()
            tpl = ChatTemplate(Path(__file__).parent / "chat_template.jinja")
            svc = Service(eng, tok, tpl, model_name="qwen-test")
            svc.nvme_reaper.root_dir = tmp
            svc.lineage_store = ResponseLineageStore(root_dir=tmp)

            tools_a = [
                {"name": "zeta", "description": "z", "parameters": {"type": "object", "properties": {}}},
                {"name": "alpha", "description": "a", "parameters": {"type": "object", "properties": {}}},
            ]
            tools_b = list(reversed(tools_a))
            sys_text = "Repo rules: " + ("x" * 2400)
            msgs = [{"role": "system", "content": sys_text}, {"role": "user", "content": "Explain module A."}]

            with mock.patch.dict(
                os.environ,
                {
                    "STRATA_BASE_PREFIX_CLONE": "1",
                    "STRATA_BASE_MIN_TOKENS": "2048",
                    "STRATA_CANONICAL_TOOLS": "1",
                    "STRATA_NVME_PERSIST": "1",
                },
            ):
                ct_a = canonicalize_tools(tools_a)
                ct_b = canonicalize_tools(tools_b)
                self.assertEqual([t["name"] for t in ct_a], ["alpha", "zeta"])
                self.assertEqual(ct_a, ct_b)

                ids_a = svc.encode_prompt(msgs, ct_a, {})
                ids_b = svc.encode_prompt(msgs, ct_b, {})
                self.assertEqual(ids_a, ids_b)

                binfo_a = extract_base_prefix(svc, {}, msgs, ct_a, {}, ids_a, "openai")
                binfo_b = extract_base_prefix(svc, {}, msgs, ct_b, {}, ids_b, "openai")
                self.assertIsNotNone(binfo_a)
                self.assertEqual(binfo_a.base_key, binfo_b.base_key)
                self.assertGreaterEqual(binfo_a.root_len, 2048)
                self.assertEqual(ids_a[: binfo_a.root_len], binfo_a.root_ids)

                # Gate rejects when prompt has no user suffix beyond root_len
                self.assertIsNone(extract_base_prefix(svc, {}, msgs, ct_a, {}, binfo_a.root_ids, "openai"))

                # Gate fails closed on BPE prefix mismatch
                corrupted = list(ids_a)
                corrupted[10] ^= 1
                self.assertIsNone(extract_base_prefix(svc, {}, msgs, ct_a, {}, corrupted, "openai"))

                # Singleflight guard prevents concurrent duplicate base_save_key
                sf = BasePrefixSingleflight()
                self.assertTrue(sf.try_acquire(binfo_a.base_key))
                self.assertFalse(sf.try_acquire(binfo_a.base_key))
                sf.release(binfo_a.base_key)
                self.assertTrue(sf.try_acquire(binfo_a.base_key))

                # Anthropic cache_control breakpoint extraction
                anth_req = {
                    "system": "System instructions",
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "Static repo context " + ("y" * 2400), "cache_control": {"type": "ephemeral"}}]},
                        {"role": "user", "content": "Actual question"},
                    ],
                }
                anth_msgs = [
                    {"role": "system", "content": "System instructions"},
                    {"role": "user", "content": "Static repo context " + ("y" * 2400)},
                    {"role": "user", "content": "Actual question"},
                ]
                anth_ids = svc.encode_prompt(anth_msgs, None, {})
                anth_base = extract_base_prefix(svc, anth_req, anth_msgs, None, {}, anth_ids, "anthropic")
                self.assertIsNotNone(anth_base)
                self.assertGreaterEqual(anth_base.root_len, 2048)
                self.assertLess(anth_base.root_len, len(anth_ids))
            svc.lineage_store.close()

    def test_nvme_clone_base_and_badmit_ipc_emission(self) -> None:
        eng = StrataEngine.__new__(StrataEngine)
        eng.batch = 2
        eng.slot_busy = [False, False]
        eng.slot_held = [[], []]
        eng.slot_used = [0.0, 0.0]
        eng.slot_group = [0, 0]
        eng.slot_groups = 1
        eng.slot_order = [0, 1]
        eng.slot_q = [queue.Queue(), queue.Queue()]
        eng.slot_live = [None, None]
        eng.slot_claims = set()
        eng.slot_releasing = set()
        eng.slot_cv = threading.Condition()
        eng.ctl = threading.Lock()
        eng.wlock = threading.Lock()
        eng.ctl_epoch = 0
        eng.waiting = 0
        eng.arrivals = []
        eng.wait_lens = []
        eng.gen = 1
        eng.ended = False
        eng.lines = queue.Queue()
        eng.nvme_lines = queue.Queue()
        eng._nvme_cmd_lock = threading.Lock()
        eng.session_leases = SessionLeaseRegistry()
        eng.alive = lambda: True

        skey = _hex_key("clone-sess")
        bkey = _hex_key("base-root")
        cmds: list[str] = []

        def fake_send(cmd: str) -> None:
            cmds.append(cmd)
            if cmd.startswith("NVME_CLONE_BASE "):
                req_id = cmd.split()[1]
                eng.nvme_lines.put(f"QUEUED {req_id}\n")
            elif cmd.startswith("NVME_HYDRATE_POLL "):
                eng.nvme_lines.put("READY 2048\n")

        eng._send = fake_send
        st, toks = eng.nvme_pre_admit_hydrate(skey, base_key=bkey, base_len=2048, is_base_clone=True)
        self.assertEqual((st, toks), ("READY", 2048))
        self.assertTrue(any(c.startswith("NVME_CLONE_BASE ") and f"{skey} {bkey} expect_len=2048" in c for c in cmds))

        # Fail closed on FAILED reply
        def fake_send_fail(cmd: str) -> None:
            if cmd.startswith("NVME_HYDRATE_START "):
                eng.nvme_lines.put(f"QUEUED {cmd.split()[1]}\n")
            elif cmd.startswith("NVME_HYDRATE_POLL "):
                eng.nvme_lines.put("FAILED corrupt_crc\n")

        eng._send = fake_send_fail
        st2, toks2 = eng.nvme_pre_admit_hydrate(skey)
        self.assertEqual((st2, toks2), ("FAILED", 0))

        # Verify _nvme_ipc_opts formatting for BADMIT
        c1 = threading.Event()
        setattr(c1, "_strata_nvme_key", skey)
        setattr(c1, "_strata_base_save_key", bkey)
        setattr(c1, "_strata_base_save_len", 2048)
        with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "1"}):
            opts_cold = eng._nvme_ipc_opts(c1, is_badmit=True, include_base_save=True)
            self.assertIn(f"nvme_key={skey}", opts_cold)
            self.assertIn("allow_nvme=0", opts_cold)
            self.assertIn(f"base_save_key={bkey} base_save_len=2048", opts_cold)
        with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "0"}):
            self.assertEqual(eng._nvme_ipc_opts(c1, is_badmit=True, include_base_save=True), "")

    def test_base_prefix_cache_hits_under_5ms_with_single_encode_and_vram_isolation(self) -> None:
        clear_router_caches()
        with tempfile.TemporaryDirectory() as tmp:
            tok = ByteTokenizer()
            encode_calls = {"n": 0}
            orig_encode = tok.encode

            def counting_encode(*args, **kwargs):
                encode_calls["n"] += 1
                return orig_encode(*args, **kwargs)

            tok.encode = counting_encode
            eng = FakeEngine()
            eng.batch = 2
            eng.slot_busy = [False, False]
            eng.slot_held = [[], []]
            eng.slot_used = [0.0, 0.0]
            eng.slot_group = [0, 0]
            eng.slot_groups = 1
            eng.slot_order = [0, 1]
            eng.slot_q = [queue.Queue(), queue.Queue()]
            eng.slot_live = [None, None]
            eng.slot_claims = set()
            eng.slot_releasing = set()
            eng.slot_cv = threading.Condition()
            eng.ctl = threading.Lock()
            eng.wlock = threading.Lock()
            eng.nvme_lines = queue.Queue()
            eng._nvme_cmd_lock = threading.Lock()
            eng.TURN_ID = 248045
            eng.session_leases = SessionLeaseRegistry(cache_dir=tmp)
            eng.alive = lambda: True

            tpl = ChatTemplate(Path(__file__).parent / "chat_template.jinja")
            svc = Service(eng, tok, tpl, model_name="qwen-test")
            svc.nvme_reaper.root_dir = tmp
            svc.lineage_store = ResponseLineageStore(root_dir=tmp)

            # Verify PromptEncoder path is used when svc.prompts exists (0 raw tok.encode calls)
            prompts_calls = {"n": 0}

            class _FakePrompts:
                def encode(self_p, text, plain=(), store=True):
                    prompts_calls["n"] += 1
                    return orig_encode(text, parse_special=True)

            svc.prompts = _FakePrompts()

            tools = [{"name": "alpha", "description": "a", "parameters": {"type": "object", "properties": {}}}]
            sys_text = "Repo rules: " + ("x" * 2400)
            msgs1 = [{"role": "system", "content": sys_text}, {"role": "user", "content": "Thread 1"}]
            msgs2 = [{"role": "system", "content": sys_text}, {"role": "user", "content": "Thread 2"}]
            full1 = orig_encode(tpl.render(msgs1, tools=tools), parse_special=True)
            full2 = orig_encode(tpl.render(msgs2, tools=tools), parse_special=True)

            with mock.patch.dict(
                os.environ,
                {
                    "STRATA_BASE_PREFIX_CLONE": "1",
                    "STRATA_BASE_MIN_TOKENS": "2048",
                    "STRATA_CANONICAL_TOOLS": "1",
                    "STRATA_NVME_PERSIST": "1",
                },
            ):
                encode_calls["n"] = 0
                base1 = extract_base_prefix(svc, {}, msgs1, tools, {}, full1, "openai")
                self.assertIsNotNone(base1)
                self.assertEqual(encode_calls["n"], 0)
                self.assertEqual(prompts_calls["n"], 1)

                # Repeated calls with identical system+tools hit _BASE_PREFIX_CACHE in < 5ms with 0 extra encodes
                t0 = time.perf_counter()
                for _ in range(8):
                    base2 = extract_base_prefix(svc, {}, msgs2, tools, {}, full2, "openai")
                    self.assertIsNotNone(base2)
                    self.assertEqual(base2.base_key, base1.base_key)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertLess(elapsed_ms, 5.0)
                self.assertEqual(encode_calls["n"], 0)
                self.assertEqual(prompts_calls["n"], 1)

                # Verify _pre_admit_nvme VRAM short-circuit for exact owning session_key vs cross-session isolation
                skey_owner = _hex_key("owner-sess")
                skey_other = _hex_key("other-sess")
                eng.session_leases.acquire("owner-sess", slot=0, held_count=len(full1), token_ids=full1, session_key=skey_owner)
                eng.slot_held[0] = list(full1)

                nvme_cmds: list[str] = []

                def fake_send(cmd: str) -> None:
                    nvme_cmds.append(cmd)
                    if cmd == "NVME_CACHE_STATUS":
                        eng.nvme_lines.put("NVME_CACHE_STATUS ram_slots=0 ram_bytes=0 ram_cap=4096 evictions=0 evicted_keys=none\n")
                    elif cmd.startswith(("NVME_HYDRATE_START ", "NVME_CLONE_BASE ")):
                        req_id = cmd.split()[1]
                        if cmd.startswith("NVME_CLONE_BASE "):
                            eng.nvme_lines.put(f"QUEUED {req_id}\n")
                        else:
                            eng.nvme_lines.put("MISS\n")
                    elif cmd.startswith("NVME_HYDRATE_POLL "):
                        eng.nvme_lines.put(f"READY {base1.root_len}\n")

                eng._send = fake_send

                # Exact owner hits VRAM slot 0 -> 0 NVMe commands sent (no NVME_CACHE_STATUS)
                c_owner = threading.Event()
                setattr(c_owner, "_strata_session_id", "owner-sess")
                setattr(c_owner, "_strata_nvme_key", skey_owner)
                setattr(c_owner, "_strata_base_key", base1.base_key)
                setattr(c_owner, "_strata_base_len", base1.root_len)
                eng._pre_admit_nvme(full1 + [99], c_owner)
                self.assertEqual(nvme_cmds, [])

                # Different Turn-1 session NEVER reuses slot 0's VRAM; sends NVME_CLONE_BASE directly
                c_other = threading.Event()
                setattr(c_other, "_strata_session_id", "other-sess")
                setattr(c_other, "_strata_nvme_key", skey_other)
                setattr(c_other, "_strata_base_key", base1.base_key)
                setattr(c_other, "_strata_base_len", base1.root_len)
                setattr(c_other, "_strata_is_turn1", True)
                eng._pre_admit_nvme(full2, c_other)
                self.assertTrue(any(c.startswith(f"NVME_CLONE_BASE ") and f"{skey_other} {base1.base_key}" in c for c in nvme_cmds))
                self.assertEqual(getattr(c_other, "_strata_nvme_hydrated_tokens", 0), base1.root_len)
            svc.lineage_store.close()


if __name__ == "__main__":
    unittest.main()
