"""Unit tests for NVMe v2 persistence routing, 7-day TTL/watermark reaper, unified session router, and base-prefix cloning."""
from __future__ import annotations

import array
try:
    import fcntl
except ImportError:  # Windows CI has no fcntl
    fcntl = None  # type: ignore[assignment]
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

    @unittest.skipIf(fcntl is None, "fcntl unavailable on Windows")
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

    def test_512k_and_1m_token_header_roundtrip_without_elision(self) -> None:
        self.assertEqual(nvme_session_streamer.HEADER_SIZE, 8 * 1024 * 1024)
        self.assertEqual(nvme_session_streamer.HEADER_SIZE % nvme_session_streamer.ALIGNMENT, 0)

        tokens_512k = [100000 + (i % 51936) for i in range(524288)]
        tokens_1m = [100000 + (i % 51936) for i in range(1048576)]

        with tempfile.TemporaryDirectory() as tmp:
            # 1) 512K pack_header / unpack_header round-trip
            hdr_512k = nvme_session_streamer.pack_header(
                "s512k", 2 * 1024 * 1024, num_tokens=len(tokens_512k), token_ids=tokens_512k
            )
            self.assertEqual(len(hdr_512k), 8 * 1024 * 1024)
            p512 = os.path.join(tmp, "s512k.bin")
            with open(p512, "wb") as f:
                f.write(hdr_512k)
            meta_512 = nvme_session_streamer.unpack_header(p512)
            self.assertIsNotNone(meta_512)
            self.assertFalse(meta_512.get("token_ids_elided"))
            self.assertEqual(meta_512.get("header_size"), 8 * 1024 * 1024)
            self.assertEqual(meta_512.get("token_ids"), tokens_512k)

            # 2) 1M pack_header / unpack_header round-trip
            hdr_1m = nvme_session_streamer.pack_header(
                "s1m", 2 * 1024 * 1024, num_tokens=len(tokens_1m), token_ids=tokens_1m
            )
            self.assertEqual(len(hdr_1m), 8 * 1024 * 1024)
            p1m = os.path.join(tmp, "s1m.bin")
            with open(p1m, "wb") as f:
                f.write(hdr_1m)
            meta_1m = nvme_session_streamer.unpack_header(p1m)
            self.assertIsNotNone(meta_1m)
            self.assertFalse(meta_1m.get("token_ids_elided"))
            self.assertEqual(len(meta_1m.get("token_ids") or []), 1048576)

            # 3) Full write_session_checkpoint -> read_session_checkpoint round-trip (portable across tmpfs)
            real_open = os.open
            direct_mask = getattr(os, "O_DIRECT", 0) | getattr(os, "O_NOATIME", 0)
            real_lib = nvme_session_streamer._lib

            def portable_open(path, flags, *args, **kwargs):
                return real_open(path, flags & ~direct_mask, *args, **kwargs)

            class _PortableLib:
                def nvme_alloc_aligned(self, size):
                    return real_lib.nvme_alloc_aligned(size)

                def nvme_free_aligned(self, ptr):
                    return real_lib.nvme_free_aligned(ptr)

                def nvme_stream_write_direct(self, path_b, ptr, size, _threads):
                    with open(path_b.decode("utf-8"), "wb") as f:
                        f.write(b"\x00" * size)
                    return 0.001

                def nvme_stream_read_direct(self, path_b, _ptr, _size, _threads):
                    with open(path_b.decode("utf-8"), "rb") as f:
                        f.read(4096)
                    return 0.001

            lib_patch = _PortableLib() if real_lib is not None else None
            with mock.patch.object(nvme_session_streamer, "SESSIONS_DIR", tmp), \
                 mock.patch.object(nvme_session_streamer, "_KNOWN_SESSIONS", None), \
                 mock.patch.object(nvme_session_streamer, "_lib", lib_patch), \
                 mock.patch("serve.nvme_session_streamer.os.open", side_effect=portable_open):
                wres = nvme_session_streamer.write_session_checkpoint(
                    "s512k-rt",
                    payload_buf=None,
                    payload_size=2 * 1024 * 1024,
                    num_tokens=len(tokens_512k),
                    token_ids=tokens_512k,
                )
                self.assertEqual(wres["status"], "ok")
                self.assertEqual(wres["bytes_written"], 10 * 1024 * 1024)
                rres = nvme_session_streamer.read_session_checkpoint("s512k-rt")
                self.assertEqual(rres["status"], "ok")
                rmeta = rres["metadata"]
                self.assertFalse(rmeta.get("token_ids_elided"))
                self.assertEqual(rmeta.get("token_ids"), tokens_512k)

    def test_legacy_2mib_header_backward_compatibility(self) -> None:
        import array
        import hashlib
        import struct

        legacy_hdr_size = 2 * 1024 * 1024
        legacy_payload = 2 * 1024 * 1024
        tids = [11, 22, 33, 44]
        arr = array.array("i", tids)
        raw_tr = arr.tobytes()
        meta = {
            "session_id": "legacy-2m",
            "model": "test",
            "tokens": 4,
            "gdn_bytes": 117669888,
            "qsa_bytes": 0,
            "payload_size": legacy_payload,
            "total_file_size": legacy_hdr_size + legacy_payload + 2 * 1024 * 1024,
            "format": "strata_v2_direct_nvme",
            "token_trailer_offset": legacy_hdr_size + legacy_payload,
            "token_trailer_count": len(tids),
            "token_trailer_dtype": "int32",
            "token_trailer_aligned_bytes": 2 * 1024 * 1024,
            "token_trailer_sha256": hashlib.sha256(raw_tr).hexdigest(),
        }
        meta_json = json.dumps(meta).encode("utf-8")
        buf = bytearray(legacy_hdr_size + legacy_payload + 2 * 1024 * 1024)
        buf[:len(nvme_session_streamer.MAGIC)] = nvme_session_streamer.MAGIC
        buf[12:16] = struct.pack("<I", 1)
        buf[16:20] = struct.pack("<I", len(meta_json))
        buf[20:20 + len(meta_json)] = meta_json
        off = legacy_hdr_size + legacy_payload
        buf[off:off + len(raw_tr)] = raw_tr

        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "legacy.bin")
            with open(p, "wb") as f:
                f.write(buf)
            unpacked = nvme_session_streamer.unpack_header(p)
            self.assertIsNotNone(unpacked)
            self.assertEqual(unpacked.get("token_ids"), tids)
            self.assertEqual(nvme_session_streamer._effective_header_size(unpacked), legacy_hdr_size)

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
                p64_700, _ = self._write_mock_strsess_v2(sess_file, stored_700)

                # 3a) H2 <think>-stripped Turn 2: nvme_seq (700) > len(prompt) (600) with matching prefix64 MUST hydrate
                # (C++ rewinds to turn_at checkpoint; full token_hash64 is NOT enforced on session hydrates).
                c_think_stripped = threading.Event()
                setattr(c_think_stripped, "_strata_session_id", "guard-sess")
                setattr(c_think_stripped, "_strata_nvme_key", skey)
                with mock.patch("serve.server._tokens_hash64", side_effect=AssertionError("must not full-hash session")) as m_h64:
                    eng._pre_admit_nvme(list(range(550)) + [8888] * 50, c_think_stripped)
                    self.assertEqual(m_h64.call_count, 0)
                self.assertTrue(any(c.startswith("NVME_HYDRATE_START ") for c in sent_cmds))
                start_think = next(c for c in sent_cmds if c.startswith("NVME_HYDRATE_START "))
                self.assertIn("prompt_len=600", start_think)
                self.assertIn(f"expect_prefix_hash={p64_700}", start_think)
                self.assertNotIn("expect_hash64=", start_think)
                self.assertEqual(getattr(c_think_stripped, "_strata_nvme_hydrated_tokens", 0), 600)
                sent_cmds.clear()

                # 3b) prefix64 mismatch -> skip hydrate (0 IPC)
                c_bad_pfx = threading.Event()
                setattr(c_bad_pfx, "_strata_session_id", "guard-sess")
                setattr(c_bad_pfx, "_strata_nvme_key", skey)
                eng._pre_admit_nvme([9999] + list(range(1, 750)), c_bad_pfx)
                self.assertEqual(sent_cmds, [])

                # 3c) hdr.seq_len < min_hydrate_tokens (512) -> skip hydrate (0 IPC)
                self._write_mock_strsess_v2(sess_file, list(range(300)))
                c_hdr_short = threading.Event()
                setattr(c_hdr_short, "_strata_session_id", "guard-sess")
                setattr(c_hdr_short, "_strata_nvme_key", skey)
                eng._pre_admit_nvme(list(range(650)), c_hdr_short)
                self.assertEqual(sent_cmds, [])

                # 3d) BaseClone (is_base_clone=True): strict seq_len <= plen + full token_hash64 enforced!
                bkey = _hex_key("guard-base")
                bfile = base_path(tmp, bkey)
                self._write_mock_strsess_v2(bfile, stored_700)
                c_base_too_long = threading.Event()
                setattr(c_base_too_long, "_strata_session_id", "fresh-turn1")
                setattr(c_base_too_long, "_strata_nvme_key", _hex_key("fresh-turn1"))
                setattr(c_base_too_long, "_strata_base_key", bkey)
                setattr(c_base_too_long, "_strata_base_len", 700)
                setattr(c_base_too_long, "_strata_is_turn1", True)
                eng._pre_admit_nvme(list(range(600)), c_base_too_long)
                self.assertEqual(sent_cmds, [])

                stored_600 = list(range(600))
                p64, h64 = self._write_mock_strsess_v2(bfile, stored_600)
                # Mismatch at token 200 (after prefix64) must skip BaseClone
                c_base_bad_h64 = threading.Event()
                setattr(c_base_bad_h64, "_strata_session_id", "fresh-turn1-bad")
                setattr(c_base_bad_h64, "_strata_nvme_key", _hex_key("fresh-turn1-bad"))
                setattr(c_base_bad_h64, "_strata_base_key", bkey)
                setattr(c_base_bad_h64, "_strata_base_len", 600)
                setattr(c_base_bad_h64, "_strata_is_turn1", True)
                mut_650 = list(range(650))
                mut_650[200] = 999999
                eng._pre_admit_nvme(mut_650, c_base_bad_h64)
                self.assertEqual(sent_cmds, [])

                # Exact BaseClone match sends NVME_CLONE_BASE with exact expect_prefix_hash & expect_hash64
                c_base_ok = threading.Event()
                setattr(c_base_ok, "_strata_session_id", "fresh-turn1-ok")
                setattr(c_base_ok, "_strata_nvme_key", _hex_key("fresh-turn1-ok"))
                setattr(c_base_ok, "_strata_base_key", bkey)
                setattr(c_base_ok, "_strata_base_len", 600)
                setattr(c_base_ok, "_strata_is_turn1", True)
                eng._pre_admit_nvme(list(range(650)), c_base_ok)
                self.assertTrue(any(c.startswith("NVME_CLONE_BASE ") for c in sent_cmds))
                clone_cmd = next(c for c in sent_cmds if c.startswith("NVME_CLONE_BASE "))
                self.assertIn("prompt_len=650", clone_cmd)
                self.assertIn(f"expect_prefix_hash={p64}", clone_cmd)
                self.assertIn(f"expect_hash64={h64}", clone_cmd)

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


    def test_h2_fast_hash64_parity_and_400k_prefix64_under_1ms(self) -> None:
        def ref_hash64(data: bytes, seed: int = 0) -> int:
            p1 = 0x9E3779B185EBCA87
            p2 = 0xC2B2AE3D27D4EB4F
            p3 = 0x165667B19E3779F9
            p4 = 0x85EBCA77C2B2AE63
            p5 = 0x27D4EB2F165667C5
            u64 = 0xFFFFFFFFFFFFFFFF

            def rotl(x: int, r: int) -> int:
                return ((x << r) | (x >> (64 - r))) & u64

            def rnd(acc: int, w: int) -> int:
                return (rotl((acc + w * p2) & u64, 31) * p1) & u64

            n = len(data)
            l0 = (seed + p1 + p2) & u64
            l1 = (seed + p2) & u64
            l2 = seed & u64
            l3 = (seed - p1) & u64
            off = 0
            while off + 32 <= n:
                w0, w1, w2, w3 = struct.unpack_from("<4Q", data, off)
                l0, l1, l2, l3 = rnd(l0, w0), rnd(l1, w1), rnd(l2, w2), rnd(l3, w3)
                off += 32
            h = (rotl(l0, 1) + rotl(l1, 7) + rotl(l2, 12) + rotl(l3, 18)) & u64
            for lane in (l0, l1, l2, l3):
                h ^= rnd(0, lane)
                h = (h * p1 + p4) & u64
            h = (h + n) & u64
            while off + 8 <= n:
                (w,) = struct.unpack_from("<Q", data, off)
                h ^= rnd(0, w)
                h = (rotl(h, 27) * p1 + p4) & u64
                off += 8
            while off < n:
                h ^= (data[off] * p5) & u64
                h = (rotl(h, 11) * p1) & u64
                off += 1
            h ^= h >> 33
            h = (h * p2) & u64
            h ^= h >> 29
            h = (h * p3) & u64
            h ^= h >> 32
            return h

        for sz in (0, 1, 3, 4, 7, 8, 15, 31, 32, 33, 63, 64, 127, 256, 513):
            payload = bytes((i * 131 + 17) & 0xFF for i in range(sz))
            for seed in (0, 1, 0x434F4E4649473031):
                self.assertEqual(session_hash64(payload, seed), ref_hash64(payload, seed))

        arr_toks = array.array("i", range(513))
        list_toks = list(arr_toks)
        self.assertEqual(tokens_hash64(arr_toks), tokens_hash64(list_toks))
        self.assertEqual(tokens_hash64(list_toks), ref_hash64(arr_toks.tobytes(), 0))
        self.assertEqual(tokens_prefix64_hash64(list_toks), ref_hash64(arr_toks[:64].tobytes(), 0))

        prompt_400k = list(range(400_000))
        t0 = time.perf_counter()
        p64 = tokens_prefix64_hash64(prompt_400k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(p64, tokens_prefix64_hash64(prompt_400k[:64]))
        self.assertLess(elapsed_ms, 1.0)

    def test_h3_hash_v2_lineage_o_completion_tokens_and_async_sqlite(self) -> None:
        clear_router_caches()
        with tempfile.TemporaryDirectory() as tmp:
            svc, _eng = self._make_svc(tmp)
            tok = svc.tok
            # Construct a 200K-token prompt without running slow Jinja over 200K chars in test setup:
            big_user = "U" * 200_000
            msgs_t1 = [
                {"role": "system", "content": "You are a precise coding assistant."},
                {"role": "user", "content": big_user},
            ]
            tools = [{"name": "read_file", "description": "Read file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]
            prompt_t1 = svc.encode_prompt(msgs_t1, tools, {})
            self.assertGreater(len(prompt_t1), 200_000)

            asst_msg = {
                "role": "assistant",
                "reasoning_content": "Let me inspect main.py carefully.",
                "content": "I will read main.py now.",
                "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "main.py"}}}],
            }

            with mock.patch.dict(os.environ, {"STRATA_SESSION_HASH_V2": "1", "STRATA_UNIFIED_SESSION_LEASE": "1"}):
                res1 = resolve_and_acquire_session(
                    svc, {}, {}, "openai",
                    messages=msgs_t1, tools=tools, kwargs={},
                    lineage_store=svc.lineage_store,
                )
                self.assertTrue(res1.is_turn1)

                # Warm dummy gen-prompt suffix cache once, then assert O(completion_tokens) encode sizes
                encode_lengths: list[int] = []
                orig_encode = tok.encode

                def spy_encode(text, *args, **kwargs):
                    encode_lengths.append(len(text))
                    return orig_encode(text, *args, **kwargs)

                tok.encode = spy_encode
                t0 = time.perf_counter()
                record_turn_lineage(
                    svc, {}, res1,
                    messages=msgs_t1, tools=tools, kwargs={},
                    prompt_tokens=prompt_t1,
                    generated_tokens=[42, 43, 44],
                    assistant_message=asst_msg,
                    response_id="resp_fast_1",
                    lineage_store=svc.lineage_store,
                    reaper=svc.nvme_reaper,
                )
                lineage_ms = (time.perf_counter() - t0) * 1000.0
                tok.encode = orig_encode

                # Zero 200K re-encodes: every encoded string in record_turn_lineage is O(completion_tokens) (< 1024 chars)
                self.assertTrue(all(n < 1024 for n in encode_lengths), f"unexpected full re-encode: {encode_lengths}")
                self.assertLess(lineage_ms, 50.0)

                # Immediate write-through hit BEFORE SQLite background flush completes
                self.assertIsNotNone(svc.lineage_store.get_response("resp_fast_1"))

                # Both full assistant message AND <think>-stripped assistant message MUST hit hash_v2_alias
                msgs_t2_full = msgs_t1 + [asst_msg, {"role": "user", "content": "Next step"}]
                stripped_asst = {k: v for k, v in asst_msg.items() if k != "reasoning_content"}
                msgs_t2_stripped = msgs_t1 + [stripped_asst, {"role": "user", "content": "Next step"}]

                r2_full = resolve_and_acquire_session(
                    svc, {}, {}, "openai",
                    messages=msgs_t2_full, tools=tools, kwargs={},
                    lineage_store=svc.lineage_store,
                )
                r2_stripped = resolve_and_acquire_session(
                    svc, {}, {}, "openai",
                    messages=msgs_t2_stripped, tools=tools, kwargs={},
                    lineage_store=svc.lineage_store,
                )
                self.assertEqual(r2_full.source, "hash_v2_alias")
                self.assertEqual(r2_stripped.source, "hash_v2_alias")
                self.assertEqual(r2_full.session_key, res1.session_key)
                self.assertEqual(r2_stripped.session_key, res1.session_key)

                # Drain background SQLite worker via close() and verify disk persistence on fresh store
                svc.lineage_store.close()
                fresh_store = ResponseLineageStore(root_dir=tmp)
                try:
                    self.assertIsNotNone(fresh_store.get_response("resp_fast_1"))
                    r2_disk = resolve_and_acquire_session(
                        svc, {}, {}, "openai",
                        messages=msgs_t2_stripped, tools=tools, kwargs={},
                        lineage_store=fresh_store,
                    )
                    self.assertEqual(r2_disk.source, "hash_v2_alias")
                    self.assertEqual(r2_disk.session_key, res1.session_key)
                finally:
                    fresh_store.close()

    def test_h3_push_nvme_hydrate_done_and_prehydrate_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tok = ByteTokenizer()
            eng = StrataEngine.__new__(StrataEngine)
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
            eng.lines = queue.Queue()
            eng.nvme_lines = queue.Queue()
            eng._nvme_cmd_lock = threading.Lock()
            eng.TURN_ID = 248045
            eng.gen = 1
            eng.ended = False
            eng.last = {}
            eng.progress = None
            eng.progress_ms = 0
            eng.reused = 0
            eng.log = None
            eng.PARALLEL_STICKY_S = 0
            eng.YIELDS_MAX = 0
            eng._ctl_erred = False
            eng._ctl_mode = None
            eng._ctl_result = None
            eng._yielded = None
            eng.session_leases = SessionLeaseRegistry(cache_dir=tmp)
            eng.max_context = 32768
            eng.vision = None
            eng.nvme_reaper = NvmeReaper(root_dir=tmp)
            eng.alive = lambda: not eng.ended
            eng.load = lambda: None
            eng.sampling_keys = lambda _s: ""
            eng.pen_from_key = lambda _o, _l: ""

            # 1) Verify _pump dispatches NVME_HYDRATE_DONE directly to waiter Event without touching nvme_lines
            ev, slot_res = eng._register_nvme_hydrate_waiter("reqpush1")
            eng.proc = SimpleNamespace(
                stdout=iter(["NVME_HYDRATE_DONE reqpush1 READY 4096\n", "T 7\n"]),
                poll=lambda: None,
                stdin=io.StringIO(),
            )
            eng._pump()
            eng.ended = False
            self.assertTrue(ev.is_set())
            self.assertEqual(slot_res, [("READY", 4096)])
            # Drain EOF None from queues; assert NVME_HYDRATE_DONE never entered nvme_lines
            nvme_items = []
            while not eng.nvme_lines.empty():
                x = eng.nvme_lines.get_nowait()
                if x is not None:
                    nvme_items.append(x)
            self.assertEqual(nvme_items, [])
            while not eng.lines.empty():
                eng.lines.get_nowait()
            eng._pop_nvme_hydrate_waiter("reqpush1")

            # 2) Verify STRATA_NVME_PREHYDRATE_OVERLAP=1 + STRATA_NVME_HYDRATE_PUSH=1 launches NVME_HYDRATE_START
            # BEFORE svc.prepare() and sends ZERO NVME_HYDRATE_POLL commands!
            tpl = ChatTemplate(Path(__file__).parent / "chat_template.jinja")
            svc = Service(eng, tok, tpl, model_name="qwen-test")
            svc.nvme_reaper.root_dir = tmp
            svc.lineage_store = ResponseLineageStore(root_dir=tmp)

            msgs = [
                {"role": "system", "content": "Sys " + ("a" * 600)},
                {"role": "user", "content": "User " + ("b" * 600)},
                {"role": "assistant", "content": "Asst"},
                {"role": "user", "content": "Turn 2 question"},
            ]
            expected_ids = svc.encode_prompt(msgs, None, {})
            sid = "overlap-explicit-sid"
            skey = normalize_nvme_key(sid)
            TestNvmePersistAndPreAdmit._write_mock_strsess_v2(session_path(tmp, skey), expected_ids[:800])

            events_order: list[str] = []
            nvme_sent: list[str] = []

            def fake_send(cmd: str) -> None:
                nvme_sent.append(cmd)
                if cmd.startswith("NVME_HYDRATE_START "):
                    events_order.append("hydrate_start")
                    rid = cmd.split()[1]
                    eng.nvme_lines.put(f"QUEUED {rid}\n")
                    threading.Timer(0.005, lambda: eng._dispatch_nvme_hydrate_done(f"NVME_HYDRATE_DONE {rid} READY 800")).start()
                elif cmd.startswith("NVME_HYDRATE_POLL "):
                    events_order.append("hydrate_poll")
                    eng.nvme_lines.put("READY 800\n")

            eng._send = fake_send
            orig_prepare = svc.prepare

            def spy_prepare(*args, **kwargs):
                events_order.append("svc_prepare")
                return orig_prepare(*args, **kwargs)

            svc.prepare = spy_prepare

            def fake_gen_batched(ids_in, max_new, sampling, cancel, embeddings=None):
                eng._pre_admit_nvme(list(ids_in), cancel)
                events_order.append(f"hydrated={getattr(cancel, '_strata_nvme_hydrated_tokens', 0)}")
                eng.last = {"prompt": len(ids_in), "tokens": 1, "prefill_ms": 1.0, "decode_ms": 1.0, "finish": "stop", "reused": 800}
                yield tok.encode("!")[0]

            eng.generate_batched = fake_gen_batched
            eng.batch = 2

            with mock.patch.dict(
                os.environ,
                {
                    "STRATA_NVME_PERSIST": "1",
                    "STRATA_UNIFIED_SESSION_LEASE": "1",
                    "STRATA_NVME_PREHYDRATE_OVERLAP": "1",
                    "STRATA_NVME_HYDRATE_PUSH": "1",
                },
            ):
                httpd = serve(svc, port=0)
                base = f"http://127.0.0.1:{httpd.server_address[1]}"
                try:
                    req = urllib.request.Request(
                        base + "/v1/chat/completions",
                        data=json.dumps({"model": "qwen-test", "messages": msgs, "max_tokens": 4}).encode("utf-8"),
                        headers={"Content-Type": "application/json", "X-Strata-Session-Id": sid},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                    self.assertIn("choices", body)
                finally:
                    httpd.shutdown()
                    httpd.server_close()

            self.assertEqual(events_order[:3], ["hydrate_start", "svc_prepare", "hydrated=800"])
            self.assertFalse(any(c.startswith("NVME_HYDRATE_POLL ") for c in nvme_sent))
            svc.lineage_store.close()

    def test_h3_sse_done_flush_canonical_tools_dedup_and_nvme_lease_eviction(self) -> None:
        # 1) SessionLeaseRegistry.cleanup_expired() evicts expired "nvme" entries from leases & _key_to_sid
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "1"}):
                reg = SessionLeaseRegistry(cache_dir=tmp)
                skey = _hex_key("evict-me")
                reg.acquire("evict-me", slot=0, held_count=1024, token_ids=[1, 2, 3], session_key=skey)
                reg.demote_to_nvme("evict-me")
                self.assertIn("evict-me", reg.leases)
                self.assertEqual(reg.leases["evict-me"]["token_ids"], [])
                reg.leases["evict-me"]["expires_at"] = time.time() - 1.0
                cleaned = reg.cleanup_expired()
                self.assertEqual(cleaned, 1)
                self.assertNotIn("evict-me", reg.leases)
                self.assertNotIn(skey, reg._key_to_sid)

            # 2) SSE [DONE] flushes wfile BEFORE _record_turn_lineage, and _canonicalize_tools runs ONCE
            from serve.server import MockEngine
            tok = ByteTokenizer()
            eng = MockEngine(tok, ["</think>\nok"])
            tpl = ChatTemplate(Path(__file__).parent / "chat_template.jinja")
            svc = Service(eng, tok, tpl, model_name="qwen-test")
            svc.nvme_reaper.root_dir = tmp
            svc.lineage_store = ResponseLineageStore(root_dir=tmp)

            order: list[str] = []
            canon_calls = {"n": 0}
            orig_canon = canonicalize_tools

            def spy_canon(tools):
                canon_calls["n"] += 1
                return orig_canon(tools)

            orig_lineage = record_turn_lineage
            lineage_entered = threading.Event()
            lineage_release = threading.Event()

            def spy_lineage(*args, **kwargs):
                lineage_entered.set()
                lineage_release.wait(timeout=3.0)
                order.append("record_turn_lineage_done")
                return orig_lineage(*args, **kwargs)

            with (
                mock.patch("serve.server._canonicalize_tools", side_effect=spy_canon),
                mock.patch("serve.server._record_turn_lineage", side_effect=spy_lineage),
                mock.patch.dict(
                    os.environ,
                    {
                        "STRATA_UNIFIED_SESSION_LEASE": "1",
                        "STRATA_CANONICAL_TOOLS": "1",
                    },
                ),
            ):
                httpd = serve(svc, port=0)
                base = f"http://127.0.0.1:{httpd.server_address[1]}"
                try:
                    req = urllib.request.Request(
                        base + "/v1/chat/completions",
                        data=json.dumps(
                            {
                                "model": "qwen-test",
                                "stream": True,
                                "messages": [{"role": "user", "content": "hi"}],
                                "tools": [{"type": "function", "function": {"name": "t1", "parameters": {"type": "object"}}}],
                                "max_tokens": 4,
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json", "X-Strata-Session-Id": "sse-flush-sid"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        for raw_ln in resp:
                            if raw_ln.strip() == b"data: [DONE]":
                                # Client received flushed [DONE] BEFORE _record_turn_lineage was allowed to finish!
                                order.append("client_saw_done")
                                lineage_release.set()
                                break
                    lineage_release.set()
                    for _ in range(50):
                        if "record_turn_lineage_done" in order:
                            break
                        time.sleep(0.005)
                finally:
                    lineage_release.set()
                    httpd.shutdown()
                    httpd.server_close()

            self.assertEqual(canon_calls["n"], 1)
            self.assertEqual(order, ["client_saw_done", "record_turn_lineage_done"])
            svc.lineage_store.close()

    def test_h4_explicit_session_id_is_turn1_and_early_singleflight_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc, tok = self._make_svc(tmp)
            with mock.patch.dict(os.environ, {"STRATA_UNIFIED_SESSION_LEASE": "1", "STRATA_BASE_PREFIX_CLONE": "1"}):
                # Explicit header on Turn 1 (no assistant message) MUST set is_turn1=True
                r_t1 = resolve_and_acquire_session(
                    svc,
                    {"X-Strata-Session-Id": "explicit-c1"},
                    {},
                    "openai",
                    messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "u1"}],
                    tools=None,
                    kwargs={},
                    lineage_store=svc.lineage_store,
                )
                self.assertTrue(r_t1.is_turn1)
                self.assertEqual(r_t1.session_id, "explicit-c1")

                # Explicit header on Turn 2 (assistant message present) sets is_turn1=False
                r_t2 = resolve_and_acquire_session(
                    svc,
                    {"X-Strata-Session-Id": "explicit-c1"},
                    {},
                    "openai",
                    messages=[
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "u1"},
                        {"role": "assistant", "content": "a1"},
                        {"role": "user", "content": "u2"},
                    ],
                    tools=None,
                    kwargs={},
                    lineage_store=svc.lineage_store,
                )
                self.assertFalse(r_t2.is_turn1)

            # Verify BasePrefixSingleflight is released right at first token / BADM BEFORE decode completes!
            eng = StrataEngine.__new__(StrataEngine)
            eng.wlock = threading.Lock()
            eng.lines = queue.Queue()
            eng.nvme_lines = queue.Queue()
            eng._nvme_cmd_lock = threading.Lock()
            eng.TURN_ID = 248045
            eng.silence_s = 0.0
            eng.can_stop = False
            eng.closing = False
            eng.ended = False
            eng.last = {}
            eng.progress = None
            eng.progress_ms = 0
            eng.reused = 0
            eng.prefill_tok_s_mean = None
            eng.session_leases = SessionLeaseRegistry(cache_dir=tmp)
            eng.nvme_reaper = NvmeReaper(root_dir=tmp)
            eng.base_singleflight = BasePrefixSingleflight()
            eng.alive = lambda: True
            eng.sampling_keys = lambda _s: ""
            eng._raise_if_closed_under = lambda _f, _c: None
            eng._send = lambda cmd: eng.nvme_lines.put("MISS\n")
            eng.proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(), poll=lambda: None)

            bkey = _hex_key("early-release-base")
            cancel = threading.Event()
            setattr(cancel, "_strata_session_id", "pioneer-1")
            setattr(cancel, "_strata_nvme_key", _hex_key("pioneer-1"))
            setattr(cancel, "_strata_base_key", bkey)
            setattr(cancel, "_strata_base_len", 600)
            setattr(cancel, "_strata_is_turn1", True)

            eng.lines.put("T 101\n")
            with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "1", "STRATA_BASE_PREFIX_CLONE": "1"}):
                gen = eng.generate(list(range(700)), 4, {}, cancel)
                first_tok = next(gen)
                self.assertEqual(first_tok, 101)
                # Singleflight MUST already be released while decode is still in progress (before DONE)!
                self.assertFalse(getattr(cancel, "_strata_base_singleflight_owned", False))
                self.assertTrue(eng.base_singleflight.try_acquire(bkey))
                eng.base_singleflight.release(bkey)
                eng.lines.put("DONE 700 1 1.0 1.0 stop\n")
                list(gen)
            svc.lineage_store.close()


    def test_f1_explicit_think_stripped_routes_to_bgenb_and_hydrated_never_cold_retries(self) -> None:
        from serve.server import AdmitTicket

        eng = StrataEngine.__new__(StrataEngine)
        eng.batch = 4
        eng.slot_busy = [False, False, False, False]
        eng.slot_held = [[], [], [], []]
        eng.slot_held_crc = [None, None, None, None]
        eng.slot_used = [0.0, 0.0, 0.0, 0.0]
        eng.slot_group = [0, 0, 1, 1]
        eng.slot_groups = 2
        eng.slot_gs = 0
        eng.slot_order = [0, 1, 2, 3]
        eng.slot_q = [queue.Queue() for _ in range(4)]
        eng.slot_live = [None] * 4
        eng.slot_claims = set()
        eng.slot_releasing = set()
        eng.slot_cv = threading.Condition()
        eng.ctl = threading.Lock()
        eng.wlock = threading.Lock()
        eng.ctl_epoch = 0
        eng.waiting = 0
        eng.admitting = 0
        eng.arrivals = []
        eng.wait_lens = []
        eng._admit_tickets = []
        eng.gen = 1
        eng.ended = False
        eng.last = {}
        eng.log = None
        eng.lines = queue.Queue()
        eng.nvme_lines = queue.Queue()
        eng._nvme_cmd_lock = threading.Lock()
        eng.session_leases = SessionLeaseRegistry()
        eng.alive = lambda: True

        # Part A: _admit_cohort with 2 BaseClone tickets (base_crc proven) + 1 explicit-ID <think>-stripped Turn-2 ticket
        # (exp_seq=0, exp_crc=0, hyd=1200 < len(prompt)=1500 <= BATCH_ADMIT_MAX_DELTA):
        # BaseClone tickets MUST batch-admit with pfx=1000 & exact base_crc; explicit <think>-stripped ticket MUST NOT
        # set pfx=1200 and MUST fall back cleanly to "serial" (BGENB checkpoint rewind)!
        base_ids = list(range(1000))
        base_crc = zlib.crc32(array.array("i", base_ids).tobytes()) & 0xFFFFFFFF

        def make_ticket(sid: str, prompt: list[int], hyd: int, base_len: int = 0, bcrc: int = 0) -> AdmitTicket:
            c = threading.Event()
            setattr(c, "_strata_session_id", sid)
            setattr(c, "_strata_nvme_key", _hex_key(sid))
            setattr(c, "_strata_nvme_hydrated_tokens", hyd)
            if base_len:
                setattr(c, "_strata_base_key", _hex_key("shared-base"))
                setattr(c, "_strata_base_len", base_len)
                setattr(c, "_strata_base_crc32", bcrc)
            entry = [len(prompt), 0]
            return AdmitTicket(entry, c, prompt, len(prompt), "", sid, 16, 1)

        t_base1 = make_ticket("bc-1", base_ids + [1, 2, 3], hyd=1000, base_len=1000, bcrc=base_crc)
        t_base2 = make_ticket("bc-2", base_ids + [4, 5, 6], hyd=1000, base_len=1000, bcrc=base_crc)
        t_think_explicit = make_ticket("explicit-t2", list(range(1500)), hyd=1200)  # exp_seq=0, base_len=0

        eng._admit_tickets = [t_base1, t_base2, t_think_explicit]
        sent_batches: list[list[tuple[int, str, list[int]]]] = []

        def fake_send_batch(records):
            sent_batches.append(records)
            for slot, _head, _ids in records:
                eng.lines.put("DONE 3 0 1.0 0.0 stop\n")
                eng.lines.put(f"BADM {slot} 1\n")

        eng._send_batch_admit = fake_send_batch
        with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "1"}):
            gen = eng._admit_cohort(t_base1, 1, eng.lines)
            try:
                while True:
                    next(gen)
            except StopIteration as stop:
                admitted = stop.value

        self.assertTrue(admitted)
        self.assertEqual(t_base1.outcome, "cohort")
        self.assertEqual(t_base2.outcome, "cohort")
        self.assertEqual(t_think_explicit.outcome, "serial")
        self.assertEqual(len(sent_batches), 1)
        self.assertEqual(len(sent_batches[0]), 2)
        for _slot, head, delta_ids in sent_batches[0]:
            self.assertIn(f"pfx=1000 pfx_hash={base_crc:08x}", head)
            self.assertEqual(len(delta_ids), 3)

        # Part B: _drain_admit_outcomes on ERR BGEND_MISMATCH for a hydrated ticket MUST fall back to "serial" (BGENB),
        # NEVER retry cold BGBD pfx=0!
        t_hyd_err = make_ticket("hyd-mismatch", list(range(1200)), hyd=1000, base_len=1000, bcrc=base_crc)
        t_hyd_err.slot = 0
        eng.slot_busy[0] = True
        eng.slot_claims.add(0)
        sent_batches.clear()
        eng.lines.put("ERR BGEND_MISMATCH 0\n")
        eng.lines.put("BADM 0 0\n")
        drain_gen = eng._drain_admit_outcomes([t_hyd_err], 1, eng.lines)
        for _ in drain_gen:
            pass
        self.assertEqual(t_hyd_err.outcome, "serial")
        self.assertEqual(sent_batches, [])  # 0 cold BGBD pfx=0 retries!
        self.assertFalse(eng.slot_busy[0])

        # Part C: Mismatched speculative prehydrate skips _await_nvme_hydrate immediately without blocking
        with tempfile.TemporaryDirectory() as tmp:
            eng.nvme_reaper = NvmeReaper(root_dir=tmp)
            skey_bad = _hex_key("spec-mismatch")
            sfile = session_path(tmp, skey_bad)
            TestNvmePersistAndPreAdmit._write_mock_strsess_v2(sfile, list(range(600)))
            hdr_bad = eng.nvme_reaper.probe_key_header(skey_bad, is_base=False)
            c_spec = threading.Event()
            setattr(c_spec, "_strata_session_id", "spec-mismatch")
            setattr(c_spec, "_strata_nvme_key", skey_bad)
            ev_never, sr_never = eng._register_nvme_hydrate_waiter("req_never")
            setattr(
                c_spec,
                "_strata_spec_hydrate",
                {"status": "QUEUED", "req_id": "req_never", "ev": ev_never, "slot_res": sr_never, "hdr": hdr_bad, "session_key": skey_bad},
            )
            t0 = time.perf_counter()
            with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "1", "STRATA_NVME_HYDRATE_PUSH": "1"}):
                eng._pre_admit_nvme([999999] + list(range(1, 700)), c_spec)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(dt_ms, 20.0)
            self.assertEqual(getattr(c_spec, "_strata_nvme_hydrated_tokens", 0), 0)
            self.assertNotIn("req_never", eng._nvme_hydrate_waiters)

    def test_f4_lineage_store_bounded_put_and_server_shutdown_closers(self) -> None:
        # 1) Verify server._main delegates shutdown closers to agx_ext.build_closers (nvme_reaper.stop + lineage_store.close)
        server_src = (Path(__file__).parent / "server.py").read_text(encoding="utf-8")
        self.assertIn("agx_ext.build_closers(", server_src)
        agx_src = (Path(__file__).parent / "agx" / "__init__.py").read_text(encoding="utf-8")
        self.assertIn('getattr(getattr(svc, "nvme_reaper", None), "stop", None)', agx_src)
        self.assertIn('getattr(getattr(svc, "lineage_store", None), "close", None)', agx_src)

        # 2) Verify ResponseLineageStore.flush() and close() never block forever on a full queue and commit residual items
        with tempfile.TemporaryDirectory() as tmp:
            store = ResponseLineageStore(root_dir=tmp)
            skey = _hex_key("f4-sess")
            store.put_response("resp-f4", skey, "sid-f4", 512, prompt_crc32=1234, messages=[{"role": "user", "content": "hi"}])
            self.assertTrue(store.flush(timeout=2.0))
            store.close(timeout=2.0)

            # Re-open from disk and verify SQLite WAL persisted cleanly across shutdown
            store2 = ResponseLineageStore(root_dir=tmp)
            try:
                row = store2.get_response("resp-f4")
                self.assertIsNotNone(row)
                self.assertEqual(row["session_key"], skey)
                self.assertEqual(row["seq_len"], 512)
            finally:
                store2.close(timeout=2.0)


    def test_qa1_openai_wire_string_tool_arguments_lineage_and_http_200(self) -> None:
        from serve.frontend import openai_to_messages
        from serve.server import MockEngine

        clear_router_caches()
        with tempfile.TemporaryDirectory() as tmp:
            svc, _eng = self._make_svc(tmp)
            tools_openai = [
                {
                    "type": "function",
                    "function": {
                        "name": "list_files",
                        "description": "List files in directory",
                        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                    },
                }
            ]
            req_t1 = {
                "messages": [{"role": "user", "content": "Inspect workspace files."}],
                "tools": tools_openai,
            }
            msgs_t1, tpl_tools, kw_t1 = openai_to_messages(req_t1)
            prompt_t1 = svc.encode_prompt(msgs_t1, tpl_tools, kw_t1)

            wire_asst = {
                "role": "assistant",
                "content": None,
                "reasoning_content": "Let me call list_files first.",
                "tool_calls": [
                    {
                        "id": "call_abc123",
                        "type": "function",
                        "function": {"name": "list_files", "arguments": '{"path": "."}'},
                    }
                ],
            }

            with mock.patch.dict(os.environ, {"STRATA_SESSION_HASH_V2": "1", "STRATA_UNIFIED_SESSION_LEASE": "1"}):
                res1 = resolve_and_acquire_session(
                    svc, {}, req_t1, "openai",
                    messages=msgs_t1, tools=tpl_tools, kwargs=kw_t1,
                    lineage_store=svc.lineage_store,
                )
                with mock.patch("serve.session_router._encode_messages_no_gen_prompt", side_effect=AssertionError("must not fall back")) as m_fb:
                    record_turn_lineage(
                        svc, {}, res1,
                        messages=msgs_t1, tools=tpl_tools, kwargs=kw_t1,
                        prompt_tokens=prompt_t1,
                        generated_tokens=[1, 2, 3],
                        assistant_message=wire_asst,
                        lineage_store=svc.lineage_store,
                    )
                    self.assertEqual(m_fb.call_count, 0)

                # Caller's wire object must NOT be mutated in-place (HTTP 200 JSON needs string arguments)
                self.assertIsNone(wire_asst["content"])
                self.assertIsInstance(wire_asst["tool_calls"][0]["function"]["arguments"], str)

                # Turn 2 (<think>-stripped OpenAI wire history + tool result) must hit hash_v2_alias!
                wire_asst_stripped = {k: v for k, v in wire_asst.items() if k != "reasoning_content"}
                req_t2 = {
                    "messages": [
                        {"role": "user", "content": "Inspect workspace files."},
                        wire_asst_stripped,
                        {"role": "tool", "tool_call_id": "call_abc123", "content": "main.py\nutils.py"},
                    ],
                    "tools": tools_openai,
                }
                msgs_t2, tpl_tools2, kw_t2 = openai_to_messages(req_t2)
                res2 = resolve_and_acquire_session(
                    svc, {}, req_t2, "openai",
                    messages=msgs_t2, tools=tpl_tools2, kwargs=kw_t2,
                    lineage_store=svc.lineage_store,
                )
                self.assertEqual(res2.source, "hash_v2_alias")
                self.assertEqual(res2.session_key, res1.session_key)
            svc.lineage_store.close()

            # End-to-end HTTP /v1/chat/completions non-streaming tool call under HashV2 returns HTTP 200 (never 400!)
            tok_http = ByteTokenizer()
            tool_reply = "Let me check.</think>\n<tool_call>\n<function=list_files>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>"
            eng_http = MockEngine(tok_http, [tool_reply, tool_reply])
            tpl_http = ChatTemplate(Path(__file__).parent / "chat_template.jinja")
            svc_http = Service(eng_http, tok_http, tpl_http, model_name="qwen-test")
            svc_http.nvme_reaper.root_dir = tmp
            svc_http.lineage_store = ResponseLineageStore(root_dir=tmp)

            with mock.patch.dict(
                os.environ,
                {"STRATA_SESSION_HASH_V2": "1", "STRATA_UNIFIED_SESSION_LEASE": "1"},
            ):
                httpd = serve(svc_http, port=0)
                base = f"http://127.0.0.1:{httpd.server_address[1]}"
                try:
                    payload = {
                        "model": "qwen-test",
                        "stream": False,
                        "messages": [{"role": "user", "content": "List files."}],
                        "tools": tools_openai,
                        "max_tokens": 128,
                    }
                    req = urllib.request.Request(
                        base + "/v1/chat/completions",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        self.assertEqual(resp.status, 200)
                        out_json = json.loads(resp.read().decode("utf-8"))
                    tc_out = out_json["choices"][0]["message"]["tool_calls"]
                    self.assertEqual(tc_out[0]["function"]["name"], "list_files")
                    self.assertIsInstance(tc_out[0]["function"]["arguments"], str)
                    self.assertEqual(json.loads(tc_out[0]["function"]["arguments"]), {"path": "."})

                    # Also verify fault-injected ValueError in _record_turn_lineage still returns HTTP 200
                    with mock.patch("serve.server._record_turn_lineage", side_effect=ValueError("injected template error")):
                        req2 = urllib.request.Request(
                            base + "/v1/chat/completions",
                            data=json.dumps(payload).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req2, timeout=10) as resp2:
                            self.assertEqual(resp2.status, 200)
                finally:
                    httpd.shutdown()
                    httpd.server_close()
                    svc_http.lineage_store.close()


if __name__ == "__main__":
    unittest.main()
