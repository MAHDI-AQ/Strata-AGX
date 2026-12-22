#!/usr/bin/env python3
"""Offline Hypothesis RuleBasedStateMachine (200x40, <45s) for Strata 3-Tier Session Lease,
in-place monotonic delta append, NVMe v2 STRSESS persistence/reaper, and Zero-Radix symbol ban.

Run via pytest or directly:
    python3 terminal/tests/serving_gates/test_kv_nvme_state_machine.py --mode offline
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import logging
import os
import random
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    from hypothesis import HealthCheck, settings, strategies as st
    from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("hypothesis is not installed") from exc

TERMINAL_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = TERMINAL_DIR.parent
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve.nvme_reaper import (  # noqa: E402
    NvmeReaper,
    STRSESS_V2_ALIGN_BYTES,
    STRSESS_V2_FOOTER_BYTES,
    STRSESS_V2_HEADER_BYTES,
    STRSESS_V2_MAGIC,
    STRSESS_V2_VERSION,
    base_path,
    normalize_nvme_key,
    probe_strsess_v2_header,
    session_hash64,
    session_path,
    tokens_hash64,
    tokens_prefix64_hash64,
)
from serve.server import SessionLeaseRegistry  # noqa: E402
from serve.session_router import (  # noqa: E402
    BasePrefixSingleflight,
    ResponseLineageStore,
     clear_router_caches,
    crc32_prefix,
)


SHARED_SYSTEM_PREFIX: tuple[int, ...] = tuple(1000 + i for i in range(64))
NUM_AGENTS = 12
NUM_VRAM_SLOTS = 8
LIVE_PID = 12345
DEAD_PID = 999999

BANNED_RADIX_PAGED_PATTERN = re.compile(
    r"\b("
    r"RadixTree|RadixCache|RadixNode|"
    r"PagedKV|PagedKVCache|PagedAttention|BlockTables|"
    r"HiCache|PrefixTree"
    r")\b"
)


def _agent_sid(agent_idx: int) -> str:
    return f"sess_agent_{agent_idx:02d}"


def _agent_key(agent_idx: int) -> str:
    return hashlib.sha256(f"strata-agent-session-{agent_idx:02d}".encode("utf-8")).hexdigest()


def _base_key(base_idx: int) -> str:
    return hashlib.sha256(f"strata-immutable-base-{base_idx:02d}".encode("utf-8")).hexdigest()


def _private_fact_token(agent_idx: int) -> int:
    return 900_000 + agent_idx


def _write_strsess_v2_atomic(root_dir: str, dst_path: str, tokens: list[int], mtime: float) -> int:
    """Write a 4 KiB-aligned STRSESS v2 image via tmp/*.tmp + os.replace with verified header hash."""
    tok_bytes = struct.pack(f"<{len(tokens)}I", *tokens)
    raw_payload = struct.pack("<I", len(tokens)) + tok_bytes
    pad_len = (-len(raw_payload)) % STRSESS_V2_ALIGN_BYTES
    if len(raw_payload) + pad_len == 0:
        pad_len = STRSESS_V2_ALIGN_BYTES
    payload = raw_payload + (b"\x00" * pad_len)
    total_bytes = STRSESS_V2_HEADER_BYTES + len(payload) + STRSESS_V2_FOOTER_BYTES
    assert total_bytes % STRSESS_V2_ALIGN_BYTES == 0

    hdr = bytearray(STRSESS_V2_HEADER_BYTES)
    hdr[0:8] = STRSESS_V2_MAGIC
    struct.pack_into("<II", hdr, 8, STRSESS_V2_VERSION, STRSESS_V2_HEADER_BYTES)
    struct.pack_into("<Q", hdr, 40, len(tokens))
    struct.pack_into("<Q", hdr, 64, total_bytes)
    struct.pack_into("<Q", hdr, 184, tokens_hash64(tokens))
    struct.pack_into("<Q", hdr, 224, tokens_prefix64_hash64(tokens))
    hdr_checksum = session_hash64(hdr, 0)
    struct.pack_into("<Q", hdr, 248, hdr_checksum)

    footer = bytearray(STRSESS_V2_FOOTER_BYTES)
    struct.pack_into("<Q", footer, 0, hdr_checksum)

    tmp_dir = os.path.join(root_dir, "tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    tmp_path = os.path.join(tmp_dir, f"{LIVE_PID}_write_{os.path.basename(dst_path)}.tmp")
    with open(tmp_path, "wb") as f:
        f.write(hdr)
        f.write(payload)
        f.write(footer)
    os.replace(tmp_path, dst_path)
    os.utime(dst_path, (mtime, mtime))
    return total_bytes


def _read_strsess_v2_tokens(path: str) -> list[int]:
    info = probe_strsess_v2_header(path, verify_checksum=True)
    if info is None:
        raise RuntimeError(f"Corrupt or unaligned STRSESS v2 header at {path}")
    with open(path, "rb") as f:
        f.seek(STRSESS_V2_HEADER_BYTES)
        (n_tok,) = struct.unpack("<I", f.read(4))
        if n_tok != info.seq_len:
            raise RuntimeError(f"Token count mismatch: payload={n_tok} vs header={info.seq_len}")
        toks = list(struct.unpack(f"<{n_tok}I", f.read(4 * n_tok)))
    if tokens_hash64(toks) != info.token_hash64:
        raise RuntimeError("Token hash mismatch after NVMe v2 restore")
    if tokens_prefix64_hash64(toks) != info.prefix64_hash64:
        raise RuntimeError("Prefix64 hash mismatch after NVMe v2 restore")
    return toks


def scan_source_for_banned_symbols(text: str, *, is_python: bool = False) -> list[str]:
    """Detect banned Radix/PagedKV/HiCache architecture identifiers in code."""
    hits: list[str] = []
    if is_python:
        tree = ast.parse(text)
        for node in ast.walk(tree):
            names = []
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                names.append(node.name)
            elif isinstance(node, ast.Name):
                names.append(node.id)
            elif isinstance(node, ast.Attribute):
                names.append(node.attr)
            for nm in names:
                if BANNED_RADIX_PAGED_PATTERN.search(nm):
                    hits.append(nm)
        return sorted(set(hits))

    # Strip C/C++ comments before scanning identifiers so doc notes explaining the ban never mask/confuse code tokens
    stripped = re.sub(r"//[^\n]*", "", text)
    stripped = re.sub(r"/\*[\s\S]*?\*/", "", stripped)
    return sorted({m.group(0) for m in BANNED_RADIX_PAGED_PATTERN.finditer(stripped)})


class KvNvmeLeaseStateMachine(RuleBasedStateMachine):
    """Stateful model-based verification of Strata's 3-Tier Session Lease + NVMe v2 persistence."""

    def __init__(self) -> None:
        super().__init__()
        self._serve_logger = logging.getLogger("strata.serve")
        self._prev_log_level = self._serve_logger.level
        self._serve_logger.setLevel(logging.WARNING)
        self.tmpdir = tempfile.mkdtemp(prefix="strata_kv_nvme_sm_")
        self.nvme_dir = os.path.join(self.tmpdir, "nvme_v2")
        self.clock = 1_700_000_000.0
        self._env_patch = mock.patch.dict(
            os.environ,
            {
                "STRATA_NVME_PERSIST": "1",
                "STRATA_NVME_V2_DIR": self.nvme_dir,
            },
            clear=False,
        )
        self._time_patch = mock.patch("serve.server.time.time", side_effect=lambda: self.clock)
        self._env_patch.start()
        self._time_patch.start()

        clear_router_caches()
        self.registry = SessionLeaseRegistry(default_ttl=600.0, cache_dir=self.nvme_dir)
        self.reaper = NvmeReaper(
            root_dir=self.nvme_dir,
            ttl_sec=604800.0,
            high_bytes=320_000,
            low_bytes=192_000,
            min_free_bytes=64 * 1024 * 1024,
            touch_min_interval_sec=60.0,
            pid_alive_fn=lambda pid: pid == LIVE_PID,
            active_keys_fn=self.registry.active_nvme_keys,
        )
        self.reaper.ensure_dirs()
        self.singleflight = BasePrefixSingleflight()
        self.lineage = ResponseLineageStore(db_path=os.path.join(self.tmpdir, "lineage.sqlite"))

        # Shadow oracle model
        self.expected_tokens: dict[str, list[int]] = {}
        self.expected_tier: dict[str, str] = {}
        self.expected_slot: dict[str, int | None] = {}
        self.expected_ram_exp: dict[str, float] = {}
        self.nvme_on_disk: set[str] = set()
        self.bases_on_disk: set[str] = set()
        self.expected_responses: dict[str, tuple[str, int, float]] = {}
        self.resp_seq = 0

    def teardown(self) -> None:
        try:
            self.lineage.close(timeout=2.0)
        finally:
            self._time_patch.stop()
            self._env_patch.stop()
            self._serve_logger.setLevel(self._prev_log_level)
            shutil.rmtree(self.tmpdir, ignore_errors=True)

    @initialize()
    def init_cluster(self) -> None:
        self.clock = 1_700_000_000.0

    @rule(
        agent_idx=st.integers(min_value=0, max_value=NUM_AGENTS - 1),
        slot=st.integers(min_value=0, max_value=NUM_VRAM_SLOTS - 1),
        delta=st.lists(st.integers(min_value=10, max_value=50000), min_size=4, max_size=16),
    )
    def acquire_or_append_monotonic_delta(self, agent_idx: int, slot: int, delta: list[int]) -> None:
        sid = _agent_sid(agent_idx)
        sk = _agent_key(agent_idx)
        secret = _private_fact_token(agent_idx)

        if sid not in self.expected_tokens:
            new_tokens = list(SHARED_SYSTEM_PREFIX) + [secret] + list(delta)
        else:
            # In-place monotonic delta append: previous tokens stay immutable prefix
            prev = self.expected_tokens[sid]
            new_tokens = prev + list(delta)
            assert new_tokens[: len(prev)] == prev

        # Any other agent currently occupying `slot` in VRAM must demote to Tier-2 RAM (never to void)
        for other_sid, other_slot in list(self.expected_slot.items()):
            if other_sid != sid and other_slot == slot and self.expected_tier.get(other_sid) == "vram":
                self.expected_tier[other_sid] = "ram"
                self.expected_slot[other_sid] = None
                self.expected_ram_exp[other_sid] = self.clock + self.registry.ram_ttl

        lease = self.registry.acquire(
            session_id=sid,
            slot=slot,
            held_count=len(new_tokens),
            token_ids=new_tokens,
            session_key=sk,
        )
        assert lease["tier"] == "vram"
        assert lease["slot"] == slot

        self.expected_tokens[sid] = new_tokens
        self.expected_tier[sid] = "vram"
        self.expected_slot[sid] = slot

        self.resp_seq += 1
        resp_id = f"resp_{self.resp_seq:06d}"
        self.lineage.put_response(
            response_id=resp_id,
            session_key=sk,
            session_id=sid,
            seq_len=len(new_tokens),
            prompt_crc32=crc32_prefix(new_tokens),
        )
        self.expected_responses[resp_id] = (sk, len(new_tokens), self.clock)

    @rule(base_idx=st.integers(min_value=0, max_value=1))
    def publish_immutable_base_prefix(self, base_idx: int) -> None:
        bkey = _base_key(base_idx)
        assert self.singleflight.try_acquire(bkey) is True
        # Second concurrent caller must observe singleflight lock
        assert self.singleflight.try_acquire(bkey) is False
        try:
            bpath = base_path(self.nvme_dir, bkey)
            base_tokens = list(SHARED_SYSTEM_PREFIX) + [700_000 + base_idx] * 16
            _write_strsess_v2_atomic(self.nvme_dir, bpath, base_tokens, self.clock)
            hdr = self.reaper.probe_key_header(bkey, is_base=True)
            assert hdr is not None and hdr.seq_len == len(base_tokens)
            self.bases_on_disk.add(normalize_nvme_key(bkey))
        finally:
            self.singleflight.release(bkey)
        assert self.singleflight.try_acquire(bkey) is True
        self.singleflight.release(bkey)

    @rule(agent_idx=st.integers(min_value=0, max_value=NUM_AGENTS - 1))
    def release_vram_lease_to_ram(self, agent_idx: int) -> None:
        sid = _agent_sid(agent_idx)
        if self.expected_tier.get(sid) != "vram":
            return
        self.registry.release(sid)
        self.expected_tier[sid] = "ram"
        self.expected_slot[sid] = None
        self.expected_ram_exp[sid] = self.clock + self.registry.ram_ttl

    @rule(agent_idx=st.integers(min_value=0, max_value=NUM_AGENTS - 1))
    def park_ram_session_to_nvme(self, agent_idx: int) -> None:
        sid = _agent_sid(agent_idx)
        sk = _agent_key(agent_idx)
        if self.expected_tier.get(sid) != "ram":
            return
        spath = session_path(self.nvme_dir, sk)
        _write_strsess_v2_atomic(self.nvme_dir, spath, self.expected_tokens[sid], self.clock)
        updated = self.registry.sync_cpp_evictions([sk])
        assert updated == 1
        self.expected_tier[sid] = "nvme"
        self.expected_slot[sid] = None
        self.nvme_on_disk.add(normalize_nvme_key(sk))

    @rule(
        agent_idx=st.integers(min_value=0, max_value=NUM_AGENTS - 1),
        slot=st.integers(min_value=0, max_value=NUM_VRAM_SLOTS - 1),
    )
    def hydrate_nvme_session_with_active_pin_guard(self, agent_idx: int, slot: int) -> None:
        sid = _agent_sid(agent_idx)
        sk = _agent_key(agent_idx)
        norm_sk = normalize_nvme_key(sk)
        spath = session_path(self.nvme_dir, sk)
        if (
            self.expected_tier.get(sid) != "nvme"
            or norm_sk not in self.nvme_on_disk
            or not os.path.exists(spath)
        ):
            return

        # Pin hydration and run an adversarial reaper pass past 7-day TTL to verify active-hydration protection
        self.registry.mark_hydrating(sk, True)
        try:
            protected_before = set(self.registry.active_nvme_keys())
            assert norm_sk in protected_before
            fake_statvfs = lambda _p: SimpleNamespace(f_bavail=2048, f_frsize=65536)
            self.reaper.run_reap_pass(now=self.clock + 9 * 86400.0, statvfs_fn=fake_statvfs)
            assert os.path.exists(spath), "Active hydrating STRSESS v2 file was illegally unlinked by reaper"
            self._reconcile_disk_sets_after_reap(protected_before)

            restored = _read_strsess_v2_tokens(spath)
            assert restored == self.expected_tokens[sid]
            assert restored[len(SHARED_SYSTEM_PREFIX)] == _private_fact_token(agent_idx)
            for other in range(NUM_AGENTS):
                if other != agent_idx:
                    assert _private_fact_token(other) not in restored, "Cross-agent private fact leak!"
        finally:
            self.registry.mark_hydrating(sk, False)

        for other_sid, other_slot in list(self.expected_slot.items()):
            if other_sid != sid and other_slot == slot and self.expected_tier.get(other_sid) == "vram":
                self.expected_tier[other_sid] = "ram"
                self.expected_slot[other_sid] = None
                self.expected_ram_exp[other_sid] = self.clock + self.registry.ram_ttl

        self.registry.acquire(
            session_id=sid,
            slot=slot,
            held_count=len(restored),
            token_ids=restored,
            session_key=sk,
        )
        self.reaper.touch_key(sk, is_base=False, now=self.clock)
        self.expected_tier[sid] = "vram"
        self.expected_slot[sid] = slot

    @rule(
        dt=st.sampled_from([30.0, 400.0, 2000.0, 86400.0 * 8]),
        low_free_space=st.booleans(),
    )
    def advance_clock_and_reap(self, dt: float, low_free_space: bool) -> None:
        # Plant one dead-PID tmp orphan (must be swept) and one live-PID tmp file (must survive if fresh)
        tmp_dir = os.path.join(self.nvme_dir, "tmp")
        dead_tmp = os.path.join(tmp_dir, f"{DEAD_PID}_orphan.tmp")
        live_tmp = os.path.join(tmp_dir, f"{LIVE_PID}_inflight.tmp")
        Path(dead_tmp).write_bytes(b"x" * 64)
        Path(live_tmp).write_bytes(b"y" * 64)
        os.utime(dead_tmp, (self.clock - 120.0, self.clock - 120.0))
        os.utime(live_tmp, (self.clock + dt, self.clock + dt))

        self.clock += dt
        protected_before = set(self.registry.active_nvme_keys())
        free_bytes = (16 * 1024 * 1024) if low_free_space else (512 * 1024 * 1024)
        fake_statvfs = lambda _p: SimpleNamespace(f_bavail=free_bytes // 4096, f_frsize=4096)

        self.reaper.run_reap_pass(now=self.clock, statvfs_fn=fake_statvfs)

        assert not os.path.exists(dead_tmp), "Dead-PID orphan .tmp was not swept"
        assert os.path.exists(live_tmp), "Live-PID .tmp was prematurely unlinked"
        os.unlink(live_tmp)

        self._reconcile_disk_sets_after_reap(protected_before)

    def _reconcile_disk_sets_after_reap(self, protected_before: set[str]) -> None:
        """Verify protected keys survived reap and prune unlinked unprotected keys from shadow sets."""
        for pk in list(self.nvme_on_disk):
            spath = session_path(self.nvme_dir, pk)
            if pk in protected_before:
                assert os.path.exists(spath), f"Protected active key {pk} was unlinked by reaper"
            elif not os.path.exists(spath):
                self.nvme_on_disk.discard(pk)

        for bk in list(self.bases_on_disk):
            if not os.path.exists(base_path(self.nvme_dir, bk)):
                self.bases_on_disk.discard(bk)

    @invariant()
    def check_3tier_lease_and_nvme_invariants(self) -> None:
        seen_slots: dict[int, str] = {}
        for sid, tier in self.expected_tier.items():
            actual = self.registry.leases.get(sid)
            assert actual is not None, f"Session {sid} vanished to the void"
            assert actual["tier"] == tier, f"Tier mismatch for {sid}: actual={actual['tier']} expected={tier}"
            assert actual["slot"] == self.expected_slot[sid]
            if tier == "vram":
                slot = actual["slot"]
                assert slot is not None and 0 <= slot < NUM_VRAM_SLOTS
                assert slot not in seen_slots, f"VRAM slot {slot} double-leased to {seen_slots[slot]} and {sid}"
                seen_slots[slot] = sid
                assert actual["held_count"] == len(self.expected_tokens[sid])

        # Every on-disk STRSESS v2 image must remain 4 KiB-aligned with valid checksum
        for sk in self.nvme_on_disk:
            p = session_path(self.nvme_dir, sk)
            st_info = os.stat(p)
            assert st_info.st_size % STRSESS_V2_ALIGN_BYTES == 0
            assert probe_strsess_v2_header(p, verify_checksum=True) is not None

        for resp_id, (exp_sk, exp_cnt, created_at) in self.expected_responses.items():
            row = self.lineage.get_response(resp_id)
            if self.lineage.ttl_sec > 0 and (self.clock - created_at) > self.lineage.ttl_sec:
                assert row is None, f"Expired response {resp_id} was not filtered by lineage TTL"
            else:
                assert row is not None
                assert row["session_key"] == exp_sk
                assert row["seq_len"] == exp_cnt


TestKvNvmeStateful = KvNvmeLeaseStateMachine.TestCase
TestKvNvmeStateful.settings = settings(
    max_examples=200,
    stateful_step_count=40,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)


class TestZeroRadixAndPagedKvSymbolBan(unittest.TestCase):
    """Enforces permanent architectural ban on RadixTree, PagedKV, and HiCache across Strata."""

    def test_scanner_catches_synthetic_radix_and_paged_kv_symbols(self) -> None:
        self.assertEqual(
            scan_source_for_banned_symbols("class RadixTree:\n    pass\n", is_python=True),
            ["RadixTree"],
        )
        self.assertEqual(
            scan_source_for_banned_symbols("// Zero-Radix note\nstruct PagedKVCache { int x; };", is_python=False),
            ["PagedKVCache"],
        )
        self.assertEqual(
            scan_source_for_banned_symbols("# Zero-Radix Base-Prefix Extraction\nx = 1\n", is_python=True),
            [],
        )

    def test_zero_radix_and_paged_kv_symbols_across_engine_and_serve(self) -> None:
        roots = [
            REPO_ROOT / "engine" / "include",
            REPO_ROOT / "engine" / "src",
            REPO_ROOT / "terminal" / "serve",
        ]
        code_exts = {".h", ".hpp", ".cuh", ".cpp", ".cu", ".py"}
        scanned = 0
        violations: list[tuple[str, list[str]]] = []

        for root in roots:
            if not root.exists():
                continue
            for path in sorted(root.rglob("*")):
                if not path.is_file() or path.suffix not in code_exts:
                    continue
                if "__pycache__" in path.parts or path.name.startswith("test_"):
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
                hits = scan_source_for_banned_symbols(text, is_python=(path.suffix == ".py"))
                scanned += 1
                if hits:
                    violations.append((str(path.relative_to(REPO_ROOT)), hits))

        self.assertGreaterEqual(scanned, 50, f"Expected >=50 source files scanned, got {scanned}")
        self.assertEqual(violations, [], f"Banned Radix/PagedKV/HiCache symbols detected: {violations}")


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex((host, port)) == 0


def _is_systemd_unit_active(unit: str) -> bool:
    try:
        res = subprocess.run(
            ["systemctl", "is-active", "--quiet", unit],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> tuple[int, dict]:
    req_headers = {"Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw) if raw.strip() else {"error": str(e)}
        except Exception:
            body = {"error": raw or str(e)}
        return e.code, body


class IsolatedStrataServer:
    """Manages an isolated `:18096` Strata server in a `systemd-run --user --scope` unit with Zero-NVML teardown."""

    def __init__(
        self,
        *,
        base_config: str,
        port: int = 18096,
        boot_timeout: float = 240.0,
        allow_coexist: bool = False,
        nvme_high_bytes: int = 64 * 1024 * 1024,
        nvme_low_bytes: int = 32 * 1024 * 1024,
    ) -> None:
        if port == 8096:
            raise ValueError("Port 8096 is reserved for live strata-serve; --mode live-isolated must use an isolated port")
        self.base_config = base_config
        self.port = port
        self.boot_timeout = boot_timeout
        self.allow_coexist = allow_coexist
        self.nvme_high_bytes = nvme_high_bytes
        self.nvme_low_bytes = nvme_low_bytes

        self.tmpdir = ""
        self.nvme_dir = ""
        self.conv_dir = ""
        self.log_path = ""
        self.unit_name = f"strata-kv-gate-isolated-{os.getpid()}-{int(time.time())}"
        self.proc: subprocess.Popen | None = None
        self._log_fh = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _build_isolated_config(self) -> str:
        with open(self.base_config, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        cfg["host"] = "127.0.0.1"
        cfg["port"] = self.port
        cfg["cwd"] = str(TERMINAL_DIR)
        cfg["log"] = os.path.join(self.tmpdir, "engine.log")

        args = list(cfg.get("args") or [])
        def _set_arg(flag: str, value: str) -> None:
            if flag in args:
                idx = args.index(flag)
                if idx + 1 < len(args):
                    args[idx + 1] = value
                else:
                    args.append(value)
            else:
                args.extend([flag, value])

        _set_arg("--batch", "4")
        _set_arg("--conversation-cache-slots", "2")
        _set_arg("--conversation-cache-min-tokens", "64")
        cfg["args"] = args

        env = dict(cfg.get("env") or {})
        env.update(
            {
                "STRATA_NVME_PERSIST": "1",
                "STRATA_NVME_REAPER": "1",
                "STRATA_NVME_PERSIST_DIR": self.nvme_dir,
                "STRATA_CONVERSATION_CACHE_DIR": self.conv_dir,
                "STRATA_UNIFIED_SESSION_LEASE": "1",
                "STRATA_SESSION_HASH_V2": "1",
                "STRATA_NVME_HYDRATE_MIN_PROMPT_TOKENS": "64",
                "STRATA_NVME_REAPER_INTERVAL_SEC": "1.0",
                "STRATA_NVME_HIGH_BYTES": str(self.nvme_high_bytes),
                "STRATA_NVME_LOW_BYTES": str(self.nvme_low_bytes),
                "STRATA_NVME_MIN_FREE_BYTES": "0",
            }
        )
        cfg["env"] = env

        cfg_path = os.path.join(self.tmpdir, "config.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        return cfg_path

    def __enter__(self) -> "IsolatedStrataServer":
        if not self.allow_coexist and _is_systemd_unit_active("strata-serve.service"):
            raise RuntimeError(
                "strata-serve.service is active on :8096; stop it before running --mode live-isolated "
                "(or pass --allow-coexist with an isolated GPU config)"
            )
        if _is_port_open("127.0.0.1", self.port):
            raise RuntimeError(f"Isolated port 127.0.0.1:{self.port} is already in use")

        self.tmpdir = tempfile.mkdtemp(prefix="strata_kv_live_iso_")
        self.nvme_dir = os.path.join(self.tmpdir, "nvme_v2")
        self.conv_dir = os.path.join(self.tmpdir, "conv_cache")
        os.makedirs(self.nvme_dir, exist_ok=True)
        os.makedirs(self.conv_dir, exist_ok=True)
        self.log_path = os.path.join(self.tmpdir, "server.log")
        cfg_path = self._build_isolated_config()

        cmd = [
            "systemd-run",
            "--user",
            "--scope",
            f"--unit={self.unit_name}",
            "-p",
            "MemoryHigh=infinity",
            "--",
            sys.executable,
            "serve/server.py",
            "--engine",
            "strata",
            "--config",
            cfg_path,
            "--port",
            str(self.port),
        ]
        self._log_fh = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(TERMINAL_DIR),
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        deadline = time.monotonic() + self.boot_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"Isolated server exited prematurely (rc={self.proc.returncode}); check {self.log_path}"
                )
            try:
                code, body = _http_json(f"{self.base_url}/health", timeout=2.0)
                if code == 200 and body.get("loaded") is True:
                    return self
            except Exception:
                pass
            time.sleep(1.0)

        raise TimeoutError(f"Isolated server on :{self.port} did not become ready within {self.boot_timeout}s")

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        # Zero-NVML teardown: wait strictly on PID exit (no nvidia-smi / NVML calls), then quiet settle
        try:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=25.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=10.0)
            subprocess.run(
                ["systemctl", "--user", "stop", f"{self.unit_name}.scope"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10.0,
                check=False,
            )
            time.sleep(5.0)
        finally:
            if self._log_fh is not None:
                self._log_fh.close()
                self._log_fh = None
            if self.tmpdir and os.path.isdir(self.tmpdir):
                shutil.rmtree(self.tmpdir, ignore_errors=True)


class LiveIsolatedKvChaosRunner:
    """Runs a 20x20 chaos sequence against an isolated `:18096` server."""

    def __init__(
        self,
        *,
        server: IsolatedStrataServer,
        episodes: int = 20,
        steps_per_episode: int = 20,
        request_timeout: float = 60.0,
        seed: int = 20261204,
    ) -> None:
        self.server = server
        self.episodes = episodes
        self.steps_per_episode = steps_per_episode
        self.request_timeout = request_timeout
        self.rng = random.Random(seed)
        self.num_agents = 8
        self.canaries = {i: f"CANARY_ALPHA_{i:02d}_{self.rng.randrange(0x1000, 0xFFFF):04X}" for i in range(self.num_agents)}
        self.histories: dict[int, list[dict[str, str]]] = {}
        self.last_meta: dict[int, dict] = {}
        self.nvme_files_seen: set[str] = set()
        self.total_requests = 0

    def _shared_padding(self) -> str:
        return " ".join(f"ctx{i:03d}" for i in range(96))

    def _chat(self, agent_idx: int, user_text: str, *, release: bool = False, max_tokens: int = 24) -> str:
        sid = _agent_sid(agent_idx)
        msgs = self.histories.setdefault(
            agent_idx,
            [
                {
                    "role": "system",
                    "content": f"Shared prefix {self._shared_padding()}. Session reference code: {self.canaries[agent_idx]}.",
                }
            ],
        )
        msgs.append({"role": "user", "content": user_text})
        headers = {"X-Session-Id": sid}
        if release:
            headers["X-Session-Release"] = "true"
        code, body = _http_json(
            f"{self.server.base_url}/v1/chat/completions",
            method="POST",
            payload={
                "model": "strata",
                "messages": msgs,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            headers=headers,
            timeout=self.request_timeout,
        )
        if code != 200:
            raise AssertionError(f"HTTP {code} for {sid}: {body}")
        choices = body.get("choices") or []
        msg_obj = (choices[0].get("message") or {}) if choices else {}
        content = msg_obj.get("content") or msg_obj.get("reasoning_content") or ""
        leak_surface = f"{msg_obj.get('content') or ''}\n{msg_obj.get('reasoning_content') or ''}"
        self.last_meta[agent_idx] = {
            "finish_reason": choices[0].get("finish_reason") if choices else None,
            "usage": body.get("usage"),
        }
        msgs.append({"role": "assistant", "content": content})
        self.total_requests += 1

        # Cross-session canary leak check
        for other_idx, other_canary in self.canaries.items():
            if other_idx != agent_idx and other_canary in leak_surface:
                raise AssertionError(f"Cross-session canary leak: {sid} received {other_canary}")
        return content

    def _verify_nvme_disk_invariants(self) -> None:
        sess_dir = os.path.join(self.server.nvme_dir, "sessions")
        if not os.path.isdir(sess_dir):
            return
        for fname in os.listdir(sess_dir):
            if not fname.endswith(".strsess"):
                continue
            fpath = os.path.join(sess_dir, fname)
            st_info = os.stat(fpath)
            if st_info.st_size % STRSESS_V2_ALIGN_BYTES != 0:
                raise AssertionError(f"Unaligned STRSESS v2 file: {fpath} ({st_info.st_size} bytes)")
            if probe_strsess_v2_header(fpath, verify_checksum=True) is None:
                raise AssertionError(f"Corrupt STRSESS v2 header/checksum: {fpath}")
            self.nvme_files_seen.add(fname)

    def run(self) -> dict:
        for ep in range(self.episodes):
            for step in range(self.steps_per_episode):
                agent_idx = self.rng.randrange(self.num_agents)
                op = self.rng.random()
                if agent_idx not in self.histories or op < 0.55:
                    self._chat(agent_idx, f"Acknowledge turn ep={ep} step={step} briefly.", max_tokens=12)
                elif op < 0.80:
                    self._chat(agent_idx, f"Park check ep={ep} step={step}.", release=True, max_tokens=8)
                else:
                    reply = self._chat(
                        agent_idx,
                        "Echo your exact Session reference code followed by END.",
                        max_tokens=64,
                    )
                    if self.canaries[agent_idx] not in reply:
                        meta = self.last_meta.get(agent_idx) or {}
                        raise AssertionError(
                            f"Canary recall failed for {_agent_sid(agent_idx)}: expected {self.canaries[agent_idx]}, "
                            f"got {reply!r} (finish_reason={meta.get('finish_reason')}, usage={meta.get('usage')})"
                        )
                if step % 5 == 4:
                    self._verify_nvme_disk_invariants()

        _, metrics = _http_json(f"{self.server.base_url}/metrics", timeout=10.0)
        self._verify_nvme_disk_invariants()
        cc = metrics.get("conversation_cache") or {}
        if int(cc.get("parks", 0) or 0) <= 0:
            raise AssertionError(f"Expected RAM parks > 0 during 20x20 chaos, got {cc}")
        return {
            "episodes": self.episodes,
            "steps_per_episode": self.steps_per_episode,
            "total_requests": self.total_requests,
            "nvme_files_seen": len(self.nvme_files_seen),
            "conversation_cache": cc,
            "nvme_reaper": metrics.get("nvme_reaper") or {},
            "session_tiers": metrics.get("session_tiers") or {},
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Strata KV/NVMe Hypothesis state-machine & Zero-Radix gate")
    parser.add_argument(
        "--mode",
        choices=("offline", "live-isolated"),
        default="offline",
        help="Execution mode (offline model-based or live-isolated :18096 chaos)",
    )
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--stateful-step-count", type=int, default=None)
    parser.add_argument("--port", type=int, default=18096, help="Isolated HTTP port for live-isolated (default 18096)")
    parser.add_argument("--config", default="/srv/models/recipes/stock-q3-s/config.json", help="Base config for live-isolated")
    parser.add_argument("--boot-timeout", type=float, default=240.0)
    parser.add_argument("--request-timeout", type=float, default=60.0)
    parser.add_argument("--allow-coexist", action="store_true", help="Allow running even if strata-serve.service is active")
    args, _remaining = parser.parse_known_args(argv)

    if args.mode == "live-isolated":
        episodes = args.max_examples if args.max_examples is not None else 20
        steps = args.stateful_step_count if args.stateful_step_count is not None else 20
        with IsolatedStrataServer(
            base_config=args.config,
            port=args.port,
            boot_timeout=args.boot_timeout,
            allow_coexist=args.allow_coexist,
        ) as srv:
            summary = LiveIsolatedKvChaosRunner(
                server=srv,
                episodes=episodes,
                steps_per_episode=steps,
                request_timeout=args.request_timeout,
            ).run()
        print(json.dumps({"mode": "live-isolated", "status": "PASS", **summary}, indent=2))
        return 0

    max_examples = args.max_examples if args.max_examples is not None else 200
    step_count = args.stateful_step_count if args.stateful_step_count is not None else 40
    TestKvNvmeStateful.settings = settings(
        max_examples=max_examples,
        stateful_step_count=step_count,
        deadline=None,
        derandomize=True,
        suppress_health_check=[HealthCheck.too_slow],
    )
    suite = unittest.TestSuite(
        [
            unittest.defaultTestLoader.loadTestsFromTestCase(TestZeroRadixAndPagedKvSymbolBan),
            unittest.defaultTestLoader.loadTestsFromTestCase(TestKvNvmeStateful),
        ]
    )
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
