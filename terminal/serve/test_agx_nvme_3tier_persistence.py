"""Tests for 3-tier NVMe persistence, SessionLeaseRegistry, env propagation, and NVME_FLUSH_ALL."""
from __future__ import annotations

import os
import queue
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

try:
    import pytest
except ImportError:  # the minimal serving runtime check runs unittest with the runtime requirements only
    raise unittest.SkipTest("needs pytest (fixtures)")

SERVE_ROOT = Path(__file__).resolve().parents[1]
if str(SERVE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVE_ROOT))

from serve.agx import nvme_tier
from serve.nvme_reaper import DailyTbwBudget


class _FakeProc:
    def __init__(self, engine):
        self.engine = engine
        self.returncode = None
        self.sent: list[str] = []
        self.stdin = self
        self.stdout = self

    def poll(self):
        return self.returncode

    def write(self, data: str):
        self.sent.append(data)
        if "NVME_FLUSH_ALL" in data and getattr(self.engine, "nvme_lines", None) is not None:
            self.engine.nvme_lines.put("NVME_FLUSH_ALL OK flushed=2\n")
        if "QUIT" in data:
            self.returncode = 0

    def flush(self):
        pass

    def close(self):
        pass

    def wait(self, timeout=None):
        return 0 if self.returncode is None else self.returncode

    def terminate(self):
        self.returncode = -15

    def kill(self):
        self.returncode = -9


def _install_fake_server(monkeypatch):
    class FakeEngine:
        def __init__(self):
            self.proc = None
            self.ended = False
            self.closing = False
            self.log = None
            self.pump = None
            self.wlock = threading.Lock()
            self.progress = None
            self.last = {}
            self.progress_ms = 0
            self.reused = 0
            self.env = {}

        def alive(self):
            return self.proc is not None and self.proc.poll() is None

        def _send(self, cmd: str):
            self.proc.write(cmd + "\n")

    class FakeService:
        def __init__(self, engine=None):
            self.engine = engine

    ns = {
        "StrataEngine": FakeEngine,
        "Service": FakeService,
        "FATAL_PREFIXES": (),
        "ENGINE_QUIT_WAIT_S": 5,
        "ENGINE_TERM_WAIT_S": 2,
        "ENGINE_KILL_WAIT_S": 2,
        "EngineStuck": RuntimeError,
        "parse_batch_window_sample": lambda _l: None,
        "parse_stage_in_flight_sample": lambda _l: None,
    }
    monkeypatch.setattr(nvme_tier, "_SERVER_NS", ns)
    nvme_tier.install(ns)
    return ns, FakeEngine, FakeService


def test_env_defaults_and_delta_v2_propagation(monkeypatch):
    for k in (
        "STRATA_NVME_PERSIST",
        "STRATA_NVME_DELTA_V2",
        "STRATA_NVME_DELTA_V3",
        "STRATA_NVME_TBW_SOFT_GB",
        "STRATA_NVME_TBW_HARD_GB",
        "STRATA_NVME_WRITE_QUEUE_MIB",
    ):
        monkeypatch.delenv(k, raising=False)
    ns, _, _ = _install_fake_server(monkeypatch)
    assert ns["NVME_PERSIST"] is False

    nvme_tier._refresh_env_settings(
        {
            "env": {
                "STRATA_NVME_PERSIST": "1",
                "STRATA_NVME_DELTA_V2": "1",
                "STRATA_NVME_TBW_HARD_GB": "93",
                "STRATA_NVME_WRITE_QUEUE_MIB": "2048",
            }
        }
    )
    assert ns["NVME_PERSIST"] is True
    assert os.environ["STRATA_NVME_DELTA_V2"] == "1"
    assert os.environ["STRATA_NVME_TBW_HARD_GB"] == "93"
    assert os.environ["STRATA_NVME_WRITE_QUEUE_MIB"] == "2048"


def test_3tier_session_lease_transitions_and_active_protection(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATA_NVME_PERSIST", "1")
    monkeypatch.setenv("STRATA_NVME_SESSION_TTL_SEC", "3600")
    tbw = DailyTbwBudget(str(tmp_path))
    reg = nvme_tier.SessionLeaseRegistry(default_ttl=600.0, cache_dir=str(tmp_path), tbw_budget=tbw)

    reg.acquire("sess-a", slot=0, held_count=4096, session_key="a" * 64)
    assert reg.get_slot("sess-a") == 0
    assert reg.get_session_tier("sess-a")[0] == "vram"

    # Re-assigning slot 0 demotes sess-a to warm Host RAM (Never-Evict-to-the-Void).
    reg.acquire("sess-b", slot=0, held_count=2048, session_key="b" * 64)
    assert reg.get_slot("sess-a") is None
    assert reg.get_session_tier("sess-a")[0] == "ram"
    assert reg.get_session_tier("sess-b")[0] == "vram"

    # Explicit demotion to NVMe drops in-memory token_ids and keeps lease alive on NVMe.
    assert reg.demote_to_nvme("sess-a") is not None
    assert reg.get_session_tier("sess-a")[0] == "nvme"
    assert reg.get_lease("sess-a")["token_ids"] == []
    active = reg.active_nvme_keys()
    assert "b" * 64 in active and "a" * 64 not in active

    # Simulate C++ RAM eviction sync -> moves lease to NVMe.
    assert reg.sync_cpp_evictions(["b" * 64]) == 0  # still in vram
    reg.demote_to_ram("sess-b")
    assert reg.sync_cpp_evictions(["b" * 64]) == 1
    assert reg.get_session_tier("sess-b")[0] == "nvme"


def test_shutdown_sends_nvme_flush_all_before_quit(monkeypatch):
    monkeypatch.setenv("STRATA_NVME_PERSIST", "1")
    monkeypatch.setenv("STRATA_NVME_DELTA_V2", "1")
    _, FakeEngine, _ = _install_fake_server(monkeypatch)
    eng = FakeEngine()
    proc = _FakeProc(eng)
    eng.proc = proc
    eng._send = lambda cmd: proc.write(cmd + "\n")
    eng.close(deadline=time.monotonic() + 20.0)
    joined = "".join(proc.sent)
    assert "STOP\n" in joined
    assert "NVME_FLUSH_ALL\n" in joined
    assert "QUIT\n" in joined
    assert joined.index("NVME_FLUSH_ALL\n") < joined.index("QUIT\n")


def test_conv_drop_and_slot_drop_clean_state(monkeypatch):
    _, FakeEngine, _ = _install_fake_server(monkeypatch)
    eng = FakeEngine()
    eng.nvme_lines = queue.Queue()
    eng.proc = _FakeProc(eng)
    eng.session_leases = nvme_tier.SessionLeaseRegistry(cache_dir=tempfile.gettempdir())
    key = "c" * 64
    eng.session_leases.acquire("sess-c", slot=1, held_count=1024, session_key=key)

    def _send(cmd: str):
        if cmd.startswith("CONV_DROP "):
            eng.nvme_lines.put(f"OK CONV_DROP {key} cleared=1\n")
        elif cmd.startswith("SLOT_DROP "):
            eng.nvme_lines.put("OK SLOT_DROP 1 dropped\n")

    eng._send = _send
    eng.slot_held = [[], [1, 2, 3]]
    r1 = nvme_tier.conv_drop(eng, key)
    assert r1["ok"] is True and eng.session_leases.get_lease("sess-c") is None
    r2 = nvme_tier.slot_drop(eng, 1)
    assert r2["ok"] is True and eng.slot_held[1] == []


# Exact 256 B (512-hex) golden Bloom vector emitted by C++ `SharedKvTier0Index::CacheDigestBloom256`
# for `"sess-alpha-42"` (k=4 SHA-256 11-bit probes -> bit-exact C++ <-> Python cross-language parity).
_CPP_GOLDEN_BLOOM_SESS_ALPHA_42 = (
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0001800000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000004000000000000000800000000"
)


def test_bloom256_cross_language_cpp_parity_and_or_merge():
    b = bytearray(nvme_tier.BLOOM256_BYTES)
    assert len(b) == 256
    nvme_tier.bloom256_add_key(b, "sess-alpha-42")
    hx = nvme_tier.bloom256_to_hex(bytes(b))
    assert len(hx) == 512
    assert hx == _CPP_GOLDEN_BLOOM_SESS_ALPHA_42
    assert nvme_tier.bloom256_contains(bytes(b), "sess-alpha-42") is True
    assert nvme_tier.bloom256_contains(bytes(b), "sess-unseen-999") is False

    b2 = nvme_tier.bloom256_build(["sess-beta-7"])
    merged = nvme_tier.bloom256_or(bytes(b), b2)
    assert nvme_tier.bloom256_contains(merged, "sess-alpha-42") is True
    assert nvme_tier.bloom256_contains(merged, "sess-beta-7") is True
    assert nvme_tier.bloom256_from_hex(nvme_tier.bloom256_to_hex(merged)) == merged
    assert nvme_tier.bloom256_from_hex("badhex") is None


def test_nvme_cache_status_parses_bloom_digest_epoch_and_health_piggyback(monkeypatch):
    import json
    import urllib.request
    from serve import server

    # 1. Verify nvme_cache_status parses C++ cache_digest + cache_epoch + evicted_keys
    monkeypatch.setenv("STRATA_NVME_PERSIST", "1")
    _, FakeEngine, _ = _install_fake_server(monkeypatch)
    eng = FakeEngine()
    eng.nvme_lines = queue.Queue()
    eng.proc = _FakeProc(eng)
    cpp_hex = _CPP_GOLDEN_BLOOM_SESS_ALPHA_42

    def _send_status(cmd: str):
        if cmd == "NVME_CACHE_STATUS":
            eng.nvme_lines.put(
                f"NVME_CACHE_STATUS ram_entries=2 disk_entries=1 evicted_keys=ev-old-1,ev-old-2 "
                f"compat_key=ckpt1234 cache_digest={cpp_hex} cache_epoch=42\n"
            )

    eng._send = _send_status
    st = eng.nvme_cache_status(force=True)
    assert st is not None
    assert st["cache_digest"] == cpp_hex
    assert st["cache_epoch"] == 42
    assert st["evicted_keys"] == ["ev-old-1", "ev-old-2"]
    assert st["compat_key"] == "ckpt1234"
    assert eng._last_nvme_status["cache_epoch"] == 42

    # 2. Verify live HTTP /health piggyback via server.make_handler (opt-in OFF vs ON)
    class _FakeHealthSvc:
        model = "qwen4-test"
        family = "qwen4"
        api_key = ""
        api_keys = {}
        images = None
        allowed_hosts = ["*"]
        any_host = True
        cors_origins = []
        trusted_origins = []
        host_names = []
        api_monitor = False
        mcp = None
        status_lock = threading.Lock()
        active_cancels = set()
        started_at = 1

        def __init__(self):
            self.engine = eng
            self.session_leases = nvme_tier.SessionLeaseRegistry(cache_dir=tempfile.gettempdir())
            self.session_leases.compat_key = "ckpt1234"
            self.session_leases.acquire("sess-vram-1", slot=0, held_count=8192, session_key="sess-vram-1")
            self.session_leases.acquire("sess-ram-2", slot=1, held_count=8192, session_key="sess-ram-2")
            self.session_leases.demote_to_ram("sess-ram-2")
            self.session_leases.acquire("sess-nvme-3", slot=2, held_count=8192, session_key="sess-nvme-3")
            self.session_leases.demote_to_nvme("sess-nvme-3")

        def reported_ctx(self):
            return 262144

        def has_vision(self):
            return True

        draining = False
        admission_reserved = 0

        def is_thermal_draining(self):
            return False

        def loaded(self):
            return True

    svc = _FakeHealthSvc()
    httpd = server.Server(("127.0.0.1", 0), server.make_handler(svc))
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        # Opt-in OFF -> standard /health without cache_digest
        monkeypatch.setenv("STRATA_HEALTH_CACHE_DIGEST", "0")
        monkeypatch.setenv("STRATA_NVME_PERSIST", "0")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5.0) as resp:
            body_off = json.loads(resp.read().decode("utf-8"))
        assert body_off["status"] == "ok"
        assert "cache_digest" not in body_off

        # Opt-in ON -> /health piggybacks 256 B Bloom cache_digest + per-tier Blooms + evicted_keys
        monkeypatch.setenv("STRATA_HEALTH_CACHE_DIGEST", "1")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5.0) as resp:
            body_on = json.loads(resp.read().decode("utf-8"))
        assert body_on["status"] == "ok"
        assert len(body_on["cache_digest"]) == 512
        assert body_on["compat_key"] == "ckpt1234"
        assert body_on["cache_epoch"] >= 42
        assert "ev-old-1" in body_on["evicted_keys"]

        l1_b = nvme_tier.bloom256_from_hex(body_on["cache_tier_digests"]["l1"])
        l2_b = nvme_tier.bloom256_from_hex(body_on["cache_tier_digests"]["l2"])
        l3_b = nvme_tier.bloom256_from_hex(body_on["cache_tier_digests"]["l3"])
        comb_b = nvme_tier.bloom256_from_hex(body_on["cache_digest"])
        assert nvme_tier.bloom256_contains(l1_b, "sess-vram-1")
        assert nvme_tier.bloom256_contains(l2_b, "sess-ram-2")
        assert nvme_tier.bloom256_contains(l3_b, "sess-nvme-3")
        assert nvme_tier.bloom256_contains(l3_b, "sess-alpha-42")  # merged from C++ Bloom!
        assert nvme_tier.bloom256_contains(comb_b, "sess-vram-1")
        assert nvme_tier.bloom256_contains(comb_b, "sess-alpha-42")
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=2.0)


def test_r2_health_digest_env_propagation_and_digest_without_nvme_persist(monkeypatch):
    """cfg['env'] propagates STRATA_HEALTH_CACHE_DIGEST & L2/PLE flags, and nvme_cache_status works when digest is ON."""
    for k in ("STRATA_NVME_PERSIST", "STRATA_HEALTH_CACHE_DIGEST", "STRATA_L2_GDN_COMPRESS", "STRATA_L2_PARK_MIN_TOKENS"):
        monkeypatch.delenv(k, raising=False)
    _, FakeEngine, _ = _install_fake_server(monkeypatch)
    nvme_tier._refresh_env_settings(
        {
            "env": {
                "STRATA_HEALTH_CACHE_DIGEST": "1",
                "STRATA_L2_GDN_COMPRESS": "1",
                "STRATA_L2_PARK_MIN_TOKENS": "4096",
            }
        }
    )
    assert os.environ["STRATA_HEALTH_CACHE_DIGEST"] == "1"
    assert os.environ["STRATA_L2_GDN_COMPRESS"] == "1"
    assert os.environ["STRATA_L2_PARK_MIN_TOKENS"] == "4096"

    # Even with STRATA_NVME_PERSIST=0, nvme_cache_status queries C++ cache_digest when STRATA_HEALTH_CACHE_DIGEST=1!
    eng = FakeEngine()
    eng.nvme_lines = queue.Queue()
    eng.proc = _FakeProc(eng)
    eng._send = lambda cmd: eng.nvme_lines.put(
        f"NVME_CACHE_STATUS persist=0 delta_v2=0 compat_key=pp4abc12 evicted_keys=none "
        f"cache_digest={_CPP_GOLDEN_BLOOM_SESS_ALPHA_42} cache_epoch=7\n"
    ) if cmd == "NVME_CACHE_STATUS" else None
    st = eng.nvme_cache_status(force=True, timeout=0.5)
    assert st is not None
    assert st["cache_epoch"] == 7
    assert st["compat_key"] == "pp4abc12"
    assert st["cache_digest"] == _CPP_GOLDEN_BLOOM_SESS_ALPHA_42


