#!/usr/bin/env python3
"""Unit tests for Phase 1A nvme_reaper.py, server.py ConvCacheLog, and prometheus.py metrics."""
import os
import sys
import tempfile
import time
from pathlib import Path

WT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WT / "terminal"))

from serve.nvme_reaper import NvmeReaper, _GIB
from serve.server import ConvCacheLog
from serve import prometheus


def test_reaper_watermarks_and_tmp_guard() -> None:
    with tempfile.TemporaryDirectory() as td:
        for k in ("STRATA_NVME_HIGH_BYTES", "STRATA_NVME_HIGH_GIB", "STRATA_NVME_LOW_BYTES", "STRATA_NVME_LOW_GIB",
                  "STRATA_NVME_DELTA_V2", "STRATA_SEGPOOL_V2", "STRATA_MERKLE_CACHE"):
            os.environ.pop(k, None)
        reaper_def = NvmeReaper(root_dir=td, pid_alive_fn=lambda pid: pid == os.getpid())
        assert reaper_def.high_bytes == 700 * _GIB, f"default-0 expected 700 GiB high, got {reaper_def.high_bytes}"
        assert reaper_def.low_bytes == 600 * _GIB, f"default-0 expected 600 GiB low, got {reaper_def.low_bytes}"
        os.environ["STRATA_NVME_DELTA_V2"] = "1"
        try:
            reaper = NvmeReaper(root_dir=td, pid_alive_fn=lambda pid: pid == os.getpid())
            assert reaper.high_bytes == 200 * _GIB, f"opt-in expected 200 GiB high, got {reaper.high_bytes}"
            assert reaper.low_bytes == 180 * _GIB, f"opt-in expected 180 GiB low, got {reaper.low_bytes}"
        finally:
            os.environ.pop("STRATA_NVME_DELTA_V2", None)
        reaper.ensure_dirs()

        tmp_dir = Path(td) / "tmp"
        # Fresh non-PID .tmp (< 30m) MUST NOT be unlinked (prevents race!)
        fresh_tmp = tmp_dir / "anon_fresh.tmp"
        fresh_tmp.write_bytes(b"fresh")
        # Stale non-PID .tmp (> 30m) MUST be unlinked via .shard.lock + flock + fstat!
        stale_tmp = tmp_dir / "anon_stale.tmp"
        stale_tmp.write_bytes(b"stale")
        # Dead-PID .tmp MUST be unlinked via .shard.lock + flock + fstat!
        dead_tmp = tmp_dir / "999999_dead.tmp"
        dead_tmp.write_bytes(b"dead")
        now = time.time()
        os.utime(stale_tmp, (now - 2400, now - 2400))
        # Stale live-PID .tmp MUST NOT be unlinked!
        live_tmp = tmp_dir / f"{os.getpid()}_live.tmp"
        live_tmp.write_bytes(b"live")
        os.utime(live_tmp, (now - 2400, now - 2400))

        swept = reaper.sweep_tmp_orphans(now=now)
        assert swept == 2, f"expected 2 swept (stale non-PID + dead-PID), got {swept}"
        assert fresh_tmp.exists(), "fresh (<30m) non-PID tmp must not be deleted"
        assert not stale_tmp.exists(), "stale (>30m) non-PID tmp must be deleted"
        assert not dead_tmp.exists(), "dead-PID tmp must be deleted"
        assert live_tmp.exists(), "live-PID tmp must not be deleted"
        assert (tmp_dir / ".shard.lock").exists(), ".shard.lock must be used for tmp sweeps"
    print("OK: test_reaper_watermarks_and_tmp_guard")


def test_metrics_export() -> None:
    with tempfile.NamedTemporaryFile("w+", delete=False) as tf:
        tf.write("strata nvme: metrics write_base=1048576 write_leaf=2097152 read=4194304 cancelled=3\n")
        tf.flush()
        log_path = tf.name
    try:
        clog = ConvCacheLog()
        st = clog.poll(log_path, 0)
        assert st["nvme_spill_write_bytes_base"] == 1048576
        assert st["nvme_spill_write_bytes_leaf"] == 2097152
        assert st["nvme_spill_read_bytes"] == 4194304
        assert st["nvme_spill_cancelled"] == 3

        metrics_dict = {
            "engine": {"model": "Qwen4-35B-A3B", "max_context": 262144},
            "live": {"state": "idle"},
            "totals": {"prompt_tokens": 100, "reused": 50, "output_tokens": 10, "prompt_ms": 10, "decode_ms": 20},
            "hardware": {},
            "requests": [],
            "nvme_spill": {
                "write_bytes_base": st["nvme_spill_write_bytes_base"],
                "write_bytes_leaf": st["nvme_spill_write_bytes_leaf"],
                "read_bytes": st["nvme_spill_read_bytes"],
                "cancelled": st["nvme_spill_cancelled"],
                "cache_disk_bytes": 123456789,
            },
        }
        lat = {k: ([0] * len(prometheus.BUCKETS), 0.0, 0) for k in ("ttft", "itl", "e2e")}
        rendered = prometheus.render(metrics_dict, lat)
        assert 'strata_nvme_spill_write_bytes_total{model_name="Qwen4-35B-A3B",tier="base"} 1048576' in rendered
        assert 'strata_nvme_spill_write_bytes_total{model_name="Qwen4-35B-A3B",tier="leaf"} 2097152' in rendered
        assert 'strata_nvme_spill_read_bytes_total{model_name="Qwen4-35B-A3B"} 4194304' in rendered
        assert 'strata_nvme_spill_cancelled_total{model_name="Qwen4-35B-A3B"} 3' in rendered
        assert 'strata_cache_disk_bytes{model_name="Qwen4-35B-A3B"} 123456789' in rendered
    finally:
        os.unlink(log_path)
    print("OK: test_metrics_export")


def test_delta_v2_sidecar_accounting_touch_ttl_lru() -> None:
    with tempfile.TemporaryDirectory() as td:
        k1 = "a" * 64
        k2 = "b" * 64
        reaper = NvmeReaper(
            root_dir=td,
            ttl_sec=3600.0,
            high_bytes=5000,
            low_bytes=3000,
            min_free_bytes=0,
            touch_min_interval_sec=60.0,
        )
        reaper.ensure_dirs()
        s1_dir = Path(td) / "sessions" / k1[:2]
        s2_dir = Path(td) / "sessions" / k2[:2]
        s1_dir.mkdir(parents=True, exist_ok=True)
        s2_dir.mkdir(parents=True, exist_ok=True)

        # Session k1: ONLY Delta V2 sidecars (.strsess.gdn.slots + .strsess.qsa.delta, no legacy .strsess)
        f1_gdn = s1_dir / f"{k1}.strsess.gdn.slots"
        f1_qsa = s1_dir / f"{k1}.strsess.qsa.delta"
        f1_gdn.write_bytes(b"G" * 2048)
        f1_qsa.write_bytes(b"Q" * 1500)

        # Session k2: Delta V2 sidecars (newer, smaller)
        f2_gdn = s2_dir / f"{k2}.strsess.gdn.slots"
        f2_qsa = s2_dir / f"{k2}.strsess.qsa.delta"
        f2_gdn.write_bytes(b"g" * 1200)
        f2_qsa.write_bytes(b"q" * 1200)

        now = time.time()
        os.utime(f1_gdn, (now - 100, now - 100))
        os.utime(f1_qsa, (now - 100, now - 100))
        os.utime(f2_gdn, (now - 10, now - 10))
        os.utime(f2_qsa, (now - 10, now - 10))

        entries, total = reaper.scan_catalog()
        assert len(entries) == 2, f"expected 2 grouped delta_v2 sessions, got {len(entries)}"
        assert total == 2048 + 1500 + 1200 + 1200, f"expected 5948 bytes, got {total}"

        # touch_key must work on Delta V2-only session keys
        assert reaper.touch_key(k2, is_base=False, now=now), "touch_key must touch Delta V2 sidecars"

        # LRU reaping (total=5948 > high=5000 -> reap oldest k1 down to <= low=3000)
        stats = reaper.run_reap_pass(now=now)
        assert stats["reaped_lru"] == 1, f"expected 1 LRU reap, got {stats}"
        assert stats["reaped_bytes"] == 3548, f"expected 3548 reaped bytes, got {stats}"
        assert stats["total_bytes"] == 2400, f"expected 2400 remaining bytes, got {stats}"
        assert not f1_gdn.exists() and not f1_qsa.exists(), "both Delta V2 sidecars for k1 must be unlinked together"
        assert f2_gdn.exists() and f2_qsa.exists(), "newer k2 sidecars must survive LRU"

        # TTL reaping on k2
        os.utime(f2_gdn, (now - 7200, now - 7200))
        os.utime(f2_qsa, (now - 7200, now - 7200))
        stats2 = reaper.run_reap_pass(now=now)
        assert stats2["reaped_ttl"] == 1, f"expected 1 TTL reap, got {stats2}"
        assert stats2["total_bytes"] == 0, f"expected 0 bytes after TTL reap, got {stats2}"
        assert not f2_gdn.exists() and not f2_qsa.exists(), "TTL must reap both Delta V2 sidecars"
    print("OK: test_delta_v2_sidecar_accounting_touch_ttl_lru")


if __name__ == "__main__":
    test_reaper_watermarks_and_tmp_guard()
    test_metrics_export()
    test_delta_v2_sidecar_accounting_touch_ttl_lru()
    print("PASS: test_cache_p1a_metrics_reaper")
