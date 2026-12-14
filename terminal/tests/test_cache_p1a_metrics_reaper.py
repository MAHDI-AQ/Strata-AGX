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


if __name__ == "__main__":
    test_reaper_watermarks_and_tmp_guard()
    test_metrics_export()
    print("PASS: test_cache_p1a_metrics_reaper")
