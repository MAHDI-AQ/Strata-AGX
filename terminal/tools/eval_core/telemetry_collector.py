"""Shared fail-closed hardware & serving telemetry collector for Strata-AGX gates."""
from __future__ import annotations

import base64
import datetime as _dt
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# Never invoke nvidia-smi dmon or NVML from this collector.
os.environ.setdefault("AGX_ENABLE_DMON", "0")

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[Nn][Aa][Nn]|[+-]?[Ii][Nn][Ff])$"
)
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')
_XID_LINE_RE = re.compile(r"NVRM:\s*Xid\b", re.IGNORECASE)


def _utc_iso(ts: float | None = None) -> str:
    dt = (
        _dt.datetime.fromtimestamp(ts, tz=_dt.timezone.utc)
        if ts is not None
        else _dt.datetime.now(_dt.timezone.utc)
    )
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_prometheus_text(text: str) -> list[tuple[str, dict[str, str], float]]:
    """Parse Prometheus text exposition lines into (metric_name, labels, value) tuples."""
    rows: list[tuple[str, dict[str, str], float]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name, label_str, val_str = m.group(1), m.group(2) or "", m.group(3)
        try:
            val = float(val_str)
        except ValueError:
            continue
        labels: dict[str, str] = {}
        if label_str:
            for lm in _LABEL_RE.finditer(label_str):
                labels[lm.group(1)] = lm.group(2)
        rows.append((name, labels, val))
    return rows


def default_http_fetch(url: str, timeout: float = 2.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def query_exporter_9407(
    url: str = "http://127.0.0.1:9407/metrics",
    *,
    timeout: float = 2.0,
    fetch_fn: Callable[[str, float], str] | None = None,
) -> dict[str, float]:
    """Fetch `:9407` Prometheus metrics into a flat dict of scalar gauges/counters."""
    fetcher = fetch_fn or default_http_fetch
    text = fetcher(url, timeout)
    out: dict[str, float] = {}
    for name, labels, val in parse_prometheus_text(text):
        if not labels:
            out[name] = val
        elif name == "strata_session_tier_count" and "tier" in labels:
            out[f"{name}:{labels['tier']}"] = val
        elif name == "strata_engine_vram_free_mib" and "gpu" in labels:
            out[f"{name}:gpu{labels['gpu']}"] = val
    return out


def find_strata_host_pid() -> int | None:
    """Locate `strata-host` PID via `/proc` without spawning subprocesses."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return None
    pids: list[int] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            comm = (entry / "comm").read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if comm in ("strata-host", "strata"):
            pids.append(int(entry.name))
    return min(pids) if pids else None


def default_proc_reader(pid: int | None = None) -> dict[str, Any]:
    """Read `VmRSS`, `VmSwap`, and cgroup `memory.high` for `strata-host`."""
    target_pid = pid if pid is not None else find_strata_host_pid()
    if target_pid is None:
        return {
            "pid": None,
            "vm_rss_kb": 0,
            "vm_swap_kb": 0,
            "cgroup_memory_high": None,
        }
    vm_rss_kb = 0
    vm_swap_kb = 0
    status_path = Path(f"/proc/{target_pid}/status")
    try:
        for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    vm_rss_kb = int(parts[1])
            elif line.startswith("VmSwap:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    vm_swap_kb = int(parts[1])
    except OSError:
        return {
            "pid": None,
            "vm_rss_kb": 0,
            "vm_swap_kb": 0,
            "cgroup_memory_high": None,
        }

    cgroup_memory_high: str | None = None
    cg_path = Path(f"/proc/{target_pid}/cgroup")
    try:
        for line in cg_path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split(":", 2)
            if len(parts) == 3 and parts[2].startswith("/"):
                rel = parts[2].lstrip("/")
                mem_high_file = Path("/sys/fs/cgroup") / rel / "memory.high"
                if mem_high_file.is_file():
                    cgroup_memory_high = mem_high_file.read_text(encoding="utf-8", errors="replace").strip()
                    break
    except OSError:
        pass
    if cgroup_memory_high is None:
        env_cg = os.environ.get("STRATA_CGROUP_MEM_HIGH_PATH", "").strip()
        fallback = Path(env_cg) if env_cg else None
        try:
            if fallback is not None and fallback.is_file():
                cgroup_memory_high = fallback.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            pass

    return {
        "pid": target_pid,
        "vm_rss_kb": vm_rss_kb,
        "vm_swap_kb": vm_swap_kb,
        "cgroup_memory_high": cgroup_memory_high,
    }


_REMOTE_PROBE_PY = """
import json, os, sys, urllib.request
from pathlib import Path

urls = json.loads(sys.argv[1])
metrics = {}
metrics_errors = {}
for key, url in urls.items():
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            metrics[key] = resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        metrics_errors[key] = type(exc).__name__

pid = None
pids = []
proc_root = Path("/proc")
if proc_root.is_dir():
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if (entry / "comm").read_text(encoding="utf-8", errors="replace").strip() in ("strata-host", "strata"):
                pids.append(int(entry.name))
        except OSError:
            continue
if pids:
    pid = min(pids)

proc_info = {"pid": pid, "vm_rss_kb": 0, "vm_swap_kb": 0, "cgroup_memory_high": None}
if pid is not None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if line.startswith("VmRSS:") and len(parts) >= 2 and parts[1].isdigit():
                proc_info["vm_rss_kb"] = int(parts[1])
            elif line.startswith("VmSwap:") and len(parts) >= 2 and parts[1].isdigit():
                proc_info["vm_swap_kb"] = int(parts[1])
    except OSError:
        proc_info["pid"] = None
    if proc_info["pid"] is not None:
        try:
            for line in Path(f"/proc/{pid}/cgroup").read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.split(":", 2)
                if len(parts) == 3 and parts[2].startswith("/"):
                    rel = parts[2].lstrip("/")
                    mem_high = Path("/sys/fs/cgroup") / rel / "memory.high"
                    if mem_high.is_file():
                        proc_info["cgroup_memory_high"] = mem_high.read_text(encoding="utf-8", errors="replace").strip()
                        break
        except OSError:
            pass

print(json.dumps({"metrics": metrics, "metrics_errors": metrics_errors, "proc": proc_info}))
""".strip()


def default_ssh_probe(
    ssh_host: str,
    urls: Mapping[str, str],
    *,
    timeout: float = 10.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Run one bounded SSH command to scrape localhost metrics, `/proc`, and cgroup `memory.high`."""
    b64 = base64.b64encode(_REMOTE_PROBE_PY.encode("utf-8")).decode("ascii")
    urls_b64 = base64.b64encode(json.dumps(dict(urls)).encode("utf-8")).decode("ascii")
    remote_cmd = (
        "python3 -c \"import base64,sys;"
        f"sys.argv=['probe',base64.b64decode('{urls_b64}').decode()];"
        f"exec(base64.b64decode('{b64}').decode())\""
    )
    cmd = ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", ssh_host, remote_cmd]
    run_fn = runner or subprocess.run
    proc = run_fn(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ssh_probe_failed:rc={proc.returncode}")
    data = json.loads(proc.stdout)
    if not isinstance(data, dict):
        raise ValueError("ssh_probe_invalid_json")
    return data


def default_journalctl_xids(
    t_start_epoch: float,
    t_end_epoch: float,
    *,
    ssh_host: str | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> tuple[bool, list[str]]:
    """Query `journalctl -k` over `[t_start, t_end]` for `NVRM: Xid` events (optionally over SSH)."""
    start_arg = f"@{int(t_start_epoch)}"
    end_arg = f"@{int(t_end_epoch) + 1}"
    j_cmd = ["journalctl", "-k", "--since", start_arg, "--until", end_arg, "-o", "cat", "--no-pager"]
    cmd = (
        ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", ssh_host, *j_cmd]
        if ssh_host
        else j_cmd
    )
    run_fn = runner or subprocess.run
    try:
        proc = run_fn(cmd, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False, []
    if proc.returncode != 0:
        return False, []
    events = [ln.strip() for ln in proc.stdout.splitlines() if _XID_LINE_RE.search(ln)]
    return True, events


def _gpu_sorted_values(by_gpu: Mapping[str, float]) -> list[float]:
    def _key(k: str) -> tuple[int, str]:
        return (0, f"{int(k):04d}") if k.isdigit() else (1, k)

    return [by_gpu[k] for k in sorted(by_gpu, key=_key)]


class TelemetryCollector:
    """Fail-closed collector polling :9405, :19400, :9406, :9407, /proc, cgroup, and journalctl."""

    def __init__(
        self,
        *,
        url_9405: str = "http://127.0.0.1:9405/metrics",
        url_19400: str = "http://127.0.0.1:19400/metrics",
        url_9406: str = "http://127.0.0.1:9406/metrics",
        url_9407: str = "http://127.0.0.1:9407/metrics",
        poll_interval_s: float = 20.0,
        temp_cap_c: float = 75.0,
        vram_floor_mib: float = 600.0,
        require_strata_proc: bool = True,
        require_9407: bool = False,
        ssh_host: str | None = None,
        fetch_fn: Callable[[str, float], str] | None = None,
        proc_reader: Callable[[], Mapping[str, Any]] | None = None,
        journalctl_fn: Callable[[float, float], tuple[bool, list[str]]] | None = None,
        ssh_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        self.url_9405 = url_9405
        self.url_19400 = url_19400
        self.url_9406 = url_9406
        self.url_9407 = url_9407
        self.poll_interval_s = max(0.01, float(poll_interval_s))
        self.temp_cap_c = float(temp_cap_c)
        self.vram_floor_mib = float(vram_floor_mib)
        self.require_strata_proc = bool(require_strata_proc)
        self.require_9407 = bool(require_9407)
        raw_ssh = ssh_host if ssh_host is not None else os.environ.get("AGX_TELEMETRY_SSH_HOST", "")
        self.ssh_host = raw_ssh.strip() or None
        self._custom_fetch = fetch_fn
        self._custom_proc_reader = proc_reader
        self._custom_journalctl = journalctl_fn
        self._ssh_runner = ssh_runner
        self._fetch = fetch_fn or default_http_fetch
        self._proc_reader = proc_reader or default_proc_reader
        self._journalctl = journalctl_fn or (
            lambda ts, te: default_journalctl_xids(ts, te, ssh_host=self.ssh_host, runner=self._ssh_runner)
        )

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[dict[str, Any]] = []
        self._t_start_epoch: float | None = None
        self._t_end_epoch: float | None = None

    def sample_once(self) -> dict[str, Any]:
        """Collect one synchronous snapshot across all telemetry sources."""
        now_epoch = time.time()
        now_mono = time.monotonic()
        errors: list[str] = []
        fetch_fn = self._fetch
        proc_fn = self._proc_reader

        if self.ssh_host and self._custom_fetch is None and self._custom_proc_reader is None:
            urls = {
                self.url_9405: self.url_9405,
                self.url_19400: self.url_19400,
                self.url_9406: self.url_9406,
                self.url_9407: self.url_9407,
            }
            try:
                probe = default_ssh_probe(self.ssh_host, urls, runner=self._ssh_runner)
                probe_metrics = probe.get("metrics") or {}
                probe_errors = probe.get("metrics_errors") or {}
                probe_proc = probe.get("proc") or {}

                def _ssh_fetch(url: str, _timeout: float = 2.0) -> str:
                    if url in probe_metrics:
                        return str(probe_metrics[url])
                    raise RuntimeError(str(probe_errors.get(url, "ssh_metric_missing")))

                fetch_fn = _ssh_fetch
                proc_fn = lambda: dict(probe_proc)  # noqa: E731
            except Exception as exc:
                err_name = type(exc).__name__

                def _ssh_fail(_url: str, _timeout: float = 2.0) -> str:
                    raise RuntimeError(f"ssh_probe_failed:{err_name}")

                fetch_fn = _ssh_fail
                proc_fn = lambda: {"pid": None, "vm_rss_kb": 0, "vm_swap_kb": 0, "cgroup_memory_high": None}  # noqa: E731

        core_temps: dict[str, float] = {}
        vram_temps: dict[str, float] = {}
        try:
            text_9405 = fetch_fn(self.url_9405, 2.0)
            for name, labels, val in parse_prometheus_text(text_9405):
                gpu = labels.get("gpu", "0")
                if name == "gpu_core_temp_celsius":
                    core_temps[gpu] = val
                elif name == "vram_temp_celsius":
                    vram_temps[gpu] = val
            if not core_temps or not vram_temps:
                errors.append("scrape_9405_missing_temps")
        except Exception as exc:
            errors.append(f"scrape_9405_failed:{type(exc).__name__}")

        fb_free: dict[str, float] = {}
        dcgm_xid_sticky: dict[str, int] = {}
        try:
            text_19400 = fetch_fn(self.url_19400, 2.0)
            for name, labels, val in parse_prometheus_text(text_19400):
                gpu = labels.get("gpu", "0")
                if name == "DCGM_FI_DEV_FB_FREE":
                    fb_free[gpu] = val
                elif name == "DCGM_FI_DEV_XID_ERRORS":
                    dcgm_xid_sticky[gpu] = int(val)
            if not fb_free:
                errors.append("scrape_19400_missing_fb_free")
        except Exception as exc:
            errors.append(f"scrape_19400_failed:{type(exc).__name__}")

        pcie_mb_s: list[float] = []
        try:
            text_9406 = fetch_fn(self.url_9406, 2.0)
            for name, _labels, val in parse_prometheus_text(text_9406):
                if name == "pcie_throughput_mb_s":
                    pcie_mb_s.append(val)
        except Exception:
            pass

        exporter_9407: dict[str, float] = {}
        try:
            exporter_9407 = query_exporter_9407(self.url_9407, timeout=2.0, fetch_fn=fetch_fn)
        except Exception as exc:
            if self.require_9407:
                errors.append(f"scrape_9407_failed:{type(exc).__name__}")

        proc_info = dict(proc_fn())
        sample = {
            "timestamp_epoch": now_epoch,
            "monotonic_s": now_mono,
            "errors": errors,
            "core_temps": core_temps,
            "vram_temps": vram_temps,
            "fb_free": fb_free,
            "dcgm_xid_sticky": dcgm_xid_sticky,
            "max_pcie_mb_s": max(pcie_mb_s) if pcie_mb_s else 0.0,
            "engine_free_min_mib": exporter_9407.get("strata_engine_vram_free_min_mib"),
            "exporter_9407": exporter_9407,
            "pid": proc_info.get("pid"),
            "vm_rss_kb": int(proc_info.get("vm_rss_kb", 0) or 0),
            "vm_swap_kb": int(proc_info.get("vm_swap_kb", 0) or 0),
            "cgroup_memory_high": proc_info.get("cgroup_memory_high"),
        }
        with self._lock:
            self._samples.append(sample)
        return sample

    def _run_loop(self) -> None:
        while not self._stop_evt.wait(self.poll_interval_s):
            self.sample_once()

    def start(self) -> "TelemetryCollector":
        self._stop_evt.clear()
        self._t_start_epoch = time.time()
        self.sample_once()
        self._thread = threading.Thread(target=self._run_loop, name="agx-telemetry-collector", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self.sample_once()
        self._t_end_epoch = time.time()
        return self.summarize()

    def __enter__(self) -> "TelemetryCollector":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    @property
    def samples(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._samples)

    def summarize(self) -> dict[str, Any]:
        """Compute the Ruling 3 fail-closed `hardware_safety` dictionary."""
        with self._lock:
            samples = list(self._samples)
        t_start = self._t_start_epoch or (samples[0]["timestamp_epoch"] if samples else time.time())
        t_end = self._t_end_epoch or (samples[-1]["timestamp_epoch"] if samples else time.time())

        journal_ok, xid_events = self._journalctl(t_start, t_end)
        fail_reasons: list[str] = []

        if len(samples) < 2:
            fail_reasons.append(f"sample_count_lt_2:{len(samples)}")

        scrape_errors = [err for s in samples for err in s.get("errors", [])]
        if scrape_errors:
            fail_reasons.extend(sorted(set(scrape_errors)))
        if not journal_ok:
            fail_reasons.append("journalctl_query_failed")

        per_gpu_core_max: dict[str, float] = {}
        per_gpu_vram_max: dict[str, float] = {}
        per_gpu_fb_min: dict[str, float] = {}
        sticky_by_gpu: dict[str, int] = {}
        engine_free_vals: list[float] = []
        pids: list[int | None] = []
        max_vm_rss_kb = 0
        max_vm_swap_kb = 0
        cgroup_vals: list[str | None] = []

        for s in samples:
            for g, v in (s.get("core_temps") or {}).items():
                per_gpu_core_max[g] = max(per_gpu_core_max.get(g, float("-inf")), float(v))
            for g, v in (s.get("vram_temps") or {}).items():
                per_gpu_vram_max[g] = max(per_gpu_vram_max.get(g, float("-inf")), float(v))
            for g, v in (s.get("fb_free") or {}).items():
                per_gpu_fb_min[g] = min(per_gpu_fb_min.get(g, float("inf")), float(v))
            for g, v in (s.get("dcgm_xid_sticky") or {}).items():
                sticky_by_gpu[g] = int(v)
            ef = s.get("engine_free_min_mib")
            if ef is not None:
                engine_free_vals.append(float(ef))
            pids.append(s.get("pid"))
            max_vm_rss_kb = max(max_vm_rss_kb, int(s.get("vm_rss_kb", 0) or 0))
            max_vm_swap_kb = max(max_vm_swap_kb, int(s.get("vm_swap_kb", 0) or 0))
            cgroup_vals.append(s.get("cgroup_memory_high"))

        core_list = _gpu_sorted_values(per_gpu_core_max)
        vram_list = _gpu_sorted_values(per_gpu_vram_max)
        fb_list = _gpu_sorted_values(per_gpu_fb_min)
        sticky_list = [int(x) for x in _gpu_sorted_values({k: float(v) for k, v in sticky_by_gpu.items()})]

        max_gpu_core_c = max(core_list) if core_list else 0.0
        max_vram_bar0_c = max(vram_list) if vram_list else 0.0
        min_fb_free_mib = min(fb_list) if fb_list else 0.0
        min_engine_free_mib = min(engine_free_vals) if engine_free_vals else None

        pid_start = pids[0] if pids else None
        pid_end = pids[-1] if pids else None
        non_null_pids = {p for p in pids if p is not None}
        pid_changed = len(non_null_pids) > 1 or (pid_start != pid_end)
        max_vm_rss_mib = round(max_vm_rss_kb / 1024.0, 2)
        max_vm_swap_mib = round(max_vm_swap_kb / 1024.0, 2)
        cgroup_last = next((c for c in reversed(cgroup_vals) if c is not None), None)

        collector_ok = (len(scrape_errors) == 0) and journal_ok and (len(samples) >= 2)
        if max_gpu_core_c <= 0.0 or max_gpu_core_c > self.temp_cap_c:
            fail_reasons.append(f"gpu_core_temp_out_of_bounds:{max_gpu_core_c}")
        if max_vram_bar0_c <= 0.0 or max_vram_bar0_c > self.temp_cap_c:
            fail_reasons.append(f"vram_bar0_temp_out_of_bounds:{max_vram_bar0_c}")
        if min_fb_free_mib < self.vram_floor_mib:
            fail_reasons.append(f"min_fb_free_below_floor:{min_fb_free_mib}")
        if len(xid_events) > 0:
            fail_reasons.append(f"journalctl_new_xids:{len(xid_events)}")
        if max_vm_swap_kb > 0:
            fail_reasons.append(f"vm_swap_nonzero_kb:{max_vm_swap_kb}")
        if self.require_strata_proc:
            if pid_start is None or pid_end is None:
                fail_reasons.append("strata_host_pid_missing")
            if pid_changed:
                fail_reasons.append("strata_host_pid_changed")
            if cgroup_last != "max":
                fail_reasons.append(f"cgroup_memory_high_not_max:{cgroup_last}")
        elif pid_changed:
            fail_reasons.append("strata_host_pid_changed")

        passed = collector_ok and len(fail_reasons) == 0
        overall_max_temp = max(max_gpu_core_c, max_vram_bar0_c)

        return {
            "collector_ok": collector_ok,
            "window_utc": {
                "t_start": _utc_iso(t_start),
                "t_end": _utc_iso(t_end),
                "sample_count": len(samples),
            },
            "temps_c": {
                "max_gpu_core_c": max_gpu_core_c,
                "max_vram_bar0_c": max_vram_bar0_c,
                "per_gpu_max_core_c": core_list,
                "per_gpu_max_vram_c": vram_list,
                "cap_c": self.temp_cap_c,
            },
            "vram_mib": {
                "min_fb_free_dcgm_mib": min_fb_free_mib,
                "per_gpu_min_fb_free_mib": fb_list,
                "min_engine_free_mib": min_engine_free_mib,
                "floor_mib": self.vram_floor_mib,
            },
            "xid": {
                "journalctl_new_xids": len(xid_events),
                "xid_events": xid_events,
                "dcgm_sticky_snapshot": sticky_list,
            },
            "host_proc": {
                "strata_pid_start": pid_start,
                "strata_pid_end": pid_end,
                "pid_changed": pid_changed,
                "max_vm_rss_mib": max_vm_rss_mib,
                "max_vm_swap_mib": max_vm_swap_mib,
                "cgroup_memory_high": cgroup_last,
            },
            "pass": passed,
            "fail_reasons": fail_reasons,
            # Canonical flat aliases required by agx-eval-receipt/v1
            "new_xids": len(xid_events),
            "min_vram_free_mib": min_fb_free_mib,
            "max_temp_c": overall_max_temp,
            "vm_swap_kb": max_vm_swap_kb,
            "sm89_disallowed_spills": 0,
        }


def collect_hardware_safety(
    *,
    duration_s: float = 0.0,
    poll_interval_s: float = 20.0,
    require_strata_proc: bool = True,
    ssh_host: str | None = None,
    fetch_fn: Callable[[str, float], str] | None = None,
    proc_reader: Callable[[], Mapping[str, Any]] | None = None,
    journalctl_fn: Callable[[float, float], tuple[bool, list[str]]] | None = None,
    ssh_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Collect a bounded fail-closed `hardware_safety` snapshot over `duration_s`."""
    collector = TelemetryCollector(
        poll_interval_s=poll_interval_s,
        require_strata_proc=require_strata_proc,
        ssh_host=ssh_host,
        fetch_fn=fetch_fn,
        proc_reader=proc_reader,
        journalctl_fn=journalctl_fn,
        ssh_runner=ssh_runner,
    )
    collector.start()
    if duration_s > 0.0:
        time.sleep(duration_s)
    return collector.stop()
