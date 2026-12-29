#!/usr/bin/env python3
"""Offline unit tests for tools/agx/ampere_host_affinity_tune.sh.

Runs cleanly on both Windows (via Git Bash, never WSL bash.exe) and POSIX/Linux.
Verifies hybrid P-core/E-core topology splits, strict vCPU 0 IRQ exclusion,
dry-run JSON schema, Windows host power-plan guide output, fail-closed CLI
validation, and zero-codename / public-boundary cleanliness.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent / "ampere_host_affinity_tune.sh"


def _find_bash() -> str:
    if os.name == "nt":
        candidates = [
            Path(r"C:\Program Files\Git\bin\bash.exe"),
            Path(r"C:\Program Files\Git\usr\bin\bash.exe"),
            Path(r"C:\Program Files (x86)\Git\bin\bash.exe"),
        ]
        for cand in candidates:
            if cand.is_file():
                return str(cand)
        found = shutil.which("bash")
        if found and "system32" not in found.lower():
            return found
        pytest.skip("Git Bash not found on Windows host")
    found = shutil.which("bash")
    if not found:
        pytest.skip("bash not found in PATH")
    return found


def _to_bash_path(p: Path) -> str:
    s = str(p.resolve())
    if os.name == "nt" and len(s) >= 2 and s[1] == ":":
        drive = s[0].lower()
        rest = s[2:].replace("\\", "/")
        return f"/{drive}{rest}"
    return s.replace("\\", "/")


def _run_script(*args: str) -> subprocess.CompletedProcess[str]:
    bash = _find_bash()
    cmd = [bash, _to_bash_path(SCRIPT), *args]
    env = os.environ.copy()
    env["MSYS_NO_PATHCONV"] = "1"
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=30,
        check=False,
    )


def _expand_cpulist(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            out.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def test_bash_syntax_and_lf_endings() -> None:
    raw = SCRIPT.read_bytes()
    assert b"\r\n" not in raw, "ampere_host_affinity_tune.sh must use LF line endings"
    bash = _find_bash()
    res = subprocess.run(
        [bash, "-n", _to_bash_path(SCRIPT)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert res.returncode == 0, f"bash -n failed: {res.stderr}"


@pytest.mark.parametrize(
    ("vcpus", "want_engine", "want_vision", "want_cpu0_excl"),
    [
        (24, "1-15", "16-23", True),
        (32, "1-15", "16-31", True),
        (20, "1-11", "12-19", True),
        (16, "1-11", "12-15", True),
        (8, "1-5", "6-7", True),
        (4, "1-2", "3", True),
        (2, "1", "1", True),
        (1, "0", "0", False),
    ],
)
def test_topology_splits_and_cpu0_exclusion(
    vcpus: int, want_engine: str, want_vision: str, want_cpu0_excl: bool
) -> None:
    res = _run_script("--dry-run", "--json", "--vcpus", str(vcpus))
    assert res.returncode == 0, f"stderr={res.stderr}"
    data = json.loads(res.stdout)
    assert data["vcpus"] == vcpus
    assert data["engine_cpus"] == want_engine
    assert data["vision_cpus"] == want_vision
    assert data["cpu0_excluded"] is want_cpu0_excl
    assert data["dry_run"] is True
    assert data["applied_threads"] == 0
    if vcpus >= 2:
        assert 0 not in _expand_cpulist(data["engine_cpus"])


def test_explicit_pcore_strips_cpu0_and_honors_vision_override() -> None:
    res = _run_script(
        "--dry-run",
        "--json",
        "--vcpus",
        "24",
        "--pcore-cpus",
        "0-15",
        "--vision-cpus",
        "16-23",
    )
    assert res.returncode == 0, f"stderr={res.stderr}"
    data = json.loads(res.stdout)
    assert data["pcore_pool"] == "0-15"
    assert data["engine_cpus"] == "1-15"
    assert data["vision_cpus"] == "16-23"
    assert data["cpu0_excluded"] is True
    assert 0 not in _expand_cpulist(data["engine_cpus"])

    res2 = _run_script(
        "--dry-run",
        "--json",
        "--vcpus",
        "16",
        "--pcore-cpus",
        "1-7",
        "--vision-cpus",
        "8-15",
        "--pid",
        "12345",
    )
    assert res2.returncode == 0, f"stderr={res2.stderr}"
    d2 = json.loads(res2.stdout)
    assert d2["engine_cpus"] == "1-7"
    assert d2["vision_cpus"] == "8-15"
    assert any("taskset -acp 1-7 12345" in c for c in d2["commands"])
    assert len(d2["targets"]) == 1 and d2["targets"][0]["pid"] == 12345


def test_windows_power_guide_text_and_json() -> None:
    res = _run_script("--print-windows-power-guide")
    assert res.returncode == 0, f"stderr={res.stderr}"
    assert "powercfg /getactivescheme" in res.stdout
    assert "powercfg /setactive" in res.stdout
    assert "SUB_PCIEXPRESS" in res.stdout
    assert "HETEROPOLICY" in res.stdout

    res_j = _run_script("--dry-run", "--json", "--vcpus", "24", "--print-windows-power-guide")
    assert res_j.returncode == 0, f"stderr={res_j.stderr}"
    data = json.loads(res_j.stdout)
    assert "windows_power_guide" in data
    assert "powercfg /setactive" in data["windows_power_guide"]
    assert "nonvoluntary_ctxt_switches" in data["context_switch_guidance"]


@pytest.mark.parametrize(
    "bad_args",
    [
        ("--dry-run", "--vcpus", "0"),
        ("--dry-run", "--vcpus", "-4"),
        ("--dry-run", "--vcpus", "abc"),
        ("--dry-run", "--pid", "0"),
        ("--dry-run", "--pid", "notapid"),
        ("--dry-run", "--vcpus", "16", "--pcore-cpus", "0-16"),
        ("--dry-run", "--vcpus", "16", "--pcore-cpus", "8-4"),
        ("--dry-run", "--vcpus", "16", "--pcore-cpus", "0"),
        ("--dry-run", "--vcpus", "16", "--pcore-cpus", "bad"),
        ("--dry-run", "--vcpus", "16", "--vision-cpus", "16-23"),
        ("--dry-run", "--unknown-flag"),
    ],
)
def test_fail_closed_invalid_arguments(bad_args: tuple[str, ...]) -> None:
    res = _run_script(*bad_args)
    assert res.returncode != 0, f"expected non-zero exit for {bad_args}, got 0 (stdout={res.stdout})"
    assert "ERROR:" in res.stderr


def test_public_boundary_and_portability_clean() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    forbidden = re.compile(
        r"192\.168\.\d+\.\d+|"
        r"10\.\d+\.\d+\.\d+|"
        r"0000:[0-9a-fA-F]{2}:00\.0|"
        r"/home/[A-Za-z0-9_.-]+|"
        r"[A-Za-z]:\\Users\\|"
        r"/srv/[A-Za-z0-9_.-]+"
    )
    hits = forbidden.findall(text)
    assert not hits, f"forbidden private network/path/PCI identifier hits in {SCRIPT.name}: {hits}"
