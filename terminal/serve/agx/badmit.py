"""AGX Batch Admission (BADMIT), SessionLeaseRegistry, HRRN, Group-Spread & Adaptive Yield."""
from __future__ import annotations

import collections
import contextlib
import hashlib
import os
import queue
import threading
import time
from typing import Any


ADMIT_FIFO = os.environ.get("STRATA_ADMIT_FIFO", "0").strip() == "1"
ADMIT_INTERLEAVE_AGED = os.environ.get("STRATA_ADMIT_INTERLEAVE_AGED", "0").strip() == "1"


def _admit_interleave_aged_on() -> bool:
    if "STRATA_ADMIT_INTERLEAVE_AGED" in os.environ:
        return os.environ["STRATA_ADMIT_INTERLEAVE_AGED"].strip() == "1"
    return bool(ADMIT_INTERLEAVE_AGED)


def _hrrn_affinity_on() -> bool:
    return (
        os.environ.get("STRATA_HRRN_AFFINITY", "0").strip() == "1"
        or os.environ.get("STRATA_MERKLE_CACHE", "0").strip() == "1"
    )


def _sched_fair_max_cold_on() -> bool:
    """Opt-in gate: STRATA_SCHED_FAIR_MAX_COLD=1 (default: 0).
    Hoists STRATA_MAX_CONCURRENT_COLD_PREFILLS above HRRN_LREM=1, replaces O(W^2) slot_cv.notify_all()
    with O(1) per-entry Event wakeups + cached (l_rem, hit) refreshed on cache_epoch bumps, enforces
    lost-wakeup guards in finally:, and prevents ADMIT_MAX_WAIT_S aging from bypassing cold_active >= max_cold."""
    return os.environ.get("STRATA_SCHED_FAIR_MAX_COLD", "0").strip() == "1" 



def _parse_prep_window_ms_env() -> int:
    raw = (os.environ.get("STRATA_BATCH_ADMIT_PREP_WINDOW_MS") or "").strip().lower()
    if not raw or raw in ("0", "off", "false", "no"):
        return 0
    if raw in ("on", "true", "yes"):
        return 80
    return max(0, min(5000, int(raw)))


def _parse_heavy_prep_window_ms_env() -> int:
    raw = (os.environ.get("STRATA_BADMIT_HEAVY_PREP_WINDOW_MS") or "").strip().lower()
    if not raw or raw in ("0", "off", "false", "no"):
        return 0
    return max(0, min(5000, int(raw)))


def _parse_heavy_max_delta_env() -> int:
    raw = (os.environ.get("STRATA_BADMIT_HEAVY_MAX_DELTA") or "").strip().lower()
    if not raw or raw in ("0", "off", "false", "no"):
        return 0
    return max(256, int(raw))


# STRATA_BATCH_ADMIT (strictly opt-in, default OFF): protocol-level cohort admission.  When off,
# none of the values below are read by a request and the wire path is byte-identical to baseline.
try:
    BATCH_ADMIT = os.environ.get("STRATA_BATCH_ADMIT", "0").strip() == "1"
    BATCH_ADMIT_WINDOW_MS = max(0, int(os.environ.get("STRATA_BATCH_ADMIT_WINDOW_MS") or 12))
    BATCH_ADMIT_MAX = max(2, min(64, int(os.environ.get("STRATA_BATCH_ADMIT_MAX") or 8)))
    BATCH_ADMIT_MAX_DELTA = max(256, int(os.environ.get("STRATA_BATCH_ADMIT_MAX_DELTA") or 2048))
    BATCH_ADMIT_WAKE = os.environ.get("STRATA_BATCH_ADMIT_WAKE", "0").strip() == "1"
    BADMIT_STEAL_IDLE_LEASE = os.environ.get("STRATA_BADMIT_STEAL_IDLE_LEASE", "0").strip() == "1"
    BATCH_ADMIT_PREP_WINDOW_MS = _parse_prep_window_ms_env()
    BADMIT_HEAVY_MAX_DELTA = _parse_heavy_max_delta_env()
    BADMIT_HEAVY_PREP_WINDOW_MS = _parse_heavy_prep_window_ms_env()
    SLOT_HELD_FAST_META = os.environ.get("STRATA_SLOT_HELD_FAST_META", "0").strip() == "1"
    HASH_V2_PREHYDRATE = os.environ.get("STRATA_HASH_V2_PREHYDRATE", "0").strip() == "1"
    BADMIT_THINK_REWIND = os.environ.get("STRATA_BADMIT_THINK_REWIND", "0").strip() == "1"
    BADMIT_ZERO_WAIT_BYPASS = os.environ.get("STRATA_BADMIT_ZERO_WAIT_BYPASS", "0").strip() == "1"
    _ic_raw = os.environ.get("STRATA_BADMIT_IDLE_COALESCE_MS", "").strip()
    BADMIT_IDLE_COALESCE_MS = max(0.0, min(20.0, float(_ic_raw) if _ic_raw != "" else 0.0))
    _ps_raw = os.environ.get("STRATA_BADMIT_PREP_SLIDE_MAX_MS", "").strip()
    BADMIT_PREP_SLIDE_MAX_MS = max(0.0, min(60.0, float(_ps_raw) if _ps_raw != "" else 0.0))
    _pg_raw = os.environ.get("STRATA_BADMIT_PREP_SLIDE_GAP_MS", "").strip()
    BADMIT_PREP_SLIDE_GAP_MS = max(1.0, min(25.0, float(_pg_raw) if _pg_raw != "" else 4.0))
    FAST_BINARY_PREFIX = os.environ.get("STRATA_FAST_BINARY_PREFIX", "0").strip() == "1"
    NVME_SINGLEFLIGHT = os.environ.get("STRATA_NVME_SINGLEFLIGHT", "0").strip() == "1"
    SINGLEFLIGHT_HIERARCHY = os.environ.get("STRATA_SINGLEFLIGHT_HIERARCHY", "0").strip() == "1"
    QWEN4_PP4_GROUP_BALANCE = os.environ.get("STRATA_QWEN4_PP4_GROUP_BALANCE", "0").strip() == "1"
    QWEN4_SCHED_HRRN_LREM = os.environ.get("STRATA_QWEN4_SCHED_HRRN_LREM", "0").strip() == "1"
    QWEN4_BADMIT_CONC_PREFILL = os.environ.get("STRATA_QWEN4_BADMIT_CONC_PREFILL", "0").strip() == "1"
    QWEN4_BADMIT_COLD_CAP = max(2, min(64, int(os.environ.get("STRATA_QWEN4_BADMIT_COLD_CAP") or 2)))
    QWEN4_BADMIT_COLD_MAX_DELTA = max(256, min(131072, int(os.environ.get("STRATA_QWEN4_BADMIT_COLD_MAX_DELTA") or 8704)))
    QWEN4_BADMIT_COLD_COHORT_BUDGET = max(2048, min(131072, int(os.environ.get("STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET") or 34816)))
    QWEN4_BADMIT_MIXED_COLD_BUDGET = max(2048, min(32768, int(os.environ.get("STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET") or 8192)))
    _ci_raw = os.environ.get("STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS", "").strip()
    QWEN4_BADMIT_COLD_COALESCE_INIT_MS = max(0.0, min(50.0, float(_ci_raw) if _ci_raw != "" else 7.0))
    _cg_raw = os.environ.get("STRATA_QWEN4_BADMIT_COLD_COALESCE_GAP_MS", "").strip()
    QWEN4_BADMIT_COLD_COALESCE_GAP_MS = max(0.0, min(20.0, float(_cg_raw) if _cg_raw != "" else 2.5))
    _cm_raw = os.environ.get("STRATA_QWEN4_BADMIT_COLD_COALESCE_MAX_MS", "").strip()
    QWEN4_BADMIT_COLD_COALESCE_MAX_MS = max(0.0, min(50.0, float(_cm_raw) if _cm_raw != "" else 14.0))
except ValueError:
    BATCH_ADMIT = False
    BATCH_ADMIT_WINDOW_MS = 12
    BATCH_ADMIT_MAX = 8
    BATCH_ADMIT_MAX_DELTA = 2048
    BATCH_ADMIT_WAKE = False
    BADMIT_STEAL_IDLE_LEASE = False
    BATCH_ADMIT_PREP_WINDOW_MS = 0
    BADMIT_HEAVY_MAX_DELTA = 0
    BADMIT_HEAVY_PREP_WINDOW_MS = 0
    SLOT_HELD_FAST_META = False
    HASH_V2_PREHYDRATE = False
    BADMIT_THINK_REWIND = False
    BADMIT_ZERO_WAIT_BYPASS = False
    BADMIT_IDLE_COALESCE_MS = 0.0
    BADMIT_PREP_SLIDE_MAX_MS = 0.0
    BADMIT_PREP_SLIDE_GAP_MS = 4.0
    FAST_BINARY_PREFIX = False
    NVME_SINGLEFLIGHT = False
    SINGLEFLIGHT_HIERARCHY = False
    QWEN4_PP4_GROUP_BALANCE = False
    QWEN4_SCHED_HRRN_LREM = False
    QWEN4_BADMIT_CONC_PREFILL = False
    QWEN4_BADMIT_COLD_CAP = 2
    QWEN4_BADMIT_COLD_MAX_DELTA = 8704
    QWEN4_BADMIT_COLD_COHORT_BUDGET = 34816
    QWEN4_BADMIT_MIXED_COLD_BUDGET = 8192
    QWEN4_BADMIT_COLD_COALESCE_INIT_MS = 7.0
    QWEN4_BADMIT_COLD_COALESCE_GAP_MS = 2.5
    QWEN4_BADMIT_COLD_COALESCE_MAX_MS = 14.0


def _qwen4_pp4_group_balance_on() -> bool:
    if "STRATA_QWEN4_PP4_GROUP_BALANCE" in os.environ:
        return os.environ["STRATA_QWEN4_PP4_GROUP_BALANCE"].strip() == "1"
    return bool(QWEN4_PP4_GROUP_BALANCE)


def _qwen4_sched_hrrn_lrem_on() -> bool:
    if "STRATA_QWEN4_SCHED_HRRN_LREM" in os.environ:
        return os.environ["STRATA_QWEN4_SCHED_HRRN_LREM"].strip() == "1"
    return bool(QWEN4_SCHED_HRRN_LREM)


def _qwen4_badmit_conc_prefill_on() -> bool:
    if "STRATA_QWEN4_BADMIT_CONC_PREFILL" in os.environ:
        return os.environ["STRATA_QWEN4_BADMIT_CONC_PREFILL"].strip() == "1"
    return bool(QWEN4_BADMIT_CONC_PREFILL)


def _qwen4_badmit_cold_cap() -> int:
    if "STRATA_QWEN4_BADMIT_COLD_CAP" in os.environ:
        try:
            return max(2, min(64, int(os.environ["STRATA_QWEN4_BADMIT_COLD_CAP"] or 2)))
        except ValueError:
            return 2
    return int(QWEN4_BADMIT_COLD_CAP)


def _qwen4_badmit_cold_max_delta() -> int:
    if "STRATA_QWEN4_BADMIT_COLD_MAX_DELTA" in os.environ:
        try:
            return max(256, min(131072, int(os.environ["STRATA_QWEN4_BADMIT_COLD_MAX_DELTA"] or 8704)))
        except ValueError:
            return 8704
    return int(QWEN4_BADMIT_COLD_MAX_DELTA)


def _qwen4_badmit_cold_cohort_budget() -> int:
    if "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET" in os.environ:
        raw = os.environ["STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET"].strip()
        if raw != "":
            try:
                return max(2048, min(131072, int(raw)))
            except ValueError:
                return 34816
    return int(QWEN4_BADMIT_COLD_COHORT_BUDGET)


def _qwen4_badmit_mixed_cold_budget() -> int:
    if "STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET" in os.environ:
        raw = os.environ["STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET"].strip()
        if raw != "":
            try:
                return max(2048, min(32768, int(raw)))
            except ValueError:
                return 8192
    return int(QWEN4_BADMIT_MIXED_COLD_BUDGET)


def _qwen4_badmit_cold_coalesce_init_ms() -> float:
    if "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS" in os.environ:
        raw = os.environ["STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS"].strip()
        if raw != "":
            try:
                return max(0.0, min(50.0, float(raw)))
            except ValueError:
                return 7.0
    return float(QWEN4_BADMIT_COLD_COALESCE_INIT_MS)


def _qwen4_badmit_cold_coalesce_gap_ms() -> float:
    if "STRATA_QWEN4_BADMIT_COLD_COALESCE_GAP_MS" in os.environ:
        raw = os.environ["STRATA_QWEN4_BADMIT_COLD_COALESCE_GAP_MS"].strip()
        if raw != "":
            try:
                return max(0.0, min(20.0, float(raw)))
            except ValueError:
                return 2.5
    return float(QWEN4_BADMIT_COLD_COALESCE_GAP_MS)


def _qwen4_badmit_cold_coalesce_max_ms() -> float:
    if "STRATA_QWEN4_BADMIT_COLD_COALESCE_MAX_MS" in os.environ:
        raw = os.environ["STRATA_QWEN4_BADMIT_COLD_COALESCE_MAX_MS"].strip()
        if raw != "":
            try:
                return max(0.0, min(50.0, float(raw)))
            except ValueError:
                return 14.0
    return float(QWEN4_BADMIT_COLD_COALESCE_MAX_MS)


def _badmit_steal_idle_lease_on() -> bool:
    if "STRATA_BADMIT_STEAL_IDLE_LEASE" in os.environ:
        return os.environ["STRATA_BADMIT_STEAL_IDLE_LEASE"].strip() == "1"
    return bool(BADMIT_STEAL_IDLE_LEASE)


def _batch_admit_prep_window_ms() -> int:
    if "STRATA_BATCH_ADMIT_PREP_WINDOW_MS" in os.environ:
        try:
            return _parse_prep_window_ms_env()
        except ValueError:
            return 0
    return max(0, int(BATCH_ADMIT_PREP_WINDOW_MS or 0))


def _badmit_heavy_max_delta() -> int:
    if "STRATA_BADMIT_HEAVY_MAX_DELTA" in os.environ:
        try:
            return _parse_heavy_max_delta_env()
        except ValueError:
            return 0
    return max(0, int(BADMIT_HEAVY_MAX_DELTA or 0))


def _badmit_heavy_prep_window_ms() -> int:
    if "STRATA_BADMIT_HEAVY_PREP_WINDOW_MS" in os.environ:
        try:
            return _parse_heavy_prep_window_ms_env()
        except ValueError:
            return 0
    return max(0, int(BADMIT_HEAVY_PREP_WINDOW_MS or 0))


def _slot_held_fast_meta_on() -> bool:
    if "STRATA_SLOT_HELD_FAST_META" in os.environ:
        return os.environ["STRATA_SLOT_HELD_FAST_META"].strip() == "1"
    return bool(SLOT_HELD_FAST_META)


def _hash_v2_prehydrate_on() -> bool:
    if "STRATA_HASH_V2_PREHYDRATE" in os.environ:
        return os.environ["STRATA_HASH_V2_PREHYDRATE"].strip() == "1"
    return bool(HASH_V2_PREHYDRATE)


def _badmit_think_rewind_on() -> bool:
    if "STRATA_BADMIT_THINK_REWIND" in os.environ:
        return os.environ["STRATA_BADMIT_THINK_REWIND"].strip() == "1"
    return bool(BADMIT_THINK_REWIND)


def _badmit_zero_wait_bypass_on() -> bool:
    if "STRATA_BADMIT_ZERO_WAIT_BYPASS" in os.environ:
        return os.environ["STRATA_BADMIT_ZERO_WAIT_BYPASS"].strip() == "1"
    return bool(BADMIT_ZERO_WAIT_BYPASS)


_BADMIT_PREP_SLIDE_GAP_MS = 4.0


def _badmit_idle_coalesce_ms() -> float:
    if "STRATA_BADMIT_IDLE_COALESCE_MS" in os.environ:
        raw = os.environ["STRATA_BADMIT_IDLE_COALESCE_MS"].strip()
        if raw != "":
            try:
                return max(0.0, min(20.0, float(raw)))
            except ValueError:
                return 0.0
    return float(BADMIT_IDLE_COALESCE_MS)


def _badmit_prep_slide_max_ms() -> float:
    if "STRATA_BADMIT_PREP_SLIDE_MAX_MS" in os.environ:
        raw = os.environ["STRATA_BADMIT_PREP_SLIDE_MAX_MS"].strip()
        if raw != "":
            try:
                return max(0.0, min(60.0, float(raw)))
            except ValueError:
                return 0.0
    return float(BADMIT_PREP_SLIDE_MAX_MS)


def _badmit_prep_slide_gap_ms() -> float:
    if "STRATA_BADMIT_PREP_SLIDE_GAP_MS" in os.environ:
        raw = os.environ["STRATA_BADMIT_PREP_SLIDE_GAP_MS"].strip()
        if raw != "":
            try:
                return max(1.0, min(25.0, float(raw)))
            except ValueError:
                return _BADMIT_PREP_SLIDE_GAP_MS
    return float(BADMIT_PREP_SLIDE_GAP_MS)


def _fast_binary_prefix_on() -> bool:
    if "STRATA_FAST_BINARY_PREFIX" in os.environ:
        return os.environ["STRATA_FAST_BINARY_PREFIX"].strip() == "1"
    return bool(FAST_BINARY_PREFIX)


def _nvme_singleflight_on() -> bool:
    if "STRATA_NVME_SINGLEFLIGHT" in os.environ:
        return os.environ["STRATA_NVME_SINGLEFLIGHT"].strip() == "1"
    if "STRATA_SINGLEFLIGHT_HIERARCHY" in os.environ:
        return os.environ["STRATA_SINGLEFLIGHT_HIERARCHY"].strip() == "1"
    return bool(NVME_SINGLEFLIGHT or SINGLEFLIGHT_HIERARCHY)


def _singleflight_hierarchy_on() -> bool:
    if "STRATA_SINGLEFLIGHT_HIERARCHY" in os.environ:
        return os.environ["STRATA_SINGLEFLIGHT_HIERARCHY"].strip() == "1"
    return bool(SINGLEFLIGHT_HIERARCHY)



def _refresh_env_settings() -> None:
    """Re-read module-level STRATA_* globals after _main() injects cfg['env'] into os.environ."""
    global ADMIT_SHORT_FIRST, ADMIT_MAX_WAIT_S, ADMIT_FIFO, ADMIT_INTERLEAVE_AGED
    global BATCH_ADMIT, BATCH_ADMIT_WINDOW_MS, BATCH_ADMIT_MAX, BATCH_ADMIT_MAX_DELTA, BATCH_ADMIT_WAKE
    global BADMIT_STEAL_IDLE_LEASE, BATCH_ADMIT_PREP_WINDOW_MS, BADMIT_HEAVY_MAX_DELTA, BADMIT_HEAVY_PREP_WINDOW_MS
    global SLOT_HELD_FAST_META, HASH_V2_PREHYDRATE
    global BADMIT_THINK_REWIND, BADMIT_ZERO_WAIT_BYPASS, FAST_BINARY_PREFIX, NVME_SINGLEFLIGHT, SINGLEFLIGHT_HIERARCHY
    global BADMIT_IDLE_COALESCE_MS, BADMIT_PREP_SLIDE_MAX_MS, BADMIT_PREP_SLIDE_GAP_MS
    global QWEN4_PP4_GROUP_BALANCE, QWEN4_SCHED_HRRN_LREM, QWEN4_BADMIT_CONC_PREFILL
    global QWEN4_BADMIT_COLD_CAP, QWEN4_BADMIT_COLD_MAX_DELTA
    global QWEN4_BADMIT_COLD_COHORT_BUDGET, QWEN4_BADMIT_MIXED_COLD_BUDGET
    global QWEN4_BADMIT_COLD_COALESCE_INIT_MS, QWEN4_BADMIT_COLD_COALESCE_GAP_MS, QWEN4_BADMIT_COLD_COALESCE_MAX_MS
    global STREAM_WRITE_TIMEOUT_S, ENGINE_STALL_S, VISION_READY_S, VISION_ENCODE_S, ENGINE_READY_S, PEER_STALL_S, START_RETRIES
    global COALESCE_PREFILL, COALESCE_TOKENS, COALESCE_WAIT_MS, COALESCE_MIN_REQS, COALESCE_BURST_MS
    try:
        ADMIT_SHORT_FIRST = max(0, int(os.environ.get("STRATA_ADMIT_SHORT_FIRST") or 0))
    except ValueError:
        ADMIT_SHORT_FIRST = 0
    ADMIT_MAX_WAIT_S = _timeout_env("STRATA_ADMIT_MAX_WAIT_S", 30.0) or 0.0
    ADMIT_FIFO = os.environ.get("STRATA_ADMIT_FIFO", "0").strip() == "1"
    ADMIT_INTERLEAVE_AGED = os.environ.get("STRATA_ADMIT_INTERLEAVE_AGED", "0").strip() == "1"
    try:
        BATCH_ADMIT = os.environ.get("STRATA_BATCH_ADMIT", "0").strip() == "1"
        BATCH_ADMIT_WINDOW_MS = max(0, int(os.environ.get("STRATA_BATCH_ADMIT_WINDOW_MS") or 12))
        BATCH_ADMIT_MAX = max(2, min(64, int(os.environ.get("STRATA_BATCH_ADMIT_MAX") or 8)))
        BATCH_ADMIT_MAX_DELTA = max(256, int(os.environ.get("STRATA_BATCH_ADMIT_MAX_DELTA") or 2048))
        BATCH_ADMIT_WAKE = os.environ.get("STRATA_BATCH_ADMIT_WAKE", "0").strip() == "1"
        BADMIT_STEAL_IDLE_LEASE = os.environ.get("STRATA_BADMIT_STEAL_IDLE_LEASE", "0").strip() == "1"
        BATCH_ADMIT_PREP_WINDOW_MS = _parse_prep_window_ms_env()
        BADMIT_HEAVY_MAX_DELTA = _parse_heavy_max_delta_env()
        BADMIT_HEAVY_PREP_WINDOW_MS = _parse_heavy_prep_window_ms_env()
        SLOT_HELD_FAST_META = os.environ.get("STRATA_SLOT_HELD_FAST_META", "0").strip() == "1"
        HASH_V2_PREHYDRATE = os.environ.get("STRATA_HASH_V2_PREHYDRATE", "0").strip() == "1"
        BADMIT_THINK_REWIND = os.environ.get("STRATA_BADMIT_THINK_REWIND", "0").strip() == "1"
        BADMIT_ZERO_WAIT_BYPASS = os.environ.get("STRATA_BADMIT_ZERO_WAIT_BYPASS", "0").strip() == "1"
        _ic_raw = os.environ.get("STRATA_BADMIT_IDLE_COALESCE_MS", "").strip()
        BADMIT_IDLE_COALESCE_MS = max(0.0, min(20.0, float(_ic_raw) if _ic_raw != "" else 0.0))
        _ps_raw = os.environ.get("STRATA_BADMIT_PREP_SLIDE_MAX_MS", "").strip()
        BADMIT_PREP_SLIDE_MAX_MS = max(0.0, min(60.0, float(_ps_raw) if _ps_raw != "" else 0.0))
        _pg_raw = os.environ.get("STRATA_BADMIT_PREP_SLIDE_GAP_MS", "").strip()
        BADMIT_PREP_SLIDE_GAP_MS = max(1.0, min(25.0, float(_pg_raw) if _pg_raw != "" else 4.0))
        FAST_BINARY_PREFIX = os.environ.get("STRATA_FAST_BINARY_PREFIX", "0").strip() == "1"
        NVME_SINGLEFLIGHT = os.environ.get("STRATA_NVME_SINGLEFLIGHT", "0").strip() == "1"
        SINGLEFLIGHT_HIERARCHY = os.environ.get("STRATA_SINGLEFLIGHT_HIERARCHY", "0").strip() == "1"
        QWEN4_PP4_GROUP_BALANCE = os.environ.get("STRATA_QWEN4_PP4_GROUP_BALANCE", "0").strip() == "1"
        QWEN4_SCHED_HRRN_LREM = os.environ.get("STRATA_QWEN4_SCHED_HRRN_LREM", "0").strip() == "1"
        QWEN4_BADMIT_CONC_PREFILL = os.environ.get("STRATA_QWEN4_BADMIT_CONC_PREFILL", "0").strip() == "1"
        QWEN4_BADMIT_COLD_CAP = max(2, min(64, int(os.environ.get("STRATA_QWEN4_BADMIT_COLD_CAP") or 2)))
        QWEN4_BADMIT_COLD_MAX_DELTA = max(256, min(131072, int(os.environ.get("STRATA_QWEN4_BADMIT_COLD_MAX_DELTA") or 8704)))
        QWEN4_BADMIT_COLD_COHORT_BUDGET = max(2048, min(131072, int(os.environ.get("STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET") or 34816)))
        QWEN4_BADMIT_MIXED_COLD_BUDGET = max(2048, min(32768, int(os.environ.get("STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET") or 8192)))
        _ci_raw = os.environ.get("STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS", "").strip()
        QWEN4_BADMIT_COLD_COALESCE_INIT_MS = max(0.0, min(50.0, float(_ci_raw) if _ci_raw != "" else 7.0))
        _cg_raw = os.environ.get("STRATA_QWEN4_BADMIT_COLD_COALESCE_GAP_MS", "").strip()
        QWEN4_BADMIT_COLD_COALESCE_GAP_MS = max(0.0, min(20.0, float(_cg_raw) if _cg_raw != "" else 2.5))
        _cm_raw = os.environ.get("STRATA_QWEN4_BADMIT_COLD_COALESCE_MAX_MS", "").strip()
        QWEN4_BADMIT_COLD_COALESCE_MAX_MS = max(0.0, min(50.0, float(_cm_raw) if _cm_raw != "" else 14.0))
    except ValueError:
        BATCH_ADMIT = False
        BATCH_ADMIT_WINDOW_MS = 12
        BATCH_ADMIT_MAX = 8
        BATCH_ADMIT_MAX_DELTA = 2048
        BATCH_ADMIT_WAKE = False
        BADMIT_STEAL_IDLE_LEASE = False
        BATCH_ADMIT_PREP_WINDOW_MS = 0
        BADMIT_HEAVY_MAX_DELTA = 0
        BADMIT_HEAVY_PREP_WINDOW_MS = 0
        SLOT_HELD_FAST_META = False
        HASH_V2_PREHYDRATE = False
        BADMIT_THINK_REWIND = False
        BADMIT_ZERO_WAIT_BYPASS = False
        BADMIT_IDLE_COALESCE_MS = 0.0
        BADMIT_PREP_SLIDE_MAX_MS = 0.0
        BADMIT_PREP_SLIDE_GAP_MS = 4.0
        FAST_BINARY_PREFIX = False
        NVME_SINGLEFLIGHT = False
        SINGLEFLIGHT_HIERARCHY = False
        QWEN4_PP4_GROUP_BALANCE = False
        QWEN4_SCHED_HRRN_LREM = False
        QWEN4_BADMIT_CONC_PREFILL = False
        QWEN4_BADMIT_COLD_CAP = 2
        QWEN4_BADMIT_COLD_MAX_DELTA = 8704
        QWEN4_BADMIT_COLD_COHORT_BUDGET = 34816
        QWEN4_BADMIT_MIXED_COLD_BUDGET = 8192
        QWEN4_BADMIT_COLD_COALESCE_INIT_MS = 7.0
        QWEN4_BADMIT_COLD_COALESCE_GAP_MS = 2.5
        QWEN4_BADMIT_COLD_COALESCE_MAX_MS = 14.0
    STREAM_WRITE_TIMEOUT_S = float(os.environ.get("STRATA_STREAM_WRITE_TIMEOUT_S", "60") or 0)
    ENGINE_STALL_S = _timeout_env("STRATA_ENGINE_STALL_S", 90.0)
    VISION_READY_S = _timeout_env("STRATA_VISION_READY_S", 300.0)
    VISION_ENCODE_S = _timeout_env("STRATA_VISION_ENCODE_S", 300.0)
    ENGINE_READY_S = _timeout_env("STRATA_ENGINE_READY_S", 900.0)
    PEER_STALL_S = _timeout_env("STRATA_PEER_STALL_S", 120.0)
    try:
        START_RETRIES = max(0, int(os.environ.get("STRATA_START_RETRIES", "3") or 0))
    except ValueError:
        START_RETRIES = 3
    try:
        COALESCE_PREFILL = max(0, int(os.environ.get("STRATA_COALESCE_PREFILL") or 0))
    except ValueError:
        COALESCE_PREFILL = 0
    try:
        COALESCE_TOKENS = max(256, int(os.environ.get("STRATA_COALESCE_TOKENS") or 16384))
    except ValueError:
        COALESCE_TOKENS = 16384
    try:
        COALESCE_WAIT_MS = max(0, int(os.environ.get("STRATA_COALESCE_WAIT_MS") or 0))
    except ValueError:
        COALESCE_WAIT_MS = 0
    try:
        COALESCE_MIN_REQS = max(2, int(os.environ.get("STRATA_COALESCE_MIN_REQS") or 3))
    except ValueError:
        COALESCE_MIN_REQS = 3
    try:
        COALESCE_BURST_MS = max(10, int(os.environ.get("STRATA_COALESCE_BURST_MS") or 250))
    except ValueError:
        COALESCE_BURST_MS = 250
    try:
        from serve.server_parts import base as _sp_base
        _sp_base.COALESCE_PREFILL = COALESCE_PREFILL
        _sp_base.COALESCE_TOKENS = COALESCE_TOKENS
        _sp_base.COALESCE_WAIT_MS = COALESCE_WAIT_MS
        _sp_base.COALESCE_MIN_REQS = COALESCE_MIN_REQS
        _sp_base.COALESCE_BURST_MS = COALESCE_BURST_MS
    except Exception:
        pass
    try:
        StrataEngine.PARALLEL_STICKY_S = float(os.environ.get("STRATA_PARALLEL_STICKY_S", "20") or 0)
    except ValueError:
        pass



class SessionLeaseRegistry:
    """Thread-safe 3-Tier session hierarchy ('Never-Evict-to-the-Void').
    Tier 1: Hot VRAM (Standardized 10-minute lease TTL = 600s)
    Tier 2: Warm Host RAM (Displaced or expired VRAM leases stay cached in 32 GiB RAM)
    Tier 3: Cold Persistent NVMe (<cache_dir>/<session_id>.bin via direct O_DIRECT IO)
    """
    def __init__(
        self,
        default_ttl: float = 600.0,
        cache_dir: str | None = None,
        compat_key: str = "",
        tbw_budget: DailyTbwBudget | None = None,
    ):
        if cache_dir is None:
            cache_dir = os.environ.get("STRATA_CONVERSATION_CACHE_DIR") or os.path.join(
                os.path.expanduser("~"), ".cache", "strata", "conversation_cache"
            )
        self.lock = threading.Lock()
        self.default_ttl = 600.0   # Standardized 10-minute VRAM lease TTL (Owner mandate 2026-11-12)
        default_ram_ttl = 604800.0 if _idle_shadow_sync_enabled() else 1800.0
        self.ram_ttl = float(_nvme_env_int("STRATA_RAM_TTL_SEC", int(default_ram_ttl)))
        self.compat_key = _normalize_compat_key(compat_key)
        self.cache_dir = cache_dir
        self.leases: dict[str, dict] = {}
        self._key_to_sid: dict[str, str] = {}
        self._hydrating_keys: set[str] = set()
        self.tbw_budget = tbw_budget if tbw_budget is not None else DailyTbwBudget(cache_dir)
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
        except Exception:
            pass

    def set_compat_key(self, compat_key: str) -> None:
        ck = _normalize_compat_key(compat_key)
        with self.lock:
            if ck != self.compat_key and self.compat_key != "":
                self.leases.clear()
                self._key_to_sid.clear()
                self._hydrating_keys.clear()
            self.compat_key = ck

    def record_shadow_activity(self, session_id: str, seq_len: int, *, now: float | None = None) -> None:
        cur = time.time() if now is None else float(now)
        with self.lock:
            lease = self.leases.get(session_id)
            if lease is None:
                return
            lease["last_active_ts"] = cur
            lease["current_seq"] = max(int(lease.get("current_seq", 0)), int(seq_len))
            if int(seq_len) > int(lease.get("held_count", 0)):
                lease["held_count"] = int(seq_len)

    def eligible_shadow_sync_sessions(
        self,
        *,
        now: float | None = None,
        idle_sec: float | None = None,
        min_delta_tokens: int | None = None,
    ) -> list[dict]:
        """Return dirty Tier-2 RAM sessions eligible for idle shadow sync (oldest-idle first)."""
        if not _idle_shadow_sync_enabled():
            return []
        cur = time.time() if now is None else float(now)
        req_idle = _shadow_idle_threshold_sec() if idle_sec is None else float(idle_sec)
        req_delta = _shadow_min_delta_tokens() if min_delta_tokens is None else int(min_delta_tokens)
        out: list[dict] = []
        with self.lock:
            for sid, lease in self.leases.items():
                if lease.get("tier") != "ram":
                    continue
                cur_seq = int(lease.get("current_seq", lease.get("held_count", 0)) or 0)
                clean_seq = int(lease.get("nvme_clean_seq", 0) or 0)
                if cur_seq <= clean_seq or (cur_seq - clean_seq) < req_delta:
                    continue
                last_act = float(lease.get("last_active_ts", lease.get("last_accessed", 0.0)) or 0.0)
                if last_act <= 0.0 or cur < last_act or (cur - last_act) < req_idle:
                    continue
                out.append({
                    "session_id": sid,
                    "session_key": lease.get("session_key", ""),
                    "current_seq": cur_seq,
                    "nvme_clean_seq": clean_seq,
                    "delta_tokens": cur_seq - clean_seq,
                    "last_active_ts": last_act,
                    "est_bytes": int(lease.get("est_bytes", 0) or 0),
                })
        out.sort(key=lambda item: item["last_active_ts"])
        return out

    def mark_shadow_synced(
        self,
        session_id: str,
        synced_seq: int,
        *,
        reserved_est: int = 0,
        actual_written: int = 0,
        now: float | None = None,
    ) -> bool:
        """Record completed shadow sync while keeping the session HOT in Tier-2 RAM.

        Always settles the TBW reservation even if the lease was evicted mid-sync.
        """
        updated = False
        try:
            with self.lock:
                lease = self.leases.get(session_id)
                if lease is not None:
                    lease["nvme_clean_seq"] = max(int(lease.get("nvme_clean_seq", 0) or 0), int(synced_seq))
                    lease["clean_on_nvme"] = True
                    # Explicitly remain in RAM tier (never demote on shadow sync!).
                    updated = True
        finally:
            self.tbw_budget.commit_reservation(reserved_est, actual_written, now_s=now)
        return updated

    def mark_hydrating(self, session_key: str, active: bool) -> None:
        k = _normalize_nvme_key(session_key)
        if not k:
            return
        with self.lock:
            if active:
                self._hydrating_keys.add(k)
            else:
                self._hydrating_keys.discard(k)

    def sync_cpp_evictions(self, evicted_keys: list[str] | tuple[str, ...]) -> int:
        """Synchronize SessionLeaseRegistry with C++ ConversationCache RAM evictions."""
        if not evicted_keys:
            return 0
        now = time.time()
        updated = 0
        with self.lock:
            for raw_k in evicted_keys:
                k = _normalize_nvme_key(raw_k)
                if not k:
                    continue
                sid = self._key_to_sid.get(k)
                lease = self.leases.get(sid) if sid else self.leases.get(k)
                if lease is not None and lease.get("tier") == "ram":
                    lease["tier"] = "nvme"
                    lease["slot"] = None
                    lease["expires_at"] = now + float(_nvme_env_int("STRATA_NVME_TTL_SEC", 604800))
                    lease["last_accessed"] = now
                    updated += 1
        return updated

    def active_nvme_keys(self) -> set[str]:
        """Return normalized 64-hex keys currently active in VRAM/RAM/hydration (protected from reaper)."""
        now = time.time()
        with self.lock:
            keys = set(self._hydrating_keys)
            for sid, info in self.leases.items():
                tier = info.get("tier", "vram")
                if tier == "vram" or (tier == "ram" and info.get("expires_at", 0) > now):
                    sk = info.get("session_key") or _normalize_nvme_key(sid)
                    if sk:
                        keys.add(sk)
            return keys

    def acquire(self, session_id: str, slot: int, ttl: float | None = None, held_count: int = 0,
                prompt_hash: str = "", token_ids: list | None = None, session_key: str = "") -> dict:
        if not session_id or slot is None:
            return {}
        ttl = ttl if ttl is not None else self.default_ttl
        now = time.time()
        expires_at = now + ttl
        with self.lock:
            old = self.leases.get(session_id)
            if old and old.get("slot") != slot and old.get("tier") == "vram":
                logger.info(f"Session lease re-assignment: session={session_id} from slot={old.get('slot')} to slot={slot}")

            # If another session occupied this slot in VRAM, demote it to Tier 2 RAM! Never evict to void!
            for sid, info in list(self.leases.items()):
                if sid != session_id and info.get("slot") == slot and info.get("tier") == "vram":
                    logger.info(f"[strata 3-tier] Slot {slot} transferring from {sid} to {session_id}. Demoting {sid} to Tier 2 (RAM).")
                    info["tier"] = "ram"
                    info["slot"] = None
                    info["expires_at"] = now + self.ram_ttl

            norm_key = _normalize_nvme_key(session_key) if session_key else (old.get("session_key") if old else "") or _normalize_nvme_key(session_id)
            lease = {
                "session_id": session_id,
                "session_key": norm_key,
                "tier": "vram",
                "slot": slot,
                "expires_at": expires_at,
                "held_count": int(held_count),
                "prompt_hash": str(prompt_hash),
                "token_ids": list(token_ids) if token_ids else (old.get("token_ids", []) if old else []),
                "token_ids_arr": (_to_i32_array(token_ids) if token_ids else (old.get("token_ids_arr") if old else None)),
                "last_accessed": now
            }
            self.leases[session_id] = lease
            if norm_key:
                self._key_to_sid[norm_key] = session_id
            logger.info(f"[strata 3-tier] Tier 1 (VRAM) lease acquired: session={session_id} slot={slot} ttl={ttl:.1f}s tokens={held_count}")
            return lease

    def demote_to_ram(self, session_id: str) -> dict | None:
        """Evicts a session from Tier 1 (VRAM) to Tier 2 (Host RAM). Never to the void."""
        now = time.time()
        with self.lock:
            lease = self.leases.get(session_id)
            if not lease:
                return None
            old_slot = lease.get("slot")
            lease["tier"] = "ram"
            lease["slot"] = None
            lease["expires_at"] = now + self.ram_ttl
            lease["last_accessed"] = now
            logger.info(f"[strata 3-tier] Demoted session {session_id} from VRAM slot {old_slot} to Tier 2 (RAM).")
            print(f"[strata 3-tier] Demoted session {session_id} from VRAM slot {old_slot} to Tier 2 (RAM).", flush=True)
            return lease

    def demote_to_nvme(self, session_id: str) -> dict | None:
        """Evicts a session from Tier 2 (Host RAM) to Tier 3 (Cold NVMe Persistent Overflow)."""
        now = time.time()
        with self.lock:
            lease = self.leases.get(session_id)
            if not lease:
                return None
            token_ids = lease.get("token_ids", [])
            tokens = lease.get("held_count", len(token_ids))
            try:
                if not _nvme_env_flag("STRATA_NVME_PERSIST", "0"):
                    from serve import nvme_session_streamer
                    nvme_session_streamer.write_session_checkpoint(
                        session_id=session_id,
                        num_tokens=tokens,
                        token_ids=token_ids,
                        payload_size=2 * 1024 * 1024
                    )
                lease["tier"] = "nvme"
                lease["slot"] = None
                if _nvme_env_flag("STRATA_NVME_PERSIST", "0"):
                    lease["token_ids"] = []
                lease["expires_at"] = now + (
                    float(_nvme_env_int("STRATA_NVME_TTL_SEC", 604800))
                    if _nvme_env_flag("STRATA_NVME_PERSIST", "0")
                    else 86400.0 * 30
                )
                lease["last_accessed"] = now
                if not _nvme_env_flag("STRATA_NVME_PERSIST", "0") or _nvme_env_flag("STRATA_NVME_DEBUG", "0"):
                    logger.info(f"[strata 3-tier] Spilled session {session_id} to Tier 3 (NVMe Overflow): tokens={tokens}")
                    print(f"[strata 3-tier] Spilled session {session_id} from RAM to Tier 3 (NVMe Overflow): tokens={tokens}", flush=True)
                return lease
            except Exception as e:
                logger.error(f"[strata 3-tier] Failed to spill session {session_id} to NVMe: {e}")
                return None

    def release(self, session_id: str) -> dict | None:
        """Release active VRAM slot lease without triggering synthetic NVMe spill when C++ owns NVMe."""
        if not session_id:
            return None
        if not _nvme_env_flag("STRATA_NVME_PERSIST", "0"):
            return self.demote_to_nvme(session_id)
        now = time.time()
        with self.lock:
            lease = self.leases.get(session_id)
            if not lease:
                return None
            if lease.get("tier") == "vram":
                lease["tier"] = "ram"
                lease["slot"] = None
                lease["expires_at"] = now + self.ram_ttl
            lease["last_accessed"] = now
            if _nvme_env_flag("STRATA_NVME_DEBUG", "0"):
                logger.info(f"[strata 3-tier] Released VRAM lease for {session_id} -> tier={lease.get('tier')}")
            return lease

    def get_slot(self, session_id: str) -> int | None:
        if not session_id:
            return None
        now = time.time()
        with self.lock:
            lease = self.leases.get(session_id)
            if not lease:
                return None
            tier = lease.get("tier", "vram")
            if tier == "vram":
                if lease["expires_at"] <= now:
                    # Expired in VRAM -> Demote to RAM! Never to void!
                    lease["tier"] = "ram"
                    old_slot = lease.get("slot")
                    lease["slot"] = None
                    lease["expires_at"] = now + self.ram_ttl
                    logger.info(f"[strata 3-tier] VRAM lease expired for {session_id} (slot {old_slot}) -> demoted to Tier 2 (RAM)")
                    print(f"[strata session-lease] VRAM lease expired for {session_id} -> demoted to Tier 2 (RAM)", flush=True)
                    return None
                return lease.get("slot")
            return None

    def cleanup_expired(self) -> int:
        now = time.time()
        cleaned = 0
        with self.lock:
            for sid, info in list(self.leases.items()):
                tier = info.get("tier", "vram")
                if info.get("expires_at", 0) <= now:
                    if tier == "vram":
                        # VRAM expired -> demote to RAM
                        info["tier"] = "ram"
                        old_slot = info.get("slot")
                        info["slot"] = None
                        info["expires_at"] = now + self.ram_ttl
                        cleaned += 1
                        print(f"[strata 3-tier] VRAM lease expired for {sid} -> demoted to Tier 2 (RAM).", flush=True)
                    elif tier == "ram":
                        # RAM expired -> mark nvme; when STRATA_NVME_PERSIST=1 C++ owns O_DIRECT spill (no 0x5A stub write)
                        persist_v2 = _nvme_env_flag("STRATA_NVME_PERSIST", "0")
                        token_ids = [] if persist_v2 else list(info.get("token_ids", []))
                        tokens = info.get("held_count", len(info.get("token_ids", [])))
                        info["tier"] = "nvme"
                        if persist_v2:
                            info["token_ids"] = []
                        info["expires_at"] = now + (
                            float(_nvme_env_int("STRATA_NVME_TTL_SEC", 604800))
                            if persist_v2
                            else 86400.0 * 30
                        )
                        cleaned += 1
                        if not persist_v2:
                            def _spill_nvme(_sid=sid, _tokens=tokens, _tids=token_ids):
                                try:
                                    from serve import nvme_session_streamer
                                    nvme_session_streamer.write_session_checkpoint(
                                        session_id=_sid,
                                        num_tokens=_tokens,
                                        token_ids=_tids,
                                        payload_size=2 * 1024 * 1024,
                                    )
                                    print(f"[strata 3-tier] RAM lease expired for {_sid} -> spilled to Tier 3 (NVMe Overflow).", flush=True)
                                except Exception as e:
                                    logger.error(f"[strata 3-tier] Background spill to NVMe failed for {_sid}: {e}")
                            threading.Thread(target=_spill_nvme, daemon=True).start()
                    elif tier == "nvme":
                        self.leases.pop(sid, None)
                        sk = info.get("session_key") or _normalize_nvme_key(sid)
                        if sk and self._key_to_sid.get(sk) == sid:
                            self._key_to_sid.pop(sk, None)
                        cleaned += 1
        return cleaned

    def get_leased_slots(self) -> dict[int, str]:
        now = time.time()
        with self.lock:
            active = {}
            for sid, info in list(self.leases.items()):
                if info.get("tier") == "vram" and info.get("slot") is not None:
                    if info.get("expires_at", 0) > now:
                        active[info["slot"]] = sid
                    else:
                        info["tier"] = "ram"
                        info["slot"] = None
                        info["expires_at"] = now + self.ram_ttl
            return active

    def get_leased_slots_last_accessed(self) -> dict[int, float]:
        """Thread-safe snapshot of `{slot: last_accessed}` for active Tier-1 VRAM leases."""
        now = time.time()
        with self.lock:
            out: dict[int, float] = {}
            for _sid, info in list(self.leases.items()):
                if info.get("tier") == "vram" and info.get("slot") is not None:
                    if info.get("expires_at", 0) > now:
                        la = info.get("last_accessed")
                        if la is not None:
                            out[int(info["slot"])] = float(la)
                    else:
                        info["tier"] = "ram"
                        info["slot"] = None
                        info["expires_at"] = now + self.ram_ttl
            return out

    def get_session_tier(self, session_id: str, session_key: str = "") -> tuple[str, dict | None]:
        """Queries whether a session lives in Tier 1 (VRAM), Tier 2 (RAM), or Tier 3 (NVMe)."""
        if not session_id and not session_key:
            return "not_cached", None
        now = time.time()
        lease = None
        if session_id:
            with self.lock:
                lease = self.leases.get(session_id)
                if lease:
                    tier = lease.get("tier", "vram")
                    if tier == "vram" and lease.get("expires_at", 0) > now and lease.get("slot") is not None:
                        return "vram", lease
                    elif tier == "ram" or (tier == "vram" and lease.get("expires_at", 0) <= now):
                        return "ram", lease
                    elif tier == "nvme" and lease.get("expires_at", 0) > now:
                        return "nvme", lease

        # Check direct NVMe disk storage (prefer session_key for hash-v2 sessions)
        try:
            if _nvme_env_flag("STRATA_NVME_PERSIST", "0"):
                from serve.nvme_reaper import resolve_nvme_v2_dir
                v2_dir = resolve_nvme_v2_dir()
                lease_key = lease.get("session_key", "") if isinstance(lease, dict) else ""
                for probe_key in (session_key, lease_key, session_id):
                    if not probe_key:
                        continue
                    v2_path = _nvme_session_path(v2_dir, probe_key, compat_key=self.compat_key)
                    if not v2_path:
                        continue
                    for cand in (v2_path, f"{v2_path}.gdn.slots", f"{v2_path}.qsa.delta"):
                        if os.path.isfile(cand):
                            return "nvme", {"file_path": cand, "compat_key": self.compat_key}
            elif session_id:
                from serve import nvme_session_streamer
                if nvme_session_streamer.has_session(session_id):
                    meta = nvme_session_streamer.get_session_metadata(session_id)
                    if meta is not None:
                        if _nvme_env_flag("STRATA_CACHE_COMPAT_NS", "0") and (
                            not isinstance(meta, dict)
                            or not self.compat_key
                            or meta.get("compat_key") != self.compat_key
                            or meta.get("has_real_kv_state") is not True
                        ):
                            return "not_cached", None
                        return "nvme", meta
        except Exception:
            pass

        return "not_cached", None

    def promote_from_nvme(self, session_id: str, slot: int, engine) -> bool:
        """Hydrates session state from Tier 3 (NVMe) directly into an engine VRAM slot in <40ms."""
        if _nvme_env_flag("STRATA_NVME_PERSIST", "0"):
            self.acquire(session_id=session_id, slot=slot, ttl=self.default_ttl)
            return True
        try:
            from serve import nvme_session_streamer
            compat_ns_on = _nvme_env_flag("STRATA_CACHE_COMPAT_NS", "0")
            if compat_ns_on:
                pre_meta = nvme_session_streamer.get_session_metadata(session_id)
                if (
                    not isinstance(pre_meta, dict)
                    or not self.compat_key
                    or pre_meta.get("compat_key") != self.compat_key
                    or pre_meta.get("has_real_kv_state") is not True
                ):
                    logger.info(
                        "[strata 3-tier] Refusing legacy/incompatible NVMe promotion for %s "
                        "(returning MISS to avoid crash).",
                        session_id,
                    )
                    return False
            res = nvme_session_streamer.read_session_checkpoint(session_id)
            meta = res.get("metadata") or {}
            if compat_ns_on and (
                not self.compat_key
                or meta.get("compat_key") != self.compat_key
                or meta.get("has_real_kv_state") is not True
            ):
                logger.info(
                    "[strata 3-tier] Refusing incompatible checkpoint payload for %s (MISS).",
                    session_id,
                )
                return False
            tokens = meta.get("tokens", 0)
            token_ids = meta.get("token_ids", [])
            dur_ms = res.get("duration_s", 0) * 1000.0
            if token_ids and hasattr(engine, "slot_held") and slot < len(engine.slot_held):
                if hasattr(engine, "_set_slot_held"):
                    engine._set_slot_held(slot, list(token_ids))
                else:
                    engine.slot_held[slot] = list(token_ids)
                print(f"[strata 3-tier] Restored {len(token_ids)} tokens from NVMe to slot {slot} for session {session_id} in {dur_ms:.1f}ms (<40ms target).", flush=True)
            self.acquire(session_id=session_id, slot=slot, ttl=self.default_ttl, held_count=tokens, token_ids=token_ids)
            return True
        except Exception as e:
            logger.error(f"[strata 3-tier] Failed to promote session {session_id} from NVMe: {e}")
            return False

    def get_lease(self, session_id: str) -> dict | None:
        if not session_id:
            return None
        with self.lock:
            lease = self.leases.get(session_id)
            return dict(lease) if lease else None

    def touch(self, session_id: str, ttl: float | None = None) -> dict | None:
        if not session_id:
            return None
        ttl = ttl if ttl is not None else self.default_ttl
        now = time.time()
        with self.lock:
            lease = self.leases.get(session_id)
            if not lease:
                return None
            lease["expires_at"] = now + ttl
            lease["last_accessed"] = now
            logger.info(f"Session lease refreshed: session={session_id} tier={lease.get('tier')} ttl={ttl:.1f}s")
            print(f"[strata session-lease] Session lease refreshed: session={session_id} tier={lease.get('tier')} ttl={ttl:.1f}s", flush=True)
            return dict(lease)


class AdmitTicket:
    """STRATA_BATCH_ADMIT: one waiting request's place in a cohort.  Created and read under
    `StrataEngine.slot_cv`; `ready_ev` is the only cross-thread wakeup a follower needs.  The leader
    owns the control lines and sets `outcome` for every ticket before signalling it, so a follower
    never touches `ctl` or the shared control queues itself."""
    __slots__ = ("entry", "cancel", "prompt", "prompt_arr", "plen", "opts", "session_id", "max_new", "slot",
                 "held_crc", "pfx", "delta_prev_len", "delta_prev_crc", "born", "state",
                 "ready_ev", "outcome", "admit_done")

    def __init__(self, entry, cancel, prompt, plen, opts, session_id, max_new, born):
        self.entry = entry
        self.cancel = cancel
        self.prompt = prompt
        _pa = getattr(cancel, "_strata_prompt_arr", None) if cancel is not None else None
        if isinstance(_pa, array.array) and _pa.typecode == "i" and len(_pa) == len(prompt):
            self.prompt_arr = _pa
        elif isinstance(prompt, array.array) and prompt.typecode == "i":
            self.prompt_arr = prompt
        else:
            self.prompt_arr = None
        self.plen = plen
        self.opts = opts
        self.session_id = session_id
        self.max_new = max_new
        self.slot = None
        self.held_crc = 0
        self.pfx = 0
        self.delta_prev_len = 0
        self.delta_prev_crc = None
        self.born = born
        self.state = "waiting"
        self.ready_ev = threading.Event()
        self.outcome = None
        self.admit_done = None


class AdmissionPrepGuard:
    """Idempotent guard keeping an arriving request visible in `engine._pre_admit` across
    `prepare -> session resolve -> extract_base_prefix -> _pre_admit_nvme` until atomic handoff
    inside `_take_control` (or `try/finally` cleanup on early error, cancel, or non-batch path)."""
    __slots__ = ("engine", "_active", "_lock")

    def __init__(self, engine) -> None:
        self.engine = engine
        self._active = False
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self._active

    def enter(self) -> "AdmissionPrepGuard":
        eng = self.engine
        if (BATCH_ADMIT and BATCH_ADMIT_WAKE and isinstance(eng, StrataEngine)
                and getattr(eng, "batch", 0) > 0):
            with self._lock:
                if not self._active:
                    self._active = True
                    eng.begin_prepare()
        return self

    def release(self, *, under_slot_cv: bool = False) -> bool:
        with self._lock:
            if not self._active:
                return False
            self._active = False
        eng = self.engine
        if eng is not None:
            if under_slot_cv:
                eng._pre_admit = max(0, getattr(eng, "_pre_admit", 0) - 1)
                eng.slot_cv.notify_all()
            else:
                eng.end_prepare()
        return True

    def __enter__(self) -> "AdmissionPrepGuard":
        return self.enter()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.release(under_slot_cv=False)
        return False


def begin_prepare(self) -> None:
    """WAKE: mark a request as preparing its prompt off the control lines."""
    with self.slot_cv:
        self._pre_admit = getattr(self, "_pre_admit", 0) + 1
        self.slot_cv.notify_all()

def end_prepare(self) -> None:
    with self.slot_cv:
        self._pre_admit = max(0, getattr(self, "_pre_admit", 0) - 1)
        self.slot_cv.notify_all()

def _sched_meta_map(self) -> dict:
    m = self.__dict__.get("_sched_meta")
    if m is None:
        m = {}
        self.__dict__["_sched_meta"] = m
    return m

def _sched_entry_meta(self, entry) -> dict:
    m = self._sched_meta_map()
    eid = id(entry)
    meta = m.get(eid)
    if meta is None:
        meta = {"ev": threading.Event(), "epoch": -1, "mode": None, "l_rem": None, "hit": False}
        m[eid] = meta
    return meta

def _bump_sched_cache_epoch_locked(self, *, wake: bool = True) -> int:
    """Bump scheduler cache_epoch (caller holds self.slot_cv) so cached (l_rem, hit) lazily refreshes."""
    ep = int(self.__dict__.get("_sched_cache_epoch", 0)) + 1
    self.__dict__["_sched_cache_epoch"] = ep
    if wake and _sched_fair_max_cold_on():
        self._schedule_and_wake_next_locked()
    return ep

def _bump_sched_cache_epoch(self, *, wake: bool = True) -> int:
    cv = self.__dict__.get("slot_cv")
    if cv is None:
        ep = int(self.__dict__.get("_sched_cache_epoch", 0)) + 1
        self.__dict__["_sched_cache_epoch"] = ep
        return ep
    with cv:
        return self._bump_sched_cache_epoch_locked(wake=wake)

def _notify_slot_live_changed(self) -> None:
    """Wake next eligible waiter when a slot leaves 'reading' (cold_active drops) or frees."""
    if not _sched_fair_max_cold_on():
        return
    cv = self.__dict__.get("slot_cv")
    if cv is None:
        return
    with cv:
        self._schedule_and_wake_next_locked()

@staticmethod
def _max_cold_prefills() -> int:
    try:
        return max(1, int(os.environ.get("STRATA_MAX_CONCURRENT_COLD_PREFILLS", "2")))
    except ValueError:
        return 2

def _count_cold_active(self) -> int:
    cold_active = 0
    for rlive in getattr(self, "slot_live", ()) or ():
        if isinstance(rlive, dict) and rlive.get("state") == "reading":
            if int(rlive.get("prompt_tokens", 0) or 0) - int(rlive.get("prompt_read", 0) or 0) >= 2048:
                cold_active += 1
    return cold_active

@staticmethod
def _entry_priority_rank(entry) -> int:
    rq = entry[4] if len(entry) > 4 else None
    raw = str(getattr(rq, "_strata_priority", "") or "").strip().lower() if rq is not None else ""
    if raw == "interactive":
        return 0
    if raw == "background":
        return 2
    return 1

def _cached_entry_lrem_and_hit(self, entry, mode: str) -> tuple[int, bool]:
    """Return cached (l_rem, hit) for `entry`, recomputing ONLY when cache_epoch advances."""
    cur_epoch = int(self.__dict__.get("_sched_cache_epoch", 0))
    meta = self._sched_entry_meta(entry)
    if meta["epoch"] == cur_epoch and meta["mode"] == mode and meta["l_rem"] is not None:
        return meta["l_rem"], meta["hit"]
    prompt_e = entry[3] if len(entry) > 3 else None
    cancel_e = entry[4] if len(entry) > 4 else None
    if mode == "hrrn_lrem":
        l_rem, hit = self._hrrn_lrem_and_hit(entry[0], prompt_e, cancel_e)
    elif mode == "hrrn_affinity":
        l_rem = self._merkle_affinity_lrem(entry)
        hit = bool(prompt_e is not None and l_rem < len(prompt_e))
    else:
        l_rem = max(0, int(entry[0]))
        hit = False
    meta["epoch"] = cur_epoch
    meta["mode"] = mode
    meta["l_rem"] = l_rem
    meta["hit"] = hit
    self.__dict__["_sched_lrem_recomputes"] = int(self.__dict__.get("_sched_lrem_recomputes", 0)) + 1
    return l_rem, hit

def _entry_after_ok_locked(self, entry) -> bool:
    """Whether `entry` is eligible under its `after_epoch` yield guard (caller holds `self.slot_cv`)."""
    ae = entry[5] if len(entry) > 5 else None
    return ae is None or self.ctl_epoch > ae or self.waiting <= 1

def _schedule_and_wake_next_locked(self):
    """Compute _admit_next() ONCE under self.slot_cv and wake ONLY that single waiter's Event (O(1))."""
    if not _sched_fair_max_cold_on():
        self.slot_cv.notify_all()
        return None
    meta_map = self._sched_meta_map()
    if not self.alive() and not getattr(self, "starting", False):
        self.__dict__["_sched_next_entry"] = None
        for meta in list(meta_map.values()):
            meta["ev"].set()
        self.slot_cv.notify_all()
        return None
    wait_lens = getattr(self, "wait_lens", ()) or ()
    order_active = ADMIT_SHORT_FIRST > 0 or _qwen4_sched_hrrn_lrem_on() or _hrrn_affinity_on()
    nxt = self._admit_next() if order_active else None
    if nxt is None:
        # Non-ordered continuation waiters (new=False) — or any waiter when ordering is off —
        # are never blocked by cold_active cap, but MUST still respect after_epoch eligibility.
        for e in wait_lens:
            if not self._entry_after_ok_locked(e):
                continue
            if (not order_active) or not (len(e) > 2 and e[2]):
                nxt = e
                break
    self.__dict__["_sched_next_entry"] = nxt
    if nxt is not None:
        meta = meta_map.get(id(nxt))
        if meta is not None:
            meta["ev"].set()
            self.__dict__["_sched_o1_wakeups"] = int(self.__dict__.get("_sched_o1_wakeups", 0)) + 1
    for e in wait_lens:
        rq = e[4] if len(e) > 4 else None
        if rq is not None and rq.is_set():
            meta = meta_map.get(id(e))
            if meta is not None:
                meta["ev"].set()
    return nxt

def _next_starve_timeout_locked(self, entry, now: float, max_wait: float) -> float:
    """Exact wait until the next ADMIT_MAX_WAIT_S aging transition (0 ms poll gap)."""
    timeout = max_wait
    if ADMIT_MAX_WAIT_S > 0 and self._count_cold_active() < self._max_cold_prefills():
        for e in getattr(self, "wait_lens", ()) or ():
            if len(e) > 2 and e[2]:
                rem = (float(e[1]) + ADMIT_MAX_WAIT_S) - now
                if 0.0 < rem < timeout:
                    timeout = rem
    return max(0.001, timeout) if timeout > 0.0 else 0.0

def _release_control(self) -> None:
    if ADMIT_FIFO:
        with self.slot_cv:
            self._ctl_owner = None
            self.ctl.release()
            self.slot_cv.notify_all()
    elif _sched_fair_max_cold_on():
        with self.slot_cv:
            self._ctl_seq = getattr(self, "_ctl_seq", 0) + 1
            self.ctl.release()
            self._schedule_and_wake_next_locked()
            if getattr(self, "_admit_tickets", None):
                self.slot_cv.notify_all()
    elif BATCH_ADMIT and BATCH_ADMIT_WAKE:
        # WAKE: no follower may sit in the bounded 250 ms ticket wait after ctl is freed.
        with self.slot_cv:
            self._ctl_seq = getattr(self, "_ctl_seq", 0) + 1
            self.ctl.release()
            self.slot_cv.notify_all()
    else:
        self.ctl.release()

def _hrrn_lrem_and_hit(self, plen: int, prompt, cancel, session_id: str | None = None) -> tuple[int, bool]:
    """Return (L_rem, tier1_or_tier2_hit) for STRATA_QWEN4_SCHED_HRRN_LREM."""
    l_rem = max(0, int(plen))
    hit = bool(prompt is not None and l_rem < len(prompt))
    if cancel is not None:
        hyd = int(getattr(cancel, "_strata_nvme_hydrated_tokens", 0) or 0)
        if prompt is not None and 0 < hyd < len(prompt):
            l_rem = min(l_rem, max(1, len(prompt) - hyd))
            hit = True
        if session_id is None:
            session_id = getattr(cancel, "_strata_session_id", None)
    if not hit and session_id and hasattr(self, "session_leases") and self.session_leases is not None:
        tier, sdata = self.session_leases.get_session_tier(session_id)
        if tier in ("vram", "ram") and isinstance(sdata, dict):
            held = int(sdata.get("held_count", 0) or 0)
            tids = sdata.get("token_ids") or ()
            if prompt is not None and tids:
                if _fast_binary_prefix_on():
                    p_arr = getattr(cancel, "_strata_prompt_arr", None) if cancel is not None else None
                    mv_p = memoryview(p_arr) if (isinstance(p_arr, array.array) and p_arr.typecode == "i" and len(p_arr) == len(prompt)) else None
                    t_arr = sdata.get("token_ids_arr")
                    mv_t = memoryview(t_arr) if (isinstance(t_arr, array.array) and t_arr.typecode == "i" and len(t_arr) == len(tids)) else None
                    pfx = _lcp_len_zero_copy(prompt, tids, mv_a=mv_p, mv_b=mv_t)
                else:
                    lim = min(len(prompt), len(tids))
                    pfx = 0
                    while pfx < lim and prompt[pfx] == tids[pfx]:
                        pfx += 1
                if pfx > 0:
                    l_rem = min(l_rem, max(1, len(prompt) - pfx))
                    hit = True
            elif held > 0 and (prompt is None or l_rem < len(prompt)):
                hit = True
    return l_rem, hit

@staticmethod
def _hrrn_priority_key(l_rem: int, arr_ts: float, now_ts: float, tier_hit: bool) -> tuple[float, int, float]:
    """Starvation-free HRRN score on uncached delta L_rem (lower key = higher priority)."""
    w_ms = max(0.0, (now_ts - arr_ts) * 1000.0)
    s_est_ms = max(15.0, float(l_rem) / 35.0)
    prio = ((w_ms + s_est_ms) / s_est_ms) * (1.25 if tier_hit else 1.0)
    return (-prio, l_rem, arr_ts)

def _hrrn_entry_key(self, e, now_ts: float) -> tuple[float, int, float]:
    prompt_e = e[3] if len(e) > 3 else None
    cancel_e = e[4] if len(e) > 4 else None
    l_rem, hit = self._hrrn_lrem_and_hit(e[0], prompt_e, cancel_e)
    return self._hrrn_priority_key(l_rem, e[1], now_ts, hit)

def _aged_starvation_pick(self, candidates, now: float, l_rem_fn):
    """Bounded-wait anti-starvation promotion (and optional 1-for-1 interleaving) for HRRN schedulers.

    When ADMIT_MAX_WAIT_S > 0 and at least one candidate has waited >= ADMIT_MAX_WAIT_S,
    promote aged entries ahead of continuous warm l_rem < 2048 bursts. When
    STRATA_ADMIT_INTERLEAVE_AGED=1 and an aged heavy turn was just admitted, admit 1
    waiting non-aged short/warm turn before admitting the next aged heavy turn.
    Returns None when no candidate has aged past ADMIT_MAX_WAIT_S.
    """
    if ADMIT_MAX_WAIT_S <= 0:
        return None
    aged = [e for e in candidates if (now - float(e[1])) >= ADMIT_MAX_WAIT_S]
    if not aged:
        return None

    def _is_heavy(e) -> bool:
        if self._entry_is_heavy(e):
            return True
        return l_rem_fn(e) >= 2048

    if _admit_interleave_aged_on() and bool(getattr(self, "_last_admitted_aged_heavy", False)):
        def _is_short(e) -> bool:
            lr = l_rem_fn(e)
            if ADMIT_SHORT_FIRST > 0:
                return (not self._entry_is_heavy(e)) and lr <= ADMIT_SHORT_FIRST
            return lr < 2048

        short_waiters = [
            e for e in candidates
            if (now - float(e[1])) < ADMIT_MAX_WAIT_S and _is_short(e)
        ]
        if short_waiters:
            return min(short_waiters, key=lambda e: (l_rem_fn(e), float(e[1])))

    return min(aged, key=lambda e: (0 if _is_heavy(e) else 1, float(e[1])))

def _admit_next_fifo(self, fifo_q):
    """Pick the next eligible waiter in deterministic FIFO order (with optional ADMIT_SHORT_FIRST + ADMIT_MAX_WAIT_S).
    Caller holds self.slot_cv."""
    now = time.monotonic()
    eligible = [e for e in fifo_q if (e[5] is None or self.ctl_epoch > e[5] or self.waiting <= 1)]
    if not eligible:
        return None
    if _qwen4_sched_hrrn_lrem_on():
        rescued = self._aged_starvation_pick(
            eligible,
            now,
            lambda e: self._hrrn_lrem_and_hit(e[0], e[3] if len(e) > 3 else None, e[4] if len(e) > 4 else None)[0],
        )
        if rescued is not None:
            return rescued
        return min(eligible, key=lambda e: self._hrrn_entry_key(e, now))
    if ADMIT_SHORT_FIRST > 0:
        if _admit_interleave_aged_on() and ADMIT_MAX_WAIT_S > 0:
            rescued = self._aged_starvation_pick(eligible, now, lambda e: int(e[0]))
            if rescued is not None:
                return rescued
        oldest = eligible[0]
        if now - oldest[1] >= ADMIT_MAX_WAIT_S:
            return oldest
        short = [e for e in eligible if e[0] <= ADMIT_SHORT_FIRST]
        if short:
            return min(short, key=lambda e: (e[0], e[1]))
        return oldest
    return eligible[0]

# ---- STRATA_BATCH_ADMIT: cohort admission (all of this is dead code when the flag is off) ----

def _set_admit_outcome(self, ticket, outcome: str) -> None:
    """Publish one member's outcome; the leader is the only thread that calls this."""
    with self.slot_cv:
        if ticket.outcome is None:
            ticket.outcome = outcome
        ticket.ready_ev.set()
        self.slot_cv.notify_all()

def _free_admit_slot(self, ticket) -> None:
    """Give back a claimed cohort slot when its request is not continuing (BADM 0 / fallback)."""
    with self.slot_cv:
        if ticket.slot is not None:
            self.slot_busy[ticket.slot] = False
            self.slot_claims.discard(ticket.slot)
            if ticket.slot < len(self.slot_live):
                self.slot_live[ticket.slot] = None
            ticket.slot = None
        self._schedule_and_wake_next_locked()
        if getattr(self, "_admit_tickets", None):
            self.slot_cv.notify_all()

def _send_batch_admit(self, records) -> None:
    """Write `BADMIT n ...` and the n BGBD frames + binary arrays as ONE wlock section/flush.

    `records` is an ordered list of (slot, header_without_bin, ids).  Exactly like BGENB/BGEND,
    each frame's header is one text line followed by its int32 array; the whole batch is one
    write so no other request can interleave a frame between the BADMIT and its payloads."""
    try:
        parts = []
        for slot, head, ids in records:
            if isinstance(ids, memoryview) and ids.format == "i" and ids.c_contiguous and ids.ndim == 1:
                mv = ids
            elif isinstance(ids, array.array) and ids.typecode == "i":
                mv = memoryview(ids)
            else:
                mv = memoryview(array.array("i", ids))
            parts.append((int(slot), str(head), mv))
        chunks = [(f"BADMIT {len(parts)} " + " ".join(str(s) for s, _, _ in parts) + "\n").encode("utf-8")]
        for _slot, head, mv in parts:
            chunks.append((f"{head} bin={len(mv)}\n").encode("utf-8"))
            chunks.append(mv)
        with self.wlock:
            if self.log:
                try:
                    self.log.write("[strata engine cmd] BADMIT " + " ".join(h for _, h, _ in parts) + "\n")
                    self.log.flush()
                except Exception:
                    pass
            for chunk in chunks:
                self.proc.stdin.buffer.write(chunk)
            self.proc.stdin.buffer.flush()
    except (OSError, AttributeError, ValueError):
        if getattr(self, "closing", False):
            raise EngineClosing("This Strata server is closing.") from None
        raise EngineDied("The inference engine died while a batch admission was being sent.") from None

def _quarantine_admit_drain(self, tickets, born: int, lines_q, stopped_slots=None) -> None:
    """A closed leader hands its unfinished cohort here: drain the BADMs the engine still owes,
    stop/free the slots and wake any follower still waiting, then release ctl exactly once.

    A per-slot ERR is NOT an outcome: generate.cpp still owes BADM <slot> 0 after it.  Only a
    whole-cohort ERR cancels the whole pending set without a BADM."""
    stopped = set(stopped_slots or ())

    def work():
        pending = {t.slot: t for t in tickets if t.slot is not None}
        deadline = time.monotonic() + max(10.0, float(ENGINE_STALL_S or 30.0))
        try:
            while pending and time.monotonic() < deadline and self.alive():
                try:
                    line = lines_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if line is None:
                    break
                f = line.split()
                if line.startswith("BADM "):
                    try:
                        slot = int(f[1])
                    except (IndexError, ValueError):
                        continue
                    t = pending.pop(slot, None)     # consume it: nobody may read it as their own
                    if len(f) > 2 and f[2] == "1":
                        if t is not None and slot not in stopped:
                            self._release_slot_when_done(slot, None, born)
                    elif t is not None and slot not in stopped:
                        self._free_admit_slot(t)    # a refused slot never started: no BSTOP
                    continue
                if line.startswith(("ERR BADMIT_SLOT", "ERR BGEND_MISMATCH")):
                    continue                        # its BADM 0 is still coming
                if line.startswith("ERR"):
                    for t in list(pending.values()):
                        pending.pop(t.slot)
                        if t.slot not in stopped:
                            self._free_admit_slot(t)
            for t in list(pending.values()):
                if t.slot not in stopped:
                    self._free_admit_slot(t)
        finally:
            for t in tickets:
                if t.outcome is None:
                    self._set_admit_outcome(t, "serial")
            self._release_control()                 # the ownership was handed to this thread

    threading.Thread(target=work, daemon=True, name="strata-admit-quarantine").start()

def _drain_admit_outcomes(self, chosen, born, lines_q, ownership=None):
    """Leader-only: read every cohort member's BADM from `self.lines` while holding ctl.

    Per-slot ERRs (BGEND_MISMATCH / BADMIT_SLOT) are NOT outcomes: generate.cpp always emits
    BADM <slot> 0 after them, so the line must be consumed before ctl is handed on.  A retried
    member is re-sent as its own BGBD cohort only after that BADM, keeping its slot claimed.
    `yield None` is the same 10 s heartbeat the other control waits use.  A closed or stalled
    leader hands its pending BADMs, slots and ctl to the quarantine thread."""
    pending = {t.slot: t for t in chosen}
    cancelled_slots: set[int] = set()
    retried: set[int] = set()
    want_retry: set[int] = set()
    retry_tickets: list = []
    pending_done = None
    last_rx = beat = time.monotonic()
    limit = max(10.0, float(ENGINE_STALL_S or 30.0))

    def finish_retries():
        """Send queued cold retries, now that every earlier BADM has been consumed."""
        nonlocal pending_done
        pending_done = None
        keep = []
        for t in retry_tickets:
            if t.cancel.is_set() or t.slot in cancelled_slots:
                self._free_admit_slot(t)
                self._set_admit_outcome(t, "cancel")
            else:
                keep.append(t)
        retry_tickets.clear()
        want_retry.clear()
        for t in keep:
            retried.add(t.slot)
            t.pfx = 0
            t.held_crc = 0
            t.delta_prev_len = 0
            t.delta_prev_crc = None
            t.admit_done = None
            pending[t.slot] = t
        if keep:
            self._send_batch_admit([(t.slot,
                f"BGBD {t.slot} {t.max_new}{t.opts}{self._nvme_ipc_opts(t.cancel, is_badmit=True, include_base_save=True, include_base_clone=False)} pfx=0 pfx_hash=00000000",
                t.prompt) for t in keep])

    try:
        while pending or retry_tickets:
            if not self.alive() or self.gen != born:
                for t in list(pending.values()) + list(retry_tickets):
                    self._set_admit_outcome(t, "engine_died")
                raise EngineDied("the engine stopped while a batch admission was being read")
            for t in list(pending.values()):
                if t.cancel.is_set() and t.slot not in cancelled_slots:
                    cancelled_slots.add(t.slot)
                    # One BSTOP, registered once; the slot is freed at its BDONE.  Keep the
                    # ticket in pending: its BADM is still owed on the control lines.
                    self._release_slot_when_done(t.slot, None, born)
                    self._set_admit_outcome(t, "cancel")
            if not pending:
                finish_retries()
                if not pending:
                    return
            try:
                line = lines_q.get(timeout=0.5)
            except queue.Empty:
                if time.monotonic() - last_rx >= limit:
                    for t in retry_tickets:         # un-sent: no BADM is owed for these
                        self._free_admit_slot(t)
                        self._set_admit_outcome(t, "serial")
                    retry_tickets.clear()
                    want_retry.clear()
                    if pending:
                        if ownership is not None:
                            ownership["handed"] = True
                        self._quarantine_admit_drain(list(pending.values()), born, lines_q, cancelled_slots)
                    return
                if time.monotonic() - beat >= 10.0:
                    beat = time.monotonic()
                    yield None
                continue
            last_rx = beat = time.monotonic()
            if line is None:
                for t in list(pending.values()) + list(retry_tickets):
                    self._set_admit_outcome(t, "engine_died")
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
            f = line.split()
            if line.startswith("BADM "):
                done_for_slot, pending_done = pending_done, None
                try:
                    slot = int(f[1])
                except (IndexError, ValueError):
                    continue
                status = f[2] if len(f) > 2 else "0"
                t = pending.pop(slot, None)
                if t is None:
                    continue
                if t.cancel.is_set() or slot in cancelled_slots:
                    self._release_base_singleflight(self, t.cancel, ok=False)
                    if status != "1":
                        self._free_admit_slot(t)
                    self._set_admit_outcome(t, "cancel")
                elif status == "1":
                    t.admit_done = done_for_slot
                    self._release_base_singleflight(self, t.cancel)
                    self._set_admit_outcome(t, "cohort")
                elif slot in want_retry and slot not in retried:
                    retry_tickets.append(t)         # keep the slot claimed for the retry
                else:
                    self._free_admit_slot(t)
                    self._set_admit_outcome(t, "serial")
            elif line.startswith("ERR BGEND_MISMATCH"):
                slot = next((int(x) for x in f[1:] if x.isdigit()), None)
                t = pending.get(slot)
                retry_max_delta = (
                    max(BATCH_ADMIT_MAX_DELTA, _qwen4_badmit_cold_max_delta())
                    if _qwen4_badmit_conc_prefill_on()
                    else BATCH_ADMIT_MAX_DELTA
                )
                if (
                    t is not None
                    and slot not in cancelled_slots
                    and slot not in retried
                    and len(t.prompt) <= retry_max_delta
                    and not getattr(t.cancel, "_strata_nvme_hydrated_tokens", 0)
                ):
                    want_retry.add(slot)            # no pop/free/outcome: BADM 0 follows
            elif line.startswith("ERR BADMIT_SLOT"):
                continue                            # its BADM 0 is still coming
            elif line.startswith("ERR"):
                pending_done = None
                self._raise_if_fatal_gpu(line)
                for t in retry_tickets:
                    self._free_admit_slot(t)
                    self._set_admit_outcome(t, "serial")
                retry_tickets.clear()
                want_retry.clear()
                for t in list(pending.values()):
                    pending.pop(t.slot)
                    if t.slot not in cancelled_slots:
                        self._free_admit_slot(t)
                    self._set_admit_outcome(t, "serial")
                return
            elif line.startswith("DONE"):
                # One partial DONE immediately precedes each cohort member's BADM; capture
                # per-ticket without mutating thread-local self.last on the leader.
                try:
                    pending_done = self._parse_done_dict(line)
                except (ValueError, IndexError):
                    pending_done = None
                self._last_done = line
                continue
    except GeneratorExit:
        for t in retry_tickets:
            self._free_admit_slot(t)
            self._set_admit_outcome(t, "serial")
        retry_tickets.clear()
        if ownership is not None:
            ownership["handed"] = True
        self._quarantine_admit_drain(list(pending.values()), born, lines_q, cancelled_slots)
        raise

def _active_decode_slots(self) -> int:
    slot_live = getattr(self, "slot_live", None) or ()
    busy = getattr(self, "slot_busy", None) or ()
    n_dec = 0
    for b, live in enumerate(slot_live):
        if isinstance(live, dict) and live.get("state") == "decoding":
            if b >= len(busy) or busy[b]:
                n_dec += 1
    return n_dec

def _admit_cohort(self, lead, born, lines_q, ownership=None):
    """Leader-only generator: form a cohort under slot_cv, claim distinct slots in ONE block,
    write BADMIT+BGBD atomically, then drain all outcomes.  Caller holds ctl and releases it
    exactly once after this returns.  Returns True when the leader's own slot was admitted."""
    def _is_heavy_turn(t_cand, eff_cand: int) -> bool:
        return eff_cand > 512 and len(t_cand.prompt) >= 32768

    cold_conc_on = _qwen4_badmit_conc_prefill_on()
    cold_cap = _qwen4_badmit_cold_cap() if cold_conc_on else 0
    cold_max_delta = _qwen4_badmit_cold_max_delta() if cold_conc_on else BATCH_ADMIT_MAX_DELTA
    cold_cohort_budget_cfg = _qwen4_badmit_cold_cohort_budget() if cold_conc_on else QWEN4_BADMIT_COLD_COHORT_BUDGET
    mixed_cold_budget = _qwen4_badmit_mixed_cold_budget() if cold_conc_on else 8192
    cold_init_ms = _qwen4_badmit_cold_coalesce_init_ms() if cold_conc_on else 0.0
    cold_gap_ms = _qwen4_badmit_cold_coalesce_gap_ms() if cold_conc_on else 0.0
    cold_max_ms = _qwen4_badmit_cold_coalesce_max_ms() if cold_conc_on else 0.0
    ticket_max_delta = max(BATCH_ADMIT_MAX_DELTA, cold_max_delta) if cold_conc_on else BATCH_ADMIT_MAX_DELTA
    hrrn_on = _qwen4_sched_hrrn_lrem_on()
    zero_wait_bypass_on = _badmit_zero_wait_bypass_on()
    think_rewind_on = _badmit_think_rewind_on()
    fast_bin_pfx_on = _fast_binary_prefix_on()
    tok_proxy = getattr(self, "_tok_proxy", None)

    def _est_ticket_delta(t_obj) -> int:
        eff_d = self._estimate_uncached_len(t_obj.prompt, session_id=t_obj.session_id)
        hyd_d = int(getattr(t_obj.cancel, "_strata_nvme_hydrated_tokens", 0) or 0)
        if 0 < hyd_d < len(t_obj.prompt):
            eff_d = min(eff_d, max(1, len(t_obj.prompt) - hyd_d))
        return eff_d

    window = BATCH_ADMIT_WINDOW_MS / 1000.0
    prep_ms = _batch_admit_prep_window_ms() if BATCH_ADMIT_WAKE else 0
    heavy_prep_ms = _badmit_heavy_prep_window_ms() if BATCH_ADMIT_WAKE else 0
    idle_coalesce_ms = _badmit_idle_coalesce_ms()
    slide_max_ms = _badmit_prep_slide_max_ms() if BATCH_ADMIT_WAKE else 0.0
    slide_gap_s = _badmit_prep_slide_gap_ms() / 1000.0
    started = time.monotonic()
    deadline = started + window
    prep_deadline = started + max(window, prep_ms / 1000.0) if prep_ms > 0 else deadline
    heavy_prep_deadline = started + max(window, heavy_prep_ms / 1000.0) if heavy_prep_ms > 0 else deadline
    slide_cap_deadline = started + max(window, slide_max_ms / 1000.0) if slide_max_ms > 0.0 else deadline
    prev_cold_count = 0
    last_cold_arrival = started
    cold_stage2_armed = False
    seen_ticket_ids: set[int] = set()
    last_enqueue = started
    while True:
        with self.slot_cv:
            cand = [t for t in self._admit_tickets
                    if t.state == "waiting" and not t.cancel.is_set() and t.prompt is not None]
            now = time.monotonic()
            if slide_max_ms > 0.0 and cand:
                new_arrival = False
                for t_seen in cand:
                    tid = id(t_seen)
                    if tid not in seen_ticket_ids:
                        seen_ticket_ids.add(tid)
                        new_arrival = True
                if new_arrival:
                    last_enqueue = now
            recent = sum(1 for ts in self.arrivals if now - ts <= window)
            active_decode = self._active_decode_slots() if cold_conc_on else 0
            eff_cold_budget = (
                cold_cohort_budget_cfg
                if active_decode == 0
                else min(cold_cohort_budget_cfg, mixed_cold_budget)
            )
            pre_admit = getattr(self, "_pre_admit", 0) if BATCH_ADMIT_WAKE else 0
            idle_waiters_now = int(getattr(self, "_idle_coalesce_waiters", 0) or 0) if idle_coalesce_ms > 0.0 else 0
            burst_cold = (
                [t for t in cand if 1024 <= t.plen <= ticket_max_delta]
                if cold_conc_on
                else []
            )
            has_strict_cold = cold_conc_on and any(t.plen > BATCH_ADMIT_MAX_DELTA for t in cand)
            has_burst_cold = bool(burst_cold)
            cand_cap = (
                min(max(1, self.batch), max(BATCH_ADMIT_MAX, cold_cap))
                if (cold_conc_on and (has_strict_cold or has_burst_cold))
                else min(BATCH_ADMIT_MAX, max(1, self.batch))
            )
            enough = len(cand) >= cand_cap
            cold_hold_active = False
            if cold_conc_on and (has_strict_cold or has_burst_cold):
                free_slots = sum(1 for b in range(self.batch) if not self.slot_busy[b])
                cold_target = min(cold_cap, max(2, free_slots)) if free_slots > 0 else cold_cap
                burst_cold_tokens = sum(t.plen for t in burst_cold)
                cold_full = (len(burst_cold) >= cold_target) or (burst_cold_tokens >= eff_cold_budget)
                if active_decode == 0 and has_burst_cold and (not cold_full) and cold_max_ms > 0.0:
                    if len(burst_cold) > prev_cold_count:
                        if prev_cold_count > 0 or len(burst_cold) >= 2:
                            cold_stage2_armed = True
                        prev_cold_count = len(burst_cold)
                        last_cold_arrival = now
                    if cold_stage2_armed:
                        if cold_gap_ms > 0.0:
                            eff_deadline = min(
                                started + cold_max_ms / 1000.0,
                                last_cold_arrival + cold_gap_ms / 1000.0,
                            )
                        else:
                            eff_deadline = started
                    elif cold_init_ms > 0.0:
                        eff_deadline = started + min(cold_init_ms, cold_max_ms) / 1000.0
                    else:
                        eff_deadline = started
                    cold_hold_active = eff_deadline > started
                else:
                    eff_deadline = started      # 0 ms hold when active_decode > 0, full, over-delta, or init=0
                if idle_waiters_now > 0 and idle_coalesce_ms > 0.0:
                    eff_deadline = max(eff_deadline, started + idle_coalesce_ms / 1000.0)
            elif (slide_max_ms > 0.0 and cand and (pre_admit > 0 or len(cand) >= 2)
                  and all(t.plen <= BATCH_ADMIT_MAX_DELTA and not _is_heavy_turn(t, t.plen) for t in cand)):
                slide_deadline = min(slide_cap_deadline, last_enqueue + slide_gap_s)
                base_prep = prep_deadline if (prep_ms > 0 and pre_admit > 0) else deadline
                eff_deadline = max(deadline, base_prep, slide_deadline)
            elif prep_ms > 0 and pre_admit > 0:
                eff_deadline = prep_deadline
            elif heavy_prep_ms > 0 and pre_admit > 0 and cand:
                has_heavy = any(_is_heavy_turn(t, t.plen) for t in cand)
                has_short = any(not _is_heavy_turn(t, t.plen) for t in cand)
                eff_deadline = heavy_prep_deadline if (has_heavy and not has_short) else deadline
            else:
                eff_deadline = deadline
            if zero_wait_bypass_on:
                inflight_tok = int(getattr(tok_proxy, "inflight_count", 0) or 0) if tok_proxy is not None else 0
                eligible_cand = [t for t in cand if _est_ticket_delta(t) <= ticket_max_delta]
                lead_over_delta = (lead is not None and lead in cand and lead not in eligible_cand)
                if not eligible_cand:
                    break
                if lead_over_delta and len(eligible_cand) < 2:
                    break
                if (len(eligible_cand) < 2 and pre_admit == 0 and inflight_tok == 0
                        and self.waiting <= len(cand) and idle_waiters_now == 0):
                    break
            if (enough or now >= eff_deadline
                    or (lead is not None and lead.cancel.is_set())
                    or ((not cold_hold_active) and len(cand) < 2 and self.waiting == 0
                        and pre_admit == 0 and recent < 2 and idle_waiters_now == 0)):
                break
            self.slot_cv.wait(timeout=min(0.05, max(0.0005, eff_deadline - now)))
    now_sort = time.monotonic()
    def _cohort_sort_key(t):
        arr = t.entry[1] if (getattr(t, "entry", None) and len(t.entry) > 1) else 0.0
        if hrrn_on:
            l_rem, hit = self._hrrn_lrem_and_hit(t.plen, t.prompt, t.cancel, session_id=t.session_id)
            return self._hrrn_priority_key(l_rem, arr, now_sort, hit)
        if ADMIT_SHORT_FIRST > 0:
            aged = ADMIT_MAX_WAIT_S > 0 and (now_sort - arr) >= ADMIT_MAX_WAIT_S
            is_long = 0 if (t.plen <= ADMIT_SHORT_FIRST or aged) else 1
            sub_plen = t.plen if (t.plen <= ADMIT_SHORT_FIRST and not aged) else 0
            sub_ctx = len(t.prompt) if sub_plen > 0 else 0
            return (is_long, sub_plen, sub_ctx, arr)
        return (arr,)
    cand.sort(key=_cohort_sort_key)
    window_ms = (time.monotonic() - started) * 1000.0
    claimed_at = time.monotonic()
    chosen: list = []
    chosen_slots: set[int] = set()
    stolen_idle_leases: list[tuple[int, str]] = []
    cohort_delta = [0]
    cohort_has_heavy = [False]
    cohort_has_cold = [False]
    cohort_has_burst_cold = [False]
    cohort_short_led = [False]
    cohort_cold_count = [0]
    deferred_tickets: set = set()
    with self.slot_cv:
        active_decode_claim = self._active_decode_slots() if cold_conc_on else 0
        cold_cohort_budget = (
            cold_cohort_budget_cfg
            if active_decode_claim == 0
            else min(cold_cohort_budget_cfg, mixed_cold_budget)
        )
        nvme_persist_on = self._engine_nvme_flag("STRATA_NVME_PERSIST", "0")
        steal_idle_on = _badmit_steal_idle_lease_on()
        fast_meta_on = _slot_held_fast_meta_on()
        try:
            allow_steal_pass1 = os.environ.get("STRATA_STRICT_SESSION_LEASE") != "1"
        except Exception:
            allow_steal_pass1 = True

        def _try_claim_ticket(t, hyd: int, eff_hint: int, *, allow_steal_flag: bool, is_steal_pass: bool) -> bool:
            active_before = (
                self.session_leases.get_leased_slots()
                if (is_steal_pass and hasattr(self, "session_leases") and self.session_leases is not None)
                else None
            )
            pick_kwargs = (
                {"l_rem": eff_hint}
                if getattr(self.pick_slot, "__func__", None) is StrataEngine.pick_slot
                else {}
            )
            is_ephem_t = bool(getattr(t.cancel, "_strata_ephemeral", False))
            eff_steal_flag = False if is_ephem_t else allow_steal_flag
            slot = self.pick_slot(
                t.prompt,
                session_id=(None if is_ephem_t else t.session_id),
                allow_lease_steal=eff_steal_flag,
                allow_nvme_promote=False,
                **pick_kwargs,
            )
            if slot is None or slot in chosen_slots:
                return False
            displaced_sid = ""
            if active_before is not None:
                owner_sid = active_before.get(slot, "")
                if owner_sid and owner_sid != (t.session_id or ""):
                    displaced_sid = owner_sid
            pfx = 0
            pfx_crc = 0
            if not displaced_sid:
                h_ref = self.slot_held[slot]
                if h_ref:
                    mv_p = None
                    mv_h = None
                    if fast_bin_pfx_on:
                        if t.prompt_arr is None:
                            t.prompt_arr = _to_i32_array(t.prompt)
                        mv_p = memoryview(t.prompt_arr) if t.prompt_arr is not None else None
                        mv_h = self._get_slot_held_mv(slot, h_ref)
                    meta_s = None
                    if fast_meta_on:
                        meta_s = self._get_slot_held_meta(slot, h_ref)
                        hlen = meta_s[0]
                        if (
                            0 < hlen <= len(t.prompt)
                            and (hlen < 64 or _tokens_prefix64_hash64(t.prompt) == meta_s[1])
                            and t.prompt[hlen - 1] == h_ref[hlen - 1]
                            and _prefix_eq_zero_copy(t.prompt, h_ref, hlen, mv_a=mv_p, mv_b=mv_h)
                        ):
                            pfx = hlen
                            pfx_crc = meta_s[2]
                    else:
                        hlen = len(h_ref)
                        if hlen <= len(t.prompt) and _prefix_eq_zero_copy(t.prompt, h_ref, hlen, mv_a=mv_p, mv_b=mv_h):
                            pfx = hlen
                            pfx_crc = self._get_slot_held_crc(slot, h_ref)
                    # Opt-in <think>-aware BADMIT prefix rewind: match pre-<think> turn_k checkpoint
                    # in slot_held so multi-turn Qwen4 prompts join BADMIT instead of falling back to BGENB.
                    if pfx == 0 and think_rewind_on:
                        turn_id = getattr(self, "TURN_ID", -1)
                        turn_k = meta_s[3] if meta_s is not None else (self._scan_last_turn_idx(h_ref, turn_id) if turn_id >= 0 else 0)
                        cand_tk = 0
                        if (
                            0 < turn_k < len(t.prompt)
                            and t.prompt[turn_k - 1] == h_ref[turn_k - 1]
                            and _prefix_eq_zero_copy(t.prompt, h_ref, turn_k, mv_a=mv_p, mv_b=mv_h)
                        ):
                            cand_tk = turn_k
                        elif turn_id >= 0:
                            lcp = _lcp_len_zero_copy(t.prompt, h_ref, mv_a=mv_p, mv_b=mv_h) if fast_bin_pfx_on else self._slot_agree(slot, t.prompt, {})
                            branch_min = max(1, int(getattr(self, "BRANCH_BOUNDARY_MIN", 256) or 0))
                            if branch_min <= lcp < len(t.prompt):
                                earlier_tk = self._scan_last_turn_idx(
                                    h_ref, turn_id, start_floor=branch_min, fallback=0, end_ceil=min(lcp, len(h_ref) - 1)
                                )
                                if branch_min <= earlier_tk <= lcp and earlier_tk < len(t.prompt):
                                    cand_tk = earlier_tk
                        if cand_tk > 0:
                            pfx = cand_tk
                            pfx_crc = _prefix_crc32_zero_copy(h_ref, cand_tk, mv=mv_h)
            if pfx == 0 and hyd > 0:
                if hyd < len(t.prompt):
                    exp_seq = int(getattr(t.cancel, "_strata_expected_seq", 0) or 0)
                    exp_crc = int(getattr(t.cancel, "_strata_expected_crc32", 0) or 0)
                    base_len_t = int(getattr(t.cancel, "_strata_base_len", 0) or 0)
                    base_crc_t = int(getattr(t.cancel, "_strata_base_crc32", 0) or 0)
                    if base_len_t > 0 and hyd == base_len_t and base_crc_t:
                        pfx = hyd
                        pfx_crc = base_crc_t
                    elif exp_seq > 0 and hyd == exp_seq and exp_crc:
                        _mv_t = memoryview(t.prompt_arr) if (fast_bin_pfx_on and t.prompt_arr is not None) else None
                        actual_crc = _prefix_crc32_zero_copy(t.prompt, hyd, mv=_mv_t) if fast_bin_pfx_on else (zlib.crc32(array.array("i", t.prompt[:hyd]).tobytes()) & 0xFFFFFFFF)
                        if actual_crc == exp_crc:
                            pfx = hyd
                            pfx_crc = actual_crc
                base_len_h = int(getattr(t.cancel, "_strata_base_len", 0) or 0)
                if pfx == 0 and think_rewind_on and not (base_len_h > 0 and hyd == base_len_h):
                    exp_tk = int(getattr(t.cancel, "_strata_expected_turn_k", 0) or 0)
                    exp_tk_crc = int(getattr(t.cancel, "_strata_expected_turn_crc32", 0) or 0)
                    if 0 < exp_tk < len(t.prompt) and exp_tk <= hyd and exp_tk_crc:
                        _mv_t = memoryview(t.prompt_arr) if (fast_bin_pfx_on and t.prompt_arr is not None) else None
                        tk_crc = _prefix_crc32_zero_copy(t.prompt, exp_tk, mv=_mv_t) if fast_bin_pfx_on else (zlib.crc32(array.array("i", t.prompt[:exp_tk]).tobytes()) & 0xFFFFFFFF)
                        if tk_crc == exp_tk_crc:
                            pfx = exp_tk
                            pfx_crc = tk_crc
                if pfx == 0:
                    # Hydrated session without proven full-prefix CRC match (e.g. explicit-ID Turn 2 or
                    # <think>-stripped Turn 2 needing checkpoint rewind): route cleanly to BGENB.
                    return True
            delta_t = len(t.prompt) - pfx
            if delta_t > ticket_max_delta:
                return True                         # no claim: leave t for the serial BGENB fallback
            if cold_conc_on and chosen:
                is_cold_t = delta_t > BATCH_ADMIT_MAX_DELTA
                is_burst_cold_t = delta_t >= 1024
                if (not cohort_has_cold[0]) and is_cold_t:
                    deferred_tickets.add(t)
                    return True
                if is_cold_t and cohort_cold_count[0] >= cold_cap:
                    deferred_tickets.add(t)
                    return True
                if active_decode_claim > 0 and (cohort_delta[0] + delta_t) > cold_cohort_budget:
                    deferred_tickets.add(t)
                    return True
                if (cohort_has_cold[0] or is_cold_t) and (cohort_delta[0] + delta_t) > cold_cohort_budget:
                    deferred_tickets.add(t)
                    return True
                if (cohort_has_burst_cold[0] or is_burst_cold_t) and (
                    len(chosen) >= max(BATCH_ADMIT_MAX, cold_cap)
                    or (cohort_delta[0] + delta_t) > cold_cohort_budget
                ):
                    deferred_tickets.add(t)
                    return True
                if ADMIT_SHORT_FIRST > 0 and (not cohort_has_cold[0]):
                    if cohort_short_led[0] and len(chosen) >= BATCH_ADMIT_MAX:
                        deferred_tickets.add(t)
                        return True
                    if not (cohort_has_burst_cold[0] and (not cohort_short_led[0]) and is_burst_cold_t):
                        heavy_cap = _badmit_heavy_max_delta()
                        max_delta = (
                            max(BATCH_ADMIT_MAX_DELTA, heavy_cap)
                            if (cohort_has_heavy[0] and heavy_cap > 0)
                            else BATCH_ADMIT_MAX_DELTA
                        )
                        if (cohort_delta[0] + delta_t) > max_delta:
                            deferred_tickets.add(t)
                            return True
            chosen_slots.add(slot)
            self.slot_busy[slot] = True
            self.slot_claims.add(slot)
            setattr(t.cancel, "_strata_slot", slot)
            if t.session_id:
                setattr(t.cancel, "_strata_session_id", t.session_id)
            t.slot = slot
            t.pfx = pfx
            t.held_crc = pfx_crc
            t.delta_prev_len = pfx
            t.delta_prev_crc = t.held_crc if pfx else None
            t.state = "claimed"
            chosen.append(t)
            if len(chosen) == 1 and delta_t < 1024:
                cohort_short_led[0] = True
            cohort_delta[0] += delta_t
            if cold_conc_on:
                if delta_t > BATCH_ADMIT_MAX_DELTA:
                    cohort_has_cold[0] = True
                    cohort_cold_count[0] += 1
                if delta_t >= 1024:
                    cohort_has_burst_cold[0] = True
            if delta_t > 512 and len(t.prompt) >= 32768:
                cohort_has_heavy[0] = True
            if displaced_sid:
                stolen_idle_leases.append((slot, displaced_sid))
            return True

        def _cohort_budget_exceeded(t_cand, eff_cand: int) -> bool:
            if not chosen:
                return False
            if cold_conc_on:
                is_cold_cand = eff_cand > BATCH_ADMIT_MAX_DELTA
                is_burst_cold_cand = eff_cand >= 1024
                if (not cohort_has_cold[0]) and is_cold_cand:
                    return True
                if is_cold_cand and cohort_cold_count[0] >= cold_cap:
                    return True
                if active_decode_claim > 0 and (cohort_delta[0] + eff_cand) > cold_cohort_budget:
                    return True
                if cohort_has_cold[0] or is_cold_cand:
                    return (cohort_delta[0] + eff_cand) > cold_cohort_budget
                if cohort_has_burst_cold[0] or is_burst_cold_cand:
                    if len(chosen) >= max(BATCH_ADMIT_MAX, cold_cap):
                        return True
                    if (cohort_delta[0] + eff_cand) > cold_cohort_budget:
                        return True
            if ADMIT_SHORT_FIRST <= 0:
                return False
            if not cohort_has_heavy[0] and _is_heavy_turn(t_cand, eff_cand):
                return True
            if cold_conc_on and cohort_has_burst_cold[0] and (not cohort_short_led[0]) and eff_cand >= 1024:
                if len(chosen) >= max(BATCH_ADMIT_MAX, cold_cap):
                    return True
                return (cohort_delta[0] + eff_cand) > cold_cohort_budget
            if cold_conc_on and cohort_short_led[0] and len(chosen) >= BATCH_ADMIT_MAX:
                return True
            heavy_cap = _badmit_heavy_max_delta()
            max_delta = (
                max(BATCH_ADMIT_MAX_DELTA, heavy_cap)
                if (cohort_has_heavy[0] and heavy_cap > 0)
                else BATCH_ADMIT_MAX_DELTA
            )
            return (cohort_delta[0] + eff_cand) > max_delta

        cand_limit = (
            max(BATCH_ADMIT_MAX, cold_cap)
            if (cold_conc_on and any(1024 <= t.plen <= ticket_max_delta for t in cand))
            else BATCH_ADMIT_MAX
        )
        for t in cand[cand_limit:]:
            if not t.cancel.is_set():
                deferred_tickets.add(t)

        pass2_deferred: list[tuple[object, int, int]] = []
        for t in cand[:cand_limit]:
            eff = self._estimate_uncached_len(t.prompt, session_id=t.session_id)
            hyd = int(getattr(t.cancel, "_strata_nvme_hydrated_tokens", 0) or 0) if nvme_persist_on else 0
            if 0 < hyd < len(t.prompt):
                eff = min(eff, max(1, len(t.prompt) - hyd))
            if eff > ticket_max_delta and len(t.prompt) > ticket_max_delta:
                continue
            if _cohort_budget_exceeded(t, eff):
                deferred_tickets.add(t)
                continue
            placed_or_terminal = _try_claim_ticket(
                t, hyd, eff, allow_steal_flag=allow_steal_pass1, is_steal_pass=False
            )
            if not placed_or_terminal and steal_idle_on and not allow_steal_pass1:
                pass2_deferred.append((t, hyd, eff))

        if pass2_deferred and steal_idle_on:
            for t, hyd, eff in pass2_deferred:
                if _cohort_budget_exceeded(t, eff):
                    deferred_tickets.add(t)
                    continue
                _try_claim_ticket(t, hyd, eff, allow_steal_flag=True, is_steal_pass=True)

        if len(chosen) < 2:
            for t in chosen:
                self.slot_busy[t.slot] = False
                self.slot_claims.discard(t.slot)
                setattr(t.cancel, "_strata_slot", None)
                t.slot = None
                self._admit_tickets.remove(t)
                self._set_admit_outcome(t, "serial")
                if getattr(t.cancel, "_strata_admit_ticket", None) is t:
                    t.cancel._strata_admit_ticket = None
            for t in list(self._admit_tickets):
                if t in deferred_tickets and not t.cancel.is_set():
                    continue
                self._admit_tickets.remove(t)
                self._set_admit_outcome(t, "serial")
                if getattr(t.cancel, "_strata_admit_ticket", None) is t:
                    t.cancel._strata_admit_ticket = None
            self._schedule_and_wake_next_locked()
            self.slot_cv.notify_all()
            return False
        if stolen_idle_leases and hasattr(self, "session_leases") and self.session_leases is not None:
            for _st_slot, displaced_sid in stolen_idle_leases:
                self.session_leases.demote_to_ram(displaced_sid)
                if _sched_fair_max_cold_on():
                    self._bump_sched_cache_epoch(wake=True)
        records = []
        for t in chosen:
            nvme_opts = self._nvme_ipc_opts(t.cancel, is_badmit=True, include_base_save=(t.pfx == 0))
            head = f"BGBD {t.slot} {t.max_new}{t.opts}{nvme_opts}"
            head += f" pfx={t.pfx} pfx_hash={t.held_crc:08x}"
            src_arr = t.prompt_arr if t.prompt_arr is not None else (
                t.prompt if (isinstance(t.prompt, array.array) and t.prompt.typecode == "i") else None
            )
            if src_arr is not None:
                ids = memoryview(src_arr)[t.pfx:] if t.pfx else memoryview(src_arr)
            else:
                ids = t.prompt[t.pfx:] if t.pfx else t.prompt
            records.append((t.slot, head, ids))
            self._admit_tickets.remove(t)
            t.state = "sent"
            self.slot_live[t.slot] = {"slot": t.slot, "request_id": getattr(t.cancel, "_strata_request_id", None),
                                      "state": "reading", "prompt_tokens": len(t.prompt), "prompt_read": 0,
                                      "generated": 0, "started": time.time(), "first_token": None,
                                      "max_tokens": int(t.max_new) if t.max_new else None}
            setattr(t.cancel, "_strata_held_count", len(t.prompt))
        # Members that did not qualify (cancel, over-long delta, no free slot) must not wait
        # for an outcome nobody will publish: send them straight back to the serial path.
        # Tickets deferred solely by cohort budget/isolation stay queued for the next cohort.
        for t in list(self._admit_tickets):
            if t in deferred_tickets and not t.cancel.is_set():
                continue
            self._admit_tickets.remove(t)
            self._set_admit_outcome(t, "serial")
            if getattr(t.cancel, "_strata_admit_ticket", None) is t:
                t.cancel._strata_admit_ticket = None
        self._schedule_and_wake_next_locked()
        self.slot_cv.notify_all()
    claim_ms = (time.monotonic() - claimed_at) * 1000.0
    for t in chosen:                                # a previous request's BT/BDONE must not be read as this one's
        while not self.slot_q[t.slot].empty():
            self.slot_q[t.slot].get_nowait()
    sent_at = time.monotonic()
    self._send_batch_admit(records)
    send_ms = (time.monotonic() - sent_at) * 1000.0
    _deferred_parks: list[tuple[str, list[int]]] = []
    with self.slot_cv:
        for t in chosen:
            if _tier2_delta_admit_on() and not getattr(t.cancel, "_strata_ephemeral", False):
                _prev_held = list(self.slot_held[t.slot]) if self.slot_held[t.slot] else []
                _dp = self._tier2_on_slot_overwrite(
                    t.slot,
                    _prev_held,
                    getattr(t.cancel, "_strata_nvme_key", None) or t.session_id,
                    defer_park=True,
                )
                if _dp is not None:
                    _deferred_parks.append(_dp)
            self._set_slot_held(t.slot, [])
    for _pk_skey, _pk_toks in _deferred_parks:
        self._tier2_shadow_park(_pk_skey, _pk_toks)
    drained_at = time.monotonic()
    yield from self._drain_admit_outcomes(chosen, born, lines_q, ownership)
    drain_ms = (time.monotonic() - drained_at) * 1000.0
    # One line per formed cohort (n >= 2 here): the Stage-2 TTFT breakdown.
    note = (f"[strata batch admit] n={len(chosen)} slots={[t.slot for t in chosen]} "
            f"pfx={[t.pfx for t in chosen]} deltas={[len(t.prompt) - t.pfx for t in chosen]} "
            f"window_ms={window_ms:.2f} claim_ms={claim_ms:.2f} "
            f"send_ms={send_ms:.2f} drain_ms={drain_ms:.2f}")
    if getattr(self, "log", None) is not None:
        try:
            self.log.write(note + "\n")
            self.log.flush()
        except Exception:
            print(note, flush=True)
    else:
        print(note, flush=True)
    return lead.outcome == "cohort"

def _take_control(self, cancel, plen: int, after_epoch: int | None = None, new: bool = False, prompt=None,
                  max_new: int = 1, admit_opts: str = "", arrival=None):
    """Waits for the control lines (one prompt read at a time), yielding None heartbeats; False when cancelled.
    `after_epoch`: a request whose read gave way lets the requests waiting then go first.
    `new`: the request's first admission (STRATA_ADMIT_SHORT_FIRST orders only these)."""
    # A later leg of the same request reuses this cancel Event.  A ticket from an earlier
    # cohort must never make it look already admitted: that would skip the BGEN and leak ctl.
    cancel._strata_admit_ticket = None
    born = getattr(self, "gen", 0)
    cohort_claimed = False
    ticket = None
    lines_q = getattr(self, "lines", None)
    prep_guard = getattr(cancel, "_strata_prep_guard", None) if cancel is not None else None
    has_active_guard = isinstance(prep_guard, AdmissionPrepGuard) and prep_guard.active
    # STRATA_BATCH_ADMIT c=1 fast path: no other recent arrival and nobody waiting.  No cohort,
    # no AdmitTicket, no BADMIT, no slot_cv wait - the solo/serial wire path is unchanged.
    zero_wait_bypass = _badmit_zero_wait_bypass_on()
    bypass_ticket_create = False
    use_fifo = ADMIT_FIFO
    fair_o1 = _sched_fair_max_cold_on() and not use_fifo
    idle_coalesce_ms = _badmit_idle_coalesce_ms()
    entry = None
    my_ev = None
    enqueued_early = False

    def _enqueue_entry_locked(now_enq: float) -> None:
        nonlocal entry, ticket, my_ev, enqueued_early
        entry_arrival = now_enq if arrival is None else arrival
        entry = [plen, entry_arrival, new, prompt, cancel, after_epoch]  # (length, arrival, ordered, prompt, cancel, after_epoch)
        self.waiting += 1
        self.wait_lens.append(entry)
        sw = self.__dict__.get("_slot_waiters")
        if arrival is None or (sw is not None and sw.pop(cancel, None) is None):
            self.arrivals.append(entry[1])
        if use_fifo:
            fifo_q = self.__dict__.setdefault("_ctl_fifo_q", collections.deque())
            fifo_q.append(entry)
        if fair_o1:
            my_ev = self._sched_entry_meta(entry)["ev"]
        if (BATCH_ADMIT and not ADMIT_FIFO and new and not bypass_ticket_create
                and prompt is not None and lines_q is not None):
            ticket = AdmitTicket(entry, cancel, list(prompt), plen, admit_opts,
                                 getattr(cancel, "_strata_session_id", None), max_new, born)
            self._admit_tickets.append(ticket)
            setattr(cancel, "_strata_admit_ticket", ticket)
        if has_active_guard:
            prep_guard.release(under_slot_cv=True)
        elif ticket is not None:
            self.slot_cv.notify_all()
        if fair_o1:
            self._schedule_and_wake_next_locked()
        enqueued_early = True

    def _wait_idle_coalesce_locked(own_pre: int, idle_ok: bool) -> tuple[bool, bool]:
        """Wait up to idle_coalesce_ms for concurrent peer arrivals before taking idle bypass.
        Caller holds self.slot_cv. Returns (should_bypass, cancelled)."""
        if not (idle_coalesce_ms > 0.0 and idle_ok and not (bypass_ticket_create and self.waiting == 0)):
            return idle_ok, False
        other_waiters = int(getattr(self, "_idle_coalesce_waiters", 0) or 0)
        if other_waiters > 0:
            self._idle_coalesce_gen = int(getattr(self, "_idle_coalesce_gen", 0) or 0) + 1
            _enqueue_entry_locked(time.monotonic())
            self.slot_cv.notify_all()
            return False, False
        if self.ctl.locked():
            return idle_ok, False
        my_ic_gen = int(getattr(self, "_idle_coalesce_gen", 0) or 0)
        self._idle_coalesce_waiters = other_waiters + 1
        ic_clean_bypass = False
        try:
            ic_deadline = time.monotonic() + idle_coalesce_ms / 1000.0
            while True:
                rem = ic_deadline - time.monotonic()
                if rem <= 0.0 or cancel.is_set():
                    break
                self.slot_cv.wait(timeout=rem)
                if int(getattr(self, "_idle_coalesce_gen", 0) or 0) != my_ic_gen:
                    idle_ok = False
                    break
                cur_raw_pre = getattr(self, "_pre_admit", 0) if BATCH_ADMIT_WAKE else 0
                cur_other_pre = max(0, cur_raw_pre - own_pre)
                cur_other_waiters = max(0, int(getattr(self, "_idle_coalesce_waiters", 0) or 0) - 1)
                cur_inf = int(getattr(tok_proxy_tc, "inflight_count", 0) or 0) if (zero_wait_bypass and tok_proxy_tc is not None) else 0
                if (self.waiting > 0 or cur_other_pre > 0 or cur_other_waiters > 0
                        or self._admit_tickets or cur_inf > 0):
                    idle_ok = False
                    break
            if cancel.is_set():
                if has_active_guard:
                    prep_guard.release(under_slot_cv=True)
                return False, True
            if idle_ok:
                now_ic = time.monotonic()
                rec_ic = sum(1 for t in self.arrivals if now_ic - t <= BATCH_ADMIT_WINDOW_MS / 1000.0)
                cur_raw_pre = getattr(self, "_pre_admit", 0) if BATCH_ADMIT_WAKE else 0
                cur_other_pre = max(0, cur_raw_pre - own_pre)
                cur_other_waiters = max(0, int(getattr(self, "_idle_coalesce_waiters", 0) or 0) - 1)
                cur_inf = int(getattr(tok_proxy_tc, "inflight_count", 0) or 0) if (zero_wait_bypass and tok_proxy_tc is not None) else 0
                idle_ok = (
                    self.waiting == 0 and cur_other_pre == 0 and cur_other_waiters == 0
                    and (rec_ic < 2 or (zero_wait_bypass and cur_inf == 0 and not self._admit_tickets))
                )
            if not idle_ok:
                _enqueue_entry_locked(time.monotonic())
            ic_clean_bypass = bool(idle_ok)
            return idle_ok, False
        finally:
            rem_w = max(0, int(getattr(self, "_idle_coalesce_waiters", 0) or 0) - 1)
            self._idle_coalesce_waiters = rem_w
            if rem_w == 0 and not ic_clean_bypass:
                self.slot_cv.notify_all()

    if (BATCH_ADMIT and not ADMIT_FIFO and new
            and prompt is not None and lines_q is not None):
        now = time.monotonic()
        tok_proxy_tc = getattr(self, "_tok_proxy", None)
        inflight_tok_tc = int(getattr(tok_proxy_tc, "inflight_count", 0) or 0) if (zero_wait_bypass and tok_proxy_tc is not None) else 0
        if zero_wait_bypass:
            _cold_on = _qwen4_badmit_conc_prefill_on()
            _tmax_d = max(BATCH_ADMIT_MAX_DELTA, _qwen4_badmit_cold_max_delta()) if _cold_on else BATCH_ADMIT_MAX_DELTA
            _eff_d = self._estimate_uncached_len(prompt, session_id=getattr(cancel, "_strata_session_id", None))
            _hyd_d = int(getattr(cancel, "_strata_nvme_hydrated_tokens", 0) or 0)
            if 0 < _hyd_d < len(prompt):
                _eff_d = min(_eff_d, max(1, len(prompt) - _hyd_d))
            if _eff_d > _tmax_d and len(prompt) > _tmax_d:
                with self.slot_cv:
                    _snap_wait_tks = [
                        _tk for _tk in self._admit_tickets
                        if _tk.state == "waiting" and not _tk.cancel.is_set() and _tk.prompt is not None
                    ]
                _elig_wait = 0
                for _tk in _snap_wait_tks:
                    _tk_eff = self._estimate_uncached_len(_tk.prompt, session_id=_tk.session_id)
                    _tk_hyd = int(getattr(_tk.cancel, "_strata_nvme_hydrated_tokens", 0) or 0)
                    if 0 < _tk_hyd < len(_tk.prompt):
                        _tk_eff = min(_tk_eff, max(1, len(_tk.prompt) - _tk_hyd))
                    if _tk_eff <= _tmax_d:
                        _elig_wait += 1
                        if _elig_wait >= 2:
                            break
                if _elig_wait < 2:
                    bypass_ticket_create = True
        if has_active_guard:
            with self.slot_cv:
                recent = sum(1 for t in self.arrivals if now - t <= BATCH_ADMIT_WINDOW_MS / 1000.0)
                waiting = self.waiting
                raw_pre = getattr(self, "_pre_admit", 0) if BATCH_ADMIT_WAKE else 0
                own_pre = 1 if (BATCH_ADMIT_WAKE and prep_guard.active) else 0
                other_pre_admit = max(0, raw_pre - own_pre)
                _idle_bypass = (waiting == 0 and other_pre_admit == 0 and (recent < 2 or (zero_wait_bypass and inflight_tok_tc == 0 and not self._admit_tickets)))
                _idle_bypass, _ic_cancelled = _wait_idle_coalesce_locked(own_pre, _idle_bypass)
                if _ic_cancelled:
                    return False
                if (_idle_bypass or (bypass_ticket_create and self.waiting == 0)) and self.ctl.acquire(blocking=False):
                    prep_guard.release(under_slot_cv=True)
                    if cancel.is_set():
                        self.ctl.release()
                        return False
                    if not self.alive() and not getattr(self, "starting", False):
                        self.ctl.release()
                        raise EngineDied("the engine stopped while this request waited; it was not sent")
                    self.arrivals.append(time.monotonic())
                    self.ctl_epoch += 1
                    self.slot_cv.notify_all()
                    return True
        else:
            if idle_coalesce_ms > 0.0:
                with self.slot_cv:
                    recent = sum(1 for t in self.arrivals if now - t <= BATCH_ADMIT_WINDOW_MS / 1000.0)
                    waiting = self.waiting
                    pre_admit = getattr(self, "_pre_admit", 0) if BATCH_ADMIT_WAKE else 0
                    _idle_bypass2 = (waiting == 0 and pre_admit == 0 and (recent < 2 or (zero_wait_bypass and inflight_tok_tc == 0 and not self._admit_tickets)))
                    _idle_bypass2, _ic_cancelled2 = _wait_idle_coalesce_locked(0, _idle_bypass2)
                    if _ic_cancelled2:
                        return False
                    if (_idle_bypass2 or (bypass_ticket_create and self.waiting == 0)) and self.ctl.acquire(blocking=False):
                        if cancel.is_set():
                            self.ctl.release()
                            return False
                        if not self.alive() and not getattr(self, "starting", False):
                            self.ctl.release()
                            raise EngineDied("the engine stopped while this request waited; it was not sent")
                        self.arrivals.append(time.monotonic())
                        self.ctl_epoch += 1
                        self._schedule_and_wake_next_locked()
                        self.slot_cv.notify_all()
                        return True
            else:
                with self.slot_cv:
                    recent = sum(1 for t in self.arrivals if now - t <= BATCH_ADMIT_WINDOW_MS / 1000.0)
                    waiting = self.waiting
                    pre_admit = getattr(self, "_pre_admit", 0) if BATCH_ADMIT_WAKE else 0
                    _idle_bypass2 = (waiting == 0 and pre_admit == 0 and (recent < 2 or (zero_wait_bypass and inflight_tok_tc == 0 and not self._admit_tickets)))
                if (_idle_bypass2 or (bypass_ticket_create and waiting == 0)) and self.ctl.acquire(blocking=False):
                    if cancel.is_set():
                        self.ctl.release()
                        return False
                    if not self.alive() and not getattr(self, "starting", False):
                        self.ctl.release()
                        raise EngineDied("the engine stopped while this request waited; it was not sent")
                    with self.slot_cv:
                        self.arrivals.append(time.monotonic())
                        self.ctl_epoch += 1
                        self._schedule_and_wake_next_locked()
                        self.slot_cv.notify_all()
                    return True
    if not enqueued_early:
        with self.slot_cv:
            _enqueue_entry_locked(time.monotonic())
    beat = time.monotonic()
    try:
        while True:
            # STRATA_BATCH_ADMIT: a cohort member never blocks in ctl.acquire(timeout=...).
            # The leader acquired ctl nonblocking; followers sleep on their ticket's event and
            # wake only when the leader has published every outcome.  A fallback member drops
            # its ticket and joins the normal serial path below.
            seen_seq = None
            if ticket is not None and BATCH_ADMIT_WAKE:
                # A releaser bumps _ctl_seq under slot_cv, so this cannot miss a wakeup.
                with self.slot_cv:
                    seen_seq = getattr(self, "_ctl_seq", 0)
            if ticket is not None:
                outcome = ticket.outcome
                if outcome == "cohort":
                    with self.slot_cv:
                        if ticket in self._admit_tickets:
                            self._admit_tickets.remove(ticket)
                        self.ctl_epoch += 1
                        self._schedule_and_wake_next_locked()
                        self.slot_cv.notify_all()
                    cohort_claimed = True
                    return True
                if outcome == "cancel":
                    return False
                if outcome == "engine_died":
                    raise EngineDied("the engine stopped while this request waited; it was not sent")
                if outcome == "serial":
                    if getattr(cancel, "_strata_admit_ticket", None) is ticket:
                        cancel._strata_admit_ticket = None
                    ticket = None
                elif self._ticket_can_lead(ticket) and self.ctl.acquire(blocking=False):
                    ownership = {"handed": False}  # a closed drain may hand ctl to quarantine
                    try:
                        yield from self._admit_cohort(ticket, born, lines_q, ownership)
                    finally:
                        if not ownership["handed"]:
                            self._release_control()   # exactly once, by the leader
                    continue
                else:
                    if BATCH_ADMIT_WAKE:
                        # Bounded step keeps cancel, the queue deadline and the 10 s beat responsive.
                        with self.slot_cv:
                            step = 0.25
                            deadline = getattr(cancel, "_strata_queue_deadline", None)
                            if deadline is not None:
                                step = min(step, max(0.001, deadline - time.monotonic()))
                            def _woke():
                                return (ticket.outcome is not None
                                        or getattr(self, "_ctl_seq", 0) != seen_seq
                                        or cancel.is_set()
                                        or (not self.alive() and not getattr(self, "starting", False)))
                            self.slot_cv.wait_for(_woke, timeout=step)
                    else:
                        ticket.ready_ev.wait(timeout=0.25)   # bounded: cancel / engine death still checked
                    if cancel.is_set():
                        return False
                    if not self.alive() and not getattr(self, "starting", False):
                        raise EngineDied("the engine stopped while this request waited; it was not sent")
                    deadline = getattr(cancel, "_strata_queue_deadline", None)
                    if deadline is not None and time.monotonic() >= deadline:
                        raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                    if time.monotonic() - beat >= 10.0:
                        beat = time.monotonic()
                        yield None
                    continue
            deadline = getattr(cancel, "_strata_queue_deadline", None)
            if deadline is not None and time.monotonic() >= deadline:
                raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
            if not self.alive() and not getattr(self, "starting", False):
                # #1012: the engine is gone and nobody is starting it again: this request was not sent, so it
                # ends now (a clean 503) instead of waiting for control lines nothing will answer on.  While a
                # restart is under way it keeps waiting and goes on with the new engine.
                raise EngineDied("the engine stopped while this request waited; it was not sent")
            left = deadline - time.monotonic() if deadline is not None else 0.5
            if use_fifo:
                got = False
                with self.slot_cv:
                    fifo_q = self.__dict__.setdefault("_ctl_fifo_q", collections.deque())
                    if (self.__dict__.get("_ctl_owner") is None
                            and self.alive()
                            and left > 0
                            and self._admit_next_fifo(fifo_q) is entry
                            and self.ctl.acquire(blocking=False)):
                        if deadline is not None and time.monotonic() >= deadline:
                            self.ctl.release()
                            raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                        self._ctl_owner = entry
                        if entry in fifo_q:
                            fifo_q.remove(entry)
                        if new and _admit_interleave_aged_on():
                            self._record_admitted_aged_heavy(entry)
                        got = True
                    else:
                        self.slot_cv.wait(timeout=min(0.5, max(0, left)))
                if got:
                    break
            elif fair_o1:
                order_active = ADMIT_SHORT_FIRST > 0 or _qwen4_sched_hrrn_lrem_on() or _hrrn_affinity_on()
                wait_s = None
                with self.slot_cv:
                    cur_next = self.__dict__.get("_sched_next_entry")
                    if (cur_next is None
                            or (cur_next not in self.wait_lens)
                            or not self._entry_after_ok_locked(cur_next)):
                        self._schedule_and_wake_next_locked()
                        cur_next = self.__dict__.get("_sched_next_entry")
                    after_ok = self._entry_after_ok_locked(entry)
                    if new and order_active:
                        turn = after_ok and (cur_next is entry)
                    else:
                        turn = after_ok and (cur_next is entry or not order_active)
                    if not turn or not self.alive():
                        my_ev.clear()
                        now_w = time.monotonic()
                        beat_left = max(0.001, 10.0 - (now_w - beat))
                        cap_w = min(max(0.0, left), beat_left) if deadline is not None else beat_left
                        wait_s = self._next_starve_timeout_locked(entry, now_w, cap_w)
                if turn and self.alive() and left > 0 and self.ctl.acquire(timeout=min(0.5, left)):
                    if new and order_active:
                        with self.slot_cv:
                            first = self._admit_next() is entry
                            if not first:
                                self.ctl.release()
                                self._schedule_and_wake_next_locked()
                        if not first:
                            continue
                    if self.alive():
                        if deadline is not None and time.monotonic() >= deadline:
                            self.ctl.release()
                            with self.slot_cv:
                                self._schedule_and_wake_next_locked()
                            raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                        if new and order_active and _admit_interleave_aged_on():
                            with self.slot_cv:
                                self._record_admitted_aged_heavy(entry)
                        break
                    self.ctl.release()
                    with self.slot_cv:
                        self._schedule_and_wake_next_locked()
                    continue
                if wait_s is not None and wait_s > 0.0:
                    woke = my_ev.wait(timeout=wait_s)
                    if not woke:
                        # Exact ADMIT_MAX_WAIT_S deadline reached (0 ms poll gap): re-evaluate winner once.
                        with self.slot_cv:
                            self._schedule_and_wake_next_locked()
            else:
                order_active = ADMIT_SHORT_FIRST > 0 or _qwen4_sched_hrrn_lrem_on() or _hrrn_affinity_on()
                with self.slot_cv:
                    turn = after_epoch is None or self.ctl_epoch > after_epoch or self.waiting <= 1
                    if turn and new and order_active:
                        turn = self._admit_next() is entry
                if turn and left > 0 and self.ctl.acquire(timeout=min(0.5, left)):
                    if new and order_active:
                        with self.slot_cv:              # a higher-priority request came while waiting in acquire()
                            first = self._admit_next() is entry
                        if not first:
                            self.ctl.release()
                            with self.slot_cv:
                                self.slot_cv.notify_all()
                            continue
                    if self.alive():
                        if deadline is not None and time.monotonic() >= deadline:
                            self.ctl.release()
                            raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                        if new and order_active and _admit_interleave_aged_on():
                            with self.slot_cv:
                                self._record_admitted_aged_heavy(entry)
                        break
                    self.ctl.release()                  # it died (or is being restarted) while this one was getting
                    turn = False                        # the lines: not the engine this request was meant for
                if not turn:
                    with self.slot_cv:
                        # #4738 (PR #4738's approach): the turn was read, and the lock given up, before this wait: a
                        # notification sent in between is gone.  Read it again under the lock and only wait when this
                        # request still has to.
                        eligible = after_epoch is None or self.ctl_epoch > after_epoch or self.waiting <= 1
                        if eligible and new and order_active:
                            eligible = self._admit_next() is entry
                        if not eligible or not self.alive():
                            self.slot_cv.wait(timeout=min(0.5, max(0, left)))
            if cancel.is_set():
                return False
            if time.monotonic() - beat >= 10.0:     # a heartbeat every 10 s, as the engine's own wait
                beat = time.monotonic()
                yield None
    finally:
        with self.slot_cv:
            previous_waiting = self.waiting
            self.waiting = max(0, self.waiting - 1)
            if entry in self.wait_lens:
                self.wait_lens.remove(entry)
            fifo_q = self.__dict__.get("_ctl_fifo_q")
            if fifo_q is not None and entry in fifo_q:
                fifo_q.remove(entry)
            if fair_o1:
                self._sched_meta_map().pop(id(entry), None)
                if self.__dict__.get("_sched_next_entry") is entry:
                    self.__dict__["_sched_next_entry"] = None
                # Lost-wakeup guard: unconditionally re-pick and wake next eligible waiter
                # whether this entry disconnected, cancelled, expired, or admitted while waiters remain.
                self._schedule_and_wake_next_locked()
            elif use_fifo or (previous_waiting > 1 and self.waiting <= 1) or (new and (ADMIT_SHORT_FIRST > 0 or _qwen4_sched_hrrn_lrem_on() or _hrrn_affinity_on())):
                # a waiter that leaves (cancelled, closed) can make another one the next in turn: tell it
                self.slot_cv.notify_all()
            if ticket is not None:
                if ticket in self._admit_tickets:
                    self._admit_tickets.remove(ticket)
                if ticket.outcome is None:
                    ticket.outcome = "serial"
                    ticket.ready_ev.set()
                if not cohort_claimed and getattr(cancel, "_strata_admit_ticket", None) is ticket:
                    cancel._strata_admit_ticket = None
                if not fair_o1 or self._admit_tickets:
                    self.slot_cv.notify_all()
    with self.slot_cv:
        self.ctl_epoch += 1
        if fair_o1:
            self._schedule_and_wake_next_locked()
        else:
            self.slot_cv.notify_all()
    return True

def _release_preslot(self, cancel):
    """STRATA_COALESCE_PREFILL: the request that was given a slot ahead of its turn left before using it."""
    slot = getattr(cancel, "_strata_preslot", None)
    if slot is None:
        return
    cancel._strata_preslot = None
    with self.slot_cv:
        self.slot_busy[slot] = False
        self.slot_claims.discard(slot)
        self._schedule_and_wake_next_locked()
        self.slot_cv.notify_all()

def _coalesce(self, cancel, lead_prompt, eff_plen=None):
    """STRATA_COALESCE_PREFILL (the caller holds the control lines and sends its BGEN right after): reserve free slots
    for requests still waiting for the control lines and send their prompts as BCO lines; the engine reads them in the
    same layer-major pass as the BGEN's prompt.  Each follower finds its slot in cancel._strata_preslot."""
    cold_only = os.environ.get("STRATA_COALESCE_COLD_ONLY", "0").strip().lower() in ("1", "on", "true", "yes")

    def _best_prefix(p: list[int]) -> int:
        agreed: dict = {}
        return max((self._slot_prefix(b, p, agreed) for b in range(self.batch)), default=0)

    if cold_only:
        if len(lead_prompt) < 2048:
            return
        with self.slot_cv:
            if any(isinstance(lv, dict) and lv.get("state") == "decoding" for lv in self.slot_live):
                return
            lead_prefix = _best_prefix(lead_prompt)
            if lead_prefix >= 512 or len(lead_prompt) - lead_prefix < 2048:
                return
    elif len(lead_prompt) >= COALESCE_TOKENS or (eff_plen is not None and eff_plen < 512):
        return
    picked = []
    total = len(lead_prompt)
    def seen() -> int:
        now = time.monotonic()
        with self.slot_cv:
            return max(sum(1 for t in self.arrivals if now - t <= COALESCE_BURST_MS / 1000.0), 1 + len(self.wait_lens))
    recent = seen()
    if recent < COALESCE_MIN_REQS and COALESCE_WAIT_MS > 0:
        time.sleep(0.010)
        recent = seen()
    with self.slot_cv:
        has_waiting = bool(self.wait_lens)
    if not has_waiting and recent < COALESCE_MIN_REQS:
        return
    if COALESCE_WAIT_MS > 0:
        time.sleep(min(COALESCE_WAIT_MS, 15) / 1000.0)
    with self.slot_cv:
        if cold_only and any(isinstance(lv, dict) and lv.get("state") == "decoding" for lv in self.slot_live):
            return
        for e in list(self.wait_lens):
            if len(picked) >= COALESCE_PREFILL - 1:
                break
            prompt = e[3] if len(e) > 4 else None
            rq = e[4] if len(e) > 4 else None
            if prompt is None or rq is None or rq is cancel or getattr(rq, "_strata_preslot", None) is not None:
                continue
            if getattr(rq, "_strata_co", False) or len(prompt) < 32 or total + len(prompt) > COALESCE_TOKENS:
                continue
            if cold_only:
                if len(prompt) < 2048:
                    continue
                p_prefix = _best_prefix(prompt)
                if p_prefix >= 512 or len(prompt) - p_prefix < 2048:
                    continue
            req_sid = getattr(rq, "_strata_session_id", None)
            strict_lease = os.environ.get("STRATA_STRICT_SESSION_LEASE") == "1"
            try:
                slot = self.pick_slot(prompt, session_id=req_sid, allow_lease_steal=not strict_lease)
            except TypeError:
                slot = self.pick_slot(prompt)
            if slot is None:
                break
            self.slot_busy[slot] = True
            self.slot_claims.add(slot)
            self._set_slot_held(slot, [])
            rq._strata_preslot = slot
            rq._strata_co = True
            total += len(prompt)
            picked.append((slot, prompt))
    for slot, prompt in picked:
        self._send(f"BCO {slot} {','.join(str(int(t)) for t in prompt)}")
    if picked:
        print(f"[strata] coalesce: {len(picked)} waiting prompt(s) ({total - len(lead_prompt)} tokens) read with this "
              f"request's {len(lead_prompt)}", flush=True)

def _ticket_can_lead(self, ticket) -> bool:
    """Under ADMIT_SHORT_FIRST or STRATA_QWEN4_SCHED_HRRN_LREM, a ticket must not preempt a higher-priority
    serial request already selected by _admit_next() without an active admit ticket."""
    hrrn_on = _qwen4_sched_hrrn_lrem_on() or _hrrn_affinity_on()
    if not hrrn_on and ADMIT_SHORT_FIRST <= 0:
        return True
    with self.slot_cv:
        nxt = self._admit_next()
        if nxt is None or nxt is ticket.entry:
            return True
        if hrrn_on:
            if len(nxt) > 4 and getattr(nxt[4], "_strata_admit_ticket", None) is None:
                return False
            return True
        if (nxt[0] <= ADMIT_SHORT_FIRST
                and nxt[0] < ticket.plen
                and (ADMIT_MAX_WAIT_S <= 0 or (time.monotonic() - nxt[1]) < ADMIT_MAX_WAIT_S)
                and len(nxt) > 4
                and getattr(nxt[4], "_strata_admit_ticket", None) is None):
            return False
        return True

@staticmethod
def _entry_is_heavy(e) -> bool:
    """True for heavy/long-context admission entries: uncached delta > ADMIT_SHORT_FIRST, or
    warm heavy turns (delta > 512 on >= 32K prompt, or delta > 512 when prompt is omitted)."""
    plen_e = e[0]
    if ADMIT_SHORT_FIRST > 0 and plen_e > ADMIT_SHORT_FIRST:
        return True
    prompt_e = e[3] if len(e) > 3 else None
    if prompt_e is not None:
        return plen_e > 512 and len(prompt_e) >= 32768
    return plen_e > 512

@staticmethod
def _merkle_affinity_lrem(entry) -> int:
    """Effective remaining uncached prompt tokens under STRATA_MERKLE_CACHE / STRATA_HRRN_AFFINITY."""
    eff_e = max(1, int(entry[0]))
    prompt_e = entry[3] if len(entry) > 3 else None
    full_e = len(prompt_e) if prompt_e is not None else eff_e
    rq = entry[4] if len(entry) > 4 else None
    cached = 0
    if rq is not None:
        cached = max(
            int(getattr(rq, "_strata_merkle_cached_tokens", 0) or 0),
            int(getattr(rq, "_strata_nvme_hydrated_tokens", 0) or 0),
        )
    if cached > 0:
        return min(eff_e, max(1, full_e - cached))
    return eff_e

def _record_admitted_aged_heavy(self, entry) -> None:
    """Update `_last_admitted_aged_heavy` after admitting a new waiter (caller holds `self.slot_cv`)."""
    if not _admit_interleave_aged_on():
        return
    if _qwen4_sched_hrrn_lrem_on():
        l_rem_entry = self._hrrn_lrem_and_hit(
            entry[0],
            entry[3] if len(entry) > 3 else None,
            entry[4] if len(entry) > 4 else None,
        )[0]
        is_heavy_entry = self._entry_is_heavy(entry) or l_rem_entry >= 2048
    elif _hrrn_affinity_on():
        l_rem_entry = self._merkle_affinity_lrem(entry)
        is_heavy_entry = self._entry_is_heavy(entry) or l_rem_entry >= 2048
    else:
        is_heavy_entry = self._entry_is_heavy(entry)
    self._last_admitted_aged_heavy = (
        ADMIT_MAX_WAIT_S > 0
        and (time.monotonic() - float(entry[1])) >= ADMIT_MAX_WAIT_S
        and is_heavy_entry
    )

def _admit_next(self):
    """STRATA_ADMIT_SHORT_FIRST=<tokens> (the caller holds slot_cv): the new request that takes the control lines
    next - one whose prompt is at most that long (it reads little) before a longer one, in arrival order within
    each; a longer one that has waited STRATA_ADMIT_MAX_WAIT_S counts as short (it is never held back for good).
    With STRATA_ADMIT_INTERLEAVE_AGED=1, aged heavy turns interleave 1-for-1 with waiting short turns so
    simultaneous aging bursts never stack multiple heavy prefills ahead of interactive short turns.
    Off (unset or 0): whoever gets the lock first, as before.  Only the order changes, never what is read."""
    now = time.monotonic()
    ordered = [e for e in self.wait_lens if len(e) > 2 and e[2]]
    sleeping = self.__dict__.get("_slot_waiters")
    if sleeping:
        assigned = [e for e in ordered if len(e) > 4 and getattr(e[4], "_strata_preslot", None) is not None]
        if assigned:
            return min(assigned, key=lambda e: e[1])
        ordered.extend(sleeping.values())
    if _sched_fair_max_cold_on():
        ordered = [e for e in ordered if self._entry_after_ok_locked(e)]
    if not ordered:
        return None
    if _sched_fair_max_cold_on() and (_qwen4_sched_hrrn_lrem_on() or _hrrn_affinity_on()):
        hrrn_lrem_mode = _qwen4_sched_hrrn_lrem_on()
        mode = "hrrn_lrem" if hrrn_lrem_mode else "hrrn_affinity"
        max_cold = self._max_cold_prefills()
        cold_active = self._count_cold_active()

        def _cached_lrem(e) -> int:
            return self._cached_entry_lrem_and_hit(e, mode)[0]

        # Fair max_cold guard: max_cold is hoisted ABOVE HRRN_LREM=1 and ADMIT_MAX_WAIT_S aging NEVER
        # bypasses cold_active >= max_cold (zero simultaneous cold stampede!).
        if cold_active >= max_cold:
            candidates = [e for e in ordered if _cached_lrem(e) < 2048]
            if not candidates:
                return None
        else:
            candidates = ordered

        # Aged cold waiters immediately jump ahead of warm waiters once cold_active < max_cold.
        rescued = self._aged_starvation_pick(candidates, now, _cached_lrem)
        if rescued is not None:
            return rescued

        if hrrn_lrem_mode:
            def _fair_lrem_key(e):
                l_rem, hit = self._cached_entry_lrem_and_hit(e, mode)
                prio_k = self._hrrn_priority_key(l_rem, float(e[1]), now, hit)
                return (self._entry_priority_rank(e), prio_k[0], prio_k[1], prio_k[2])
            return min(candidates, key=_fair_lrem_key)

        def _fair_aff_key(e):
            l_rem, _ = self._cached_entry_lrem_and_hit(e, mode)
            wait_s = max(0.0, now - float(e[1]))
            service_s = max(0.015, float(l_rem) / 35000.0)
            hrrn = (wait_s + service_s) / service_s
            return (0 if l_rem < 2048 else 1, self._entry_priority_rank(e), -hrrn, l_rem, float(e[1]))

        return min(candidates, key=_fair_aff_key)
    if _qwen4_sched_hrrn_lrem_on():
        rescued = self._aged_starvation_pick(
            ordered,
            now,
            lambda e: self._hrrn_lrem_and_hit(e[0], e[3] if len(e) > 3 else None, e[4] if len(e) > 4 else None)[0],
        )
        if rescued is not None:
            return rescued
        return min(ordered, key=lambda e: self._hrrn_entry_key(e, now))
    if _hrrn_affinity_on():
        try:
            max_cold = max(1, int(os.environ.get("STRATA_MAX_CONCURRENT_COLD_PREFILLS", "2")))
        except ValueError:
            max_cold = 2
        cold_active = 0
        for rlive in getattr(self, "slot_live", ()):
            if isinstance(rlive, dict) and rlive.get("state") == "reading":
                if int(rlive.get("prompt_tokens", 0) or 0) - int(rlive.get("prompt_read", 0) or 0) >= 2048:
                    cold_active += 1

        _l_rem = self._merkle_affinity_lrem

        candidates = ordered
        if cold_active >= max_cold:
            warm_only = [e for e in ordered if _l_rem(e) < 2048]
            if warm_only:
                candidates = warm_only

        rescued = self._aged_starvation_pick(candidates, now, _l_rem)
        if rescued is not None:
            return rescued

        def _hrrn_key(entry):
            l_rem = _l_rem(entry)
            wait_s = max(0.0, now - float(entry[1]))
            service_s = max(0.015, float(l_rem) / 35000.0)
            hrrn = (wait_s + service_s) / service_s
            # Prefer warm/cached turns and highest HRRN score (negative for min()).
            return (0 if l_rem < 2048 else 1, -hrrn, l_rem, float(entry[1]))

        return min(candidates, key=_hrrn_key)
    if _admit_interleave_aged_on() and ADMIT_MAX_WAIT_S > 0:
        last_aged_heavy = bool(getattr(self, "_last_admitted_aged_heavy", False))
        has_waiting_short = last_aged_heavy and any(
            (not self._entry_is_heavy(e)) and e[0] <= ADMIT_SHORT_FIRST
            for e in ordered
        )

        def _interleave_key(e):
            is_heavy = self._entry_is_heavy(e)
            is_aged = (now - e[1]) >= ADMIT_MAX_WAIT_S
            if has_waiting_short:
                # Just admitted an aged heavy turn: guarantee 1 short turn runs next.
                if (not is_heavy) and e[0] <= ADMIT_SHORT_FIRST:
                    return (0, e[0], e[1])
                if is_aged:
                    return (1, 0, e[1])
                return (2 if e[0] <= ADMIT_SHORT_FIRST else 3, e[0], e[1])
            if is_aged and is_heavy:
                return (0, 0, e[1])
            if e[0] <= ADMIT_SHORT_FIRST or is_aged:
                return (0, e[0] if not is_aged else 0, e[1])
            return (1, 0, e[1])

        return min(ordered, key=_interleave_key)
    return min(
        ordered,
        key=lambda e: (
            0 if e[0] <= ADMIT_SHORT_FIRST or now - e[1] >= ADMIT_MAX_WAIT_S else 1,
            e[1],
        ),
    )

SOLO_AGAIN_MAX = 2      # how often a request left alone in a slot goes back to the solo path
SOLO_AGAIN_MIN_LEFT = 32  # ... only with at least this many tokens still allowed (max_tokens)

def _may_go_solo(self, left: int, times: int, embeddings, session_id=None, session_has_lease: bool = False) -> bool:
    """A request decoding in a slot that is alone now (no other slot busy, nobody waiting) goes back to the solo
    path with its MTP drafts: the engine continues it from the slot's sessions (its slot cache; INFO
    slot_cache=1).  STRATA_PARALLEL_SOLO=0 keeps it in the slot."""
    if (session_id or session_has_lease or
            os.environ.get("STRATA_PARALLEL_SOLO") == "0" or
            (getattr(self, "env", None) or {}).get("STRATA_PARALLEL_SOLO") == "0" or
            "--batch-mtp" in (getattr(self, "args", None) or []) or
            embeddings or times >= self.SOLO_AGAIN_MAX or left < self.SOLO_AGAIN_MIN_LEFT or
            not (self.info or {}).get("slot_cache")):
        return False
    if self.slot_read and self._several_chats():        # its next turn is read in this slot: it stays
        return False
    with self.slot_cv:
        return sum(1 for b in self.slot_busy if b) == 1 and self.waiting == 0


def _adaptive_byield_enabled(self) -> bool:
    v = os.environ.get("STRATA_QWEN4_ADAPTIVE_BYIELD")
    if v is None:
        v = (getattr(self, "env", None) or {}).get("STRATA_QWEN4_ADAPTIVE_BYIELD")
    return str(v or "").strip() == "1"

def _yield_cap_for(self, init_l_rem: int) -> int:
    """Opt-in adaptive BYIELD: request-level BYIELD preemption cap (<=8), strictly decoupled from uncapped decode interleaving."""
    if not self._adaptive_byield_enabled():
        return self.YIELDS_MAX
    return min(8, max(2, (max(1, int(init_l_rem)) + 4095) // 4096))

def _shorter_waiting(self, plen: int) -> bool:
    """#656 / #9741 / Opt-in adaptive BYIELD: someone waits for the control lines with a significantly shorter uncached prompt that can use a slot."""
    def _can_use_slot(e, free: bool) -> bool:
        if free:
            return True
        if len(e) > 5 and e[5] is not None:
            return True
        req = e[4] if len(e) > 4 else None
        return getattr(req, "_strata_preslot", None) is not None

    if self._adaptive_byield_enabled():
        if plen < 2048:
            return False
        with self.slot_cv:
            free = not all(self.slot_busy)
            return any(e[0] * 100 <= plen * 65 and _can_use_slot(e, free) for e in self.wait_lens)
    with self.slot_cv:
        free = not all(self.slot_busy)
        return any(e[0] * 2 <= plen and _can_use_slot(e, free) for e in self.wait_lens)


def drafter_in_slot_zero(self) -> bool:
    return bool(getattr(self, "inkling_engine", False) and (getattr(self, "info", None) or {}).get("drafting") in ("dspark", "dflash2"))

def pick_slot(self, prompt: list[int], session_id: str | None = None, allow_lease_steal: bool = True,
              allow_nvme_promote: bool = True, patience_until: float | None = None,
              l_rem: int | None = None) -> int | None:
    """A free slot for `prompt` (the caller holds slot_cv): direct lease affinity if session_id is active,
    else unleased free slot, prioritizing longest held prefix. None: every slot is busy.
    `allow_nvme_promote=False` (cohort admission) keeps a slow NVMe promotion out of the slot_cv
    critical section; the request is admitted cold into a free slot instead of stalling the cohort."""
    if patience_until is not None and getattr(self, "inkling_engine", False) and time.monotonic() < patience_until:
        sps = getattr(self, "slot_prompt", None)
        if sps is not None:
            for b in range(min(self.batch, len(sps))):
                sp = sps[b]
                if self.slot_busy[b] and sp and len(prompt) > len(sp) and _prefix_eq_zero_copy(prompt, sp, len(sp)):
                    return None
    if hasattr(self, "session_leases"):
        if self.session_leases.cleanup_expired() and _sched_fair_max_cold_on():
            self._bump_sched_cache_epoch(wake=True)

    free = [b for b in self.slot_order if not self.slot_busy[b]]
    if not free:
        return None

    # 0. Dedicated project slot pinning (Pillar 1):
    # Project 1 -> Slot 0, Project 2 -> Slot 1, Project 3 -> Slot 2, Project 4 -> Slot 3
    project_slot = None
    if session_id:
        s_lower = session_id.lower()
        literal_slots = {f"slot-{i}": i for i in range(8)}
        if s_lower in literal_slots:
            project_slot = literal_slots[s_lower]
        else:
            p_idx = None
            for idx in range(8):
                n = idx + 1
                if s_lower in (str(n), f"p{n}", f"proj-{n}", f"project-{n}", f"project{n}"):
                    p_idx = idx
                    break
            if p_idx is not None:
                if getattr(self, "mtp_piped", False) and p_idx < len(self.slot_order):
                    project_slot = self.slot_order[p_idx]
                else:
                    project_slot = p_idx

    if project_slot is not None and project_slot < self.batch:
        if not self.slot_busy[project_slot]:
            if session_id and hasattr(self, "session_leases"):
                leased_b = self.session_leases.get_slot(session_id)
                if leased_b == project_slot:
                    logger.info(f"Session lease affinity hit: session={session_id} assigned leased slot={leased_b}")
                    print(f"[strata session-lease] Tier 1 (VRAM) hit: session={session_id} assigned slot={leased_b}", flush=True)
            logger.info(f"Project dedicated slot assigned: session={session_id} slot={project_slot}")
            print(f"[strata project-pin] Dedicated slot {project_slot} claimed for session={session_id}", flush=True)
            return project_slot
        # If project slot is busy, wait for it! (Do not steal another project's slot)
        return None

    slot_group = getattr(self, "slot_group", None) or [0] * self.batch
    busy_in = {}
    for b in range(self.batch):
        if self.slot_busy[b]:
            busy_in[slot_group[b]] = busy_in.get(slot_group[b], 0) + 1

    # 1. Direct session lease affinity: if session_id has an active VRAM lease on slot b and slot b is free, claim it immediately!
    ram_held_est = 0
    if session_id and hasattr(self, "session_leases"):
        leased_b = self.session_leases.get_slot(session_id)
        if leased_b is not None and leased_b in free:
            logger.info(f"Session lease affinity hit: session={session_id} assigned leased slot={leased_b}")
            print(f"[strata session-lease] Tier 1 (VRAM) hit: session={session_id} assigned slot={leased_b}", flush=True)
            return leased_b

        # Check Tier 2 (RAM) or Tier 3 (NVMe)
        tier, sdata = self.session_leases.get_session_tier(session_id)
        if tier == "nvme" and allow_nvme_promote:
            active_leases = self.session_leases.get_leased_slots() if hasattr(self, "session_leases") else {}
            unleased_free = [b for b in free if b not in active_leases or (session_id and active_leases[b] == session_id)]
            if not unleased_free and not allow_lease_steal:
                return None
            nvme_pool = unleased_free if unleased_free else free
            candidate_slot = min(nvme_pool, key=lambda b: (busy_in.get(slot_group[b], 0) if self.slot_groups > 1 else 0, bool(self.slot_held[b]), self.slot_used[b]))
            print(f"[strata 3-tier] Tier 3 (NVMe) hit for session={session_id}. Promoting to slot {candidate_slot}...", flush=True)
            if self.session_leases.promote_from_nvme(session_id, candidate_slot, self) and _sched_fair_max_cold_on():
                self._bump_sched_cache_epoch(wake=True)
            return candidate_slot
        elif tier == "ram":
            ram_held_est = int(getattr(sdata, "held_count", 0) or (sdata.get("held_count", 0) if isinstance(sdata, dict) else 0))
            print(f"[strata 3-tier] Tier 2 (Host RAM) hit for session={session_id}. Engine conversation cache will hydrate slot.", flush=True)

    # 2. Protect leased slots from ephemeral/unleased requests:
    active_leases = self.session_leases.get_leased_slots() if hasattr(self, "session_leases") else {}
    unleased_free = [b for b in free if b not in active_leases or (session_id and active_leases[b] == session_id)]
    if not unleased_free and not allow_lease_steal:
        return None
    if not unleased_free and allow_lease_steal and _badmit_steal_idle_lease_on():
        reg = getattr(self, "session_leases", None)
        slot_last_acc = (
            reg.get_leased_slots_last_accessed()
            if reg is not None and hasattr(reg, "get_leased_slots_last_accessed")
            else {}
        )
        def _idle_lease_steal_key(b: int):
            last_acc = slot_last_acc.get(b, float(self.slot_used[b]))
            return (
                last_acc,
                busy_in.get(slot_group[b], 0) if self.slot_groups > 1 else 0,
                float(self.slot_used[b]),
                (self.slot_order.index(b) if hasattr(self, "slot_order") and b in self.slot_order else b),
            )
        return min(free, key=_idle_lease_steal_key)
    pool = unleased_free if unleased_free else free

    pp4_balance_key = None
    pp4_group_rank = None
    if _qwen4_pp4_group_balance_on() and self.slot_groups > 1:
        decoding_in = {g: 0 for g in range(self.slot_groups)}
        prefilling_in = {g: 0 for g in range(self.slot_groups)}
        ctx_tok = {g: 0 for g in range(self.slot_groups)}
        slot_live = getattr(self, "slot_live", None) or []
        for b in range(self.batch):
            if not self.slot_busy[b]:
                continue
            g = slot_group[b]
            live = slot_live[b] if b < len(slot_live) else None
            if live is not None and live.get("state") == "decoding":
                decoding_in[g] = decoding_in.get(g, 0) + 1
                ctx_tok[g] = ctx_tok.get(g, 0) + int(live.get("prompt_tokens", 0) or 0) + int(live.get("generated", 0) or 0)
            else:
                prefilling_in[g] = prefilling_in.get(g, 0) + 1
                if live is not None:
                    ctx_tok[g] = ctx_tok.get(g, 0) + int(live.get("prompt_tokens", 0) or 0)
        if l_rem is not None:
            eff_l_rem = max(0, int(l_rem))
        else:
            agreed_est = {}
            best_pfx_est = max((self._slot_prefix(b, prompt, agreed_est) for b in pool if self.slot_held[b]), default=0)
            eff_l_rem = max(0, len(prompt) - max(best_pfx_est, ram_held_est))
        if eff_l_rem <= 2048:
            def _pp4_group_rank(g: int):
                return (
                    1 if decoding_in.get(g, 0) > 0 else 0,
                    decoding_in.get(g, 0),
                    ctx_tok.get(g, 0),
                    prefilling_in.get(g, 0),
                )
        else:
            def _pp4_group_rank(g: int):
                return (
                    decoding_in.get(g, 0),
                    prefilling_in.get(g, 0),
                    ctx_tok.get(g, 0),
                )
        pp4_group_rank = _pp4_group_rank
        def _pp4_balance_key(b: int):
            return (
                _pp4_group_rank(slot_group[b]),
                bool(self.slot_held[b]),
                self.slot_used[b],
                (self.slot_order.index(b) if hasattr(self, "slot_order") and b in self.slot_order else b),
            )
        pp4_balance_key = _pp4_balance_key

    group_spread = (os.environ.get("STRATA_PICK_SLOT_GROUP_SPREAD") == "1")
    if group_spread and self.slot_groups > 1:
        group_last_used = {
            g: max((self.slot_used[x] for x in range(self.batch) if slot_group[x] == g), default=0.0)
            for g in range(self.slot_groups)
        }
        def _spread_key(b):
            return (
                busy_in.get(slot_group[b], 0),
                bool(self.slot_held[b]),
                group_last_used.get(slot_group[b], 0.0),
                self.slot_used[b],
                (self.slot_order.index(b) if hasattr(self, "slot_order") and b in self.slot_order else b),
            )
    else:
        _spread_key = None

    affinity_v2 = (
        os.environ.get("STRATA_SLOT_AFFINITY_V2", "0").strip() == "1"
        or os.environ.get("STRATA_MERKLE_CACHE", "0").strip() == "1"
    )
    if affinity_v2:
        # #8617 alternating-chat slot affinity: even when slot_gs > 1 (PP4 --batch-groups 4),
        # check warm prefix match FIRST so alternating chats stay pinned to their warm slot!
        agreed_v2: dict = {}
        pfx_min = self.SLOT_PREFIX_MIN if self.slot_groups > 1 else 1
        best_pfx_b = max(pool, key=lambda b: self._slot_prefix(b, prompt, agreed_v2))
        if self._slot_prefix(best_pfx_b, prompt, agreed_v2) >= pfx_min:
            matching_v2 = [b for b in pool if self._slot_prefix(b, prompt, agreed_v2) >= pfx_min]
            return max(
                matching_v2,
                key=lambda b: (
                    self._slot_prefix(b, prompt, agreed_v2),
                    -busy_in.get(slot_group[b], 0) if self.slot_groups > 1 else 0,
                ),
            )
        # T_hold = 2..15s sticky slot hold: avoid evicting a recently-used warm slot when an empty
        # or expired-hold slot is available in the pool.
        try:
            t_hold = float(os.environ.get("STRATA_SLOT_STICKY_HOLD_S", "5.0"))
        except ValueError:
            t_hold = 5.0
        t_hold = min(15.0, max(2.0, t_hold))
        now_t = time.time()
        non_sticky = [
            b for b in pool
            if (len(self.slot_held[b]) < pfx_min) or ((now_t - float(self.slot_used[b])) >= t_hold)
        ]
        if non_sticky:
            pool = non_sticky

    gs = getattr(self, "slot_gs", 0)
    if gs > 1:
        if pp4_balance_key is not None:
            return min(pool, key=pp4_balance_key)
        if _spread_key is not None:
            return min(pool, key=_spread_key)
        if getattr(self, "mtp_piped", False):
            return min(pool, key=lambda b: (busy_in.get(slot_group[b], 0), bool(self.slot_held[b]), self.slot_used[b], self.slot_order.index(b)))
        def fills_hole(b):
            g0 = b - b % gs
            return any(self.slot_busy[x] for x in range(b + 1, g0 + gs))
        return min(pool, key=lambda b: (not fills_hole(b), bool(self.slot_held[b]), self.slot_used[b], self.slot_order.index(b)))

    agreed = {}
    held_prefix = lambda b: self._slot_prefix(b, prompt, agreed)
    best = max(pool, key=held_prefix)
    keep0 = getattr(self, "inkling_engine", False) and self._keeps_slot0_chat() and any(b != 0 for b in pool)
    if self.drafter_in_slot_zero() and 0 in pool and not keep0 and (best == 0 or held_prefix(best) < self.SLOT0_PREFIX_MAX):
        return 0
    matching = [b for b in pool if held_prefix(b) >= (self.SLOT_PREFIX_MIN if self.slot_groups > 1 else 1)]
    if matching:
        if self.slot_groups > 1:
            if pp4_group_rank is not None:
                return min(matching, key=lambda b: (pp4_group_rank(slot_group[b]), -held_prefix(b)))
            return max(matching, key=lambda b: (-busy_in.get(slot_group[b], 0), held_prefix(b)))
        return max(matching, key=held_prefix)
    if held_prefix(best) >= (self.SLOT_PREFIX_MIN if self.slot_groups > 1 else 1):
        return best

    if pp4_balance_key is not None:
        return min(pool, key=pp4_balance_key)
    if _spread_key is not None:
        return min(pool, key=_spread_key)
    return min(pool, key=lambda b: (busy_in.get(slot_group[b], 0) if self.slot_groups > 1 else 0,
                                    bool(self.slot_held[b]),
                                    len(self.slot_held[b]) >= self.SIDE_REQUEST_MIN,
                                    self.slot_used[b]))


def pop_prepared_hint(self, expected_len: int | None = None):
    tls = getattr(self, "_prep_hint_tls", None)
    if tls is None:
        return None
    h = getattr(tls, "hint", None)
    tls.hint = None
    if h is None:
        return None
    if expected_len is not None and len(h) >= 4 and h[3] != expected_len:
        return None
    return h

def begin_admission_prep_early(self) -> AdmissionPrepGuard:
    """Start an AdmissionPrepGuard in do_POST right after reserve_inference() (before body read/JSON parse)
    when STRATA_BATCH_ADMIT_PREP_WINDOW_MS > 0 or STRATA_BADMIT_PREP_SLIDE_MAX_MS > 0; no-op when disabled."""
    eng = getattr(self, "engine", None)
    guard = AdmissionPrepGuard(eng)
    if _batch_admit_prep_window_ms() > 0 or _badmit_prep_slide_max_ms() > 0.0:
        guard.enter()
    return guard

def begin_admission_prep(self, cancel: threading.Event | None,
                         existing_guard: AdmissionPrepGuard | None = None) -> AdmissionPrepGuard:
    """Start (or adopt an active early) AdmissionPrepGuard spanning prepare -> resolve -> base_prefix ->
    _pre_admit_nvme when STRATA_BATCH_ADMIT_PREP_WINDOW_MS > 0 or STRATA_BADMIT_PREP_SLIDE_MAX_MS > 0;
    no-op when disabled."""
    eng = getattr(self, "engine", None)
    if (isinstance(existing_guard, AdmissionPrepGuard) and existing_guard.active
            and existing_guard.engine is eng):
        if cancel is not None:
            setattr(cancel, "_strata_prep_guard", existing_guard)
        return existing_guard
    if isinstance(existing_guard, AdmissionPrepGuard) and existing_guard.active:
        existing_guard.release()
    guard = AdmissionPrepGuard(eng)
    if cancel is not None and (_batch_admit_prep_window_ms() > 0 or _badmit_prep_slide_max_ms() > 0.0):
        guard.enter()
        if guard.active:
            setattr(cancel, "_strata_prep_guard", guard)
    return guard

@contextlib.contextmanager
def admit_preparing(self, cancel: threading.Event | None = None):
    """WAKE: keep a peer that is inside svc.prepare() visible to cohort admission.

    With the flag off (the default) this is a no-op and the wire path is unchanged.
    """
    guard = getattr(cancel, "_strata_prep_guard", None) if cancel is not None else None
    if isinstance(guard, AdmissionPrepGuard) and guard.active:
        yield
        return
    eng = getattr(self, "engine", None)
    active = BATCH_ADMIT and BATCH_ADMIT_WAKE and isinstance(eng, StrataEngine)
    if active:
        eng.begin_prepare()
    try:
        yield
    finally:
        if active:
            eng.end_prepare()


ENGINE_METHODS = {
    "begin_prepare": begin_prepare,
    "end_prepare": end_prepare,
    "_sched_meta_map": _sched_meta_map,
    "_sched_entry_meta": _sched_entry_meta,
    "_bump_sched_cache_epoch_locked": _bump_sched_cache_epoch_locked,
    "_bump_sched_cache_epoch": _bump_sched_cache_epoch,
    "_notify_slot_live_changed": _notify_slot_live_changed,
    "_max_cold_prefills": _max_cold_prefills,
    "_count_cold_active": _count_cold_active,
    "_entry_priority_rank": _entry_priority_rank,
    "_cached_entry_lrem_and_hit": _cached_entry_lrem_and_hit,
    "_entry_after_ok_locked": _entry_after_ok_locked,
    "_schedule_and_wake_next_locked": _schedule_and_wake_next_locked,
    "_next_starve_timeout_locked": _next_starve_timeout_locked,
    "_release_control": _release_control,
    "_hrrn_lrem_and_hit": _hrrn_lrem_and_hit,
    "_hrrn_priority_key": _hrrn_priority_key,
    "_hrrn_entry_key": _hrrn_entry_key,
    "_aged_starvation_pick": _aged_starvation_pick,
    "_admit_next_fifo": _admit_next_fifo,
    "_set_admit_outcome": _set_admit_outcome,
    "_free_admit_slot": _free_admit_slot,
    "_send_batch_admit": _send_batch_admit,
    "_quarantine_admit_drain": _quarantine_admit_drain,
    "_drain_admit_outcomes": _drain_admit_outcomes,
    "_active_decode_slots": _active_decode_slots,
    "_admit_cohort": _admit_cohort,
    "_take_control": _take_control,
    "_release_preslot": _release_preslot,
    "_coalesce": _coalesce,
    "_ticket_can_lead": _ticket_can_lead,
    "_entry_is_heavy": _entry_is_heavy,
    "_merkle_affinity_lrem": _merkle_affinity_lrem,
    "_record_admitted_aged_heavy": _record_admitted_aged_heavy,
    "_admit_next": _admit_next,
    "_may_go_solo": _may_go_solo,
    "_adaptive_byield_enabled": _adaptive_byield_enabled,
    "_yield_cap_for": _yield_cap_for,
    "_shorter_waiting": _shorter_waiting,
    "drafter_in_slot_zero": drafter_in_slot_zero,
    "pick_slot": pick_slot,
}
SERVICE_METHODS = {
    "pop_prepared_hint": pop_prepared_hint,
    "begin_admission_prep_early": begin_admission_prep_early,
    "begin_admission_prep": begin_admission_prep,
    "admit_preparing": admit_preparing,
}
GLOBALS_EXPORT = {
    "SessionLeaseRegistry": SessionLeaseRegistry,
    "AdmitTicket": AdmitTicket,
    "AdmissionPrepGuard": AdmissionPrepGuard,
    "ADMIT_FIFO": ADMIT_FIFO,
    "ADMIT_INTERLEAVE_AGED": ADMIT_INTERLEAVE_AGED,
    "_admit_interleave_aged_on": _admit_interleave_aged_on,
    "_hrrn_affinity_on": _hrrn_affinity_on,
    "_sched_fair_max_cold_on": _sched_fair_max_cold_on,
    "_parse_prep_window_ms_env": _parse_prep_window_ms_env,
    "_parse_heavy_prep_window_ms_env": _parse_heavy_prep_window_ms_env,
    "_parse_heavy_max_delta_env": _parse_heavy_max_delta_env,
    "BATCH_ADMIT": BATCH_ADMIT,
    "BATCH_ADMIT_WINDOW_MS": BATCH_ADMIT_WINDOW_MS,
    "BATCH_ADMIT_MAX": BATCH_ADMIT_MAX,
    "BATCH_ADMIT_MAX_DELTA": BATCH_ADMIT_MAX_DELTA,
    "BATCH_ADMIT_WAKE": BATCH_ADMIT_WAKE,
    "BADMIT_STEAL_IDLE_LEASE": BADMIT_STEAL_IDLE_LEASE,
    "BATCH_ADMIT_PREP_WINDOW_MS": BATCH_ADMIT_PREP_WINDOW_MS,
    "BADMIT_HEAVY_MAX_DELTA": BADMIT_HEAVY_MAX_DELTA,
    "BADMIT_HEAVY_PREP_WINDOW_MS": BADMIT_HEAVY_PREP_WINDOW_MS,
    "SLOT_HELD_FAST_META": SLOT_HELD_FAST_META,
    "HASH_V2_PREHYDRATE": HASH_V2_PREHYDRATE,
    "BADMIT_THINK_REWIND": BADMIT_THINK_REWIND,
    "BADMIT_ZERO_WAIT_BYPASS": BADMIT_ZERO_WAIT_BYPASS,
    "BADMIT_IDLE_COALESCE_MS": BADMIT_IDLE_COALESCE_MS,
    "BADMIT_PREP_SLIDE_MAX_MS": BADMIT_PREP_SLIDE_MAX_MS,
    "BADMIT_PREP_SLIDE_GAP_MS": BADMIT_PREP_SLIDE_GAP_MS,
    "FAST_BINARY_PREFIX": FAST_BINARY_PREFIX,
    "NVME_SINGLEFLIGHT": NVME_SINGLEFLIGHT,
    "SINGLEFLIGHT_HIERARCHY": SINGLEFLIGHT_HIERARCHY,
    "QWEN4_PP4_GROUP_BALANCE": QWEN4_PP4_GROUP_BALANCE,
    "QWEN4_SCHED_HRRN_LREM": QWEN4_SCHED_HRRN_LREM,
    "QWEN4_BADMIT_CONC_PREFILL": QWEN4_BADMIT_CONC_PREFILL,
    "QWEN4_BADMIT_COLD_CAP": QWEN4_BADMIT_COLD_CAP,
    "QWEN4_BADMIT_COLD_MAX_DELTA": QWEN4_BADMIT_COLD_MAX_DELTA,
    "QWEN4_BADMIT_COLD_COHORT_BUDGET": QWEN4_BADMIT_COLD_COHORT_BUDGET,
    "QWEN4_BADMIT_MIXED_COLD_BUDGET": QWEN4_BADMIT_MIXED_COLD_BUDGET,
    "QWEN4_BADMIT_COLD_COALESCE_INIT_MS": QWEN4_BADMIT_COLD_COALESCE_INIT_MS,
    "QWEN4_BADMIT_COLD_COALESCE_GAP_MS": QWEN4_BADMIT_COLD_COALESCE_GAP_MS,
    "QWEN4_BADMIT_COLD_COALESCE_MAX_MS": QWEN4_BADMIT_COLD_COALESCE_MAX_MS,
    "_qwen4_pp4_group_balance_on": _qwen4_pp4_group_balance_on,
    "_qwen4_sched_hrrn_lrem_on": _qwen4_sched_hrrn_lrem_on,
    "_qwen4_badmit_conc_prefill_on": _qwen4_badmit_conc_prefill_on,
    "_qwen4_badmit_cold_cap": _qwen4_badmit_cold_cap,
    "_qwen4_badmit_cold_max_delta": _qwen4_badmit_cold_max_delta,
    "_qwen4_badmit_cold_cohort_budget": _qwen4_badmit_cold_cohort_budget,
    "_qwen4_badmit_mixed_cold_budget": _qwen4_badmit_mixed_cold_budget,
    "_qwen4_badmit_cold_coalesce_init_ms": _qwen4_badmit_cold_coalesce_init_ms,
    "_qwen4_badmit_cold_coalesce_gap_ms": _qwen4_badmit_cold_coalesce_gap_ms,
    "_qwen4_badmit_cold_coalesce_max_ms": _qwen4_badmit_cold_coalesce_max_ms,
    "_badmit_steal_idle_lease_on": _badmit_steal_idle_lease_on,
    "_batch_admit_prep_window_ms": _batch_admit_prep_window_ms,
    "_badmit_heavy_max_delta": _badmit_heavy_max_delta,
    "_badmit_heavy_prep_window_ms": _badmit_heavy_prep_window_ms,
    "_slot_held_fast_meta_on": _slot_held_fast_meta_on,
    "_hash_v2_prehydrate_on": _hash_v2_prehydrate_on,
    "_badmit_think_rewind_on": _badmit_think_rewind_on,
    "_badmit_zero_wait_bypass_on": _badmit_zero_wait_bypass_on,
    "_BADMIT_PREP_SLIDE_GAP_MS": _BADMIT_PREP_SLIDE_GAP_MS,
    "_badmit_idle_coalesce_ms": _badmit_idle_coalesce_ms,
    "_badmit_prep_slide_max_ms": _badmit_prep_slide_max_ms,
    "_badmit_prep_slide_gap_ms": _badmit_prep_slide_gap_ms,
    "_fast_binary_prefix_on": _fast_binary_prefix_on,
    "_nvme_singleflight_on": _nvme_singleflight_on,
    "_singleflight_hierarchy_on": _singleflight_hierarchy_on,
    "_refresh_env_settings": _refresh_env_settings,
}
