"""Cohort admission (`STRATA_BATCH_ADMIT`), HRRN/FIFO scheduling, PP4 group balance & `generate_batched` extensions."""
from __future__ import annotations

import array
import collections
import contextlib
import functools
import inspect
import logging
import os
import queue
import sys
import threading
import time
from typing import Any
import zlib

from serve import inkling_dialect
from serve.agx.ipc_zerocopy import (
    bin_token_ipc_enabled,
    lcp_len_zero_copy,
    prefix_crc32_zero_copy,
    prefix_eq_zero_copy,
    select_bin_ids,
    shm_token_ring_enabled,
    to_i32_array,
)
from serve.agx.nvme_tier import (
    _tier2_delta_admit_on,
    _tokens_prefix64_hash64,
)
from serve.agx import prediction_shadow as _agx_pred_shadow
from serve.agx import tool_schema_shadow as _agx_tool_shadow
from serve.agx.shm_grammar_mask import (
    format_mkb_line,
    format_mks_line,
    parse_mqb_line,
    parse_mqs_line,
)

logger = logging.getLogger("strata.agx.badmit")

_SERVER_NS: dict[str, Any] = {}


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


def _admit_interleave_aged_on() -> bool:
    if "STRATA_ADMIT_INTERLEAVE_AGED" in os.environ:
        return os.environ["STRATA_ADMIT_INTERLEAVE_AGED"].strip() == "1"
    return bool(_SERVER_NS.get("ADMIT_INTERLEAVE_AGED", False))


def _admit_vision_fair_quota() -> int:
    """Opt-in (`STRATA_ADMIT_VISION_FAIR_QUOTA=N`, default 0): admit at most N short coding requests
    before serving a ready vision request so 1440p vision isn't starved by `ADMIT_SHORT_FIRST=2048`."""
    raw = os.environ.get("STRATA_ADMIT_VISION_FAIR_QUOTA", "").strip()
    if not raw:
        return 0
    try:
        return max(0, min(64, int(raw)))
    except ValueError:
        return 0


def _entry_is_vision(entry) -> bool:
    return len(entry) > 4 and bool(getattr(entry[4], "_agx_admit_is_vision", False))


def _admit_cont_immunity_on() -> bool:
    """Opt-in (`STRATA_ADMIT_CONT_IMMUNITY=1`, default 0): preserve `req_start_monotonic`
    and priority class `0` on Pass-2+ continuations (answer_room / reasoning recovery / tool retry)
    so continuations never starve behind `ADMIT_SHORT_FIRST=2048` or the `ADMIT_MAX_WAIT_S` cliff."""
    if "STRATA_ADMIT_CONT_IMMUNITY" in os.environ:
        return os.environ["STRATA_ADMIT_CONT_IMMUNITY"].strip() == "1"
    return bool(_SERVER_NS.get("ADMIT_CONT_IMMUNITY", False))


def _badmit_swarm_decode_clamp_on() -> bool:
    """Opt-in (`STRATA_BADMIT_SWARM_DECODE_CLAMP=1`, default 0): clamp `has_swarm_cluster`
    budget expansion to `mixed_cold_budget` (or `STRATA_BADMIT_SWARM_MIXED_BUDGET`) whenever
    `active_decode_claim > 0` so multi-agent prefix clusters never cause HOL decode freezes."""
    if "STRATA_BADMIT_SWARM_DECODE_CLAMP" in os.environ:
        return os.environ["STRATA_BADMIT_SWARM_DECODE_CLAMP"].strip() == "1"
    return bool(_SERVER_NS.get("BADMIT_SWARM_DECODE_CLAMP", False))


def _badmit_mixed_swarm_cap_on() -> bool:
    """Opt-in (`STRATA_BADMIT_MIXED_SWARM_CAP=1`, default 0): enforce `mixed_cold_budget`
    across ALL 3 swarm-budget sites (wait loop `eff_cold_budget_w`, `ticket_max_delta`, and
    claim `cold_cohort_budget`/peer guard) whenever `active_decode_claim > 0`, while preserving
    full 131K swarm coalescing when `active_decode_claim == 0`."""
    if "STRATA_BADMIT_MIXED_SWARM_CAP" in os.environ:
        return os.environ["STRATA_BADMIT_MIXED_SWARM_CAP"].strip().lower() in ("1", "true", "yes", "on")
    return bool(_SERVER_NS.get("BADMIT_MIXED_SWARM_CAP", False))


def _pp4_group_total_busy_on() -> bool:
    """Opt-in (`STRATA_PP4_GROUP_TOTAL_BUSY=1`, default 0): rank PP4 slot groups by
    `(decoding_in + prefilling_in, heavy_in, ctx_tok)` on both short (`eff_l_rem <= 2048`)
    and long prompts to prevent PP4 admission clumping into a single group."""
    if "STRATA_PP4_GROUP_TOTAL_BUSY" in os.environ:
        return os.environ["STRATA_PP4_GROUP_TOTAL_BUSY"].strip().lower() in ("1", "true", "yes", "on")
    return bool(_SERVER_NS.get("PP4_GROUP_TOTAL_BUSY", False))


_BGEN_BYIELD_MIN_READ = 16384
_BGEN_BYIELD_COST_GATE_DEFAULT_MAX_POS = 98304


def _bgen_byield_agx_on() -> bool:
    """Opt-in (`STRATA_BGEN_BYIELD_AGX=1`, default 0): enable chunk-boundary BYIELD preemption
    on >16K serial BGEN prompt reads in `_agx_generate_batched`."""
    if "STRATA_BGEN_BYIELD_AGX" in os.environ:
        return os.environ["STRATA_BGEN_BYIELD_AGX"].strip().lower() in ("1", "true", "yes", "on")
    return bool(_SERVER_NS.get("BGEN_BYIELD_AGX", False))


def _bgen_byield_cost_gate_on() -> bool:
    """Opt-in (`STRATA_BGEN_BYIELD_COST_GATE=1`, default 0): restrict BYIELD preemption to
    BADMIT/SLOT_READ-only short waiters (<=16384 on PP4 / <=8192 on PP2), apply a net-gain
    cost gate against yield overhead, default MAX_POS to 98304, and keep starvation fallback."""
    if "STRATA_BGEN_BYIELD_COST_GATE" in os.environ:
        return os.environ["STRATA_BGEN_BYIELD_COST_GATE"].strip().lower() in ("1", "true", "yes", "on")
    return bool(_SERVER_NS.get("BGEN_BYIELD_COST_GATE", False))


def _bgen_byield_max_pos() -> int:
    """Upper ceiling on prompt tokens read so far before refusing further BYIELD
    (`STRATA_BGEN_BYIELD_MAX_POS`, default 98304 when STRATA_BGEN_BYIELD_COST_GATE=1, else 0)."""
    if "STRATA_BGEN_BYIELD_MAX_POS" in os.environ:
        raw = os.environ["STRATA_BGEN_BYIELD_MAX_POS"].strip().lower()
        if not raw or raw in ("0", "off", "false", "no"):
            return 0
        try:
            v = int(raw)
            return max(1, min(262144, v)) if v > 0 else 0
        except ValueError:
            return _BGEN_BYIELD_COST_GATE_DEFAULT_MAX_POS if _bgen_byield_cost_gate_on() else 0
    cfg = _SERVER_NS.get("BGEN_BYIELD_MAX_POS")
    if cfg is not None:
        try:
            v = int(cfg)
            if v > 0:
                return max(1, min(262144, v))
        except (TypeError, ValueError):
            pass
    return _BGEN_BYIELD_COST_GATE_DEFAULT_MAX_POS if _bgen_byield_cost_gate_on() else 0


def _badmit_cohort_group_balance_on() -> bool:
    """Opt-in (`STRATA_BADMIT_COHORT_GROUP_BALANCE=1`, default 0): pass cohort-claimed slots
    into `_agx_pick_slot` incrementing projected `decoding_in[g]` to prevent multi-group cohort
    clumping while preserving session lease, held-prefix affinity, and solo SLOT_READ isolation."""
    if "STRATA_BADMIT_COHORT_GROUP_BALANCE" in os.environ:
        return os.environ["STRATA_BADMIT_COHORT_GROUP_BALANCE"].strip().lower() in ("1", "true", "yes", "on")
    return bool(_SERVER_NS.get("BADMIT_COHORT_GROUP_BALANCE", False))


def _bgen_byield_min_read() -> int:
    """Minimum per-leg prompt tokens read before allowing a BYIELD preemption
    (`STRATA_BGEN_BYIELD_MIN_READ`, default 16384; clamped to [1, 262144])."""
    raw = os.environ.get("STRATA_BGEN_BYIELD_MIN_READ", "").strip()
    if raw:
        try:
            v = int(raw)
            return max(1, min(262144, v)) if v > 0 else _BGEN_BYIELD_MIN_READ
        except ValueError:
            pass
    cfg = _SERVER_NS.get("BGEN_BYIELD_MIN_READ")
    if cfg is not None:
        try:
            v = int(cfg)
            return max(1, min(262144, v)) if v > 0 else _BGEN_BYIELD_MIN_READ
        except (TypeError, ValueError):
            pass
    return _BGEN_BYIELD_MIN_READ


def _bgen_byield_max_read() -> int:
    """Optional upper ceiling on total prompt tokens already read before refusing further BYIELD
    (`STRATA_BGEN_BYIELD_MAX_READ`, default 0 = disabled/unlimited; when > 0, clamped to [1, 262144])."""
    raw = os.environ.get("STRATA_BGEN_BYIELD_MAX_READ", "").strip()
    if raw:
        try:
            v = int(raw)
            return max(1, min(262144, v)) if v > 0 else 0
        except ValueError:
            pass
    cfg = _SERVER_NS.get("BGEN_BYIELD_MAX_READ")
    if cfg is not None:
        try:
            v = int(cfg)
            return max(1, min(262144, v)) if v > 0 else 0
        except (TypeError, ValueError):
            pass
    return 0


def _bgen_byield_max_yields(prompt_len: int, base_max: int = 2) -> int:
    """Per-request BYIELD cap: base YIELDS_MAX (default 2), adaptive up to 4 for >65K prompts.
    Optional `STRATA_BGEN_BYIELD_MAX_YIELDS` (> 0, clamped to [1, 8]) overrides the cap explicitly."""
    raw = os.environ.get("STRATA_BGEN_BYIELD_MAX_YIELDS", "").strip()
    if raw:
        try:
            v = int(raw)
            if v > 0:
                return max(1, min(8, v))
        except ValueError:
            pass
    cfg = _SERVER_NS.get("BGEN_BYIELD_MAX_YIELDS")
    if cfg is not None:
        try:
            v = int(cfg)
            if v > 0:
                return max(1, min(8, v))
        except (TypeError, ValueError):
            pass
    base = int(base_max)
    if base <= 0:
        return 0
    if prompt_len > 65536:
        return min(4, max(base, 4))
    return min(4, base)


def _badmit_swarm_mixed_budget() -> int:
    raw = os.environ.get("STRATA_BADMIT_SWARM_MIXED_BUDGET", "").strip()
    if not raw:
        return 0
    try:
        v = int(raw)
        return max(1024, min(131072, v)) if v > 0 else 0
    except ValueError:
        return 0


def _admit_drr_aging_on() -> bool:
    """Opt-in (`STRATA_ADMIT_DRR_AGING=1`, default 0): DRR deficit credit + smooth HRRN aging
    toward tunable `STRATA_ADMIT_MAX_WAIT_S` so long prompts smoothly overtake short streams."""
    if "STRATA_ADMIT_DRR_AGING" in os.environ:
        return os.environ["STRATA_ADMIT_DRR_AGING"].strip() == "1"
    return bool(_SERVER_NS.get("ADMIT_DRR_AGING", False))


def _admit_drr_quantum_toks() -> int:
    raw = os.environ.get("STRATA_ADMIT_DRR_QUANTUM_TOKS", "").strip()
    if not raw:
        return 2048
    try:
        return max(256, min(65536, int(raw)))
    except ValueError:
        return 2048


_SARATHI_DRR_DEFAULT_SHORT_FIRST = 4608


def _sarathi_drr_enabled() -> bool:
    """True when any DRR/aging/continuation admission feature is enabled."""
    return _admit_cont_immunity_on() or _badmit_swarm_decode_clamp_on() or _admit_drr_aging_on()


def _admit_short_first_eff() -> int:
    """Effective STRATA_ADMIT_SHORT_FIRST threshold: respects explicit env value, else defaults
    to 4608 when DRR/aging admission is enabled so 4K interactive prompts stay in the SHORT bucket."""
    raw = os.environ.get("STRATA_ADMIT_SHORT_FIRST")
    if raw is not None and raw.strip() != "":
        try:
            return max(0, int(raw.strip()))
        except ValueError:
            return 0
    if _sarathi_drr_enabled():
        return _SARATHI_DRR_DEFAULT_SHORT_FIRST
    return int(_SERVER_NS.get("ADMIT_SHORT_FIRST", 0) or 0)


def _admit_max_wait_s_eff() -> float:
    raw = os.environ.get("STRATA_ADMIT_MAX_WAIT_S")
    if raw is not None and raw.strip() != "":
        try:
            v = float(raw.strip())
            return max(0.0, v)
        except ValueError:
            pass
    return float(_SERVER_NS.get("ADMIT_MAX_WAIT_S", 0.0) or 0.0)


def _cancel_is_continuation(cancel) -> bool:
    if cancel is None:
        return False
    return bool(getattr(cancel, "_strata_is_continuation", False)) or (
        getattr(cancel, "_strata_continuation_ts", None) is not None
    )


def _entry_is_continuation(entry) -> bool:
    if entry is None or len(entry) <= 4:
        return False
    return _cancel_is_continuation(entry[4])


def _continuation_arrival(cancel, now_ts: float) -> float:
    if cancel is None:
        return now_ts
    ts = getattr(cancel, "_strata_continuation_ts", None)
    if ts is None:
        ts = getattr(cancel, "_strata_req_start_monotonic", None)
    if ts is None:
        return now_ts
    try:
        f_ts = float(ts)
        return min(now_ts, f_ts) if f_ts > 0.0 else now_ts
    except (TypeError, ValueError):
        return now_ts


def _hrrn_affinity_on() -> bool:
    return os.environ.get("STRATA_HRRN_AFFINITY", "0").strip() == "1"


def _sched_fair_max_cold_on() -> bool:
    return os.environ.get("STRATA_SCHED_FAIR_MAX_COLD", "0").strip() == "1"


_WARNED_LEGACY_ALIASES: set[str] = set()


def _warn_legacy_alias(legacy: str, canonical: str) -> None:
    key = f"{legacy}>{canonical}"
    if key in _WARNED_LEGACY_ALIASES:
        return
    _WARNED_LEGACY_ALIASES.add(key)
    import sys as _sys
    print(
        f"[strata-agx] deprecated env: {legacy} -> use {canonical} (1-release compatibility alias)",
        file=_sys.stderr,
    )


def _env_first(*names: str) -> str | None:
    """Return the first present non-empty env value from `names` (canonical first, legacy fallback with 1-shot warning)."""
    for idx, name in enumerate(names):
        val = os.environ.get(name)
        if val is not None and val.strip() != "":
            if idx > 0 and names[0]:
                _warn_legacy_alias(name, names[0])
            return val
    return None


def _env_int_clamped(raw: str | None, default: int, lo: int, hi: int | None = None) -> int:
    s = (raw or "").strip()
    if not s:
        v = default
    else:
        try:
            v = int(s)
        except ValueError:
            v = default
    if v < lo:
        v = lo
    if hi is not None and v > hi:
        v = hi
    return v


def _env_float_clamped(raw: str | None, default: float, lo: float, hi: float | None = None) -> float:
    s = (raw or "").strip()
    if not s:
        v = default
    else:
        try:
            v = float(s)
            if v != v or v in (float("inf"), float("-inf")):
                v = default
        except ValueError:
            v = default
    if v < lo:
        v = lo
    if hi is not None and v > hi:
        v = hi
    return v


def _qwen4_pp4_group_balance_on() -> bool:
    raw = _env_first("STRATA_PP4_GROUP_BALANCE", "STRATA_QWEN4_PP4_GROUP_BALANCE")
    if raw is not None:
        return raw.strip() == "1"
    return bool(_SERVER_NS.get("QWEN4_PP4_GROUP_BALANCE", False))


def _qwen4_sched_hrrn_lrem_on() -> bool:
    raw = _env_first("STRATA_SCHED_HRRN_LREM", "STRATA_QWEN4_SCHED_HRRN_LREM")
    if raw is not None:
        return raw.strip() == "1"
    return bool(_SERVER_NS.get("QWEN4_SCHED_HRRN_LREM", False))


def _pf_packed_conveyor_on() -> bool:
    if "STRATA_PF_PACKED_CONVEYOR" in os.environ:
        return os.environ["STRATA_PF_PACKED_CONVEYOR"].strip().lower() in ("1", "true", "yes", "on")
    return bool(_SERVER_NS.get("PF_PACKED_CONVEYOR", False))


def _pp_micro_green_on() -> bool:
    if "STRATA_PP_MICRO_GREEN" in os.environ:
        v = os.environ["STRATA_PP_MICRO_GREEN"].strip().lower()
        return v not in ("", "0", "false", "no", "off")
    return bool(_SERVER_NS.get("PP_MICRO_GREEN", False))


def _badmit_wide_pack_defaults_on() -> bool:
    """Opt-in guard for widened packed-conveyor/64-SM GreenCtx admission limits."""
    return _pf_packed_conveyor_on() or _pp_micro_green_on()


def _qwen4_badmit_conc_prefill_on() -> bool:
    raw = _env_first("STRATA_BADMIT_CONC_PREFILL", "STRATA_QWEN4_BADMIT_CONC_PREFILL")
    if raw is not None:
        return raw.strip() == "1"
    if _badmit_wide_pack_defaults_on():
        return True
    return bool(_SERVER_NS.get("QWEN4_BADMIT_CONC_PREFILL", False))


def _qwen4_badmit_cold_cap() -> int:
    raw = _env_first("STRATA_BADMIT_COLD_CAP", "STRATA_QWEN4_BADMIT_COLD_CAP")
    if raw is not None:
        try:
            return max(2, min(64, int(raw or 2)))
        except ValueError:
            return 2
    base = int(_SERVER_NS.get("QWEN4_BADMIT_COLD_CAP", 2))
    return max(base, 24) if _badmit_wide_pack_defaults_on() else base


def _qwen4_badmit_cold_max_delta() -> int:
    raw = _env_first("STRATA_BADMIT_COLD_MAX_DELTA", "STRATA_QWEN4_BADMIT_COLD_MAX_DELTA")
    if raw is not None:
        try:
            return max(256, min(131072, int(raw or 8704)))
        except ValueError:
            return 8704
    base = int(_SERVER_NS.get("QWEN4_BADMIT_COLD_MAX_DELTA", 8704))
    return max(base, 32768) if _badmit_wide_pack_defaults_on() else base


def _qwen4_badmit_cold_cohort_budget() -> int:
    raw = _env_first("STRATA_BADMIT_COLD_COHORT_BUDGET", "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET")
    if raw is not None:
        raw_s = raw.strip()
        if raw_s != "":
            try:
                return max(2048, min(131072, int(raw_s)))
            except ValueError:
                return 34816
    base = int(_SERVER_NS.get("QWEN4_BADMIT_COLD_COHORT_BUDGET", 34816))
    return max(base, 65536) if _badmit_wide_pack_defaults_on() else base


def _qwen4_badmit_mixed_cold_budget() -> int:
    raw = _env_first("STRATA_BADMIT_MIXED_COLD_BUDGET", "STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET")
    if raw is not None:
        raw_s = raw.strip()
        if raw_s != "":
            try:
                return max(2048, min(32768, int(raw_s)))
            except ValueError:
                return 8192
    base = int(_SERVER_NS.get("QWEN4_BADMIT_MIXED_COLD_BUDGET", 8192))
    return max(base, 16384) if _badmit_wide_pack_defaults_on() else base


def _qwen4_badmit_cold_coalesce_init_ms() -> float:
    raw = _env_first("STRATA_BADMIT_COLD_COALESCE_INIT_MS", "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS")
    if raw is not None:
        raw_s = raw.strip()
        if raw_s != "":
            try:
                return max(0.0, min(50.0, float(raw_s)))
            except ValueError:
                return 7.0
    return float(_SERVER_NS.get("QWEN4_BADMIT_COLD_COALESCE_INIT_MS", 7.0))


def _qwen4_badmit_cold_coalesce_gap_ms() -> float:
    raw = _env_first("STRATA_BADMIT_COLD_COALESCE_GAP_MS", "STRATA_QWEN4_BADMIT_COLD_COALESCE_GAP_MS")
    if raw is not None:
        raw_s = raw.strip()
        if raw_s != "":
            try:
                return max(0.0, min(20.0, float(raw_s)))
            except ValueError:
                return 2.5
    return float(_SERVER_NS.get("QWEN4_BADMIT_COLD_COALESCE_GAP_MS", 2.5))


def _qwen4_badmit_cold_coalesce_max_ms() -> float:
    raw = _env_first("STRATA_BADMIT_COLD_COALESCE_MAX_MS", "STRATA_QWEN4_BADMIT_COLD_COALESCE_MAX_MS")
    if raw is not None:
        raw_s = raw.strip()
        if raw_s != "":
            try:
                return max(0.0, min(50.0, float(raw_s)))
            except ValueError:
                return 14.0
    return float(_SERVER_NS.get("QWEN4_BADMIT_COLD_COALESCE_MAX_MS", 14.0))


def _badmit_steal_idle_lease_on() -> bool:
    if "STRATA_BADMIT_STEAL_IDLE_LEASE" in os.environ:
        return os.environ["STRATA_BADMIT_STEAL_IDLE_LEASE"].strip() == "1"
    return bool(_SERVER_NS.get("BADMIT_STEAL_IDLE_LEASE", False))


def _batch_admit_prep_window_ms() -> int:
    if "STRATA_BATCH_ADMIT_PREP_WINDOW_MS" in os.environ:
        try:
            return _parse_prep_window_ms_env()
        except ValueError:
            return 0
    return max(0, int(_SERVER_NS.get("BATCH_ADMIT_PREP_WINDOW_MS", 0) or 0))


def _badmit_heavy_max_delta() -> int:
    if "STRATA_BADMIT_HEAVY_MAX_DELTA" in os.environ:
        try:
            return _parse_heavy_max_delta_env()
        except ValueError:
            return 0
    return max(0, int(_SERVER_NS.get("BADMIT_HEAVY_MAX_DELTA", 0) or 0))


def _badmit_heavy_prep_window_ms() -> int:
    if "STRATA_BADMIT_HEAVY_PREP_WINDOW_MS" in os.environ:
        try:
            return _parse_heavy_prep_window_ms_env()
        except ValueError:
            return 0
    return max(0, int(_SERVER_NS.get("BADMIT_HEAVY_PREP_WINDOW_MS", 0) or 0))


def _slot_held_fast_meta_on() -> bool:
    if "STRATA_SLOT_HELD_FAST_META" in os.environ:
        return os.environ["STRATA_SLOT_HELD_FAST_META"].strip() == "1"
    return bool(_SERVER_NS.get("SLOT_HELD_FAST_META", False))


def _badmit_think_rewind_on() -> bool:
    if "STRATA_BADMIT_THINK_REWIND" in os.environ:
        return os.environ["STRATA_BADMIT_THINK_REWIND"].strip() == "1"
    return bool(_SERVER_NS.get("BADMIT_THINK_REWIND", False))


def _badmit_zero_wait_bypass_on() -> bool:
    if "STRATA_BADMIT_ZERO_WAIT_BYPASS" in os.environ:
        return os.environ["STRATA_BADMIT_ZERO_WAIT_BYPASS"].strip() == "1"
    return bool(_SERVER_NS.get("BADMIT_ZERO_WAIT_BYPASS", False))


def _badmit_piggyback_warm_on() -> bool:
    if "STRATA_BADMIT_PIGGYBACK_WARM" in os.environ:
        return os.environ["STRATA_BADMIT_PIGGYBACK_WARM"].strip() == "1"
    return bool(_SERVER_NS.get("BADMIT_PIGGYBACK_WARM", False))


def _badmit_piggyback_max_delta() -> int:
    raw = os.environ.get("STRATA_BADMIT_PIGGYBACK_MAX_DELTA")
    if raw is not None and raw.strip() != "":
        try:
            return max(64, min(2048, int(raw.strip())))
        except ValueError:
            return 1024
    return max(64, min(2048, int(_SERVER_NS.get("BADMIT_PIGGYBACK_MAX_DELTA", 1024) or 1024)))


def _badmit_idle_coalesce_ms() -> float:
    if "STRATA_BADMIT_IDLE_COALESCE_MS" in os.environ:
        raw = os.environ["STRATA_BADMIT_IDLE_COALESCE_MS"].strip()
        if raw != "":
            try:
                return max(0.0, min(20.0, float(raw)))
            except ValueError:
                return 0.0
    return float(_SERVER_NS.get("BADMIT_IDLE_COALESCE_MS", 0.0))


def _badmit_prep_slide_max_ms() -> float:
    if "STRATA_BADMIT_PREP_SLIDE_MAX_MS" in os.environ:
        raw = os.environ["STRATA_BADMIT_PREP_SLIDE_MAX_MS"].strip()
        if raw != "":
            try:
                return max(0.0, min(60.0, float(raw)))
            except ValueError:
                return 0.0
    return float(_SERVER_NS.get("BADMIT_PREP_SLIDE_MAX_MS", 0.0))


def _badmit_prep_slide_gap_ms() -> float:
    if "STRATA_BADMIT_PREP_SLIDE_GAP_MS" in os.environ:
        raw = os.environ["STRATA_BADMIT_PREP_SLIDE_GAP_MS"].strip()
        if raw != "":
            try:
                return max(1.0, min(25.0, float(raw)))
            except ValueError:
                return 4.0
    return float(_SERVER_NS.get("BADMIT_PREP_SLIDE_GAP_MS", 4.0))


def _fast_binary_prefix_on() -> bool:
    if "STRATA_FAST_BINARY_PREFIX" in os.environ:
        return os.environ["STRATA_FAST_BINARY_PREFIX"].strip() == "1"
    return bool(_SERVER_NS.get("FAST_BINARY_PREFIX", False))


def _admit_cohort_auto_width_on() -> bool:
    if "STRATA_ADMIT_COHORT_AUTO_WIDTH" in os.environ:
        return os.environ["STRATA_ADMIT_COHORT_AUTO_WIDTH"].strip().lower() in ("1", "true", "yes", "on")
    return bool(_SERVER_NS.get("ADMIT_COHORT_AUTO_WIDTH", False))


def _badmit_subcohort_stream_on() -> bool:
    if "STRATA_BADMIT_SUBCOHORT_STREAM" in os.environ:
        return os.environ["STRATA_BADMIT_SUBCOHORT_STREAM"].strip().lower() in ("1", "true", "yes", "on")
    return bool(_SERVER_NS.get("BADMIT_SUBCOHORT_STREAM", False))


def _bgeni_binary_ipc_on() -> bool:
    raw = os.environ.get("STRATA_VISION_IPC_BINARY", "").strip()
    if raw:
        return raw.lower() in ("1", "true", "yes", "on")
    if "STRATA_BGENI_BINARY_IPC" in os.environ:
        return os.environ["STRATA_BGENI_BINARY_IPC"].strip().lower() in ("1", "true", "yes", "on")
    return bool(_SERVER_NS.get("BGENI_BINARY_IPC", False))


def _badmit_vision_pack_on() -> bool:
    if "STRATA_BADMIT_VISION_PACK" in os.environ:
        return os.environ["STRATA_BADMIT_VISION_PACK"].strip().lower() in ("1", "true", "yes", "on")
    return bool(_SERVER_NS.get("BADMIT_VISION_PACK", False))


def _badmit_vision_pack_max() -> int:
    raw = os.environ.get("STRATA_BADMIT_VISION_PACK_MAX", "").strip()
    if raw:
        try:
            return max(2, min(32, int(raw)))
        except ValueError:
            return 4
    return max(2, min(32, int(_SERVER_NS.get("BADMIT_VISION_PACK_MAX", 4) or 4)))


def _badmit_vision_coalesce_ms() -> float:
    """Opt-in (`default=0.0`): max ms to wait for peer in-flight vision encodes to join a BGBDI cohort."""
    raw = os.environ.get("STRATA_BADMIT_VISION_COALESCE_MS", "").strip()
    if raw:
        try:
            return max(0.0, min(250.0, float(raw)))
        except ValueError:
            return 0.0
    return max(0.0, min(250.0, float(_SERVER_NS.get("BADMIT_VISION_COALESCE_MS", 0.0) or 0.0)))


def _badmit_vision_coalesce_gap_ms() -> float:
    """Sliding inter-arrival gap in ms after >=2 vision tickets are queued (default 8.0, range [0, 100])."""
    raw = os.environ.get("STRATA_BADMIT_VISION_COALESCE_GAP_MS", "").strip()
    if raw:
        try:
            return max(0.0, min(100.0, float(raw)))
        except ValueError:
            return 8.0
    return max(0.0, min(100.0, float(_SERVER_NS.get("BADMIT_VISION_COALESCE_GAP_MS", 8.0) or 8.0)))


def _contig_snapshot_clone_on() -> bool:
    """Opt-in (`STRATA_CONTIG_SNAPSHOT_CLONE=1`, default 0): cluster shared-prefix swarm tickets
    in `_admit_cohort` and charge peers only their unique suffix delta toward cohort budgets."""
    if "STRATA_CONTIG_SNAPSHOT_CLONE" in os.environ:
        return os.environ["STRATA_CONTIG_SNAPSHOT_CLONE"].strip().lower() in ("1", "true", "yes", "on")
    return bool(_SERVER_NS.get("CONTIG_SNAPSHOT_CLONE", False))


def _contig_snapshot_min_prefix() -> int:
    raw = os.environ.get("STRATA_CONTIG_SNAPSHOT_MIN_PREFIX", "").strip()
    if raw:
        try:
            return max(4, min(131072, int(raw)))
        except ValueError:
            return 256
    return max(4, min(131072, int(_SERVER_NS.get("CONTIG_SNAPSHOT_MIN_PREFIX", 256) or 256)))


def _plan_swarm_prefix_clusters(cand: list, min_pfx: int) -> dict[str, Any]:
    """Identify >=2-ticket shared-prefix clusters inside `cand` for `STRATA_CONTIG_SNAPSHOT_CLONE=1`.

    Returns a dict with:
      - `cluster_id`: `{id(ticket): rank}` for clustered tickets (grouped leader-first).
      - `leader_ids`: `set[int]` of cluster leaders (pay full prefix once).
      - `eff_delta`: `{id(ticket): int}` unique suffix delta for peers (`len(prompt) - shared_lcp`).
      - `shared_lcp`: `{id(ticket): int}` aligned shared prefix length for clustered peers.
      - `max_cluster_prompt`: max prompt length among clustered leaders.
      - `cluster_total_eff`: total deduplicated prefill tokens across all clusters.
    """
    info: dict[str, Any] = {
        "cluster_id": {},
        "leader_ids": set(),
        "eff_delta": {},
        "shared_lcp": {},
        "max_cluster_prompt": 0,
        "cluster_total_eff": 0,
    }
    if len(cand) < 2 or min_pfx < 4:
        return info
    buckets: dict[int, list] = {}
    mvs: dict[int, memoryview | None] = {}
    for t in cand:
        pr = getattr(t, "prompt", None)
        if pr is None or len(pr) < min_pfx + 2:
            continue
        arr = getattr(t, "prompt_arr", None)
        if arr is None:
            arr = to_i32_array(pr)
            if arr is not None:
                t.prompt_arr = arr
        mv = memoryview(arr) if arr is not None else None
        mvs[id(t)] = mv
        fp = prefix_crc32_zero_copy(pr, min_pfx, mv=mv)
        buckets.setdefault(fp, []).append(t)

    rank = 0
    for grp in buckets.values():
        if len(grp) < 2:
            continue
        lead_t = grp[0]
        lead_mv = mvs.get(id(lead_t))
        matched_peers: list[tuple[object, int]] = []
        for peer_t in grp[1:]:
            lcp = lcp_len_zero_copy(lead_t.prompt, peer_t.prompt, mv_a=lead_mv, mv_b=mvs.get(id(peer_t)))
            max_lcp = min(len(lead_t.prompt), len(peer_t.prompt)) - 1
            aligned = (min(lcp, max_lcp) // 4) * 4
            if aligned >= min_pfx:
                matched_peers.append((peer_t, aligned))
        if not matched_peers:
            continue
        info["cluster_id"][id(lead_t)] = rank
        info["leader_ids"].add(id(lead_t))
        lead_len = len(lead_t.prompt)
        info["eff_delta"][id(lead_t)] = lead_len
        info["max_cluster_prompt"] = max(info["max_cluster_prompt"], lead_len)
        info["cluster_total_eff"] += lead_len
        for peer_t, aligned in matched_peers:
            suffix = max(1, len(peer_t.prompt) - aligned)
            info["cluster_id"][id(peer_t)] = rank
            info["shared_lcp"][id(peer_t)] = aligned
            info["eff_delta"][id(peer_t)] = suffix
            info["cluster_total_eff"] += suffix
        rank += 1
    return info


def _swarm_min_multicast_budget(swarm_plan: dict[str, Any] | None, cand: list) -> int:
    """Minimum cohort token budget needed to keep at least one `ContigSnapshotClone` multicast
    pair (cluster leader + shortest peer suffix) together, preventing clamp-induced `len==1`
    fallback into serial `BGEN`."""
    if not swarm_plan or not swarm_plan.get("leader_ids"):
        return 0
    cluster_id = swarm_plan["cluster_id"]
    eff_delta = swarm_plan["eff_delta"]
    min_budget = 0
    for lid in swarm_plan["leader_ids"]:
        cid = cluster_id.get(lid)
        leff = int(eff_delta.get(lid, 0) or 0)
        if cid is None or leff <= 0:
            continue
        peer_effs = [
            int(eff_delta.get(id(t), t.plen) or 0)
            for t in cand
            if id(t) != lid and cluster_id.get(id(t)) == cid
        ]
        if peer_effs:
            min_budget = max(min_budget, min(262144, leff + min(peer_effs)))
    return min_budget


def _swarm_cluster_min_peer_eff(swarm_plan: dict[str, Any] | None, cand: list) -> dict[int, int]:
    """Map each swarm `cid` to its shortest peer suffix delta for atomic multicast pair gating."""
    out: dict[int, int] = {}
    if not swarm_plan or not swarm_plan.get("leader_ids"):
        return out
    cluster_id = swarm_plan["cluster_id"]
    leader_ids = swarm_plan["leader_ids"]
    eff_delta = swarm_plan["eff_delta"]
    for t in cand:
        tid = id(t)
        if tid in leader_ids:
            continue
        cid = cluster_id.get(tid)
        if cid is None:
            continue
        peff = int(eff_delta.get(tid, t.plen) or 0)
        prev = out.get(cid)
        if prev is None or peff < prev:
            out[cid] = peff
    return out


def _vision_inflight_count() -> int:
    try:
        from serve import vision as _vis_mod
        return int(_vis_mod.vision_inflight_count())
    except Exception:
        return 0


class AdmitTicket:
    """STRATA_BATCH_ADMIT: one waiting request's place in a cohort."""

    __slots__ = (
        "entry", "cancel", "prompt", "prompt_arr", "plen", "opts", "session_id", "max_new", "slot",
        "held_crc", "pfx", "delta_prev_len", "delta_prev_crc", "born", "state",
        "ready_ev", "outcome", "admit_done", "embeddings",
    )

    def __init__(self, entry, cancel, prompt, plen, opts, session_id, max_new, born, embeddings=None):
        self.entry = entry
        self.cancel = cancel
        self.prompt = prompt
        arr_hint = getattr(cancel, "_strata_prompt_arr", None) if cancel is not None else None
        self.prompt_arr = (
            arr_hint
            if (isinstance(arr_hint, array.array) and arr_hint.typecode == "i" and len(arr_hint) == len(prompt))
            else None
        )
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
        self.embeddings = embeddings


class AdmissionPrepGuard:
    """RAII guard holding pre-admission preparation count on StrataEngine."""

    def __init__(self, engine) -> None:
        self._engine = engine
        self._active = False

    @property
    def active(self) -> bool:
        return self._active

    def enter(self) -> "AdmissionPrepGuard":
        if not self._active and self._engine is not None and hasattr(self._engine, "begin_prepare"):
            self._engine.begin_prepare()
            self._active = True
        return self

    def release(self, *, under_slot_cv: bool = False) -> bool:
        if not self._active:
            return False
        self._active = False
        if self._engine is not None:
            if under_slot_cv:
                self._engine._pre_admit = max(0, getattr(self._engine, "_pre_admit", 0) - 1)
                self._engine.slot_cv.notify_all()
            elif hasattr(self._engine, "end_prepare"):
                self._engine.end_prepare()
        return True

    def __enter__(self) -> "AdmissionPrepGuard":
        return self.enter()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.release()
        return False


def _release_prep_guard(cancel, *, under_slot_cv: bool = False) -> bool:
    guard = getattr(cancel, "_strata_prep_guard", None) if cancel is not None else None
    if isinstance(guard, AdmissionPrepGuard):
        return guard.release(under_slot_cv=under_slot_cv)
    return False


def _refresh_env_settings(cfg: dict | None = None) -> None:
    """Re-read module-level STRATA_* globals on server_ns after _main() injects cfg['env']."""
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        for k, v in cfg["env"].items():
            if v is None:
                continue
            sk = str(k)
            if sk.startswith("STRATA_"):
                os.environ.setdefault(sk, str(v))
    ns = _SERVER_NS
    timeout_env = ns.get("_timeout_env", lambda _n, d: d)
    ns["ADMIT_MAX_WAIT_S"] = timeout_env("STRATA_ADMIT_MAX_WAIT_S", 30.0) or 0.0
    ns["ADMIT_FIFO"] = os.environ.get("STRATA_ADMIT_FIFO", "0").strip() == "1"
    ns["ADMIT_INTERLEAVE_AGED"] = os.environ.get("STRATA_ADMIT_INTERLEAVE_AGED", "0").strip() == "1"
    ns["ADMIT_CONT_IMMUNITY"] = os.environ.get("STRATA_ADMIT_CONT_IMMUNITY", "0").strip() == "1"
    ns["BADMIT_SWARM_DECODE_CLAMP"] = os.environ.get("STRATA_BADMIT_SWARM_DECODE_CLAMP", "0").strip() == "1"
    ns["BADMIT_MIXED_SWARM_CAP"] = os.environ.get("STRATA_BADMIT_MIXED_SWARM_CAP", "0").strip().lower() in ("1", "true", "yes", "on")
    ns["PP4_GROUP_TOTAL_BUSY"] = os.environ.get("STRATA_PP4_GROUP_TOTAL_BUSY", "0").strip().lower() in ("1", "true", "yes", "on")
    ns["BGEN_BYIELD_COST_GATE"] = os.environ.get("STRATA_BGEN_BYIELD_COST_GATE", "0").strip().lower() in ("1", "true", "yes", "on")
    raw_byield_mp = os.environ.get("STRATA_BGEN_BYIELD_MAX_POS", "").strip().lower()
    if raw_byield_mp:
        if raw_byield_mp in ("0", "off", "false", "no"):
            ns["BGEN_BYIELD_MAX_POS"] = 0
        else:
            try:
                v_mp = int(raw_byield_mp)
                ns["BGEN_BYIELD_MAX_POS"] = max(1, min(262144, v_mp)) if v_mp > 0 else 0
            except ValueError:
                ns["BGEN_BYIELD_MAX_POS"] = _BGEN_BYIELD_COST_GATE_DEFAULT_MAX_POS if ns["BGEN_BYIELD_COST_GATE"] else 0
    else:
        ns["BGEN_BYIELD_MAX_POS"] = _BGEN_BYIELD_COST_GATE_DEFAULT_MAX_POS if ns["BGEN_BYIELD_COST_GATE"] else 0
    ns["BADMIT_COHORT_GROUP_BALANCE"] = os.environ.get("STRATA_BADMIT_COHORT_GROUP_BALANCE", "0").strip().lower() in ("1", "true", "yes", "on")
    ns["ADMIT_DRR_AGING"] = os.environ.get("STRATA_ADMIT_DRR_AGING", "0").strip() == "1"
    raw_sf = os.environ.get("STRATA_ADMIT_SHORT_FIRST")
    if raw_sf is not None and raw_sf.strip() != "":
        try:
            ns["ADMIT_SHORT_FIRST"] = max(0, int(raw_sf.strip()))
        except ValueError:
            ns["ADMIT_SHORT_FIRST"] = 0
    elif ns["ADMIT_CONT_IMMUNITY"] or ns["BADMIT_SWARM_DECODE_CLAMP"] or ns["ADMIT_DRR_AGING"]:
        ns["ADMIT_SHORT_FIRST"] = _SARATHI_DRR_DEFAULT_SHORT_FIRST
    else:
        ns["ADMIT_SHORT_FIRST"] = 0
    ns["PF_PACKED_CONVEYOR"] = os.environ.get("STRATA_PF_PACKED_CONVEYOR", "0").strip().lower() in ("1", "true", "yes", "on")
    mg_raw = os.environ.get("STRATA_PP_MICRO_GREEN", "0").strip().lower()
    ns["PP_MICRO_GREEN"] = mg_raw not in ("", "0", "false", "no", "off")
    wide_pack = ns["PF_PACKED_CONVEYOR"] or ns["PP_MICRO_GREEN"]
    ns["BATCH_ADMIT"] = os.environ.get("STRATA_BATCH_ADMIT", "0").strip() == "1"
    ns["BATCH_ADMIT_WINDOW_MS"] = _env_int_clamped(os.environ.get("STRATA_BATCH_ADMIT_WINDOW_MS"), 12, 0)
    ns["BATCH_ADMIT_MAX"] = _env_int_clamped(os.environ.get("STRATA_BATCH_ADMIT_MAX"), 24 if wide_pack else 8, 2, 64)
    ns["BATCH_ADMIT_MAX_DELTA"] = _env_int_clamped(os.environ.get("STRATA_BATCH_ADMIT_MAX_DELTA"), 2048, 256)
    ns["BATCH_ADMIT_WAKE"] = os.environ.get("STRATA_BATCH_ADMIT_WAKE", "0").strip() == "1"
    ns["BADMIT_STEAL_IDLE_LEASE"] = os.environ.get("STRATA_BADMIT_STEAL_IDLE_LEASE", "0").strip() == "1"
    ns["BATCH_ADMIT_PREP_WINDOW_MS"] = _parse_prep_window_ms_env()
    ns["BADMIT_HEAVY_MAX_DELTA"] = _parse_heavy_max_delta_env()
    ns["BADMIT_HEAVY_PREP_WINDOW_MS"] = _parse_heavy_prep_window_ms_env()
    ns["SLOT_HELD_FAST_META"] = os.environ.get("STRATA_SLOT_HELD_FAST_META", "0").strip() == "1"
    ns["HASH_V2_PREHYDRATE"] = os.environ.get("STRATA_HASH_V2_PREHYDRATE", "0").strip() == "1"
    ns["BADMIT_THINK_REWIND"] = os.environ.get("STRATA_BADMIT_THINK_REWIND", "0").strip() == "1"
    ns["BADMIT_ZERO_WAIT_BYPASS"] = os.environ.get("STRATA_BADMIT_ZERO_WAIT_BYPASS", "0").strip() == "1"
    ns["BADMIT_PIGGYBACK_WARM"] = os.environ.get("STRATA_BADMIT_PIGGYBACK_WARM", "0").strip() == "1"
    ns["BADMIT_PIGGYBACK_MAX_DELTA"] = _env_int_clamped(os.environ.get("STRATA_BADMIT_PIGGYBACK_MAX_DELTA"), 1024, 64, 2048)
    ns["BADMIT_IDLE_COALESCE_MS"] = _env_float_clamped(os.environ.get("STRATA_BADMIT_IDLE_COALESCE_MS"), 0.0, 0.0, 20.0)
    ns["BADMIT_PREP_SLIDE_MAX_MS"] = _env_float_clamped(os.environ.get("STRATA_BADMIT_PREP_SLIDE_MAX_MS"), 0.0, 0.0, 60.0)
    ns["BADMIT_PREP_SLIDE_GAP_MS"] = _env_float_clamped(os.environ.get("STRATA_BADMIT_PREP_SLIDE_GAP_MS"), 4.0, 1.0, 25.0)
    ns["FAST_BINARY_PREFIX"] = os.environ.get("STRATA_FAST_BINARY_PREFIX", "0").strip() == "1"
    ns["BINARY_IPC"] = os.environ.get("STRATA_BINARY_IPC", "0").strip() == "1"
    ns["BIN_TOKEN_IPC"] = bin_token_ipc_enabled()
    ns["NVME_SINGLEFLIGHT"] = os.environ.get("STRATA_NVME_SINGLEFLIGHT", "0").strip() == "1"
    ns["SINGLEFLIGHT_HIERARCHY"] = os.environ.get("STRATA_SINGLEFLIGHT_HIERARCHY", "0").strip() == "1"
    ns["QWEN4_PP4_GROUP_BALANCE"] = (_env_first("STRATA_PP4_GROUP_BALANCE", "STRATA_QWEN4_PP4_GROUP_BALANCE") or "0").strip() == "1"
    ns["QWEN4_SCHED_HRRN_LREM"] = (_env_first("STRATA_SCHED_HRRN_LREM", "STRATA_QWEN4_SCHED_HRRN_LREM") or "0").strip() == "1"
    conc_raw = _env_first("STRATA_BADMIT_CONC_PREFILL", "STRATA_QWEN4_BADMIT_CONC_PREFILL")
    ns["QWEN4_BADMIT_CONC_PREFILL"] = (conc_raw.strip() == "1") if conc_raw is not None else wide_pack
    ns["QWEN4_BADMIT_COLD_CAP"] = _env_int_clamped(_env_first("STRATA_BADMIT_COLD_CAP", "STRATA_QWEN4_BADMIT_COLD_CAP"), 24 if wide_pack else 2, 2, 64)
    ns["QWEN4_BADMIT_COLD_MAX_DELTA"] = _env_int_clamped(_env_first("STRATA_BADMIT_COLD_MAX_DELTA", "STRATA_QWEN4_BADMIT_COLD_MAX_DELTA"), 32768 if wide_pack else 8704, 256, 131072)
    ns["QWEN4_BADMIT_COLD_COHORT_BUDGET"] = _env_int_clamped(_env_first("STRATA_BADMIT_COLD_COHORT_BUDGET", "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET"), 65536 if wide_pack else 34816, 2048, 131072)
    ns["QWEN4_BADMIT_MIXED_COLD_BUDGET"] = _env_int_clamped(_env_first("STRATA_BADMIT_MIXED_COLD_BUDGET", "STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET"), 16384 if wide_pack else 8192, 2048, 32768)
    ns["QWEN4_BADMIT_COLD_COALESCE_INIT_MS"] = _env_float_clamped(_env_first("STRATA_BADMIT_COLD_COALESCE_INIT_MS", "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS"), 7.0, 0.0, 50.0)
    ns["QWEN4_BADMIT_COLD_COALESCE_GAP_MS"] = _env_float_clamped(_env_first("STRATA_BADMIT_COLD_COALESCE_GAP_MS", "STRATA_QWEN4_BADMIT_COLD_COALESCE_GAP_MS"), 2.5, 0.0, 20.0)
    ns["QWEN4_BADMIT_COLD_COALESCE_MAX_MS"] = _env_float_clamped(_env_first("STRATA_BADMIT_COLD_COALESCE_MAX_MS", "STRATA_QWEN4_BADMIT_COLD_COALESCE_MAX_MS"), 14.0, 0.0, 50.0)
    ns["ADMIT_VISION_FAIR_QUOTA"] = _admit_vision_fair_quota()
    ns["ADMIT_COHORT_AUTO_WIDTH"] = os.environ.get("STRATA_ADMIT_COHORT_AUTO_WIDTH", "0").strip().lower() in ("1", "true", "yes", "on")
    ns["BADMIT_SUBCOHORT_STREAM"] = os.environ.get("STRATA_BADMIT_SUBCOHORT_STREAM", "0").strip().lower() in ("1", "true", "yes", "on")
    ns["BADMIT_SUBCOHORT_SIZE"] = _env_int_clamped(os.environ.get("STRATA_BADMIT_SUBCOHORT_SIZE"), 8, 1, 64)
    ns["SLOT_READ_COLD_NODRAIN"] = os.environ.get("STRATA_SLOT_READ_COLD_NODRAIN", "0").strip().lower() in ("1", "true", "yes", "on")
    ns["BADMIT_MTP_RING_ASYNC"] = os.environ.get("STRATA_BADMIT_MTP_RING_ASYNC", "0").strip().lower() in ("1", "true", "yes", "on")
    ns["CONTIG_SNAPSHOT_CLONE"] = os.environ.get("STRATA_CONTIG_SNAPSHOT_CLONE", "0").strip().lower() in ("1", "true", "yes", "on")
    ns["CONTIG_SNAPSHOT_MIN_PREFIX"] = _env_int_clamped(os.environ.get("STRATA_CONTIG_SNAPSHOT_MIN_PREFIX"), 256, 4, 131072)
    ns["CONTIG_SNAPSHOT_MTP"] = os.environ.get("STRATA_CONTIG_SNAPSHOT_MTP", "0").strip().lower() in ("1", "true", "yes", "on")
    ns["BGENI_BINARY_IPC"] = os.environ.get("STRATA_BGENI_BINARY_IPC", "0").strip().lower() in ("1", "true", "yes", "on")
    ns["BADMIT_VISION_PACK"] = os.environ.get("STRATA_BADMIT_VISION_PACK", "0").strip().lower() in ("1", "true", "yes", "on")
    ns["BADMIT_VISION_PACK_MAX"] = _env_int_clamped(os.environ.get("STRATA_BADMIT_VISION_PACK_MAX"), 4, 2, 32)
    ns["BADMIT_VISION_COALESCE_MS"] = _env_float_clamped(os.environ.get("STRATA_BADMIT_VISION_COALESCE_MS"), 0.0, 0.0, 250.0)
    ns["BADMIT_VISION_COALESCE_GAP_MS"] = _env_float_clamped(os.environ.get("STRATA_BADMIT_VISION_COALESCE_GAP_MS"), 8.0, 0.0, 100.0)
    # Only overwrite COALESCE_* globals when the corresponding STRATA_COALESCE_* env var is
    # explicitly set (prevents silent drift from server_parts/base.py defaults 16384/0/3/250).
    if os.environ.get("STRATA_COALESCE_PREFILL"):
        try:
            ns["COALESCE_PREFILL"] = max(0, int(os.environ["STRATA_COALESCE_PREFILL"]))
        except ValueError:
            pass
    elif "STRATA_COALESCE_PREFILL" in os.environ:
        ns["COALESCE_PREFILL"] = 0
    if os.environ.get("STRATA_COALESCE_TOKENS"):
        try:
            ns["COALESCE_TOKENS"] = max(256, int(os.environ["STRATA_COALESCE_TOKENS"]))
        except ValueError:
            pass
    if os.environ.get("STRATA_COALESCE_WAIT_MS"):
        try:
            ns["COALESCE_WAIT_MS"] = max(0, int(os.environ["STRATA_COALESCE_WAIT_MS"]))
        except ValueError:
            pass
    if os.environ.get("STRATA_COALESCE_MIN_REQS"):
        try:
            ns["COALESCE_MIN_REQS"] = max(2, int(os.environ["STRATA_COALESCE_MIN_REQS"]))
        except ValueError:
            pass
    if os.environ.get("STRATA_COALESCE_BURST_MS"):
        try:
            ns["COALESCE_BURST_MS"] = max(10, int(os.environ["STRATA_COALESCE_BURST_MS"]))
        except ValueError:
            pass


def install(server_ns: dict[str, Any]) -> None:
    """Install BADMIT cohort admission, FIFO/HRRN scheduling, and `generate_batched` onto server_ns."""
    global _SERVER_NS
    _SERVER_NS = server_ns

    server_ns["AdmitTicket"] = AdmitTicket
    server_ns["AdmissionPrepGuard"] = AdmissionPrepGuard
    server_ns["_release_prep_guard"] = _release_prep_guard
    server_ns["_refresh_env_settings"] = _refresh_env_settings
    server_ns.setdefault("ADMIT_INTERLEAVE_AGED", False)
    _refresh_env_settings()

    StrataEngine = server_ns["StrataEngine"]
    HOLD_KEY = server_ns["HOLD_KEY"]
    LPLines = server_ns["LPLines"]
    top_logprobs = server_ns["top_logprobs"]
    EngineDied = server_ns["EngineDied"]
    EngineClosing = server_ns["EngineClosing"]
    EngineNonFinite = server_ns["EngineNonFinite"]
    QueueWaitExpired = server_ns["QueueWaitExpired"]
    GpuBusy = server_ns["GpuBusy"]
    carry_leg = server_ns["carry_leg"]
    add_carry = server_ns["add_carry"]
    prefill_leg_stats = server_ns["prefill_leg_stats"]
    btrace = server_ns.get("btrace", lambda *_a, **_kw: None)

    def _monotonic() -> float:
        return server_ns.get("time", time).monotonic()

    orig_engine_init = StrataEngine.__init__
    orig_engine_pump = getattr(StrataEngine, "_pump", None)

    class _GrammarMaskStdoutProxy:
        """Lightweight Python stdout iterator proxy intercepting `MQS`/`MQB` lines on the pump thread (adds one `isinstance` + `startswith` check per stdout line)."""

        def __init__(self, inner, engine):
            self._inner = inner
            self._engine = engine

        def __iter__(self):
            eng = self._engine
            for line in self._inner:
                if isinstance(line, str) and line.startswith(("MQS ", "MQB ")):
                    try:
                        if eng._handle_shm_grammar_line(line):
                            continue
                    except Exception as exc:
                        logger.warning("shm grammar line handler failed closed without killing pump: %s", exc)
                        continue
                yield line

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

    def _agx_badmit_engine_init(self, *args, **kwargs):
        if "_admit_tickets" not in self.__dict__:
            self._admit_tickets = []
        if "_pre_admit" not in self.__dict__:
            self._pre_admit = 0
        if "_ctl_owner" not in self.__dict__:
            self._ctl_owner = None
        if "_ctl_fifo_q" not in self.__dict__:
            self._ctl_fifo_q = collections.deque()
        if "_slot_grammar_lock" not in self.__dict__:
            self._slot_grammar_lock = threading.Lock()
        if "_slot_grammar_ctrls" not in self.__dict__:
            self._slot_grammar_ctrls = {}
        orig_engine_init(self, *args, **kwargs)
        self._admit_tickets = self.__dict__.get("_admit_tickets") or []
        self._pre_admit = self.__dict__.get("_pre_admit", 0)
        if "_slot_grammar_lock" not in self.__dict__:
            self._slot_grammar_lock = threading.Lock()
        if "_slot_grammar_ctrls" not in self.__dict__:
            self._slot_grammar_ctrls = {}

    StrataEngine.__init__ = _agx_badmit_engine_init

    def _grammar_lock(self) -> threading.Lock:
        lk = self.__dict__.get("_slot_grammar_lock")
        if lk is None:
            lk = threading.Lock()
            self.__dict__["_slot_grammar_lock"] = lk
        return lk

    def _grammar_map(self) -> dict[int, tuple[int, Any]]:
        m = self.__dict__.get("_slot_grammar_ctrls")
        if m is None:
            m = {}
            self.__dict__["_slot_grammar_ctrls"] = m
        return m

    def register_slot_grammar_ctrl(self, slot: int, req_gen: int, ctrl: Any) -> None:
        with self._grammar_lock():
            self._grammar_map()[int(slot)] = (int(req_gen), ctrl)

    def clear_slot_grammar_ctrl(self, slot: int, expected_gen: int | None = None) -> None:
        s = int(slot)
        with self._grammar_lock():
            m = self._grammar_map()
            if expected_gen is None:
                m.pop(s, None)
            else:
                cur = m.get(s)
                if cur is not None and cur[0] == int(expected_gen):
                    m.pop(s, None)

    def get_slot_grammar_ctrl(self, slot: int) -> tuple[int, Any] | None:
        with self._grammar_lock():
            return self._grammar_map().get(int(slot))

    def _write_grammar_reply_locked(self, reply: str) -> None:
        proc = getattr(self, "proc", None)
        stdin = getattr(proc, "stdin", None)
        if stdin is None:
            return
        data = reply.encode("utf-8")
        with self.wlock:
            buf = getattr(stdin, "buffer", None)
            if buf is not None:
                buf.write(data)
                buf.flush()
            else:
                stdin.write(reply)
                stdin.flush()

    def _handle_shm_grammar_line(self, line: str) -> bool:
        """Handle live `MQS`/`MQB` lines over `ShmGrammarMaskPool` (`MKS`/`MKB` reply under `self.wlock`).

        Fail-closed: never raises an uncaught exception (e.g. ping-pong overflow or bad slot index)
        that could terminate `StrataEngine._pump`.
        """
        if not isinstance(line, str) or not line.startswith(("MQS ", "MQB ")):
            return False
        pool = getattr(self, "_shm_grammar_mask_pool", None)
        disp = getattr(self, "_shm_grammar_mask_dispatcher", None)
        if pool is None or disp is None or getattr(pool, "_closed", False):
            return False

        def _safe_publish_free(slot_i: int, gen_i: int) -> int | None:
            try:
                return int(pool.publish_free(slot_i, gen_i))
            except Exception as exc:
                logger.warning(
                    "shm grammar publish_free failed closed (slot=%s req_gen=%s): %s",
                    slot_i,
                    gen_i,
                    exc,
                )
                return None

        def _safe_write_reply(reply_str: str) -> None:
            try:
                self._write_grammar_reply_locked(reply_str)
            except Exception as exc:
                logger.warning("shm grammar reply write failed closed: %s", exc)

        try:
            if line.startswith("MQS "):
                parsed_s = parse_mqs_line(line)
                if parsed_s is None:
                    return False
                slot, req_gen, window_t = parsed_s
                entry = self.get_slot_grammar_ctrl(slot)
                reply: str | None = None
                if entry is None or entry[0] != req_gen or entry[1] is None:
                    seq = _safe_publish_free(slot, req_gen)
                    if seq is not None:
                        reply = format_mks_line(slot, req_gen, seq)
                else:
                    try:
                        reply = disp.answer_mqs(slot, req_gen, entry[1], window_t=window_t, supports_mkn=True)
                    except Exception as exc:
                        logger.warning("shm grammar answer_mqs failed closed (slot=%s): %s", slot, exc)
                        seq = _safe_publish_free(slot, req_gen)
                        if seq is not None:
                            reply = format_mks_line(slot, req_gen, seq)
                if reply is not None:
                    _safe_write_reply(reply)
                return True

            parsed_b = parse_mqb_line(line)
            if parsed_b is None:
                return False
            gid, pairs = parsed_b
            matched: list[tuple[int, int, Any]] = []
            seqs_by_slot: dict[int, int] = {}
            failed_slots: set[int] = set()
            for slot, req_gen in pairs:
                entry = self.get_slot_grammar_ctrl(slot)
                if entry is not None and entry[0] == req_gen and entry[1] is not None:
                    matched.append((slot, req_gen, entry[1]))
                else:
                    sq = _safe_publish_free(slot, req_gen)
                    if sq is not None:
                        seqs_by_slot[slot] = sq
                    else:
                        failed_slots.add(slot)

            reply_b: str | None = None
            if matched and not seqs_by_slot and not failed_slots:
                try:
                    reply_b = disp.answer_mqb(gid, matched, supports_mkn=True)
                except Exception as exc:
                    logger.warning("shm grammar answer_mqb failed closed (gid=%s): %s", gid, exc)
                    ordered_fallback: list[tuple[int, int]] = []
                    for slot, req_gen in pairs:
                        sq = _safe_publish_free(slot, req_gen)
                        if sq is not None:
                            ordered_fallback.append((slot, sq))
                    if len(ordered_fallback) == len(pairs):
                        reply_b = format_mkb_line(gid, ordered_fallback)
            elif matched:
                try:
                    sub_reply = disp.answer_mqb(gid, matched, supports_mkn=True)
                    for tok in sub_reply.strip().split()[3:]:
                        s_str, q_str = tok.split(":", 1)
                        seqs_by_slot[int(s_str)] = int(q_str)
                except Exception as exc:
                    logger.warning("shm grammar mixed answer_mqb failed closed (gid=%s): %s", gid, exc)
                    for slot, req_gen, _ctrl in matched:
                        if slot not in seqs_by_slot:
                            sq = _safe_publish_free(slot, req_gen)
                            if sq is not None:
                                seqs_by_slot[slot] = sq
                if all(slot in seqs_by_slot for slot, _rg in pairs):
                    ordered = [(slot, seqs_by_slot[slot]) for slot, _rg in pairs]
                    reply_b = format_mkb_line(gid, ordered)
            else:
                if all(slot in seqs_by_slot for slot, _rg in pairs):
                    ordered = [(slot, seqs_by_slot[slot]) for slot, _rg in pairs]
                    reply_b = format_mkb_line(gid, ordered)

            if reply_b is not None:
                _safe_write_reply(reply_b)
            return True
        except Exception as exc:
            logger.warning("shm grammar line handler unexpected error (fail-closed): %s", exc)
            return True

    if callable(orig_engine_pump):
        def _agx_badmit_pump(self):
            proc = getattr(self, "proc", None)
            pool = getattr(self, "_shm_grammar_mask_pool", None)
            if proc is None or pool is None or getattr(proc, "stdout", None) is None:
                return orig_engine_pump(self)
            orig_stdout = proc.stdout
            wrapped = False
            try:
                proc.stdout = _GrammarMaskStdoutProxy(orig_stdout, self)
                wrapped = True
            except (AttributeError, TypeError):
                wrapped = False
            try:
                return orig_engine_pump(self)
            finally:
                if wrapped:
                    try:
                        proc.stdout = orig_stdout
                    except (AttributeError, TypeError):
                        pass

        StrataEngine._pump = _agx_badmit_pump

    def _stats_lock(self) -> threading.Lock:
        lk = self.__dict__.get("_agx_stats_lock")
        if lk is None:
            lk = threading.Lock()
            self.__dict__["_agx_stats_lock"] = lk
        return lk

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
        if _admit_cont_immunity_on() and _entry_is_continuation(entry):
            return 0
        rq = entry[4] if len(entry) > 4 else None
        raw = str(getattr(rq, "_strata_priority", "") or "").strip().lower() if rq is not None else ""
        if raw == "interactive":
            return 0
        if raw == "background":
            return 2
        return 1

    def _cached_entry_lrem_and_hit(self, entry, mode: str) -> tuple[int, bool]:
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
        ae = entry[5] if len(entry) > 5 else None
        return ae is None or ae is False or self.ctl_epoch > ae or self.waiting <= 1

    def _ctl_ev_map(self) -> dict:
        m = self.__dict__.get("_ctl_ev_by_id")
        if m is None:
            m = {}
            self._ctl_ev_by_id = m
        return m

    def _wake_all_waiters_locked(self) -> None:
        self.__dict__["_sched_next_entry"] = None
        meta_map = self.__dict__.get("_sched_meta")
        if meta_map:
            for meta in list(meta_map.values()):
                meta["ev"].set()
        ev_map = self.__dict__.get("_ctl_ev_by_id")
        if ev_map:
            for ev in list(ev_map.values()):
                ev.set()
        self.slot_cv.notify_all()

    def _pick_live_fifo_handoff_locked(self, fifo_q, ev_map):
        if not fifo_q:
            return None
        now = time.monotonic()
        live = []
        for e in fifo_q:
            cancel_e = e[4] if len(e) > 4 else None
            dead_entry = False
            if cancel_e is not None:
                if cancel_e.is_set():
                    dead_entry = True
                else:
                    dl_e = getattr(cancel_e, "_strata_queue_deadline", None)
                    if dl_e is not None and now >= dl_e:
                        dead_entry = True
            if dead_entry:
                ev = ev_map.get(id(e))
                if ev is not None:
                    ev.set()
            else:
                live.append(e)
        if not live:
            return None
        return self._admit_next_fifo(live)

    def _schedule_and_wake_next_locked(self, *, wake: bool = True):
        if not _sched_fair_max_cold_on():
            if wake:
                self.slot_cv.notify_all()
            return None
        meta_map = self._sched_meta_map()
        if not self.alive() and not getattr(self, "starting", False):
            self._wake_all_waiters_locked()
            return None
        wait_lens = getattr(self, "wait_lens", ()) or ()
        admit_sf = _admit_short_first_eff()
        order_active = (
            admit_sf > 0
            or _qwen4_sched_hrrn_lrem_on()
            or _hrrn_affinity_on()
            or _admit_drr_aging_on()
            or _admit_cont_immunity_on()
        )
        nxt = None
        for e in wait_lens:
            if (
                len(e) > 5
                and not e[2]
                and e[5] is not None
                and e[5] is not False
                and self._entry_after_ok_locked(e)
            ):
                nxt = e
                break
        if nxt is None:
            nxt = self._admit_next() if order_active else None
        if nxt is None:
            for e in wait_lens:
                if not self._entry_after_ok_locked(e):
                    continue
                if (not order_active) or not (len(e) > 2 and e[2]):
                    nxt = e
                    break
        self.__dict__["_sched_next_entry"] = nxt
        if wake and nxt is not None:
            meta = meta_map.get(id(nxt))
            if meta is not None:
                meta["ev"].set()
                self.__dict__["_sched_o1_wakeups"] = int(self.__dict__.get("_sched_o1_wakeups", 0)) + 1
        now_c = time.monotonic()
        for e in wait_lens:
            rq = e[4] if len(e) > 4 else None
            if rq is not None:
                dl_e = getattr(rq, "_strata_queue_deadline", None)
                if rq.is_set() or (dl_e is not None and now_c >= dl_e):
                    meta = meta_map.get(id(e))
                    if meta is not None:
                        meta["ev"].set()
        return nxt

    def _handoff_or_release_ctl_locked(self, *, release_lock: bool = True) -> bool:
        use_fifo = bool(server_ns.get("ADMIT_FIFO", False))
        fair_o1 = _sched_fair_max_cold_on() and not use_fifo
        locked_fn = getattr(self.ctl, "locked", None)

        def _do_release():
            self._ctl_owner = None
            if release_lock and (locked_fn is None or locked_fn()):
                self.ctl.release()

        if not self.alive():
            _do_release()
            self._ctl_seq = getattr(self, "_ctl_seq", 0) + 1
            self._wake_all_waiters_locked()
            return False

        if use_fifo:
            fifo_q = self.__dict__.get("_ctl_fifo_q")
            ev_map = self.__dict__.get("_ctl_ev_by_id") or {}
            nxt = self._pick_live_fifo_handoff_locked(fifo_q, ev_map) if fifo_q else None
            if nxt is not None and id(nxt) in ev_map and (locked_fn is None or locked_fn()):
                self._ctl_owner = nxt
                ev_map[id(nxt)].set()
                self.__dict__["_ctl_direct_handoffs"] = int(self.__dict__.get("_ctl_direct_handoffs", 0)) + 1
                return True
            _do_release()
            if getattr(self, "_admit_tickets", None):
                self.slot_cv.notify_all()
            return False

        if fair_o1:
            self._ctl_seq = getattr(self, "_ctl_seq", 0) + 1
            has_tickets = bool(getattr(self, "_admit_tickets", None))
            if not has_tickets and (locked_fn is None or locked_fn()):
                meta_map = self._sched_meta_map()
                nxt = self._schedule_and_wake_next_locked(wake=False)
                if nxt is not None:
                    cancel_e = nxt[4] if len(nxt) > 4 else None
                    dl_e = getattr(cancel_e, "_strata_queue_deadline", None) if cancel_e is not None else None
                    if (cancel_e is None or not cancel_e.is_set()) and (dl_e is None or time.monotonic() < dl_e):
                        meta = meta_map.get(id(nxt))
                        if meta is not None:
                            self._ctl_owner = nxt
                            meta["ev"].set()
                            self.__dict__["_sched_o1_wakeups"] = int(self.__dict__.get("_sched_o1_wakeups", 0)) + 1
                            self.__dict__["_ctl_direct_handoffs"] = int(self.__dict__.get("_ctl_direct_handoffs", 0)) + 1
                            return True
            _do_release()
            self._schedule_and_wake_next_locked()
            if has_tickets:
                self.slot_cv.notify_all()
            return False

        _do_release()
        if server_ns.get("BATCH_ADMIT", False) and server_ns.get("BATCH_ADMIT_WAKE", False):
            self._ctl_seq = getattr(self, "_ctl_seq", 0) + 1
            self.slot_cv.notify_all()
        return False

    def _next_starve_timeout_locked(self, entry, now: float, max_wait: float) -> float:
        timeout = max_wait
        admit_max_wait = _admit_max_wait_s_eff()
        if admit_max_wait > 0 and self._count_cold_active() < self._max_cold_prefills():
            for e in getattr(self, "wait_lens", ()) or ():
                if len(e) > 2 and e[2]:
                    rem = (float(e[1]) + admit_max_wait) - now
                    if 0.0 < rem < timeout:
                        timeout = rem
        return max(0.001, timeout) if timeout > 0.0 else 0.0

    def _release_control(self) -> None:
        if (
            server_ns.get("ADMIT_FIFO", False)
            or _sched_fair_max_cold_on()
            or (server_ns.get("BATCH_ADMIT", False) and server_ns.get("BATCH_ADMIT_WAKE", False))
        ):
            with self.slot_cv:
                self._handoff_or_release_ctl_locked()
        else:
            self.ctl.release()

    def _hrrn_lrem_and_hit(self, plen: int, prompt, cancel, session_id: str | None = None) -> tuple[int, bool]:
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
                        pfx = lcp_len_zero_copy(prompt, tids, mv_a=mv_p, mv_b=mv_t)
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
        w_ms = max(0.0, (now_ts - arr_ts) * 1000.0)
        s_est_ms = max(15.0, float(l_rem) / 35.0)
        prio = ((w_ms + s_est_ms) / s_est_ms) * (1.25 if tier_hit else 1.0)
        return (-prio, l_rem, arr_ts)

    @staticmethod
    def _drr_hrrn_priority_key(
        l_rem: int,
        arr_ts: float,
        now_ts: float,
        tier_hit: bool,
        admit_max_wait: float,
        long_deficit: int,
        admit_sf: int,
        prompt_len: int = 0,
        force_long: bool = False,
    ) -> tuple[int, int, float, int, float]:
        w_s = max(0.0, now_ts - arr_ts)
        is_aged = 0 if (admit_max_wait > 0.0 and w_s >= admit_max_wait) else 1
        if is_aged == 0:
            return (0, 0, 0.0, 0, arr_ts)
        short_lim = admit_sf if admit_sf > 0 else _SARATHI_DRR_DEFAULT_SHORT_FIRST
        is_long = bool(force_long) or (l_rem > short_lim) or (l_rem > 512 and prompt_len >= 32768)
        drr_promoted = 0 if (is_long and long_deficit >= l_rem) else 1
        if drr_promoted == 0:
            return (1, 0, arr_ts, l_rem, arr_ts)
        # Bucket order: 0 = DRR-promoted LONG (earned deficit), 1 = SHORT (<= short_lim, default 4608),
        # 2 = unpromoted LONG (> short_lim or heavy >=32K turn). Keeps 4K prompts in SHORT bucket while
        # preventing warm heavy 131K-229K turns from jumping short interactive turns.
        bucket = 1 if not is_long else 2
        eff_rem = max(1, l_rem - long_deficit) if (is_long and long_deficit > 0) else max(1, l_rem)
        w_ms = w_s * 1000.0
        ctx_ms = (float(prompt_len) / 500.0) if prompt_len > 0 else 0.0
        s_est_ms = max(15.0, float(eff_rem) / 35.0 + ctx_ms)
        age_boost = (1.0 + 4.0 * min(1.0, w_s / admit_max_wait) ** 2) if admit_max_wait > 0.0 else 1.0
        prio = ((w_ms + s_est_ms) / s_est_ms) * (1.25 if tier_hit else 1.0) * age_boost
        return (1, bucket, -prio, l_rem, arr_ts)

    def _drr_entry_key(self, e, now_ts: float) -> tuple[int, int, float, int, float]:
        prompt_e = e[3] if len(e) > 3 else None
        cancel_e = e[4] if len(e) > 4 else None
        l_rem, hit = self._hrrn_lrem_and_hit(e[0], prompt_e, cancel_e)
        admit_sf = _admit_short_first_eff()
        admit_max_wait = _admit_max_wait_s_eff()
        long_deficit = int(getattr(self, "_agx_drr_long_deficit", 0) or 0)
        prompt_len = len(prompt_e) if prompt_e is not None else int(e[0] or 0)
        force_long = self._entry_is_heavy(e) or (l_rem > 512 and prompt_len >= 32768)
        return self._drr_hrrn_priority_key(
            l_rem, float(e[1]), now_ts, hit, admit_max_wait, long_deficit, admit_sf,
            prompt_len=prompt_len, force_long=force_long,
        )

    def _record_admit_drr_deficit_locked(self, entry, queue_entries=None) -> None:
        if not _admit_drr_aging_on() or entry is None:
            return
        admit_sf = _admit_short_first_eff()
        short_lim = admit_sf if admit_sf > 0 else _SARATHI_DRR_DEFAULT_SHORT_FIRST
        prompt_e = entry[3] if len(entry) > 3 else None
        cancel_e = entry[4] if len(entry) > 4 else None
        l_rem = self._hrrn_lrem_and_hit(entry[0], prompt_e, cancel_e)[0]
        prompt_len = len(prompt_e) if prompt_e is not None else int(entry[0] or 0)
        is_long = (l_rem > short_lim) or (l_rem > 512 and prompt_len >= 32768) or self._entry_is_heavy(entry)
        cur = int(getattr(self, "_agx_drr_long_deficit", 0) or 0)
        if is_long:
            self._agx_drr_long_deficit = min(max(0, cur - l_rem), 65536)
            return
        q = self.wait_lens if queue_entries is None else queue_entries

        def _waiter_long_lrem(e) -> int:
            if e is entry or len(e) <= 2 or not e[2]:
                return 0
            pe = e[3] if len(e) > 3 else None
            ce = e[4] if len(e) > 4 else None
            e_lrem = self._hrrn_lrem_and_hit(e[0], pe, ce)[0]
            e_plen = len(pe) if pe is not None else int(e[0] or 0)
            if (e_lrem > short_lim) or (e_lrem > 512 and e_plen >= 32768) or self._entry_is_heavy(e):
                return max(1, e_lrem)
            return 0

        max_waiter_lrem = 0
        for e in q:
            wl = _waiter_long_lrem(e)
            if wl > max_waiter_lrem:
                max_waiter_lrem = wl
        for tk in getattr(self, "_admit_tickets", ()):
            te = getattr(tk, "entry", None)
            if te is not None:
                wl = _waiter_long_lrem(te)
                if wl > max_waiter_lrem:
                    max_waiter_lrem = wl
        if max_waiter_lrem > 0:
            cap = min(max(65536, max_waiter_lrem), 262144)
            self._agx_drr_long_deficit = min(cap, cur + _admit_drr_quantum_toks())
        else:
            self._agx_drr_long_deficit = 0

    def get_packed_conveyor_stats(self) -> dict | None:
        raw = self.__dict__.get("_agx_packed_conveyor_stats")
        if not isinstance(raw, dict) or not raw:
            if not _pf_packed_conveyor_on() and not os.environ.get("STRATA_SARATHI_PF_QUANTUM", "").strip():
                return None
            raw = {}
        hits = int(raw.get("packed_conv_hits", 0) or 0)
        attempts = int(raw.get("packed_conv_attempts", 0) or 0)
        return {
            "enabled": _pf_packed_conveyor_on(),
            "hits": hits,
            "attempts": attempts,
            "hit_rate": round(hits / attempts, 4) if attempts > 0 else 0.0,
            "decline_dm16": int(raw.get("packed_conv_dm16", 0) or 0),
            "decline_alias": int(raw.get("packed_conv_alias", 0) or 0),
            "decline_taps": int(raw.get("packed_conv_taps", 0) or 0),
            "decline_other": int(raw.get("packed_conv_other", 0) or 0),
            "sarathi_yields": int(raw.get("sarathi_yields", 0) or 0),
        }

    def _hrrn_entry_key(self, e, now_ts: float) -> tuple[float, int, float]:
        prompt_e = e[3] if len(e) > 3 else None
        cancel_e = e[4] if len(e) > 4 else None
        l_rem, hit = self._hrrn_lrem_and_hit(e[0], prompt_e, cancel_e)
        return self._hrrn_priority_key(l_rem, e[1], now_ts, hit)

    def _aged_starvation_pick(self, candidates, now: float, l_rem_fn):
        admit_max_wait = _admit_max_wait_s_eff()
        if admit_max_wait <= 0:
            return None
        aged = [e for e in candidates if (now - float(e[1])) >= admit_max_wait]
        if not aged:
            return None
        admit_sf = int(server_ns.get("ADMIT_SHORT_FIRST", 0) or 0)

        def _is_heavy(e) -> bool:
            return self._entry_is_heavy(e) or l_rem_fn(e) >= 2048

        if _admit_interleave_aged_on() and bool(getattr(self, "_last_admitted_aged_heavy", False)):
            def _is_short(e) -> bool:
                lr = l_rem_fn(e)
                if admit_sf > 0:
                    return (not self._entry_is_heavy(e)) and lr <= admit_sf
                return lr < 2048

            short_waiters = [e for e in candidates if (now - float(e[1])) < admit_max_wait and _is_short(e)]
            if short_waiters:
                return min(short_waiters, key=lambda e: (l_rem_fn(e), float(e[1])))
        return min(aged, key=lambda e: (0 if _is_heavy(e) else 1, float(e[1])))

    def _admit_next_fifo(self, fifo_q):
        now = time.monotonic()
        eligible = [
            e for e in fifo_q
            if (len(e) <= 5 or e[5] is None or e[5] is False or self.ctl_epoch > e[5] or self.waiting <= 1)
        ]
        if not eligible:
            return None
        if _admit_cont_immunity_on():
            cont_waiters = [e for e in eligible if _entry_is_continuation(e)]
            if cont_waiters:
                return min(cont_waiters, key=lambda e: float(e[1]))
        vis_quota = _admit_vision_fair_quota()
        if vis_quota > 0 and int(getattr(self, "_agx_short_since_vision", 0)) >= vis_quota:
            vis_waiters = [e for e in eligible if _entry_is_vision(e)]
            if vis_waiters:
                return min(vis_waiters, key=lambda e: e[1])
        admit_sf = int(server_ns.get("ADMIT_SHORT_FIRST", 0) or 0)
        admit_max_wait = _admit_max_wait_s_eff()
        if _admit_drr_aging_on():
            return min(eligible, key=lambda e: self._drr_entry_key(e, now))
        if _qwen4_sched_hrrn_lrem_on():
            rescued = self._aged_starvation_pick(
                eligible,
                now,
                lambda e: self._hrrn_lrem_and_hit(e[0], e[3] if len(e) > 3 else None, e[4] if len(e) > 4 else None)[0],
            )
            if rescued is not None:
                return rescued
            return min(eligible, key=lambda e: self._hrrn_entry_key(e, now))
        if admit_sf > 0:
            if _admit_interleave_aged_on() and admit_max_wait > 0:
                rescued = self._aged_starvation_pick(eligible, now, lambda e: int(e[0]))
                if rescued is not None:
                    return rescued
            oldest = eligible[0]
            if now - oldest[1] >= admit_max_wait:
                return oldest
            short = [e for e in eligible if e[0] <= admit_sf]
            if short:
                return min(short, key=lambda e: (e[0], e[1]))
            return oldest
        return eligible[0]

    def _set_admit_outcome(self, ticket, outcome: str) -> None:
        with self.slot_cv:
            if ticket.outcome is None:
                ticket.outcome = outcome
            ticket.ready_ev.set()
            self.slot_cv.notify_all()

    def _free_admit_slot(self, ticket) -> None:
        with self.slot_cv:
            if ticket.slot is not None:
                self.clear_slot_grammar_ctrl(ticket.slot)
                self.slot_busy[ticket.slot] = False
                self.slot_claims.discard(ticket.slot)
                if ticket.slot < len(self.slot_live):
                    self.slot_live[ticket.slot] = None
                ticket.slot = None
            self._schedule_and_wake_next_locked()
            if getattr(self, "_admit_tickets", None):
                self.slot_cv.notify_all()

    def _send_batch_admit(self, records) -> None:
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
        stopped = set(stopped_slots or ())
        engine_stall_s = server_ns.get("ENGINE_STALL_S") or 30.0

        def work():
            pending = {t.slot: t for t in tickets if t.slot is not None}
            deadline = time.monotonic() + max(10.0, float(engine_stall_s))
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
                        t = pending.pop(slot, None)
                        if len(f) > 2 and f[2] == "1":
                            if t is not None and slot not in stopped:
                                self._release_slot_when_done(slot, None, born)
                        elif t is not None and slot not in stopped:
                            self._free_admit_slot(t)
                        continue
                    if line.startswith(("ERR BADMIT_SLOT", "ERR BGEND_MISMATCH")):
                        continue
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
                self._release_control()

        threading.Thread(target=work, daemon=True, name="strata-admit-quarantine").start()

    def _drain_admit_outcomes(self, chosen, born, lines_q, ownership=None):
        pending = {t.slot: t for t in chosen}
        admitted_by_slot: dict[int, Any] = {}
        cancel_requested: set[int] = set()
        cancelled_slots: set[int] = set()
        retried: set[int] = set()
        want_retry: set[int] = set()
        retry_tickets: list = []
        pending_done = None
        subcohort_stream_on = _badmit_subcohort_stream_on() or _badmit_mixed_swarm_cap_on()
        last_rx = beat = time.monotonic()
        engine_stall_s = server_ns.get("ENGINE_STALL_S") or 30.0
        limit = max(10.0, float(engine_stall_s))
        batch_max_delta = int(server_ns.get("BATCH_ADMIT_MAX_DELTA", 2048) or 2048)

        def _dispatch_interleaved_slot_line(raw_line: str, toks: list[str]) -> bool:
            """Dispatch interleaved `BT`/`TOK`/`BDONE`/`LOGP` lines from earlier sub-cohorts without clobbering `pending_done`."""
            if len(toks) < 2:
                return False
            try:
                s_idx = int(toks[1])
            except ValueError:
                return False
            sq_list = getattr(self, "slot_q", None)
            busy_list = getattr(self, "slot_busy", None)
            if toks[0] in ("BT", "BDONE"):
                if sq_list and 0 <= s_idx < len(sq_list):
                    if s_idx in admitted_by_slot or (busy_list and s_idx < len(busy_list) and busy_list[s_idx]):
                        sq_list[s_idx].put(raw_line)
                if toks[0] == "BDONE":
                    self.clear_slot_grammar_ctrl(s_idx)
                return True
            if toks[0] == "TOK":
                if sq_list and 0 <= s_idx < len(sq_list):
                    if s_idx in admitted_by_slot or (busy_list and s_idx < len(busy_list) and busy_list[s_idx]):
                        rest = raw_line.split(None, 2)
                        bt_line = f"BT {s_idx} {rest[2]}" if len(rest) >= 3 else f"BT {s_idx}\n"
                        sq_list[s_idx].put(bt_line)
                return True
            if toks[0] == "LOGP":
                t_adm = admitted_by_slot.get(s_idx)
                if t_adm is not None:
                    lp_q = getattr(t_adm.cancel, "_strata_lp_lines", None)
                    if lp_q is not None and hasattr(lp_q, "append"):
                        lp_q.append((s_idx, raw_line))
                elif sq_list and 0 <= s_idx < len(sq_list) and (busy_list and s_idx < len(busy_list) and busy_list[s_idx]):
                    sq_list[s_idx].put(raw_line)
                return True
            return False

        def finish_retries():
            nonlocal pending_done
            pending_done = None
            keep = []
            for t in retry_tickets:
                if t.cancel.is_set() or t.slot in cancel_requested or t.slot in cancelled_slots:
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
                self._send_batch_admit([(
                    t.slot,
                    f"BGBD {t.slot} {t.max_new}{t.opts}{self._nvme_ipc_opts(t.cancel, is_badmit=True, include_base_save=True, include_base_clone=False)} pfx=0 pfx_hash=00000000",
                    t.prompt,
                ) for t in keep])

        try:
            while pending or retry_tickets:
                if not self.alive() or self.gen != born:
                    for t in list(pending.values()) + list(retry_tickets):
                        self._set_admit_outcome(t, "engine_died")
                    raise EngineDied("the engine stopped while a batch admission was being read")
                for t in list(pending.values()):
                    if t.cancel.is_set() and t.slot not in cancel_requested:
                        cancel_requested.add(t.slot)
                        self._set_admit_outcome(t, "cancel")
                if not pending:
                    finish_retries()
                    if not pending:
                        return
                try:
                    line = lines_q.get(timeout=0.5)
                except queue.Empty:
                    if time.monotonic() - last_rx >= limit:
                        for t in retry_tickets:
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
                if line.startswith(("MQS ", "MQB ")) and self._handle_shm_grammar_line(line):
                    continue
                if subcohort_stream_on and f and f[0] in ("BT", "TOK", "BDONE", "LOGP"):
                    _dispatch_interleaved_slot_line(line, f)
                    continue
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
                    if t.cancel.is_set() or slot in cancel_requested or slot in cancelled_slots:
                        self._release_base_singleflight(self, t.cancel, ok=False)
                        if slot not in cancelled_slots:
                            if status == "1":
                                cancelled_slots.add(slot)
                                self._release_slot_when_done(slot, None, born)
                            else:
                                self._free_admit_slot(t)
                        self._set_admit_outcome(t, "cancel")
                    elif status == "1":
                        t.admit_done = done_for_slot
                        admitted_by_slot[slot] = t
                        self._release_base_singleflight(self, t.cancel)
                        # Immediately wake follower so sub-cohort 1 streams tokens while sub-cohort 2 prefills.
                        self._set_admit_outcome(t, "cohort")
                    elif slot in want_retry and slot not in retried and not getattr(t, "embeddings", None):
                        retry_tickets.append(t)
                    else:
                        self._free_admit_slot(t)
                        self._set_admit_outcome(t, "serial")
                elif line.startswith("ERR BGEND_MISMATCH"):
                    slot = next((int(x) for x in f[1:] if x.isdigit()), None)
                    t = pending.get(slot)
                    retry_max_delta = (
                        max(batch_max_delta, _qwen4_badmit_cold_max_delta())
                        if _qwen4_badmit_conc_prefill_on()
                        else batch_max_delta
                    )
                    if (
                        t is not None
                        and slot not in cancel_requested
                        and slot not in cancelled_slots
                        and slot not in retried
                        and len(t.prompt) <= retry_max_delta
                        and not getattr(t.cancel, "_strata_nvme_hydrated_tokens", 0)
                    ):
                        want_retry.add(slot)
                elif line.startswith("ERR BADMIT_SLOT"):
                    continue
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
                    with self._stats_lock():
                        prev_last = self.last
                        try:
                            self._parse_done(line)
                            pending_done = dict(self.last) if isinstance(self.last, dict) else None
                        except (ValueError, IndexError):
                            self.last = prev_last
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
        def _is_heavy_turn(t_cand, eff_cand: int) -> bool:
            return eff_cand > 512 and len(t_cand.prompt) >= 32768

        is_vision_cohort = bool(lead is not None and getattr(lead, "embeddings", None))
        auto_width_on = _admit_cohort_auto_width_on()
        vision_pack_max = _badmit_vision_pack_max() if is_vision_cohort else 0

        batch_window_ms = int(server_ns.get("BATCH_ADMIT_WINDOW_MS", 12) or 12)
        batch_max = int(server_ns.get("BATCH_ADMIT_MAX", 8) or 8)
        batch_max_delta = int(server_ns.get("BATCH_ADMIT_MAX_DELTA", 2048) or 2048)
        batch_wake = bool(server_ns.get("BATCH_ADMIT_WAKE", False))
        admit_sf = _admit_short_first_eff()
        admit_max_wait = _admit_max_wait_s_eff()
        cont_immunity_on = _admit_cont_immunity_on()
        swarm_clamp_on = _badmit_swarm_decode_clamp_on()
        mixed_swarm_cap_on = _badmit_mixed_swarm_cap_on()
        drr_aging_on = _admit_drr_aging_on()
        drr_long_deficit = int(getattr(self, "_agx_drr_long_deficit", 0) or 0) if drr_aging_on else 0

        cold_conc_on = _qwen4_badmit_conc_prefill_on()
        cold_cap = _qwen4_badmit_cold_cap() if cold_conc_on else 0
        cold_max_delta = _qwen4_badmit_cold_max_delta() if cold_conc_on else batch_max_delta
        cold_cohort_budget_cfg = _qwen4_badmit_cold_cohort_budget()
        mixed_cold_budget_base = _qwen4_badmit_mixed_cold_budget() if (cold_conc_on or mixed_swarm_cap_on) else 8192
        mixed_cold_budget = mixed_cold_budget_base
        wide_pack_on = _badmit_wide_pack_defaults_on() and not is_vision_cohort
        if wide_pack_on:
            slot_pack_cap = max(2, min(24, int(self.batch)))
            if "STRATA_BATCH_ADMIT_MAX" not in os.environ:
                batch_max = min(max(1, int(self.batch)), max(batch_max, slot_pack_cap))
            if cold_conc_on:
                cold_cap = min(max(1, int(self.batch)), max(cold_cap, slot_pack_cap))
        if auto_width_on and not is_vision_cohort:
            slot_cap = max(1, min(64, int(self.batch)))
            batch_max = max(batch_max, slot_cap)
            if cold_conc_on:
                cold_cap = max(cold_cap, slot_cap)
            mixed_cold_budget = max(mixed_cold_budget, min(cold_cohort_budget_cfg, max(16384, slot_cap * 1024)))
        burst_min_tokens = 256 if (auto_width_on and not is_vision_cohort) else 1024
        cold_init_ms = _qwen4_badmit_cold_coalesce_init_ms() if cold_conc_on else 0.0
        cold_gap_ms = _qwen4_badmit_cold_coalesce_gap_ms() if cold_conc_on else 0.0
        cold_max_ms = _qwen4_badmit_cold_coalesce_max_ms() if cold_conc_on else 0.0
        ticket_max_delta = max(batch_max_delta, cold_max_delta) if cold_conc_on else batch_max_delta
        if is_vision_cohort:
            ticket_max_delta = max(ticket_max_delta, 32768)
            batch_max = min(max(1, self.batch), max(2, vision_pack_max))
            cold_cohort_budget_cfg = max(cold_cohort_budget_cfg, batch_max * 16384)
        hrrn_on = _qwen4_sched_hrrn_lrem_on()
        zero_wait_bypass_on = _badmit_zero_wait_bypass_on()
        think_rewind_on = _badmit_think_rewind_on()
        fast_bin_pfx_on = _fast_binary_prefix_on()
        contig_clone_on = _contig_snapshot_clone_on() and not is_vision_cohort
        contig_min_pfx = _contig_snapshot_min_prefix() if contig_clone_on else 256
        tok_proxy = getattr(self, "_tok_proxy", None)

        def _est_ticket_delta(t_obj) -> int:
            eff_d = self._estimate_uncached_len(t_obj.prompt, session_id=t_obj.session_id)
            hyd_d = int(getattr(t_obj.cancel, "_strata_nvme_hydrated_tokens", 0) or 0)
            if 0 < hyd_d < len(t_obj.prompt):
                eff_d = min(eff_d, max(1, len(t_obj.prompt) - hyd_d))
            return eff_d

        window = batch_window_ms / 1000.0
        prep_ms = _batch_admit_prep_window_ms() if batch_wake else 0
        heavy_prep_ms = _badmit_heavy_prep_window_ms() if batch_wake else 0
        idle_coalesce_ms = _badmit_idle_coalesce_ms()
        slide_max_ms = _badmit_prep_slide_max_ms() if batch_wake else 0.0
        slide_gap_s = _badmit_prep_slide_gap_ms() / 1000.0
        vis_coalesce_ms = _badmit_vision_coalesce_ms() if is_vision_cohort else 0.0
        vis_gap_ms = _badmit_vision_coalesce_gap_ms() if is_vision_cohort else 0.0
        started = time.monotonic()
        deadline = started + window
        prep_deadline = started + max(window, prep_ms / 1000.0) if prep_ms > 0 else deadline
        heavy_prep_deadline = started + max(window, heavy_prep_ms / 1000.0) if heavy_prep_ms > 0 else deadline
        slide_cap_deadline = started + max(window, slide_max_ms / 1000.0) if slide_max_ms > 0.0 else deadline
        prev_cold_count = 0
        last_cold_arrival = started
        cold_stage2_armed = False
        prev_vis_count = 0
        last_vis_arrival = started
        seen_ticket_ids: set[int] = set()
        last_enqueue = started
        while True:
            with self.slot_cv:
                cand = [
                    t for t in self._admit_tickets
                    if t.state == "waiting"
                    and not t.cancel.is_set()
                    and t.prompt is not None
                    and (bool(getattr(t, "embeddings", None)) == is_vision_cohort)
                ]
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
                active_decode = (
                    self._active_decode_slots()
                    if (cold_conc_on or auto_width_on or swarm_clamp_on or mixed_swarm_cap_on)
                    else 0
                )
                eff_cold_budget = (
                    cold_cohort_budget_cfg if active_decode == 0 else min(cold_cohort_budget_cfg, mixed_cold_budget)
                )
                pre_admit = getattr(self, "_pre_admit", 0) if batch_wake else 0
                idle_waiters_now = int(getattr(self, "_idle_coalesce_waiters", 0) or 0) if idle_coalesce_ms > 0.0 else 0
                burst_cold = (
                    [t for t in cand if burst_min_tokens <= t.plen <= ticket_max_delta]
                    if (cold_conc_on or auto_width_on) and not is_vision_cohort
                    else []
                )
                swarm_plan_wait = _plan_swarm_prefix_clusters(cand, contig_min_pfx) if contig_clone_on else None
                has_swarm_cluster_wait = bool(swarm_plan_wait and swarm_plan_wait["leader_ids"])
                if has_swarm_cluster_wait:
                    swarm_cap = min(max(1, self.batch), 24)
                    burst_cold = [
                        t for t in cand
                        if (id(t) in swarm_plan_wait["cluster_id"]) or (burst_min_tokens <= t.plen <= ticket_max_delta)
                    ]
                has_strict_cold = (
                    (cold_conc_on or has_swarm_cluster_wait)
                    and not is_vision_cohort
                    and any(t.plen > batch_max_delta for t in cand)
                )
                has_burst_cold = bool(burst_cold)
                cand_cap = (
                    min(max(1, self.batch), max(batch_max, cold_cap, 24 if has_swarm_cluster_wait else 0))
                    if ((cold_conc_on or auto_width_on or has_swarm_cluster_wait) and not is_vision_cohort and (has_strict_cold or has_burst_cold))
                    else min(batch_max, max(1, self.batch))
                )
                enough = len(cand) >= cand_cap
                cold_hold_active = False
                active_cold_burst = False
                vis_inflight = _vision_inflight_count() if (is_vision_cohort and vis_coalesce_ms > 0.0) else 0
                vis_hold_active = False
                if is_vision_cohort and vis_coalesce_ms > 0.0:
                    if len(cand) > prev_vis_count:
                        prev_vis_count = len(cand)
                        last_vis_arrival = now
                    more_vis_coming = (vis_inflight > 0) or (pre_admit > 0) or (self.waiting > len(cand))
                    if (not enough) and more_vis_coming:
                        vis_cap_dl = started + vis_coalesce_ms / 1000.0
                        if len(cand) >= 2 and vis_gap_ms > 0.0:
                            eff_deadline = min(vis_cap_dl, last_vis_arrival + vis_gap_ms / 1000.0)
                        elif len(cand) >= 2:
                            eff_deadline = started
                        else:
                            eff_deadline = vis_cap_dl
                        vis_hold_active = eff_deadline > now
                    else:
                        eff_deadline = started
                elif (cold_conc_on or has_swarm_cluster_wait) and (has_strict_cold or has_burst_cold):
                    free_slots = sum(1 for b in range(self.batch) if not self.slot_busy[b])
                    eff_cold_cap_w = max(cold_cap, 24 if has_swarm_cluster_wait else 0)
                    cold_target = min(eff_cold_cap_w, max(2, free_slots)) if free_slots > 0 else eff_cold_cap_w
                    if has_swarm_cluster_wait:
                        burst_cold_tokens = sum(
                            swarm_plan_wait["eff_delta"].get(id(t), t.plen) for t in burst_cold
                        )
                        if mixed_swarm_cap_on and active_decode > 0:
                            swarm_wait_cap = _badmit_swarm_mixed_budget() or mixed_cold_budget_base
                            eff_cold_budget_w = min(eff_cold_budget, swarm_wait_cap)
                        else:
                            eff_cold_budget_w = max(eff_cold_budget, min(131072, swarm_plan_wait["cluster_total_eff"] + 4096))
                    else:
                        burst_cold_tokens = sum(t.plen for t in burst_cold)
                        eff_cold_budget_w = eff_cold_budget
                    cold_full = (len(burst_cold) >= cold_target) or (burst_cold_tokens >= eff_cold_budget_w)
                    active_cold_burst = (
                        active_decode > 0
                        and has_burst_cold
                        and (not cold_full)
                        and cold_max_ms > 0.0
                        and (
                            len(burst_cold) >= 2
                            or pre_admit > 0
                            or recent >= 2
                            or self.waiting > len(cand)
                            or idle_waiters_now > 0
                        )
                    )
                    if (active_decode == 0 or active_cold_burst) and has_burst_cold and (not cold_full) and cold_max_ms > 0.0:
                        eff_max_ms = cold_max_ms if active_decode == 0 else min(cold_max_ms, float(max(batch_window_ms, 8)))
                        eff_init_ms = cold_init_ms if active_decode == 0 else min(cold_init_ms, eff_max_ms)
                        if len(burst_cold) > prev_cold_count:
                            if prev_cold_count > 0 or len(burst_cold) >= 2:
                                cold_stage2_armed = True
                            prev_cold_count = len(burst_cold)
                            last_cold_arrival = now
                        if cold_stage2_armed:
                            if cold_gap_ms > 0.0:
                                eff_deadline = min(
                                    started + eff_max_ms / 1000.0,
                                    last_cold_arrival + cold_gap_ms / 1000.0,
                                )
                            else:
                                eff_deadline = started
                        elif eff_init_ms > 0.0:
                            eff_deadline = started + min(eff_init_ms, eff_max_ms) / 1000.0
                        else:
                            eff_deadline = started
                        cold_hold_active = eff_deadline > started
                    else:
                        eff_deadline = started
                    if idle_waiters_now > 0 and idle_coalesce_ms > 0.0:
                        eff_deadline = max(eff_deadline, started + idle_coalesce_ms / 1000.0)
                elif (
                    slide_max_ms > 0.0 and cand and (pre_admit > 0 or len(cand) >= 2)
                    and all(t.plen <= batch_max_delta and not _is_heavy_turn(t, t.plen) for t in cand)
                ):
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
                    non_swarm_max_delta = (
                        min(ticket_max_delta, eff_cold_budget)
                        if (active_decode > 0 and not is_vision_cohort)
                        else ticket_max_delta
                    )
                    eligible_cand = [
                        t for t in cand
                        if (
                            has_swarm_cluster_wait
                            and id(t) in swarm_plan_wait["cluster_id"]
                            and (
                                not (mixed_swarm_cap_on and active_decode > 0)
                                or _est_ticket_delta(t) <= ticket_max_delta
                            )
                        )
                        or (
                            not (has_swarm_cluster_wait and id(t) in swarm_plan_wait["cluster_id"])
                            and _est_ticket_delta(t) <= non_swarm_max_delta
                        )
                    ]
                    lead_over_delta = lead is not None and lead in cand and lead not in eligible_cand
                    if not eligible_cand:
                        break
                    if lead_over_delta and len(eligible_cand) < 2:
                        break
                    if (
                        (not active_cold_burst)
                        and (not vis_hold_active)
                        and len(eligible_cand) < 2 and pre_admit == 0 and inflight_tok == 0
                        and vis_inflight == 0
                        and self.waiting <= len(cand) and idle_waiters_now == 0
                    ):
                        break
                if (
                    enough or now >= eff_deadline
                    or (lead is not None and lead.cancel.is_set())
                    or (
                        (not cold_hold_active) and (not vis_hold_active) and len(cand) < 2 and self.waiting == 0
                        and pre_admit == 0 and recent < 2 and idle_waiters_now == 0 and vis_inflight == 0
                    )
                ):
                    break
                self.slot_cv.wait(timeout=min(0.05, max(0.0005, eff_deadline - now)))
        now_sort = time.monotonic()
        swarm_plan = _plan_swarm_prefix_clusters(cand, contig_min_pfx) if contig_clone_on else None
        has_swarm_cluster = bool(swarm_plan and swarm_plan["leader_ids"])

        def _cohort_sort_key(t):
            arr = t.entry[1] if (getattr(t, "entry", None) and len(t.entry) > 1) else 0.0
            cont_cls = 0 if (cont_immunity_on and _entry_is_continuation(getattr(t, "entry", None))) else 1
            if cont_cls == 0:
                return (0, 0, 0, 0, arr)
            if has_swarm_cluster:
                cid = swarm_plan["cluster_id"].get(id(t))
                if cid is not None:
                    is_peer = 0 if (id(t) in swarm_plan["leader_ids"]) else 1
                    return (1, 1, cid, is_peer, arr)
                is_aged_inter = admit_max_wait > 0.0 and (now_sort - arr) >= admit_max_wait
                if is_aged_inter:
                    # aged interactive tickets jump ahead of unaged swarm clusters
                    # so interactive turns never starve behind repeated swarm waves.
                    return (1, 0, 0, 0, arr)
                return (1, 2, 0, 0, arr)
            if drr_aging_on:
                l_rem, hit = self._hrrn_lrem_and_hit(t.plen, t.prompt, t.cancel, session_id=t.session_id)
                p_len = len(t.prompt) if t.prompt is not None else int(t.plen or 0)
                return (
                    1,
                    *self._drr_hrrn_priority_key(
                        l_rem,
                        arr,
                        now_sort,
                        hit,
                        admit_max_wait,
                        drr_long_deficit,
                        admit_sf,
                        prompt_len=p_len,
                        force_long=_is_heavy_turn(t, l_rem),
                    ),
                )
            if hrrn_on:
                l_rem, hit = self._hrrn_lrem_and_hit(t.plen, t.prompt, t.cancel, session_id=t.session_id)
                return (1, *self._hrrn_priority_key(l_rem, arr, now_sort, hit))
            if admit_sf > 0:
                aged = admit_max_wait > 0 and (now_sort - arr) >= admit_max_wait
                is_long = 0 if (t.plen <= admit_sf or aged) else 1
                sub_plen = t.plen if (t.plen <= admit_sf and not aged) else 0
                sub_ctx = len(t.prompt) if sub_plen > 0 else 0
                return (1, is_long, sub_plen, sub_ctx, arr)
            return (1, arr)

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
        deferred_swarm_cids: set[int] = set()
        swarm_min_peer_eff = _swarm_cluster_min_peer_eff(swarm_plan, cand) if has_swarm_cluster else {}
        with self.slot_cv:
            # Re-filter `cand` against live non-cancelled waiting tickets after re-acquiring `slot_cv`
            # (prevents TOCTOU ValueError on `_admit_tickets.remove(t)` + permanent GPU slot leak).
            live_waiting_ids = {
                id(x) for x in self._admit_tickets if x.state == "waiting" and not x.cancel.is_set()
            }
            if any(id(t) not in live_waiting_ids for t in cand):
                cand = [t for t in cand if id(t) in live_waiting_ids]
                if contig_clone_on:
                    swarm_plan = _plan_swarm_prefix_clusters(cand, contig_min_pfx)
                    has_swarm_cluster = bool(swarm_plan and swarm_plan["leader_ids"])
                    swarm_min_peer_eff = _swarm_cluster_min_peer_eff(swarm_plan, cand) if has_swarm_cluster else {}
            active_decode_claim = (
                self._active_decode_slots()
                if (cold_conc_on or auto_width_on or swarm_clamp_on or mixed_swarm_cap_on)
                else 0
            )
            if has_swarm_cluster:
                swarm_max_slots = min(max(1, self.batch), 24)
                batch_max = max(batch_max, swarm_max_slots)
                cold_cap = max(cold_cap, swarm_max_slots)
                if not (mixed_swarm_cap_on and active_decode_claim > 0):
                    ticket_max_delta = max(ticket_max_delta, min(131072, swarm_plan["max_cluster_prompt"]))
                    cold_cohort_budget_cfg = max(
                        cold_cohort_budget_cfg,
                        min(131072, swarm_plan["cluster_total_eff"] + 4096),
                    )
            cold_cohort_budget = (
                cold_cohort_budget_cfg if active_decode_claim == 0 else min(cold_cohort_budget_cfg, mixed_cold_budget)
            )
            mixed_non_swarm_budget = cold_cohort_budget
            if has_swarm_cluster:
                if mixed_swarm_cap_on and active_decode_claim > 0:
                    swarm_mixed_cap = _badmit_swarm_mixed_budget() or mixed_cold_budget_base
                    cold_cohort_budget = min(cold_cohort_budget, swarm_mixed_cap)
                elif swarm_clamp_on and active_decode_claim > 0:
                    swarm_mixed_cap = _badmit_swarm_mixed_budget() or mixed_cold_budget_base
                    # clamp extra peer suffixes under active decode while preserving at
                    # least one `ContigSnapshotClone` multicast pair (`leader + shortest peer`) so
                    # the cluster NEVER drops to `len==1` and falls back to serial `BGEN`!
                    min_multicast_budget = _swarm_min_multicast_budget(swarm_plan, cand)
                    cold_cohort_budget = max(min(cold_cohort_budget, swarm_mixed_cap), min_multicast_budget)
                else:
                    cold_cohort_budget = max(
                        cold_cohort_budget,
                        min(131072, swarm_plan["cluster_total_eff"] + 4096),
                    )
            nvme_persist_on = self._engine_nvme_flag("STRATA_NVME_PERSIST", "0")
            steal_idle_on = _badmit_steal_idle_lease_on()
            fast_meta_on = _slot_held_fast_meta_on()
            cohort_group_bal_on = _badmit_cohort_group_balance_on()
            try:
                allow_steal_pass1 = os.environ.get("STRATA_STRICT_SESSION_LEASE") != "1"
            except Exception:
                allow_steal_pass1 = True

            def _try_claim_ticket(t, hyd: int, eff_hint: int, *, allow_steal_flag: bool, is_steal_pass: bool) -> bool:
                if t.cancel.is_set() or t.state != "waiting" or t not in self._admit_tickets:
                    return True
                active_before = (
                    self.session_leases.get_leased_slots()
                    if (is_steal_pass and hasattr(self, "session_leases") and self.session_leases is not None)
                    else None
                )
                is_ephem_t = bool(getattr(t.cancel, "_strata_ephemeral", False))
                eff_steal_flag = False if is_ephem_t else allow_steal_flag
                pick_kw: dict[str, Any] = {
                    "session_id": (None if is_ephem_t else t.session_id),
                    "allow_lease_steal": eff_steal_flag,
                    "allow_nvme_promote": False,
                    "l_rem": eff_hint,
                }
                if cohort_group_bal_on:
                    pick_kw["cohort_claimed_slots"] = chosen_slots
                slot = self.pick_slot(t.prompt, **pick_kw)
                if slot is None or slot in chosen_slots:
                    return False
                displaced_sid = ""
                if active_before is not None:
                    owner_sid = active_before.get(slot, "")
                    if owner_sid and owner_sid != (t.session_id or ""):
                        displaced_sid = owner_sid
                pfx = 0
                pfx_crc = 0
                if not displaced_sid and not is_vision_cohort:
                    h_ref = self.slot_held[slot]
                    if h_ref:
                        mv_p = None
                        mv_h = None
                        if fast_bin_pfx_on:
                            if t.prompt_arr is None:
                                t.prompt_arr = to_i32_array(t.prompt)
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
                                and prefix_eq_zero_copy(t.prompt, h_ref, hlen, mv_a=mv_p, mv_b=mv_h)
                            ):
                                pfx = hlen
                                pfx_crc = meta_s[2]
                        else:
                            hlen = len(h_ref)
                            if hlen <= len(t.prompt) and prefix_eq_zero_copy(t.prompt, h_ref, hlen, mv_a=mv_p, mv_b=mv_h):
                                pfx = hlen
                                pfx_crc = self._get_slot_held_crc(slot, h_ref)
                        if pfx == 0 and think_rewind_on:
                            turn_id = getattr(self, "TURN_ID", -1)
                            turn_k = meta_s[3] if meta_s is not None else (self._scan_last_turn_idx(h_ref, turn_id) if turn_id >= 0 else 0)
                            cand_tk = 0
                            if (
                                0 < turn_k < len(t.prompt)
                                and t.prompt[turn_k - 1] == h_ref[turn_k - 1]
                                and prefix_eq_zero_copy(t.prompt, h_ref, turn_k, mv_a=mv_p, mv_b=mv_h)
                            ):
                                cand_tk = turn_k
                            elif turn_id >= 0:
                                lcp = lcp_len_zero_copy(t.prompt, h_ref, mv_a=mv_p, mv_b=mv_h) if fast_bin_pfx_on else self._slot_agree(slot, t.prompt, {})
                                branch_min = max(1, int(getattr(self, "BRANCH_BOUNDARY_MIN", 256) or 0))
                                if branch_min <= lcp < len(t.prompt):
                                    earlier_tk = self._scan_last_turn_idx(
                                        h_ref, turn_id, start_floor=branch_min, fallback=0, end_ceil=min(lcp, len(h_ref) - 1)
                                    )
                                    if branch_min <= earlier_tk <= lcp and earlier_tk < len(t.prompt):
                                        cand_tk = earlier_tk
                            if cand_tk > 0:
                                pfx = cand_tk
                                pfx_crc = prefix_crc32_zero_copy(h_ref, cand_tk, mv=mv_h)
                if pfx == 0 and hyd > 0 and not is_vision_cohort:
                    if hyd < len(t.prompt):
                        exp_seq = int(getattr(t.cancel, "_strata_expected_seq", 0) or 0)
                        exp_crc = int(getattr(t.cancel, "_strata_expected_crc32", 0) or 0)
                        base_len_t = int(getattr(t.cancel, "_strata_base_len", 0) or 0)
                        base_crc_t = int(getattr(t.cancel, "_strata_base_crc32", 0) or 0)
                        if base_len_t > 0 and hyd == base_len_t and base_crc_t:
                            pfx = hyd
                            pfx_crc = base_crc_t
                        elif exp_seq > 0 and hyd == exp_seq and exp_crc:
                            mv_t = memoryview(t.prompt_arr) if (fast_bin_pfx_on and t.prompt_arr is not None) else None
                            actual_crc = prefix_crc32_zero_copy(t.prompt, hyd, mv=mv_t) if fast_bin_pfx_on else (zlib.crc32(array.array("i", t.prompt[:hyd]).tobytes()) & 0xFFFFFFFF)
                            if actual_crc == exp_crc:
                                pfx = hyd
                                pfx_crc = actual_crc
                    base_len_h = int(getattr(t.cancel, "_strata_base_len", 0) or 0)
                    if pfx == 0 and think_rewind_on and not (base_len_h > 0 and hyd == base_len_h):
                        exp_tk = int(getattr(t.cancel, "_strata_expected_turn_k", 0) or 0)
                        exp_tk_crc = int(getattr(t.cancel, "_strata_expected_turn_crc32", 0) or 0)
                        if 0 < exp_tk < len(t.prompt) and exp_tk <= hyd and exp_tk_crc:
                            mv_t = memoryview(t.prompt_arr) if (fast_bin_pfx_on and t.prompt_arr is not None) else None
                            tk_crc = prefix_crc32_zero_copy(t.prompt, exp_tk, mv=mv_t) if fast_bin_pfx_on else (zlib.crc32(array.array("i", t.prompt[:exp_tk]).tobytes()) & 0xFFFFFFFF)
                            if tk_crc == exp_tk_crc:
                                pfx = exp_tk
                                pfx_crc = tk_crc
                    if pfx == 0:
                        return True
                delta_t = len(t.prompt) - pfx
                if has_swarm_cluster and id(t) in swarm_plan["eff_delta"]:
                    delta_t = min(delta_t, swarm_plan["eff_delta"][id(t)])
                if delta_t > ticket_max_delta:
                    if (
                        mixed_swarm_cap_on
                        and active_decode_claim > 0
                        and has_swarm_cluster
                        and id(t) in swarm_plan["leader_ids"]
                    ):
                        l_cid = swarm_plan["cluster_id"].get(id(t))
                        if l_cid is not None:
                            deferred_swarm_cids.add(l_cid)
                    return True
                is_swarm_t = bool(has_swarm_cluster and id(t) in swarm_plan["cluster_id"])
                if (
                    active_decode_claim > 0
                    and not is_vision_cohort
                    and not is_swarm_t
                    and delta_t > mixed_non_swarm_budget
                ):
                    return True
                if is_vision_cohort and chosen:
                    if len(chosen) >= batch_max or (cohort_delta[0] + delta_t) > cold_cohort_budget_cfg:
                        deferred_tickets.add(t)
                        return True
                is_swarm_peer_t = bool(has_swarm_cluster and id(t) in swarm_plan["shared_lcp"])
                if is_swarm_peer_t and (swarm_clamp_on or mixed_swarm_cap_on) and active_decode_claim > 0 and chosen:
                    if len(chosen) >= batch_max or (cohort_delta[0] + delta_t) > cold_cohort_budget:
                        deferred_tickets.add(t)
                        return True
                if mixed_swarm_cap_on and active_decode_claim > 0 and not is_vision_cohort and chosen:
                    if len(chosen) >= batch_max or (cohort_delta[0] + delta_t) > cold_cohort_budget:
                        deferred_tickets.add(t)
                        return True
                if (cold_conc_on or auto_width_on) and not is_vision_cohort and not is_swarm_peer_t and chosen:
                    is_cold_t = delta_t > batch_max_delta
                    is_burst_cold_t = delta_t >= burst_min_tokens
                    if cold_conc_on and (not cohort_has_cold[0]) and is_cold_t:
                        deferred_tickets.add(t)
                        return True
                    if cold_conc_on and is_cold_t and cohort_cold_count[0] >= cold_cap:
                        deferred_tickets.add(t)
                        return True
                    if active_decode_claim > 0 and (cohort_delta[0] + delta_t) > cold_cohort_budget:
                        deferred_tickets.add(t)
                        return True
                    if cold_conc_on and (cohort_has_cold[0] or is_cold_t) and (cohort_delta[0] + delta_t) > cold_cohort_budget:
                        deferred_tickets.add(t)
                        return True
                    if (cohort_has_burst_cold[0] or is_burst_cold_t) and (
                        len(chosen) >= max(batch_max, cold_cap) or (cohort_delta[0] + delta_t) > cold_cohort_budget
                    ):
                        deferred_tickets.add(t)
                        return True
                    if admit_sf > 0 and (not cohort_has_cold[0]):
                        if cohort_short_led[0] and len(chosen) >= batch_max:
                            deferred_tickets.add(t)
                            return True
                        if not (cohort_has_burst_cold[0] and (not cohort_short_led[0]) and is_burst_cold_t):
                            heavy_cap = _badmit_heavy_max_delta()
                            max_delta = (
                                max(batch_max_delta, cold_cohort_budget)
                                if auto_width_on
                                else (
                                    max(batch_max_delta, heavy_cap)
                                    if (cohort_has_heavy[0] and heavy_cap > 0)
                                    else batch_max_delta
                                )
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
                if len(chosen) == 1 and delta_t < burst_min_tokens:
                    cohort_short_led[0] = True
                cohort_delta[0] += delta_t
                if cold_conc_on or auto_width_on:
                    if cold_conc_on and delta_t > batch_max_delta:
                        cohort_has_cold[0] = True
                        cohort_cold_count[0] += 1
                    if not is_vision_cohort and delta_t >= burst_min_tokens:
                        cohort_has_burst_cold[0] = True
                if delta_t > 512 and len(t.prompt) >= 32768:
                    cohort_has_heavy[0] = True
                if displaced_sid:
                    stolen_idle_leases.append((slot, displaced_sid))
                return True

            def _cohort_budget_exceeded(t_cand, eff_cand: int) -> bool:
                if not chosen:
                    return False
                if has_swarm_cluster and id(t_cand) in swarm_plan["shared_lcp"]:
                    if len(chosen) >= batch_max:
                        return True
                    return (cohort_delta[0] + eff_cand) > cold_cohort_budget
                if is_vision_cohort:
                    if len(chosen) >= batch_max:
                        return True
                    return (cohort_delta[0] + eff_cand) > cold_cohort_budget_cfg
                if cold_conc_on or auto_width_on:
                    is_cold_cand = eff_cand > batch_max_delta
                    is_burst_cold_cand = eff_cand >= burst_min_tokens
                    if cold_conc_on and (not cohort_has_cold[0]) and is_cold_cand:
                        return True
                    if cold_conc_on and is_cold_cand and cohort_cold_count[0] >= cold_cap:
                        return True
                    if active_decode_claim > 0 and (cohort_delta[0] + eff_cand) > cold_cohort_budget:
                        return True
                    if cold_conc_on and (cohort_has_cold[0] or is_cold_cand):
                        return (cohort_delta[0] + eff_cand) > cold_cohort_budget
                    if cohort_has_burst_cold[0] or is_burst_cold_cand:
                        if len(chosen) >= max(batch_max, cold_cap):
                            return True
                        if (cohort_delta[0] + eff_cand) > cold_cohort_budget:
                            return True
                if admit_sf <= 0:
                    return False
                if not cohort_has_heavy[0] and _is_heavy_turn(t_cand, eff_cand):
                    return True
                if (cold_conc_on or auto_width_on) and cohort_has_burst_cold[0] and (not cohort_short_led[0]) and eff_cand >= burst_min_tokens:
                    if len(chosen) >= max(batch_max, cold_cap):
                        return True
                    return (cohort_delta[0] + eff_cand) > cold_cohort_budget
                if (cold_conc_on or auto_width_on) and cohort_short_led[0] and len(chosen) >= batch_max:
                    return True
                heavy_cap = _badmit_heavy_max_delta()
                max_delta = (
                    max(batch_max_delta, cold_cohort_budget)
                    if auto_width_on
                    else (
                        max(batch_max_delta, heavy_cap)
                        if (cohort_has_heavy[0] and heavy_cap > 0)
                        else batch_max_delta
                    )
                )
                return (cohort_delta[0] + eff_cand) > max_delta

            cand_limit = (
                batch_max
                if is_vision_cohort
                else (
                    max(batch_max, cold_cap)
                    if ((cold_conc_on or auto_width_on) and any(burst_min_tokens <= t.plen <= ticket_max_delta for t in cand))
                    else batch_max
                )
            )
            for t in cand[cand_limit:]:
                if not t.cancel.is_set():
                    deferred_tickets.add(t)
            pass2_deferred: list[tuple[object, int, int]] = []
            for t in cand[:cand_limit]:
                t_swarm_cid = swarm_plan["cluster_id"].get(id(t)) if has_swarm_cluster else None
                if t_swarm_cid is not None and t_swarm_cid in deferred_swarm_cids:
                    deferred_tickets.add(t)
                    continue
                eff = self._estimate_uncached_len(t.prompt, session_id=t.session_id)
                if has_swarm_cluster and id(t) in swarm_plan["eff_delta"]:
                    eff = min(eff, swarm_plan["eff_delta"][id(t)])
                hyd = int(getattr(t.cancel, "_strata_nvme_hydrated_tokens", 0) or 0) if nvme_persist_on else 0
                if 0 < hyd < len(t.prompt):
                    eff = min(eff, max(1, len(t.prompt) - hyd))
                if eff > ticket_max_delta and (not (has_swarm_cluster and id(t) in swarm_plan["cluster_id"])) and len(t.prompt) > ticket_max_delta:
                    continue
                if (
                    active_decode_claim > 0
                    and not is_vision_cohort
                    and t_swarm_cid is None
                    and eff > mixed_non_swarm_budget
                ):
                    continue
                if (
                    mixed_swarm_cap_on
                    and active_decode_claim > 0
                    and t_swarm_cid is not None
                    and id(t) in swarm_plan["leader_ids"]
                    and (eff > ticket_max_delta or eff > cold_cohort_budget)
                ):
                    # Under active decode, an oversized swarm leader (> ticket_max_delta or > mixed_cold_budget)
                    # defers its peer suffixes and routes cleanly via serial fallback into concurrent BGEN
                    # without starving >32K prompts or letting peers mis-charge suffix-only deltas.
                    deferred_swarm_cids.add(t_swarm_cid)
                    continue
                # If `chosen` already holds an earlier higher-priority ticket (e.g., aged interactive
                # or Pass-2 continuation) and a swarm leader + its shortest peer cannot both fit in
                # the remaining budget, defer the entire cluster intact so multicast is preserved!
                if (
                    t_swarm_cid is not None
                    and id(t) in swarm_plan["leader_ids"]
                    and chosen
                    and (
                        len(chosen) + 2 > batch_max
                        or (cohort_delta[0] + eff + swarm_min_peer_eff.get(t_swarm_cid, 0)) > cold_cohort_budget
                    )
                ):
                    deferred_swarm_cids.add(t_swarm_cid)
                    deferred_tickets.add(t)
                    continue
                if _cohort_budget_exceeded(t, eff):
                    if t_swarm_cid is not None and id(t) in swarm_plan["leader_ids"]:
                        deferred_swarm_cids.add(t_swarm_cid)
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
                    chosen_slots.discard(t.slot)
                    setattr(t.cancel, "_strata_slot", None)
                    t.slot = None
                    if t in self._admit_tickets:
                        self._admit_tickets.remove(t)
                    self._set_admit_outcome(t, "serial")
                    if getattr(t.cancel, "_strata_admit_ticket", None) is t:
                        t.cancel._strata_admit_ticket = None
                for t in list(self._admit_tickets):
                    if t in deferred_tickets and not t.cancel.is_set():
                        continue
                    if bool(getattr(t, "embeddings", None)) != is_vision_cohort and not t.cancel.is_set():
                        continue
                    if t in self._admit_tickets:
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
                gctrl = getattr(t.cancel, "_strata_grammar_ctrl", None)
                if gctrl is not None:
                    ggen = int(getattr(t.cancel, "_strata_grammar_req_gen", 0) or 0)
                    self.register_slot_grammar_ctrl(t.slot, ggen, gctrl)
                if is_vision_cohort:
                    head = f"BGBDI {t.slot} {t.max_new}{t.opts} emb={t.embeddings} pfx=0 pfx_hash=00000000"
                    src_arr = t.prompt_arr if t.prompt_arr is not None else (
                        t.prompt if (isinstance(t.prompt, array.array) and t.prompt.typecode == "i") else None
                    )
                    ids = memoryview(src_arr) if src_arr is not None else t.prompt
                else:
                    nvme_opts = self._nvme_ipc_opts(t.cancel, is_badmit=True, include_base_save=(t.pfx == 0))
                    head = f"BGBD {t.slot} {t.max_new}{t.opts}{nvme_opts} pfx={t.pfx} pfx_hash={t.held_crc:08x}"
                    src_arr = t.prompt_arr if t.prompt_arr is not None else (
                        t.prompt if (isinstance(t.prompt, array.array) and t.prompt.typecode == "i") else None
                    )
                    if src_arr is not None:
                        ids = memoryview(src_arr)[t.pfx:] if t.pfx else memoryview(src_arr)
                    else:
                        ids = t.prompt[t.pfx:] if t.pfx else t.prompt
                records.append((t.slot, head, ids))
                if t in self._admit_tickets:
                    self._admit_tickets.remove(t)
                t.state = "sent"
                self.slot_live[t.slot] = {
                    "slot": t.slot,
                    "request_id": getattr(t.cancel, "_strata_request_id", None),
                    "state": "reading",
                    "prompt_tokens": len(t.prompt),
                    "prompt_read": 0,
                    "generated": 0,
                    "started": time.time(),
                    "first_token": None,
                    "max_tokens": int(t.max_new) if t.max_new else None,
                }
                setattr(t.cancel, "_strata_held_count", len(t.prompt))
            for t in list(self._admit_tickets):
                if t in deferred_tickets and not t.cancel.is_set():
                    continue
                if bool(getattr(t, "embeddings", None)) != is_vision_cohort and not t.cancel.is_set():
                    continue
                if t in self._admit_tickets:
                    self._admit_tickets.remove(t)
                self._set_admit_outcome(t, "serial")
                if getattr(t.cancel, "_strata_admit_ticket", None) is t:
                    t.cancel._strata_admit_ticket = None
            if drr_aging_on and chosen:
                chosen_entries = {
                    id(t.entry) for t in chosen if getattr(t, "entry", None) is not None
                }
                rem_entries = [e for e in self.wait_lens if id(e) not in chosen_entries]
                for t in chosen:
                    if getattr(t, "entry", None) is not None:
                        self._record_admit_drr_deficit_locked(t.entry, queue_entries=rem_entries)
            self._schedule_and_wake_next_locked()
            self.slot_cv.notify_all()
        claim_ms = (time.monotonic() - claimed_at) * 1000.0
        for t in chosen:
            while not self.slot_q[t.slot].empty():
                self.slot_q[t.slot].get_nowait()
        sent_at = time.monotonic()
        self._send_batch_admit(records)
        send_ms = (time.monotonic() - sent_at) * 1000.0
        deferred_parks: list[tuple[str, list[int]]] = []
        with self.slot_cv:
            for t in chosen:
                if _tier2_delta_admit_on() and not getattr(t.cancel, "_strata_ephemeral", False):
                    prev_held = list(self.slot_held[t.slot]) if self.slot_held[t.slot] else []
                    dp = self._tier2_on_slot_overwrite(
                        t.slot,
                        prev_held,
                        getattr(t.cancel, "_strata_nvme_key", None) or t.session_id,
                        defer_park=True,
                    )
                    if dp is not None:
                        deferred_parks.append(dp)
                self._set_slot_held(t.slot, [])
        for pk_skey, pk_toks in deferred_parks:
            self._tier2_shadow_park(pk_skey, pk_toks)
        drained_at = time.monotonic()
        yield from self._drain_admit_outcomes(chosen, born, lines_q, ownership)
        drain_ms = (time.monotonic() - drained_at) * 1000.0
        note = (
            f"[strata batch admit] n={len(chosen)} slots={[t.slot for t in chosen]} "
            f"pfx={[t.pfx for t in chosen]} deltas={[len(t.prompt) - t.pfx for t in chosen]} "
            f"window_ms={window_ms:.2f} claim_ms={claim_ms:.2f} send_ms={send_ms:.2f} drain_ms={drain_ms:.2f}"
        )
        if getattr(self, "log", None) is not None:
            try:
                self.log.write(note + "\n")
                self.log.flush()
            except Exception:
                print(note, flush=True)
        else:
            print(note, flush=True)
        return lead.outcome == "cohort"

    def _take_control(
        self,
        cancel,
        plen: int,
        after_epoch: int | None = None,
        new: bool = False,
        prompt=None,
        arrival=None,
        max_new: int = 1,
        admit_opts: str = "",
        embeddings: str | None = None,
    ):
        cancel._strata_admit_ticket = None
        born = getattr(self, "gen", 0)
        cohort_claimed = False
        ticket = None
        lines_q = getattr(self, "lines", None)
        prep_guard = getattr(cancel, "_strata_prep_guard", None) if cancel is not None else None
        has_active_guard = isinstance(prep_guard, AdmissionPrepGuard) and prep_guard.active
        batch_admit = bool(server_ns.get("BATCH_ADMIT", False))
        batch_wake = bool(server_ns.get("BATCH_ADMIT_WAKE", False))
        batch_window_ms = int(server_ns.get("BATCH_ADMIT_WINDOW_MS", 12) or 12)
        batch_max_delta = int(server_ns.get("BATCH_ADMIT_MAX_DELTA", 2048) or 2048)
        admit_fifo = bool(server_ns.get("ADMIT_FIFO", False))
        admit_sf = _admit_short_first_eff()
        zero_wait_bypass = _badmit_zero_wait_bypass_on()
        piggyback_warm_on = _badmit_piggyback_warm_on()
        bypass_ticket_create = False
        warm_piggyback_fast = False
        use_fifo = admit_fifo
        fair_o1 = _sched_fair_max_cold_on() and not use_fifo
        idle_coalesce_ms = _badmit_idle_coalesce_ms()
        entry = None
        my_ev = None
        enqueued_early = False
        acquired_ctl = False
        parked = after_epoch is not None

        def _enqueue_entry_locked(now_enq: float) -> None:
            nonlocal entry, ticket, my_ev, enqueued_early
            arr_ts = now_enq if arrival is None else arrival
            if _admit_cont_immunity_on() and _cancel_is_continuation(cancel):
                arr_ts = _continuation_arrival(cancel, arr_ts)
            entry = [plen, arr_ts, new, prompt, cancel, after_epoch if parked else None]
            self.waiting += 1
            self.wait_lens.append(entry)
            if arrival is None or self.__dict__.get("_slot_waiters", {}).pop(cancel, None) is None:
                self.arrivals.append(entry[1])
            if use_fifo:
                fifo_q = self.__dict__.setdefault("_ctl_fifo_q", collections.deque())
                fifo_q.append(entry)
                my_ev = self._ctl_ev_map().setdefault(id(entry), threading.Event())
            if fair_o1:
                my_ev = self._sched_entry_meta(entry)["ev"]
            if (
                batch_admit and not admit_fifo and new and not bypass_ticket_create
                and prompt is not None and lines_q is not None
            ):
                ticket = AdmitTicket(
                    entry, cancel, list(prompt), plen, admit_opts,
                    getattr(cancel, "_strata_session_id", None), max_new, born,
                    embeddings=embeddings,
                )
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
            if not (idle_coalesce_ms > 0.0 and idle_ok and not (bypass_ticket_create and self.waiting == 0)):
                return idle_ok, False
            other_waiters = int(getattr(self, "_idle_coalesce_waiters", 0) or 0)
            if other_waiters > 0:
                self._idle_coalesce_gen = int(getattr(self, "_idle_coalesce_gen", 0) or 0) + 1
                _enqueue_entry_locked(_monotonic())
                self.slot_cv.notify_all()
                return False, False
            if self.ctl.locked():
                return idle_ok, False
            my_ic_gen = int(getattr(self, "_idle_coalesce_gen", 0) or 0)
            self._idle_coalesce_waiters = other_waiters + 1
            ic_clean_bypass = False
            try:
                ic_deadline = _monotonic() + idle_coalesce_ms / 1000.0
                while True:
                    rem = ic_deadline - _monotonic()
                    if rem <= 0.0 or cancel.is_set():
                        break
                    self.slot_cv.wait(timeout=rem)
                    if int(getattr(self, "_idle_coalesce_gen", 0) or 0) != my_ic_gen:
                        idle_ok = False
                        break
                    cur_raw_pre = getattr(self, "_pre_admit", 0) if batch_wake else 0
                    cur_other_pre = max(0, cur_raw_pre - own_pre)
                    cur_other_waiters = max(0, int(getattr(self, "_idle_coalesce_waiters", 0) or 0) - 1)
                    cur_inflight_tok = int(getattr(getattr(self, "_tok_proxy", None), "inflight_count", 0) or 0)
                    if (
                        self.waiting > 0 or cur_other_pre > 0 or cur_other_waiters > 0
                        or cur_inflight_tok > 0 or getattr(self, "_admit_tickets", None)
                    ):
                        idle_ok = False
                        break
                if cancel.is_set():
                    if has_active_guard:
                        prep_guard.release(under_slot_cv=True)
                    return False, True
                if idle_ok:
                    now_ic = _monotonic()
                    rec_ic = sum(1 for t in self.arrivals if now_ic - t <= batch_window_ms / 1000.0)
                    cur_raw_pre = getattr(self, "_pre_admit", 0) if batch_wake else 0
                    cur_other_pre = max(0, cur_raw_pre - own_pre)
                    cur_other_waiters = max(0, int(getattr(self, "_idle_coalesce_waiters", 0) or 0) - 1)
                    cur_inflight_tok = int(getattr(getattr(self, "_tok_proxy", None), "inflight_count", 0) or 0)
                    idle_ok = (
                        self.waiting == 0 and cur_other_pre == 0 and cur_other_waiters == 0 and cur_inflight_tok == 0
                        and (rec_ic < 2 or (zero_wait_bypass and not getattr(self, "_admit_tickets", None)))
                    )
                if not idle_ok:
                    _enqueue_entry_locked(_monotonic())
                ic_clean_bypass = bool(idle_ok)
                return idle_ok, False
            finally:
                rem_w = max(0, int(getattr(self, "_idle_coalesce_waiters", 0) or 0) - 1)
                self._idle_coalesce_waiters = rem_w
                if rem_w == 0 and not ic_clean_bypass:
                    self.slot_cv.notify_all()

        if batch_admit and not admit_fifo and new and prompt is not None and lines_q is not None:
            now = _monotonic()
            tok_proxy_tc = getattr(self, "_tok_proxy", None)
            inflight_tok_tc = int(getattr(tok_proxy_tc, "inflight_count", 0) or 0) if tok_proxy_tc is not None else 0
            if zero_wait_bypass or piggyback_warm_on:
                cold_on = _qwen4_badmit_conc_prefill_on()
                tmax_d = max(batch_max_delta, _qwen4_badmit_cold_max_delta()) if cold_on else batch_max_delta
                if embeddings:
                    tmax_d = max(tmax_d, 32768)
                eff_d = self._estimate_uncached_len(prompt, session_id=getattr(cancel, "_strata_session_id", None))
                hyd_d = int(getattr(cancel, "_strata_nvme_hydrated_tokens", 0) or 0)
                if 0 < hyd_d < len(prompt):
                    eff_d = min(eff_d, max(1, len(prompt) - hyd_d))
                if (
                    piggyback_warm_on
                    and getattr(self, "slot_read", False)
                    and "slot_read=1" in admit_opts
                    and "lora_scale=" not in admit_opts
                    and "logprobs=" not in admit_opts
                    and "pin=" not in admit_opts
                    and self._active_decode_slots() > 0
                    and 0 < eff_d <= _badmit_piggyback_max_delta()
                    and eff_d < len(prompt)
                ):
                    bypass_ticket_create = True
                    warm_piggyback_fast = True
                if zero_wait_bypass and not warm_piggyback_fast and eff_d > tmax_d and len(prompt) > tmax_d:
                    with self.slot_cv:
                        snap_wait = [
                            tk for tk in self._admit_tickets
                            if tk.state == "waiting" and not tk.cancel.is_set() and tk.prompt is not None
                        ]
                    elig_wait = 0
                    for tk in snap_wait:
                        tk_eff = self._estimate_uncached_len(tk.prompt, session_id=tk.session_id)
                        tk_hyd = int(getattr(tk.cancel, "_strata_nvme_hydrated_tokens", 0) or 0)
                        if 0 < tk_hyd < len(tk.prompt):
                            tk_eff = min(tk_eff, max(1, len(tk.prompt) - tk_hyd))
                        if tk_eff <= tmax_d:
                            elig_wait += 1
                            if elig_wait >= 2:
                                break
                    if elig_wait < 2:
                        bypass_ticket_create = True
            with self.slot_cv:
                recent = sum(1 for t in self.arrivals if now - t <= batch_window_ms / 1000.0)
                waiting = self.waiting
                raw_pre = getattr(self, "_pre_admit", 0) if batch_wake else 0
                own_pre = 1 if (batch_wake and has_active_guard) else 0
                other_pre = max(0, raw_pre - own_pre)
                idle_bypass = (
                    warm_piggyback_fast
                    or (
                        waiting == 0 and other_pre == 0 and inflight_tok_tc == 0
                        and (recent < 2 or (zero_wait_bypass and not self._admit_tickets))
                    )
                )
                if not warm_piggyback_fast:
                    idle_bypass, ic_cancelled = _wait_idle_coalesce_locked(own_pre, idle_bypass)
                    if ic_cancelled:
                        return False
                if (idle_bypass or (bypass_ticket_create and self.waiting == 0)) and self.ctl.acquire(blocking=False):
                    if has_active_guard:
                        prep_guard.release(under_slot_cv=True)
                    if cancel.is_set():
                        self.ctl.release()
                        return False
                    if not self.alive() and not getattr(self, "starting", False):
                        self.ctl.release()
                        raise EngineDied("the engine stopped while this request waited; it was not sent")
                    self.arrivals.append(_monotonic())
                    self.ctl_epoch += 1
                    self._schedule_and_wake_next_locked()
                    if not fair_o1 or self._admit_tickets:
                        self.slot_cv.notify_all()
                    return True

        if not enqueued_early:
            with self.slot_cv:
                _enqueue_entry_locked(_monotonic())
        beat = _monotonic()
        try:
            while True:
                seen_seq = None
                if ticket is not None and batch_wake:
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
                            if not fair_o1 or self._admit_tickets:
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
                        ownership = {"handed": False}
                        try:
                            yield from self._admit_cohort(ticket, born, lines_q, ownership)
                        finally:
                            if not ownership["handed"]:
                                self._release_control()
                        continue
                    else:
                        if batch_wake:
                            with self.slot_cv:
                                step = 0.25
                                deadline = getattr(cancel, "_strata_queue_deadline", None)
                                if deadline is not None:
                                    step = min(step, max(0.001, deadline - _monotonic()))
                                self.slot_cv.wait_for(
                                    lambda: (
                                        ticket.outcome is not None
                                        or getattr(self, "_ctl_seq", 0) != seen_seq
                                        or cancel.is_set()
                                        or (not self.alive() and not getattr(self, "starting", False))
                                    ),
                                    timeout=step,
                                )
                        else:
                            ticket.ready_ev.wait(timeout=0.25)
                        if cancel.is_set():
                            return False
                        if not self.alive() and not getattr(self, "starting", False):
                            raise EngineDied("the engine stopped while this request waited; it was not sent")
                        deadline = getattr(cancel, "_strata_queue_deadline", None)
                        if deadline is not None and _monotonic() >= deadline:
                            raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                        if _monotonic() - beat >= 10.0:
                            beat = _monotonic()
                            yield None
                        continue

                deadline = getattr(cancel, "_strata_queue_deadline", None)
                if deadline is not None and _monotonic() >= deadline:
                    raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                if not self.alive() and not getattr(self, "starting", False):
                    raise EngineDied("the engine stopped while this request waited; it was not sent")
                left = deadline - _monotonic() if deadline is not None else 0.5
                if use_fifo:
                    got = False
                    wait_s = None
                    with self.slot_cv:
                        locked_fn = getattr(self.ctl, "locked", None)
                        if self.__dict__.get("_ctl_owner") is not None and locked_fn is not None and not locked_fn():
                            self._ctl_owner = None
                        fifo_q = self.__dict__.setdefault("_ctl_fifo_q", collections.deque())
                        if self.__dict__.get("_ctl_owner") is entry:
                            if cancel.is_set():
                                return False
                            if not self.alive() and not getattr(self, "starting", False):
                                raise EngineDied("the engine stopped while this request waited; it was not sent")
                            if not self.alive():
                                # Engine is restarting: release transferred ownership so restart can proceed.
                                self._handoff_or_release_ctl_locked()
                                my_ev.clear()
                                wait_s = min(0.5, max(0.0, left))
                            elif deadline is not None and _monotonic() >= deadline:
                                raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                            else:
                                if new and _admit_vision_fair_quota() > 0:
                                    self._record_admit_vision_fairness_locked(entry, fifo_q)
                                elif new and _admit_drr_aging_on():
                                    self._record_admit_drr_deficit_locked(entry, fifo_q)
                                if entry in fifo_q:
                                    fifo_q.remove(entry)
                                if new and _admit_interleave_aged_on():
                                    self._record_admitted_aged_heavy(entry)
                                acquired_ctl = True
                                got = True
                        elif (
                            self.__dict__.get("_ctl_owner") is None
                            and self.alive()
                            and left > 0
                            and self._admit_next_fifo(fifo_q) is entry
                            and self.ctl.acquire(blocking=False)
                        ):
                            if cancel.is_set():
                                self.ctl.release()
                                return False
                            if deadline is not None and _monotonic() >= deadline:
                                self.ctl.release()
                                raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                            self._ctl_owner = entry
                            if new and _admit_vision_fair_quota() > 0:
                                self._record_admit_vision_fairness_locked(entry, fifo_q)
                            elif new and _admit_drr_aging_on():
                                self._record_admit_drr_deficit_locked(entry, fifo_q)
                            if entry in fifo_q:
                                fifo_q.remove(entry)
                            if new and _admit_interleave_aged_on():
                                self._record_admitted_aged_heavy(entry)
                            acquired_ctl = True
                            got = True
                        else:
                            if not self.alive() and not getattr(self, "starting", False):
                                self._wake_all_waiters_locked()
                                raise EngineDied("the engine stopped while this request waited; it was not sent")
                            if self.__dict__.get("_ctl_owner") is None and self._admit_next_fifo(fifo_q) is entry:
                                self.slot_cv.wait(timeout=min(0.5, max(0.0, left)))
                            else:
                                my_ev.clear()
                                now_w = time.monotonic()
                                beat_left = max(0.001, 10.0 - (now_w - beat))
                                cap_w = min(max(0.0, left), beat_left) if deadline is not None else beat_left
                                wait_s = min(0.5, cap_w)
                    if got:
                        break
                    if wait_s is not None and wait_s > 0.0:
                        my_ev.wait(timeout=wait_s)
                elif fair_o1:
                    order_active = (
                        admit_sf > 0
                        or _qwen4_sched_hrrn_lrem_on()
                        or _hrrn_affinity_on()
                        or _admit_vision_fair_quota() > 0
                        or _admit_drr_aging_on()
                        or _admit_cont_immunity_on()
                    )
                    got = False
                    wait_s = None
                    try_blocking = False
                    with self.slot_cv:
                        locked_fn = getattr(self.ctl, "locked", None)
                        if self.__dict__.get("_ctl_owner") is not None and locked_fn is not None and not locked_fn():
                            self._ctl_owner = None
                        if self.__dict__.get("_ctl_owner") is entry:
                            if cancel.is_set():
                                return False
                            if not self.alive() and not getattr(self, "starting", False):
                                raise EngineDied("the engine stopped while this request waited; it was not sent")
                            if not self.alive():
                                self._handoff_or_release_ctl_locked()
                                my_ev.clear()
                                now_w = time.monotonic()
                                beat_left = max(0.001, 10.0 - (now_w - beat))
                                cap_w = min(max(0.0, left), beat_left) if deadline is not None else beat_left
                                wait_s = self._next_starve_timeout_locked(entry, now_w, cap_w)
                            elif deadline is not None and _monotonic() >= deadline:
                                raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                            else:
                                if new and order_active and _admit_interleave_aged_on():
                                    self._record_admitted_aged_heavy(entry)
                                if new and _admit_vision_fair_quota() > 0:
                                    self._record_admit_vision_fairness_locked(entry)
                                elif new and _admit_drr_aging_on():
                                    self._record_admit_drr_deficit_locked(entry)
                                acquired_ctl = True
                                got = True
                        else:
                            cur_next = self.__dict__.get("_sched_next_entry")
                            if cur_next is None or (cur_next not in self.wait_lens) or not self._entry_after_ok_locked(cur_next):
                                self._schedule_and_wake_next_locked()
                                cur_next = self.__dict__.get("_sched_next_entry")
                            after_ok = self._entry_after_ok_locked(entry)
                            if not new and after_epoch is not None:
                                turn = after_ok
                            else:
                                turn = after_ok and ((cur_next is entry) if (new and order_active) else (cur_next is entry or not order_active))
                            if (
                                turn
                                and self.alive()
                                and left > 0
                                and self.__dict__.get("_ctl_owner") is None
                                and self.ctl.acquire(blocking=False)
                            ):
                                if cancel.is_set():
                                    self.ctl.release()
                                    self._schedule_and_wake_next_locked()
                                    return False
                                if new and order_active and self._admit_next() is not entry:
                                    self.ctl.release()
                                    self._schedule_and_wake_next_locked()
                                    my_ev.clear()
                                    now_w = time.monotonic()
                                    beat_left = max(0.001, 10.0 - (now_w - beat))
                                    cap_w = min(max(0.0, left), beat_left) if deadline is not None else beat_left
                                    wait_s = self._next_starve_timeout_locked(entry, now_w, cap_w)
                                elif deadline is not None and time.monotonic() >= deadline:
                                    self.ctl.release()
                                    self._schedule_and_wake_next_locked()
                                    raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                                else:
                                    self._ctl_owner = entry
                                    if new and order_active and _admit_interleave_aged_on():
                                        self._record_admitted_aged_heavy(entry)
                                    if new and _admit_vision_fair_quota() > 0:
                                        self._record_admit_vision_fairness_locked(entry)
                                    elif new and _admit_drr_aging_on():
                                        self._record_admit_drr_deficit_locked(entry)
                                    acquired_ctl = True
                                    got = True
                            elif turn and self.alive() and left > 0 and self.__dict__.get("_ctl_owner") is None:
                                try_blocking = True
                            else:
                                if not self.alive() and not getattr(self, "starting", False):
                                    self._wake_all_waiters_locked()
                                    raise EngineDied("the engine stopped while this request waited; it was not sent")
                                my_ev.clear()
                                now_w = time.monotonic()
                                beat_left = max(0.001, 10.0 - (now_w - beat))
                                cap_w = min(max(0.0, left), beat_left) if deadline is not None else beat_left
                                wait_s = self._next_starve_timeout_locked(entry, now_w, cap_w)
                    if got:
                        break
                    if try_blocking and self.ctl.acquire(timeout=min(0.5, left)):
                        with self.slot_cv:
                            if cancel.is_set():
                                self.ctl.release()
                                self._schedule_and_wake_next_locked()
                                return False
                            if new and order_active and self._admit_next() is not entry:
                                self.ctl.release()
                                self._schedule_and_wake_next_locked()
                                continue
                            if not self.alive():
                                self.ctl.release()
                                self._schedule_and_wake_next_locked()
                                continue
                            if deadline is not None and time.monotonic() >= deadline:
                                self.ctl.release()
                                self._schedule_and_wake_next_locked()
                                raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                            self._ctl_owner = entry
                            if new and order_active and _admit_interleave_aged_on():
                                self._record_admitted_aged_heavy(entry)
                            if new and _admit_vision_fair_quota() > 0:
                                self._record_admit_vision_fairness_locked(entry)
                            elif new and _admit_drr_aging_on():
                                self._record_admit_drr_deficit_locked(entry)
                            acquired_ctl = True
                            break
                    if wait_s is not None and wait_s > 0.0:
                        woke = my_ev.wait(timeout=wait_s)
                        if not woke:
                            with self.slot_cv:
                                if not self.alive() and not getattr(self, "starting", False):
                                    self._wake_all_waiters_locked()
                                else:
                                    self._schedule_and_wake_next_locked()
                else:
                    order_active = (
                        admit_sf > 0
                        or _qwen4_sched_hrrn_lrem_on()
                        or _hrrn_affinity_on()
                        or _admit_vision_fair_quota() > 0
                        or _admit_drr_aging_on()
                        or _admit_cont_immunity_on()
                    )
                    with self.slot_cv:
                        turn = after_epoch is None or self.ctl_epoch > after_epoch or self.waiting <= 1
                        if turn and new and order_active:
                            turn = self._admit_next() is entry
                    if turn and left > 0 and self.ctl.acquire(timeout=min(0.5, left)):
                        if new and order_active:
                            with self.slot_cv:
                                first = self._admit_next() is entry
                            if not first:
                                self.ctl.release()
                                with self.slot_cv:
                                    self.slot_cv.notify_all()
                                continue
                        if self.alive():
                            if deadline is not None and _monotonic() >= deadline:
                                self.ctl.release()
                                raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                            if new and order_active and _admit_interleave_aged_on():
                                with self.slot_cv:
                                    self._record_admitted_aged_heavy(entry)
                            if new and _admit_vision_fair_quota() > 0:
                                with self.slot_cv:
                                    self._record_admit_vision_fairness_locked(entry)
                            elif new and _admit_drr_aging_on():
                                with self.slot_cv:
                                    self._record_admit_drr_deficit_locked(entry)
                            break
                        self.ctl.release()
                        turn = False
                    if not turn:
                        with self.slot_cv:
                            eligible = after_epoch is None or self.ctl_epoch > after_epoch or self.waiting <= 1
                            if eligible and new and order_active:
                                eligible = self._admit_next() is entry
                            if not eligible or not self.alive():
                                self.slot_cv.wait(timeout=min(0.5, max(0, left)))
                if cancel.is_set():
                    return False
                if _monotonic() - beat >= 10.0:
                    beat = _monotonic()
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
                if use_fifo:
                    self._ctl_ev_map().pop(id(entry), None)
                if fair_o1:
                    self._sched_meta_map().pop(id(entry), None)
                    if self.__dict__.get("_sched_next_entry") is entry:
                        self.__dict__["_sched_next_entry"] = None
                if not acquired_ctl and self.__dict__.get("_ctl_owner") is entry:
                    _handoff_or_release_ctl_locked(self)
                elif not self.alive() and not getattr(self, "starting", False):
                    _wake_all_waiters_locked(self)
                elif fair_o1:
                    if not acquired_ctl:
                        self._schedule_and_wake_next_locked()
                elif use_fifo:
                    if not acquired_ctl and self.__dict__.get("_ctl_owner") is None:
                        ev_map = self.__dict__.get("_ctl_ev_by_id") or {}
                        nxt = self._pick_live_fifo_handoff_locked(fifo_q, ev_map) if fifo_q else None
                        if nxt is not None and id(nxt) in ev_map:
                            ev_map[id(nxt)].set()
                elif (previous_waiting > 1 and self.waiting <= 1) or (new and (admit_sf > 0 or _qwen4_sched_hrrn_lrem_on() or _hrrn_affinity_on() or _admit_drr_aging_on() or _admit_cont_immunity_on())):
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
            if not self.alive() and not getattr(self, "starting", False):
                _wake_all_waiters_locked(self)
            elif use_fifo:
                pass
            elif fair_o1:
                if getattr(self, "_admit_tickets", None) or self.__dict__.get("_ctl_owner") is None:
                    self._schedule_and_wake_next_locked()
            else:
                self.slot_cv.notify_all()
        return True

    def _estimate_uncached_len(self, prompt: list[int], session_id: str | None = None) -> int:
        if os.environ.get("STRATA_DELTA_ADMIT", "1") == "0":
            return len(prompt)
        plen = len(prompt)
        if plen <= 1:
            return plen
        fast_meta_on = _slot_held_fast_meta_on()
        prompt_p64 = _tokens_prefix64_hash64(prompt) if fast_meta_on else 0

        def _fast_prefix_eq(h: list[int], k: int, h_p64: int) -> bool:
            if k <= 0 or k >= plen:
                return False
            if k < 64:
                return prefix_eq_zero_copy(prompt, h, k)
            if prompt_p64 != h_p64:
                return False
            return (
                prompt[k - 1] == h[k - 1]
                and prompt[k - 2] == h[k - 2]
                and prompt[k >> 1] == h[k >> 1]
                and prompt[(k * 3) >> 2] == h[(k * 3) >> 2]
            )

        def held_prefix(b: int) -> int:
            h = self.slot_held[b]
            if not h:
                return 0
            if fast_meta_on:
                len_h, h_p64, _crc, last_turn_idx = self._get_slot_held_meta(b, h)
                if _fast_prefix_eq(h, len_h, h_p64):
                    return len_h
                if _fast_prefix_eq(h, last_turn_idx, h_p64):
                    return last_turn_idx
                if _badmit_think_rewind_on() and getattr(self, "TURN_ID", -1) >= 0:
                    mv_h = self._get_slot_held_mv(b, h) if _fast_binary_prefix_on() else None
                    lcp = lcp_len_zero_copy(prompt, h, mv_b=mv_h) if _fast_binary_prefix_on() else self._slot_agree(b, prompt, {})
                    branch_min = max(1, int(getattr(self, "BRANCH_BOUNDARY_MIN", 256) or 0))
                    if branch_min <= lcp < plen:
                        ek = self._scan_last_turn_idx(h, self.TURN_ID, start_floor=branch_min, fallback=0, end_ceil=min(lcp, len(h) - 1))
                        if branch_min <= ek <= lcp and ek < plen:
                            return ek
                return 0
            if len(h) < plen and prefix_eq_zero_copy(prompt, h, len(h)):
                return len(h)
            k = len(h) - 1 - h[::-1].index(self.TURN_ID) if self.TURN_ID in h else 0
            if 0 < k < plen and prefix_eq_zero_copy(prompt, h, k):
                return k
            if _badmit_think_rewind_on() and getattr(self, "TURN_ID", -1) >= 0:
                mv_h = self._get_slot_held_mv(b, h) if _fast_binary_prefix_on() else None
                lcp = lcp_len_zero_copy(prompt, h, mv_b=mv_h) if _fast_binary_prefix_on() else self._slot_agree(b, prompt, {})
                branch_min = max(1, int(getattr(self, "BRANCH_BOUNDARY_MIN", 256) or 0))
                if branch_min <= lcp < plen:
                    ek = self._scan_last_turn_idx(h, self.TURN_ID, start_floor=branch_min, fallback=0, end_ceil=min(lcp, len(h) - 1))
                    if branch_min <= ek <= lcp and ek < plen:
                        return ek
            return 0

        with self.slot_cv:
            candidates = list(range(self.batch))
            if session_id and getattr(self, "session_leases", None) is not None:
                leased_b = self.session_leases.get_slot(session_id)
                if leased_b is not None and 0 <= leased_b < self.batch:
                    candidates = [leased_b]
            best_k = 0
            for b in candidates:
                k = held_prefix(b)
                if k > best_k:
                    best_k = k
        if _tier2_delta_admit_on() and session_id:
            tier2_k = self._tier2_shadow_lookup_lcp(session_id, prompt)
            if tier2_k > best_k:
                best_k = tier2_k
            leases = getattr(self, "session_leases", None)
            if leases is not None:
                tier, sdata = leases.get_session_tier(session_id)
                if tier == "ram" and sdata is not None:
                    tids = sdata.get("token_ids") if isinstance(sdata, dict) else getattr(sdata, "token_ids", None)
                    if tids:
                        if _fast_binary_prefix_on():
                            t_arr = sdata.get("token_ids_arr") if isinstance(sdata, dict) else getattr(sdata, "token_ids_arr", None)
                            mv_t = (
                                memoryview(t_arr)
                                if (isinstance(t_arr, array.array) and t_arr.typecode == "i" and len(t_arr) == len(tids))
                                else None
                            )
                            l2_k = lcp_len_zero_copy(prompt, tids, mv_b=mv_t)
                        else:
                            lim = min(plen, len(tids))
                            l2_k = 0
                            while l2_k < lim and prompt[l2_k] == tids[l2_k]:
                                l2_k += 1
                        l2_k = min(l2_k, plen - 1)
                        if l2_k > best_k:
                            best_k = l2_k
                    else:
                        held = int(
                            getattr(sdata, "held_count", 0)
                            or (sdata.get("held_count", 0) if isinstance(sdata, dict) else 0)
                        )
                        if 0 < held < plen and held > best_k:
                            best_k = held
        return max(1, plen - best_k)

    def _ticket_can_lead(self, ticket) -> bool:
        hrrn_on = _qwen4_sched_hrrn_lrem_on() or _hrrn_affinity_on()
        drr_on = _admit_drr_aging_on()
        cont_on = _admit_cont_immunity_on()
        admit_sf = _admit_short_first_eff()
        admit_max_wait = _admit_max_wait_s_eff()
        if not hrrn_on and not drr_on and not cont_on and admit_sf <= 0:
            return True
        with self.slot_cv:
            nxt = self._admit_next()
            if nxt is None or nxt is ticket.entry:
                return True
            if cont_on and _entry_is_continuation(nxt):
                if len(nxt) > 4 and getattr(nxt[4], "_strata_admit_ticket", None) is None:
                    return False
                return True
            if hrrn_on or drr_on:
                if len(nxt) > 4 and getattr(nxt[4], "_strata_admit_ticket", None) is None:
                    return False
                return True
            if (
                admit_sf > 0
                and nxt[0] <= admit_sf
                and nxt[0] < ticket.plen
                and (admit_max_wait <= 0 or (time.monotonic() - nxt[1]) < admit_max_wait)
                and len(nxt) > 4
                and getattr(nxt[4], "_strata_admit_ticket", None) is None
            ):
                return False
            return True

    @staticmethod
    def _entry_is_heavy(e) -> bool:
        admit_sf = _admit_short_first_eff()
        plen_e = e[0]
        if admit_sf > 0 and plen_e > admit_sf:
            return True
        prompt_e = e[3] if len(e) > 3 else None
        if prompt_e is not None:
            return plen_e > 512 and len(prompt_e) >= 32768
        return plen_e > 512

    @staticmethod
    def _merkle_affinity_lrem(entry) -> int:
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
        if not _admit_interleave_aged_on():
            return
        admit_max_wait = float(server_ns.get("ADMIT_MAX_WAIT_S", 0.0) or 0.0)
        if _qwen4_sched_hrrn_lrem_on():
            l_rem_entry = self._hrrn_lrem_and_hit(
                entry[0], entry[3] if len(entry) > 3 else None, entry[4] if len(entry) > 4 else None
            )[0]
            is_heavy_entry = self._entry_is_heavy(entry) or l_rem_entry >= 2048
        elif _hrrn_affinity_on():
            l_rem_entry = self._merkle_affinity_lrem(entry)
            is_heavy_entry = self._entry_is_heavy(entry) or l_rem_entry >= 2048
        else:
            is_heavy_entry = self._entry_is_heavy(entry)
        self._last_admitted_aged_heavy = (
            admit_max_wait > 0
            and (time.monotonic() - float(entry[1])) >= admit_max_wait
            and is_heavy_entry
        )

    def _record_admit_vision_fairness_locked(self, entry, queue_entries=None) -> None:
        self._record_admit_drr_deficit_locked(entry, queue_entries=queue_entries)
        if _entry_is_vision(entry):
            self._agx_short_since_vision = 0
            return
        q = self.wait_lens if queue_entries is None else queue_entries
        has_waiting_vision = any(
            e is not entry and len(e) > 2 and e[2] and _entry_is_vision(e)
            for e in q
        )
        if has_waiting_vision:
            self._agx_short_since_vision = int(getattr(self, "_agx_short_since_vision", 0)) + 1
        else:
            self._agx_short_since_vision = 0

    def _admit_next(self):
        now = _monotonic()
        ordered = [e for e in self.wait_lens if len(e) > 2 and e[2]]
        sleeping = getattr(self, "_slot_waiters", None)
        if sleeping:
            assigned = [e for e in ordered if len(e) > 4 and getattr(e[4], "_strata_preslot", None) is not None]
            if assigned:
                return min(assigned, key=lambda e: e[1])
            ordered.extend(sleeping.values())
        if _sched_fair_max_cold_on():
            ordered = [e for e in ordered if self._entry_after_ok_locked(e)]
        if not ordered:
            return None
        if _admit_cont_immunity_on():
            cont_entries = [e for e in ordered if _entry_is_continuation(e)]
            if cont_entries:
                return min(cont_entries, key=lambda e: float(e[1]))
        vis_quota = _admit_vision_fair_quota()
        if vis_quota > 0:
            vis_entries = [e for e in ordered if _entry_is_vision(e)]
            if vis_entries and int(getattr(self, "_agx_short_since_vision", 0)) >= vis_quota:
                return min(vis_entries, key=lambda e: e[1])
        admit_sf = _admit_short_first_eff()
        admit_max_wait = _admit_max_wait_s_eff()
        if _admit_drr_aging_on() and not _sched_fair_max_cold_on():
            return min(ordered, key=lambda e: self._drr_entry_key(e, now))
        if _sched_fair_max_cold_on() and (_qwen4_sched_hrrn_lrem_on() or _hrrn_affinity_on()):
            hrrn_lrem_mode = _qwen4_sched_hrrn_lrem_on()
            mode = "hrrn_lrem" if hrrn_lrem_mode else "hrrn_affinity"
            max_cold = self._max_cold_prefills()
            cold_active = self._count_cold_active()

            def _cached_lrem(e) -> int:
                return self._cached_entry_lrem_and_hit(e, mode)[0]

            if cold_active >= max_cold:
                candidates = [e for e in ordered if _cached_lrem(e) < 2048]
                if not candidates:
                    return None
            else:
                candidates = ordered
            rescued = self._aged_starvation_pick(candidates, now, _cached_lrem)
            if rescued is not None:
                return rescued
            if hrrn_lrem_mode:
                return min(
                    candidates,
                    key=lambda e: (
                        self._entry_priority_rank(e),
                        *self._hrrn_priority_key(self._cached_entry_lrem_and_hit(e, mode)[0], float(e[1]), now, self._cached_entry_lrem_and_hit(e, mode)[1]),
                    ),
                )
            return min(
                candidates,
                key=lambda e: (
                    0 if _cached_lrem(e) < 2048 else 1,
                    self._entry_priority_rank(e),
                    -((max(0.0, now - float(e[1])) + max(0.015, float(_cached_lrem(e)) / 35000.0)) / max(0.015, float(_cached_lrem(e)) / 35000.0)),
                    _cached_lrem(e),
                    float(e[1]),
                ),
            )
        if _qwen4_sched_hrrn_lrem_on():
            rescued = self._aged_starvation_pick(
                ordered, now,
                lambda e: self._hrrn_lrem_and_hit(e[0], e[3] if len(e) > 3 else None, e[4] if len(e) > 4 else None)[0],
            )
            if rescued is not None:
                return rescued
            return min(ordered, key=lambda e: self._hrrn_entry_key(e, now))
        return min(
            ordered,
            key=lambda e: (
                0 if e[0] <= admit_sf or now - e[1] >= admit_max_wait else 1,
                e[0] if (e[0] <= admit_sf and now - e[1] < admit_max_wait) else 0,
                e[1],
            ),
        )

    def _shorter_waiting_delta_agx(self, rem_tokens: int, pos_tokens: int = 0) -> bool:
        """True when a waiting request has uncached delta <= rem_tokens // 2 and can use a free/parked/preslot slot.
        When `STRATA_BGEN_BYIELD_COST_GATE=1`, filters to BADMIT/SLOT_READ-only short waiters
        (<=16384 on PP4 / <=8192 on PP2, never BGEN->BGEN ping-pong) plus a net-gain cost gate
        against yield overhead while keeping the starvation fallback intact."""
        if rem_tokens <= 0:
            return False
        cost_gate_on = _bgen_byield_cost_gate_on()
        waiter_cap = 16384 if int(getattr(self, "slot_groups", 1) or 1) >= 4 else 8192
        yield_cost_toks = 2048 + max(0, int(pos_tokens)) // 16
        admit_max_wait = _admit_max_wait_s_eff() if cost_gate_on else 0.0
        now = time.monotonic() if cost_gate_on else 0.0
        slot_read_on = bool(getattr(self, "slot_read", False)) if cost_gate_on else False
        with self.slot_cv:
            free = any(not b for b in self.slot_busy)
            for entry in self.wait_lens:
                if not entry:
                    continue
                length = int(entry[0])
                request = entry[4] if len(entry) > 4 else None
                parked = entry[5] if len(entry) > 5 else None
                if request is not None and request.is_set():
                    continue
                can_slot = (
                    free
                    or (parked is not None and parked is not False)
                    or (request is not None and getattr(request, "_strata_preslot", None) is not None)
                )
                if not can_slot or length < 0:
                    continue
                if not cost_gate_on:
                    if length * 2 <= rem_tokens:
                        return True
                    continue
                arr_ts = float(entry[1]) if len(entry) > 1 else now
                is_starving = admit_max_wait > 0.0 and (now - arr_ts) >= admit_max_wait
                if is_starving:
                    if length * 2 <= rem_tokens:
                        return True
                    continue
                is_new = bool(entry[2]) if len(entry) > 2 else True
                if not is_new or (parked is not None and parked is not False):
                    continue
                if length > waiter_cap:
                    continue
                ticket = getattr(request, "_strata_admit_ticket", None) if request is not None else None
                has_badmit_ticket = ticket is not None and getattr(ticket, "outcome", None) is None
                if not (has_badmit_ticket or slot_read_on):
                    continue
                if rem_tokens >= length * 2 + yield_cost_toks:
                    return True
            return False

    orig_pick_slot = getattr(StrataEngine, "pick_slot", None)

    def _agx_pick_slot(
        self,
        prompt: list[int],
        patience_until: float | None = None,
        *,
        session_id: str | None = None,
        allow_lease_steal: bool = True,
        allow_nvme_promote: bool = True,
        l_rem: int | None = None,
        cohort_claimed_slots: set[int] | None = None,
        cancel: threading.Event | None = None,
    ) -> int | None:
        if patience_until is not None and time.monotonic() < patience_until:
            _wait_own = bool(getattr(self, "inkling_engine", False))
            if not _wait_own:
                from serve.agx.reasoning_loop_breaker import loop_breaker_enabled as _lb_on
                _wait_own = _lb_on()
            if _wait_own:
                sps = getattr(self, "slot_prompt", None)
                if sps is not None:
                    for b in range(min(self.batch, len(sps))):
                        sp = sps[b]
                        if self.slot_busy[b] and sp and len(prompt) > len(sp) and prefix_eq_zero_copy(prompt, sp, len(sp)):
                            return None
        if hasattr(self, "session_leases") and self.session_leases is not None:
            if self.session_leases.cleanup_expired() and _sched_fair_max_cold_on():
                self._bump_sched_cache_epoch(wake=True)
        releasing = getattr(self, "slot_releasing", None) or ()
        cohort_bal_on = cohort_claimed_slots is not None and _badmit_cohort_group_balance_on()
        free = [
            b for b in self.slot_order
            if not self.slot_busy[b]
            and b not in releasing
            and not (cohort_bal_on and b in cohort_claimed_slots)
        ]
        if not free:
            return None
        slot_group = getattr(self, "slot_group", None) or [0] * self.batch
        busy_in = {}
        for b in range(self.batch):
            if self.slot_busy[b] or b in releasing or (cohort_bal_on and b in cohort_claimed_slots):
                busy_in[slot_group[b]] = busy_in.get(slot_group[b], 0) + 1
        ram_held_est = 0
        if session_id and hasattr(self, "session_leases") and self.session_leases is not None:
            leased_b = self.session_leases.get_slot(session_id)
            if leased_b is not None and leased_b in free:
                return leased_b
            tier, sdata = self.session_leases.get_session_tier(session_id)
            if tier == "nvme" and allow_nvme_promote:
                active_leases = self.session_leases.get_leased_slots()
                unleased_free = [b for b in free if b not in active_leases or active_leases[b] == session_id]
                if not unleased_free and not allow_lease_steal:
                    return None
                nvme_pool = unleased_free if unleased_free else free
                candidate_slot = min(
                    nvme_pool,
                    key=lambda b: (busy_in.get(slot_group[b], 0) if self.slot_groups > 1 else 0, bool(self.slot_held[b]), self.slot_used[b]),
                )
                if cancel is not None and cancel.is_set():
                    return None
                cv = getattr(self, "slot_cv", None)
                held_cv = bool(cv is not None and hasattr(cv, "_is_owned") and cv._is_owned())
                promote_fn = self.session_leases.promote_from_nvme

                def _call_promote(staged_out: dict[str, Any] | None) -> bool:
                    kw: dict[str, Any] = {}
                    try:
                        params = inspect.signature(promote_fn).parameters
                        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                        if has_varkw or "cancel" in params:
                            kw["cancel"] = cancel
                        if staged_out is not None and (has_varkw or "staged_out" in params):
                            kw["staged_out"] = staged_out
                    except (TypeError, ValueError):
                        pass
                    return bool(promote_fn(session_id, candidate_slot, self, **kw))

                promoted = False
                if held_cv:
                    # Reserve `candidate_slot` on the current generation's slot tables and unlock
                    # `slot_cv` around potentially slow (up to 30s) NVMe hydration so other slots
                    # can admit/complete concurrently without ever clobbering a restarted generation.
                    # Stage hydrated metadata/tokens while unlocked; commit `slot_held`/`slot_used`
                    # and `session_leases.acquire()` ONLY after re-acquiring `slot_cv` and verifying
                    # `engine.gen == orig_gen` and `not cancel.is_set()`.
                    orig_gen = getattr(self, "gen", None)
                    orig_busy = self.slot_busy
                    orig_claims = getattr(self, "slot_claims", None)
                    orig_busy[candidate_slot] = True
                    if orig_claims is not None:
                        orig_claims.add(candidate_slot)
                    staged_nvme: dict[str, Any] = {}
                    saved_state = cv._release_save()
                    erred = False
                    try:
                        promoted = _call_promote(staged_nvme)
                    except BaseException:
                        erred = True
                        raise
                    finally:
                        cv._acquire_restore(saved_state)
                        if candidate_slot < len(orig_busy):
                            orig_busy[candidate_slot] = False
                        if orig_claims is not None:
                            orig_claims.discard(candidate_slot)
                        gen_changed = getattr(self, "gen", None) != orig_gen
                        cancelled = bool(cancel is not None and cancel.is_set())
                        if erred or gen_changed or cancelled:
                            cv.notify_all()
                    if getattr(self, "gen", None) != orig_gen:
                        return None
                    if cancel is not None and cancel.is_set():
                        return None
                    if promoted and staged_nvme:
                        commit_fn = getattr(self.session_leases, "commit_nvme_promotion", None)
                        if callable(commit_fn):
                            promoted = bool(commit_fn(staged_nvme, self))
                else:
                    promoted = _call_promote(None)
                    if cancel is not None and cancel.is_set():
                        return None
                if promoted and _sched_fair_max_cold_on():
                    self._bump_sched_cache_epoch(wake=True)
                return candidate_slot
            elif tier == "ram":
                ram_held_est = int(getattr(sdata, "held_count", 0) or (sdata.get("held_count", 0) if isinstance(sdata, dict) else 0))

        active_leases = self.session_leases.get_leased_slots() if hasattr(self, "session_leases") and self.session_leases is not None else {}
        unleased_free = [b for b in free if b not in active_leases or (session_id and active_leases[b] == session_id)]
        if not unleased_free and not allow_lease_steal:
            return None
        if not unleased_free and allow_lease_steal and _badmit_steal_idle_lease_on():
            reg = getattr(self, "session_leases", None)
            slot_last_acc = reg.get_leased_slots_last_accessed() if reg is not None else {}
            return min(
                free,
                key=lambda b: (
                    slot_last_acc.get(b, float(self.slot_used[b])),
                    busy_in.get(slot_group[b], 0) if self.slot_groups > 1 else 0,
                    float(self.slot_used[b]),
                    self.slot_order.index(b) if b in self.slot_order else b,
                ),
            )
        pool = unleased_free if unleased_free else free
        pp4_balance_key = None
        pp4_group_rank = None
        pp4_total_busy_on = _pp4_group_total_busy_on()
        if (_qwen4_pp4_group_balance_on() or pp4_total_busy_on or cohort_bal_on) and self.slot_groups > 1:
            decoding_in = {g: 0 for g in range(self.slot_groups)}
            prefilling_in = {g: 0 for g in range(self.slot_groups)}
            heavy_in = {g: 0 for g in range(self.slot_groups)}
            ctx_tok = {g: 0 for g in range(self.slot_groups)}
            slot_live = getattr(self, "slot_live", None) or []
            for b in range(self.batch):
                in_cohort_claimed = cohort_bal_on and b in cohort_claimed_slots
                if not self.slot_busy[b] and not in_cohort_claimed:
                    continue
                g = slot_group[b]
                live = slot_live[b] if b < len(slot_live) else None
                if (live is not None and live.get("state") == "decoding") or in_cohort_claimed:
                    decoding_in[g] = decoding_in.get(g, 0) + 1
                    if live is not None:
                        slot_ctx = int(live.get("prompt_tokens", 0) or 0) + int(live.get("generated", 0) or 0)
                        ctx_tok[g] = ctx_tok.get(g, 0) + slot_ctx
                        if slot_ctx >= 32768:
                            heavy_in[g] = heavy_in.get(g, 0) + 1
                else:
                    prefilling_in[g] = prefilling_in.get(g, 0) + 1
                    if live is not None:
                        slot_ctx = int(live.get("prompt_tokens", 0) or 0)
                        ctx_tok[g] = ctx_tok.get(g, 0) + slot_ctx
                        if slot_ctx >= 32768:
                            heavy_in[g] = heavy_in.get(g, 0) + 1
            if l_rem is not None:
                eff_l_rem = max(0, int(l_rem))
            else:
                agreed_est = {}
                best_pfx_est = max((self._slot_prefix(b, prompt, agreed_est) for b in pool if self.slot_held[b]), default=0)
                eff_l_rem = max(0, len(prompt) - max(best_pfx_est, ram_held_est))
            if pp4_total_busy_on:
                def pp4_group_rank(g: int):
                    return (
                        decoding_in.get(g, 0) + prefilling_in.get(g, 0),
                        heavy_in.get(g, 0),
                        ctx_tok.get(g, 0),
                    )
            elif eff_l_rem <= 2048:
                def pp4_group_rank(g: int):
                    return (1 if decoding_in.get(g, 0) > 0 else 0, decoding_in.get(g, 0), ctx_tok.get(g, 0), prefilling_in.get(g, 0))
            else:
                def pp4_group_rank(g: int):
                    return (decoding_in.get(g, 0), prefilling_in.get(g, 0), ctx_tok.get(g, 0))
            pp4_balance_key = lambda b: (
                pp4_group_rank(slot_group[b]),
                bool(self.slot_held[b]),
                self.slot_used[b],
                self.slot_order.index(b) if b in self.slot_order else b,
            )
        gs = getattr(self, "slot_gs", 0)
        if gs > 1:
            if pp4_balance_key is not None:
                return min(pool, key=pp4_balance_key)
            def fills_hole(b):
                g0 = b - b % gs
                return any(self.slot_busy[x] for x in range(b + 1, g0 + gs))
            return min(pool, key=lambda b: (not fills_hole(b), self.slot_order.index(b)))
        agreed = {}
        held_prefix = lambda b: self._slot_prefix(b, prompt, agreed)
        best = max(pool, key=held_prefix)
        keep0 = getattr(self, "inkling_engine", False) and self._keeps_slot0_chat() and any(b != 0 for b in pool)
        if self.drafter_in_slot_zero() and 0 in pool and not keep0 and (best == 0 or held_prefix(best) < self.SLOT0_PREFIX_MAX):
            return 0
        if held_prefix(best) >= (self.SLOT_PREFIX_MIN if self.slot_groups > 1 else 1):
            return best
        if pp4_balance_key is not None:
            return min(pool, key=pp4_balance_key)
        return min(
            pool,
            key=lambda b: (
                busy_in.get(slot_group[b], 0) if self.slot_groups > 1 else 0,
                bool(self.slot_held[b]),
                len(self.slot_held[b]) >= self.SIDE_REQUEST_MIN,
                self.slot_used[b],
            ),
        )

    if callable(orig_pick_slot):
        _agx_pick_slot = functools.wraps(orig_pick_slot)(_agx_pick_slot)

    orig_generate_batched = StrataEngine.generate_batched
    from serve.agx.lora_api import (
        needs_exclusive_lora_solo,
        strip_default_lora_scale_for_wire,
        vision_zero_drain_mode,
    )

    def _agx_generate_batched(self, ids, max_new, sampling, cancel, embeddings=None):
        """AGX generate_batched: delegates to upstream when AGX cohort/binary/NVMe flags and
        exclusive LoRA-swap solo serialization are off; otherwise runs full AGX path."""
        force_lora_solo = needs_exclusive_lora_solo(self, sampling, embeddings)
        use_agx = (
            bool(server_ns.get("BATCH_ADMIT", False))
            or bool(server_ns.get("ADMIT_FIFO", False))
            or os.environ.get("STRATA_BINARY_IPC", "0") == "1"
            or bin_token_ipc_enabled()
            or shm_token_ring_enabled()
            or getattr(self, "_shm_token_bridge", None) is not None
            or self._engine_nvme_flag("STRATA_NVME_PERSIST", "0")
            or _sched_fair_max_cold_on()
            or _qwen4_sched_hrrn_lrem_on()
            or _admit_cont_immunity_on()
            or _badmit_swarm_decode_clamp_on()
            or _badmit_mixed_swarm_cap_on()
            or _admit_drr_aging_on()
            or _qwen4_pp4_group_balance_on()
            or _pp4_group_total_busy_on()
            or _badmit_cohort_group_balance_on()
            or _bgen_byield_agx_on()
            or _admit_vision_fair_quota() > 0
            or _admit_cohort_auto_width_on()
            or _badmit_subcohort_stream_on()
            or _bgeni_binary_ipc_on()
            or _badmit_vision_pack_on()
            or getattr(self, "_shm_grammar_mask_pool", None) is not None
            or _agx_pred_shadow.burst_edit_enabled()
            or getattr(cancel, "_strata_admit_ticket", None) is not None
            or force_lora_solo
            or (bool(embeddings) and vision_zero_drain_mode() != "off")
        )
        if not use_agx:
            return (yield from orig_generate_batched(self, ids, max_new, sampling, cancel, embeddings=embeddings))

        if not self.alive():
            _release_prep_guard(cancel)
            raise EngineDied("the engine is unavailable; this request was not sent")
        try:
            self._pre_admit_nvme(list(ids), cancel)
        except BaseException:
            _release_prep_guard(cancel)
            raise
        session_id = None if getattr(cancel, "_strata_ephemeral", False) else getattr(cancel, "_strata_session_id", None)
        with self._stats_lock():
            self.progress, self.progress_ms, self.reused = None, 0, 0
        born = self.gen
        hold = (sampling or {}).get(HOLD_KEY)
        has_muse_images = bool(getattr(self, "muse_engine", False) and (sampling or {}).get("strata_hy4_images"))
        exclusive_solo = has_muse_images or force_lora_solo
        wire_sampling = {k: v for k, v in (sampling or {}).items() if k != HOLD_KEY}
        if not force_lora_solo:
            wire_sampling = strip_default_lora_scale_for_wire(self, wire_sampling, embeddings=embeddings)
        keys0 = self.sampling_keys(
            wire_sampling,
            hy4=getattr(self, "hy4_engine", False),
            inkling=getattr(self, "inkling_engine", False),
            ling32=getattr(self, "ling32_engine", False),
            nemochonk=getattr(self, "nemochonk_engine", False),
            muse=getattr(self, "muse_engine", False),
            split=getattr(self, "split_engine", False),
        )
        want_lp = top_logprobs(sampling or {}) is not None
        if want_lp:
            cancel._strata_lp_lines = LPLines(cancel)
        out: list[int] = []
        pending: list[int] = []
        pending_lines: list = []
        began, first_at = time.time(), None

        def arrived(t):
            nonlocal first_at
            if first_at is None:
                first_at = time.time()
            pending.append(t)

        prompt, left = list(ids), int(max_new)
        pictures = bool(getattr(self, "q4s", False) and (sampling or {}).get("strata_hy4_images"))

        def leg_keys() -> str:
            if isinstance(hold, tuple) and len(hold) == 2 and hold[0] > 0 and hold[1] >= 0 and hold[1] not in out:
                return keys0 + f" hold={max(1, hold[0] - len(out))}:{hold[1]}"
            return keys0

        orig_len = len(prompt)
        reused0 = None
        carry = {}
        yielded_legs = []
        if session_id:
            setattr(cancel, "_strata_session_id", session_id)
        eff_plen = self._estimate_uncached_len(prompt, session_id=session_id)
        hyd_init = int(getattr(cancel, "_strata_nvme_hydrated_tokens", 0) or 0)
        if 0 < hyd_init < len(prompt):
            eff_plen = min(eff_plen, max(1, len(prompt) - hyd_init))
        pred_wire = "" if (embeddings or pictures) else _agx_pred_shadow.format_pred_ids_wire(sampling)
        tool_wire = "" if (embeddings or pictures) else _agx_tool_shadow.format_tool_ids_wire(sampling)
        admit_opts = ""
        batch_admit = bool(server_ns.get("BATCH_ADMIT", False))
        coalesce_prefill = int(server_ns.get("COALESCE_PREFILL", 0) or 0)
        vision_pack_eligible = bool(
            batch_admit
            and embeddings
            and _badmit_vision_pack_on()
            and getattr(self, "info", {}).get("badmit_vision_pack") == 1
            and not want_lp
            and not pictures
            and not exclusive_solo
            and array.array("i").itemsize == 4
            and sys.byteorder == "little"
        )
        if batch_admit and not embeddings and not want_lp and not pictures and not exclusive_solo:
            admit_opts = (
                f"{leg_keys()}{self.pen_from_key(orig_len, len(prompt))}"
                f"{pred_wire}{tool_wire}"
                f"{' slot_read=1' if self.slot_read else ''}"
            )
        elif vision_pack_eligible:
            admit_opts = f"{leg_keys()}{self.pen_from_key(orig_len, len(prompt))}"
        try:
            setattr(cancel, "_agx_admit_is_vision", bool(embeddings or pictures))
        except (AttributeError, TypeError):
            pass
        now_admit = time.monotonic()
        need_arrival = (
            (server_ns.get("ADMIT_SHORT_FIRST", 0) or 0) > 0
            or _admit_vision_fair_quota() > 0
            or _admit_drr_aging_on()
            or _qwen4_sched_hrrn_lrem_on()
            or (_admit_cont_immunity_on() and _cancel_is_continuation(cancel))
        )
        eff_arrival = (
            _continuation_arrival(cancel, now_admit)
            if (_admit_cont_immunity_on() and _cancel_is_continuation(cancel))
            else (now_admit if need_arrival else None)
        )
        try:
            ok = yield from self._take_control(
                cancel,
                eff_plen,
                new=True,
                arrival=eff_arrival,
                prompt=(
                    prompt
                    if (
                        vision_pack_eligible
                        or ((coalesce_prefill > 1 or batch_admit) and not embeddings and not want_lp and not pictures and not exclusive_solo)
                    )
                    else None
                ),
                max_new=left,
                admit_opts=admit_opts,
                embeddings=(embeddings if vision_pack_eligible else None),
            )
        finally:
            try:
                setattr(cancel, "_agx_admit_is_vision", False)
            except (AttributeError, TypeError):
                pass
            _release_prep_guard(cancel)
        if not ok:
            self._release_preslot(cancel)
            return
        admit_ticket = getattr(cancel, "_strata_admit_ticket", None)
        cancel._strata_admit_ticket = None
        in_cohort = bool(admit_ticket is not None and admit_ticket.outcome == "cohort")
        skip_take = in_cohort
        holding = not in_cohort
        born = self.gen
        lines_q, sq = getattr(self, "lines", None), getattr(self, "slot_q", None)
        slot, gen0, reserved = None, None, None
        adm_from, delta_prev_len, delta_prev_crc, same = 0, 0, None, False
        if in_cohort:
            slot = admit_ticket.slot
        pre = getattr(cancel, "_strata_preslot", None)
        if pre is not None:
            slot, cancel._strata_preslot = pre, None
        phase = "none"
        stop_sent = False
        admission_pending, admission_before = False, None
        yields, solo_again, refused = 0, 0, 0
        slot_read_so_far = 0
        leg_start_read = 0
        resumed_from_yield = False
        solo_leg = None
        admit_wait, admit_since, admit_said = False, 0.0, False
        image_drain_held = False
        engine_stall_s = server_ns.get("ENGINE_STALL_S") or 0
        try:
            while True:
                eff_plen = self._estimate_uncached_len(prompt, session_id=session_id)
                if not holding and not skip_take:
                    ok = yield from self._take_control(cancel, eff_plen)
                    if not ok:
                        return
                    holding, born = True, self.gen
                    lines_q, sq = getattr(self, "lines", None), getattr(self, "slot_q", None)
                skip_take = False
                with self.slot_cv:
                    alone = not any(self.slot_busy) and self.waiting == 0
                if exclusive_solo:
                    # Drain all active batch slots while holding ctl + _image_draining so
                    # LoRA weight swaps (e.g. vision lora_scale=0.0 vs text 0.5) never race
                    # in-flight non-blocking decode/prefill kernels on shared GPU weights.
                    if not image_drain_held:
                        with self.slot_cv:
                            self._image_draining = getattr(self, "_image_draining", 0) + 1
                        image_drain_held = True
                    while True:
                        if cancel.is_set():
                            return
                        if self.gen != born or not self.alive():
                            raise EngineDied("the engine restarted while waiting for exclusive solo turn")
                        deadline = getattr(cancel, "_strata_queue_deadline", None)
                        if deadline is not None and time.monotonic() >= deadline:
                            raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                        with self.slot_cv:
                            if not any(self.slot_busy):
                                break
                            wait_t = min(1.0, max(0.0, deadline - time.monotonic())) if deadline is not None else 1.0
                            self.slot_cv.wait(timeout=wait_t)
                        yield None
                    solo = True
                else:
                    solo_allowed = (
                        os.environ.get("STRATA_PARALLEL_SOLO") != "0"
                        and (getattr(self, "env", None) or {}).get("STRATA_PARALLEL_SOLO") != "0"
                    )
                    session_has_lease = bool(
                        session_id and hasattr(self, "session_leases") and self.session_leases is not None
                        and self.session_leases.get_slot(session_id) is not None
                    )
                    solo = (
                        alone and left > 1 and solo_allowed and not session_id
                        and not session_has_lease and not (not embeddings and self._turn_in_slot(prompt))
                    )
                if solo:
                    pf = self.pen_from_key(orig_len, len(prompt))
                    nvme_opts = self._nvme_ipc_opts(cancel, is_badmit=False, include_base_save=True)
                    head = f"GENI {left}{leg_keys()}{pf}{nvme_opts} {embeddings}" if embeddings else f"GEN {left}{leg_keys()}{pf}{pred_wire}{tool_wire}"
                    self._last_done = None
                    bin_ids = select_bin_ids(prompt, cancel)
                    if not embeddings and (os.environ.get("STRATA_BINARY_IPC", "0") == "1" or bin_token_ipc_enabled()) and array.array("i").itemsize == 4:
                        self._send_bin(head.replace("GEN ", "GENB ", 1) + nvme_opts, bin_ids)
                    elif embeddings:
                        self._send(f"{head} {','.join(str(int(t)) for t in prompt)}")
                    else:
                        self._send(f"{head}{nvme_opts} {','.join(str(int(t)) for t in prompt)}")
                    phase = "solo"
                    self._ctl_mode, self._ctl_result, self._yielded = "solo", None, None
                    self._ctl_erred = False
                    for x in self._control(cancel, arrived, want_lp=want_lp, lines_q=lines_q):
                        while pending:
                            self._release_base_singleflight(self, cancel)
                            t = pending.pop(0)
                            out.append(t)
                            yield t
                        if x is None:
                            yield None
                    phase = "none"
                    self._release_base_singleflight(self, cancel)
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if self._done_finish() == "nonfinite":
                        raise EngineNonFinite("the engine's logits became non-finite (#879)")
                    finish = (self.last or {}).get("finish") if isinstance(self.last, dict) else None
                    left = int(max_new) - len(out)
                    if cancel.is_set() or left <= 0 or finish in ("stop", "length", "hold") or (out and out[-1] in self.batch_eos_ids):
                        return
                    if exclusive_solo:
                        return
                    if reused0 is None:
                        reused0 = (self.last or {}).get("reused")
                    carry_leg(carry, self.last)
                    prompt = list(ids) + out
                while True:
                    if slot is None:
                        pick_t0 = time.monotonic()
                        while True:
                            deadline = getattr(cancel, "_strata_queue_deadline", None)
                            if deadline is not None and time.monotonic() >= deadline:
                                raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                            strict_lease = os.environ.get("STRATA_STRICT_SESSION_LEASE") == "1"
                            is_ephem_slot = bool(getattr(cancel, "_strata_ephemeral", False))
                            allow_steal = False if is_ephem_slot else ((not strict_lease) or (admit_wait and (time.monotonic() - admit_since >= 0.05)))
                            patience = pick_t0 + self.OWN_SLOT_WAIT_S
                            with self.slot_cv:
                                if cancel.is_set():
                                    slot = None
                                    if admit_wait:
                                        admit_wait = False
                                        self.admitting = max(0, self.admitting - 1)
                                    self.slot_cv.notify_all()
                                    return
                                picked = self.pick_slot(
                                    prompt,
                                    session_id=session_id,
                                    allow_lease_steal=allow_steal,
                                    patience_until=patience,
                                    cancel=cancel,
                                )
                                if cancel.is_set():
                                    slot = None
                                    if admit_wait:
                                        admit_wait = False
                                        self.admitting = max(0, self.admitting - 1)
                                    self.slot_cv.notify_all()
                                    return
                                if picked is not None:
                                    self.slot_busy[picked] = True
                                    self.slot_claims.add(picked)
                                    slot = picked
                                    setattr(cancel, "_strata_slot", slot)
                                    if session_id:
                                        setattr(cancel, "_strata_session_id", session_id)
                                    if admit_wait:
                                        admit_wait = False
                                        self.admitting = max(0, self.admitting - 1)
                                    break
                                if not admit_wait:
                                    admit_wait, admit_since = True, time.monotonic()
                                    self.admitting += 1
                            if holding:
                                self._release_control()
                                holding = False
                            with self.slot_cv:
                                if self.pick_slot(prompt, session_id=session_id, allow_lease_steal=allow_steal, patience_until=patience, allow_nvme_promote=False) is None:
                                    if (engine_stall_s or 0) > 0 and time.monotonic() - admit_since >= engine_stall_s and not admit_said:
                                        admit_said = True
                                    self._reap_orphan_slots()
                                if self.pick_slot(prompt, session_id=session_id, allow_lease_steal=allow_steal, patience_until=patience, allow_nvme_promote=False) is None:
                                    wait_remaining = deadline - time.monotonic() if deadline is not None else 1.0
                                    self.slot_cv.wait(timeout=min(1.0, max(0, wait_remaining)))
                            if cancel.is_set():
                                return
                            if not holding:
                                ok = yield from self._take_control(cancel, self._estimate_uncached_len(prompt, session_id=session_id))
                                if not ok:
                                    return
                                holding, born = True, self.gen
                                lines_q, sq = getattr(self, "lines", None), getattr(self, "slot_q", None)
                    if not in_cohort:
                        while not sq[slot].empty():
                            sq[slot].get_nowait()
                        pf = self.pen_from_key(orig_len, len(prompt))
                        sr = " slot_read=1" if self.slot_read else ""
                        if (
                            _badmit_piggyback_warm_on()
                            and self.slot_read
                            and not embeddings
                            and not want_lp
                            and not pictures
                            and self._active_decode_slots() > 0
                            and 0 < eff_plen <= _badmit_piggyback_max_delta()
                            and eff_plen < len(prompt)
                            and "lora_scale=" not in leg_keys()
                        ):
                            sr = " slot_read=1 piggyback=1"
                        head = f"BGENI {slot} {left}{leg_keys()}{pf} {embeddings}" if embeddings else f"BGEN {slot} {left}{leg_keys()}{pf}{pred_wire}{tool_wire}{sr}"
                        live = {
                            "slot": slot, "request_id": getattr(cancel, "_strata_request_id", None),
                            "state": "reading", "prompt_tokens": len(prompt), "prompt_read": min(len(prompt), slot_read_so_far),
                            "generated": 0, "started": began, "first_token": None,
                            "max_tokens": int(max_new) if max_new else None,
                        }
                        self.slot_live[slot] = live
                        setattr(cancel, "_strata_held_count", len(prompt))
                        self._last_done = None
                        held_snap = list(self.slot_held[slot]) if self.slot_held[slot] else []
                        can_delta = (
                            not resumed_from_yield
                            and not embeddings
                            and os.environ.get("STRATA_BINARY_IPC", "0") == "1"
                            and os.environ.get("STRATA_IPC_DELTA", "0") == "1"
                            and array.array("i").itemsize == 4
                            and len(held_snap) > 0
                            and len(prompt) > len(held_snap)
                            and prefix_eq_zero_copy(prompt, held_snap, len(held_snap))
                        )
                        delta_prev_len, delta_prev_crc = 0, None
                        gctrl_serial = getattr(cancel, "_strata_grammar_ctrl", None)
                        if gctrl_serial is not None:
                            ggen_serial = int(getattr(cancel, "_strata_grammar_req_gen", 0) or 0)
                            self.register_slot_grammar_ctrl(slot, ggen_serial, gctrl_serial)
                        if can_delta:
                            h = self._get_slot_held_crc(slot, held_snap)
                            delta_prev_len, delta_prev_crc = len(held_snap), h
                            nvme_opts = self._nvme_ipc_opts(cancel, is_badmit=False, include_base_save=False, include_base_clone=False)
                            dhead = head.replace("BGEN ", "BGEND ", 1) + nvme_opts + f" pfx={len(held_snap)} pfx_hash={h:08x}"
                            dsrc = select_bin_ids(prompt, cancel)
                            delta_ids = memoryview(dsrc)[len(held_snap):] if (isinstance(dsrc, array.array) and dsrc.typecode == "i") else prompt[len(held_snap):]
                            self._send_bin(dhead, delta_ids)
                        elif not embeddings and (os.environ.get("STRATA_BINARY_IPC", "0") == "1" or bin_token_ipc_enabled()) and array.array("i").itemsize == 4:
                            nvme_opts = self._nvme_ipc_opts(cancel, is_badmit=False, include_base_save=True)
                            self._send_bin(head.replace("BGEN ", "BGENB ", 1) + nvme_opts, select_bin_ids(prompt, cancel))
                        elif (
                            embeddings
                            and _bgeni_binary_ipc_on()
                            and getattr(self, "info", {}).get("bgeni_bin") == 1
                            and array.array("i").itemsize == 4
                            and sys.byteorder == "little"
                        ):
                            self._send_bin(head.replace("BGENI ", "BGENIB ", 1), select_bin_ids(prompt, cancel))
                        elif embeddings:
                            self._send(f"{head} {','.join(str(int(t)) for t in prompt)}")
                        else:
                            nvme_opts = self._nvme_ipc_opts(cancel, is_badmit=False, include_base_save=True)
                            self._send(f"{head}{nvme_opts} {','.join(str(int(t)) for t in prompt)}")
                        if not resumed_from_yield and not getattr(cancel, "_strata_ephemeral", False):
                            self._tier2_on_slot_overwrite(slot, held_snap, getattr(cancel, "_strata_nvme_key", None) or session_id)
                        resumed_from_yield = False
                        self._set_slot_held(slot, [])
                        adm_from = len(out)
                        admission_pending, admission_before = True, self.last
                        phase = "admit"
                        self._ctl_mode, self._ctl_result, self._yielded = "batch", None, None
                        self._ctl_erred = False
                        asked = False
                        byield_on = _bgen_byield_agx_on()
                        byield_max = _bgen_byield_max_yields(len(prompt), getattr(self, "YIELDS_MAX", 2))
                        min_leg_read = _bgen_byield_min_read()
                        max_yield_read = _bgen_byield_max_read()
                        max_yield_pos = _bgen_byield_max_pos()
                        leg_seen_pp = False

                        def ask():
                            nonlocal asked
                            leg_delta = max(0, slot_read_so_far - leg_start_read)
                            rem_tokens = max(0, len(prompt) - slot_read_so_far)
                            if (
                                byield_on
                                and not asked
                                and not embeddings
                                and not cancel.is_set()
                                and self._supports_byield()
                                and yields < byield_max
                                and leg_delta >= min_leg_read
                                and (max_yield_read <= 0 or slot_read_so_far <= max_yield_read)
                                and (max_yield_pos <= 0 or slot_read_so_far <= max_yield_pos)
                                and self._shorter_waiting_delta_agx(rem_tokens, slot_read_so_far)
                            ):
                                self._send_for(born, f"BYIELD {slot}")
                                asked = True

                        def note_progress(done: int, total: int | None):
                            nonlocal slot_read_so_far, leg_start_read, leg_seen_pp
                            if live["state"] != "reading":
                                return
                            ptotal = len(prompt) if total is None else total
                            clamped = min(max(0, done), ptotal)
                            live["prompt_read"] = clamped
                            if total is None:
                                if self._yielded is None and not leg_seen_pp:
                                    slot_read_so_far = clamped
                                    leg_start_read = clamped
                                elif clamped > slot_read_so_far:
                                    slot_read_so_far = clamped
                            else:
                                leg_seen_pp = True
                                if clamped > slot_read_so_far:
                                    slot_read_so_far = clamped
                                if leg_start_read > slot_read_so_far:
                                    leg_start_read = slot_read_so_far
                            if total is None and clamped > 0 and (self.progress is None or clamped > self.progress[0]):
                                self.progress = (clamped, ptotal)

                        try:
                            for x in self._control(
                                cancel,
                                arrived,
                                on_quiet=ask,
                                want_lp=want_lp,
                                lines_q=lines_q,
                                on_progress=note_progress,
                            ):
                                while pending:
                                    t = pending.pop(0)
                                    out.append(t)
                                    yield t
                                if x is None:
                                    ask()
                                    yield None
                        except ValueError as e:
                            if can_delta and "BGEND_MISMATCH" in str(e):
                                self._ctl_erred = False
                                asked = False
                                leg_seen_pp = False
                                slot_read_so_far = leg_start_read
                                delta_prev_len, delta_prev_crc = 0, None
                                nvme_opts = self._nvme_ipc_opts(cancel, is_badmit=False, include_base_save=True)
                                self._send_bin(head.replace("BGEN ", "BGENB ", 1) + nvme_opts, select_bin_ids(prompt, cancel))
                                for x in self._control(
                                    cancel,
                                    arrived,
                                    on_quiet=ask,
                                    want_lp=want_lp,
                                    lines_q=lines_q,
                                    on_progress=note_progress,
                                ):
                                    while pending:
                                        t = pending.pop(0)
                                        out.append(t)
                                        yield t
                                    if x is None:
                                        ask()
                                        yield None
                            else:
                                raise
                        cont = bool(self._ctl_result and self._ctl_result[1])
                        admission_pending = cont
                        phase = "slot" if cont else "none"
                        while pending:
                            t = pending.pop(0)
                            out.append(t)
                            yield t
                        if not cont and self._done_finish() == "nonfinite":
                            raise EngineNonFinite("the engine's logits became non-finite (#879)")
                        if not cont:
                            self._raise_if_closed_under(self._done_finish(), cancel)
                        if (
                            byield_on
                            and not cont
                            and self._yielded is not None
                            and self._yielded[0] == slot
                            and not cancel.is_set()
                        ):
                            if isinstance(self.last, dict):
                                yielded_legs.append(dict(self.last))
                            yielded_q = min(len(prompt), max(0, int(self._yielded[1])))
                            slot_read_so_far = yielded_q
                            leg_start_read = yielded_q
                            self._set_slot_held(slot, list(prompt[:yielded_q]))
                            if self.slot_live[slot] is None:
                                self.slot_live[slot] = {
                                    "slot": slot,
                                    "request_id": getattr(cancel, "_strata_request_id", None),
                                    "state": "reading",
                                    "prompt_tokens": len(prompt),
                                    "prompt_read": slot_read_so_far,
                                    "generated": 0,
                                    "started": began,
                                    "first_token": None,
                                    "max_tokens": int(max_new) if max_new else None,
                                }
                            elif self.slot_live[slot].get("state") == "reading":
                                self.slot_live[slot]["prompt_read"] = slot_read_so_far
                            self._yielded = None
                            yields += 1
                            resumed_from_yield = True
                            cancel._strata_admit_ticket = None
                            with self._stats_lock():
                                self.progress, self.progress_ms = None, 0
                            with self.slot_cv:
                                epoch = self.ctl_epoch
                            self._release_control()
                            holding = False
                            ok = yield from self._take_control(
                                cancel,
                                max(1, len(prompt) - slot_read_so_far),
                                after_epoch=epoch,
                                new=False,
                            )
                            if not ok:
                                return
                            if self.gen != born:
                                holding = True
                                raise EngineDied("the engine restarted while this request waited for it; it was not completed")
                            holding = True
                            lines_q, sq = getattr(self, "lines", None), getattr(self, "slot_q", None)
                            continue
                        self._release_base_singleflight(self, cancel)
                        break
                    else:
                        delta_prev_len = admit_ticket.delta_prev_len
                        delta_prev_crc = admit_ticket.delta_prev_crc
                        adm_from = len(out)
                        admission_pending = True
                        phase = "slot"
                        if holding:
                            self._ctl_mode, self._ctl_result, self._yielded = "batch", (0, True), None
                            self._ctl_erred = False
                        cont = True
                        live = {
                            "slot": slot, "request_id": getattr(cancel, "_strata_request_id", None),
                            "state": "reading", "prompt_tokens": len(prompt), "prompt_read": 0,
                            "generated": 0, "started": time.time(), "first_token": None,
                            "max_tokens": int(max_new) if max_new else None,
                        }
                        self.slot_live[slot] = live
                        with self._stats_lock():
                            admission_before = self.last
                            if getattr(admit_ticket, "admit_done", None) is not None:
                                self.last = dict(admit_ticket.admit_done)
                        break
                if holding:
                    self._release_control()
                    holding = False
                if not cont:
                    return
                adm_tok = len(out) > adm_from
                live.update(
                    state="decoding" if adm_tok else "reading",
                    first_token=(first_at or time.time()) if adm_tok else None,
                    generated=len(out),
                )
                if adm_tok:
                    self._notify_slot_live_changed()
                gen0 = len(out) - 1 if adm_tok else len(out)
                pending_lines.clear()
                while True:
                    if pending_lines:
                        line = pending_lines.pop(0)
                    else:
                        try:
                            line = sq[slot].get(timeout=10.0)
                        except queue.Empty:
                            if self.gen != born:
                                phase = "none"
                                raise EngineDied("the engine restarted while this request was running; it was not completed")
                            if cancel.is_set() and not stop_sent:
                                self.clear_slot_grammar_ctrl(slot)
                                self._send_for(born, f"BSTOP {slot}")
                                stop_sent = True
                            yield None
                            continue
                    if line is None:
                        phase = "none"
                        raise self._engine_died()
                    if type(line) is int:
                        t = line
                        out.append(t)
                        live["generated"] = len(out)
                        if live["first_token"] is None:
                            live.update(state="decoding", first_token=first_at or time.time())
                            self._notify_slot_live_changed()
                        if cancel.is_set():
                            if not stop_sent:
                                self.clear_slot_grammar_ctrl(slot)
                                self._send_for(born, f"BSTOP {slot}")
                                stop_sent = True
                            continue
                        yield t
                        if cancel.is_set() and not stop_sent:
                            self.clear_slot_grammar_ctrl(slot)
                            self._send_for(born, f"BSTOP {slot}")
                            stop_sent = True
                    elif type(line) is tuple:
                        for t in line:
                            out.append(t)
                            live["generated"] = len(out)
                            if live["first_token"] is None:
                                live.update(state="decoding", first_token=first_at or time.time())
                                self._notify_slot_live_changed()
                            if cancel.is_set():
                                if not stop_sent:
                                    self.clear_slot_grammar_ctrl(slot)
                                    self._send_for(born, f"BSTOP {slot}")
                                    stop_sent = True
                                continue
                            yield t
                            if cancel.is_set() and not stop_sent:
                                self.clear_slot_grammar_ctrl(slot)
                                self._send_for(born, f"BSTOP {slot}")
                                stop_sent = True
                    elif line.startswith("BT "):
                        t = int(line.split()[2])
                        out.append(t)
                        live["generated"] = len(out)
                        if live["first_token"] is None:
                            live.update(state="decoding", first_token=first_at or time.time())
                            self._notify_slot_live_changed()
                        yield t
                        if cancel.is_set() and not stop_sent:
                            self.clear_slot_grammar_ctrl(slot)
                            self._send_for(born, f"BSTOP {slot}")
                            stop_sent = True
                    elif line.startswith("BDONE "):
                        self.clear_slot_grammar_ctrl(slot)
                        phase = "none"
                        f = line.split()
                        self._apply_bdone(f)
                        admission_pending = False
                        new_held = list(prompt) + out[gen0:-1] if len(out) > gen0 else []
                        self._set_slot_held(slot, new_held, prev_len=delta_prev_len, prev_crc=delta_prev_crc)
                        if f[3:4] == ["nonfinite"]:
                            self._set_slot_held(slot, [])
                            raise EngineNonFinite("the engine's logits became non-finite (#879)")
                        self._raise_if_closed_under(f[3] if len(f) > 3 else None, cancel)
                        return
        finally:
            self._release_base_singleflight(self, cancel, ok=False)
            cancel._strata_admit_ticket = None
            undrained = None
            try:
                if phase in ("solo", "admit") and (self.gen != born or not self.alive()):
                    phase = "none"
                if phase in ("solo", "admit") and self._ctl_erred:
                    phase = "none"
                if phase == "solo":
                    self._send_for(born, "STOP")
                    if self._drain_control("DONE", born=born, lines_q=lines_q) is None and self.gen == born and self.alive():
                        undrained = "DONE"
                elif phase == "admit":
                    if len(out) == adm_from:
                        self._send_for(born, "STOP")
                    line = self._drain_control("BADM", born=born, lines_q=lines_q)
                    if line and line.startswith("BADM "):
                        admission_pending = line.split()[2:3] == ["1"]
                    if line and line.startswith("BADM ") and line.split()[2:3] == ["1"]:
                        phase = "slot"
                    elif line is None and self.gen == born and self.alive():
                        undrained = "BADM"
            except EngineDied:
                pass
            handed = False
            if undrained is not None:
                self._quarantine_control(undrained, born, lines_q, slot if undrained == "BADM" else None, holding)
                holding, handed = False, True
            bdone_in = False
            bdone_nonfinite = False
            pending_bd = next((x for x in pending_lines if isinstance(x, str) and x.startswith("BDONE ")), None)
            pending_dead = any(x is None for x in pending_lines)
            same = self.gen == born
            if phase == "slot" and slot is not None and pending_bd is not None and same:
                f = pending_bd.split()
                self._apply_bdone(f)
                admission_pending = False
                bdone_in = True
                bdone_nonfinite = f[3:4] == ["nonfinite"]
            elif phase == "slot" and slot is not None and pending_dead:
                phase = "none"
            elif phase == "slot" and slot is not None and out and out[-1] in self.batch_eos_ids and self.gen == born:
                bd = self._bdone_after_eos(slot, q=sq[slot])
                if bd is not None:
                    self._apply_bdone(bd.split())
                    admission_pending = False
                    bdone_in = True
            with self._stats_lock():
                if admission_pending and isinstance(self.last, dict) and (self.last is not admission_before or carry):
                    self.last = {**self.last, "generated": None, "decode_ms": None}
                if reused0 is not None and isinstance(self.last, dict):
                    self.last = {**self.last, "reused": reused0}
                if carry and isinstance(self.last, dict):
                    self.last = add_carry(carry, self.last)
                if yielded_legs and isinstance(self.last, dict):
                    self.last = prefill_leg_stats(yielded_legs, self.last, len(ids))
            if image_drain_held:
                with self.slot_cv:
                    self._image_draining = max(0, getattr(self, "_image_draining", 0) - 1)
                    self.slot_cv.notify_all()
            if holding:
                self._release_control()
            if admit_wait:
                with self.slot_cv:
                    self.admitting = max(0, self.admitting - 1)
            busy, claims, held, used, live_slots = (
                self.slot_busy, self.slot_claims, self.slot_held, self.slot_used, self.slot_live,
            )
            same = self.gen == born
            if slot is not None and same and not handed and slot < len(busy):
                self.clear_slot_grammar_ctrl(slot)
                live_slots[slot] = None
                used[slot] = time.time()
                if phase == "slot" and bdone_in:
                    stream = list(prompt) + out[gen0:] if gen0 is not None and len(out) > gen0 else None
                    self._set_slot_held(slot, [] if bdone_nonfinite else (stream[:-1] if stream else []), prev_len=delta_prev_len, prev_crc=delta_prev_crc)
                    with self.slot_cv:
                        busy[slot] = False
                        claims.discard(slot)
                        self._schedule_and_wake_next_locked()
                        self.slot_cv.notify_all()
                elif phase == "slot" and self.alive():
                    self._set_slot_held(slot, [])
                    stream = list(prompt) + out[gen0:] if gen0 is not None and len(out) > gen0 else None
                    self._release_slot_when_done(slot, stream, born)
                else:
                    if yields > 0 or resumed_from_yield:
                        self._set_slot_held(slot, [])
                    with self.slot_cv:
                        busy[slot] = False
                        claims.discard(slot)
                        self._schedule_and_wake_next_locked()
                        self.slot_cv.notify_all()

    StrataEngine._stats_lock = _stats_lock
    StrataEngine._grammar_lock = _grammar_lock
    StrataEngine._grammar_map = _grammar_map
    StrataEngine.register_slot_grammar_ctrl = register_slot_grammar_ctrl
    StrataEngine.clear_slot_grammar_ctrl = clear_slot_grammar_ctrl
    StrataEngine.get_slot_grammar_ctrl = get_slot_grammar_ctrl
    StrataEngine._write_grammar_reply_locked = _write_grammar_reply_locked
    StrataEngine._handle_shm_grammar_line = _handle_shm_grammar_line
    StrataEngine._sched_meta_map = _sched_meta_map
    StrataEngine._sched_entry_meta = _sched_entry_meta
    StrataEngine._bump_sched_cache_epoch_locked = _bump_sched_cache_epoch_locked
    StrataEngine._bump_sched_cache_epoch = _bump_sched_cache_epoch
    StrataEngine._notify_slot_live_changed = _notify_slot_live_changed
    StrataEngine._max_cold_prefills = _max_cold_prefills
    StrataEngine._count_cold_active = _count_cold_active
    StrataEngine._entry_priority_rank = _entry_priority_rank
    StrataEngine._cached_entry_lrem_and_hit = _cached_entry_lrem_and_hit
    StrataEngine._entry_after_ok_locked = _entry_after_ok_locked
    StrataEngine._ctl_ev_map = _ctl_ev_map
    StrataEngine._wake_all_waiters_locked = _wake_all_waiters_locked
    StrataEngine._pick_live_fifo_handoff_locked = _pick_live_fifo_handoff_locked
    StrataEngine._schedule_and_wake_next_locked = _schedule_and_wake_next_locked
    StrataEngine._handoff_or_release_ctl_locked = _handoff_or_release_ctl_locked
    StrataEngine._next_starve_timeout_locked = _next_starve_timeout_locked
    StrataEngine._release_control = _release_control
    StrataEngine._hrrn_lrem_and_hit = _hrrn_lrem_and_hit
    StrataEngine._hrrn_priority_key = _hrrn_priority_key
    StrataEngine._hrrn_entry_key = _hrrn_entry_key
    StrataEngine._drr_hrrn_priority_key = _drr_hrrn_priority_key
    StrataEngine._drr_entry_key = _drr_entry_key
    StrataEngine._record_admit_drr_deficit_locked = _record_admit_drr_deficit_locked
    StrataEngine.get_packed_conveyor_stats = get_packed_conveyor_stats
    StrataEngine._aged_starvation_pick = _aged_starvation_pick
    StrataEngine._admit_next_fifo = _admit_next_fifo
    StrataEngine._set_admit_outcome = _set_admit_outcome
    StrataEngine._free_admit_slot = _free_admit_slot
    StrataEngine._send_batch_admit = _send_batch_admit
    StrataEngine._quarantine_admit_drain = _quarantine_admit_drain
    StrataEngine._drain_admit_outcomes = _drain_admit_outcomes
    StrataEngine._active_decode_slots = _active_decode_slots
    StrataEngine._admit_cohort = _admit_cohort
    StrataEngine._take_control = _take_control
    StrataEngine._estimate_uncached_len = _estimate_uncached_len
    StrataEngine._ticket_can_lead = _ticket_can_lead
    StrataEngine._entry_is_heavy = _entry_is_heavy
    StrataEngine._merkle_affinity_lrem = _merkle_affinity_lrem
    StrataEngine._record_admitted_aged_heavy = _record_admitted_aged_heavy
    StrataEngine._record_admit_vision_fairness_locked = _record_admit_vision_fairness_locked
    def _agx_shorter_waiting(self, plen: int) -> bool:
        """Give way to a prompt at most half as long that can use a slot.

        Honors numeric after_epoch=0 (parked=True) stored in entry[5] by _take_control.
        """
        with self.slot_cv:
            free = not all(self.slot_busy)
            return any(
                length * 2 <= plen
                and (
                    free
                    or (parked is not None and parked is not False)
                    or getattr(request, "_strata_preslot", None) is not None
                )
                for length, _, _, _, request, parked in self.wait_lens
            )

    StrataEngine._admit_next = _admit_next
    StrataEngine._shorter_waiting = _agx_shorter_waiting
    StrataEngine._shorter_waiting_delta_agx = _shorter_waiting_delta_agx
    StrataEngine.pick_slot = _agx_pick_slot
    StrataEngine.generate_batched = _agx_generate_batched
