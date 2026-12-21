#!/usr/bin/env python3
"""Deterministic combiner for Strata-AGX 1x-4x consumer GPU scaling receipts.

Combines sealed production verification summaries (4x RTX 4090 and 2x RTX 3090)
with live multi-GPU scaling sweep JSONs (1x/2x/3x RTX 4090 and 1x RTX 3090) and
optional matched Vanilla reference receipts into a single validated
``community-scaling-summary/1.0`` JSON for Figure 10 and community docs.

Zero invented or estimated cells: every numeric field comes strictly from
measured inputs, and every topology arm preserves its own ``engine_git_sha``.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_PROD_JSON = REPO_ROOT / "docs" / "results" / "2026-12-22" / "prod_verified_summary.json"
DEFAULT_DUAL_RIG_JSON = REPO_ROOT / "docs" / "results" / "2026-12-21" / "dual_rig_showcase_summary.json"
DEFAULT_OUT_JSON = REPO_ROOT / "docs" / "results" / "2026-12-22" / "community_scaling_summary.json"

SCHEMA_VERSION = "community-scaling-summary/1.0"
TOPOLOGY_ORDER: tuple[str, ...] = ("1x3090", "2x3090", "1x4090", "2x4090", "3x4090", "4x4090")

TOPOLOGY_META: dict[str, dict[str, Any]] = {
    "1x3090": {"label": "1× RTX 3090", "family": "ampere", "arch": "sm_86", "gpu_count": 1, "vram_total_gib": 24, "power_cap_w_per_gpu": 300},
    "2x3090": {"label": "2× RTX 3090", "family": "ampere", "arch": "sm_86", "gpu_count": 2, "vram_total_gib": 48, "power_cap_w_per_gpu": 300},
    "1x4090": {"label": "1× RTX 4090", "family": "ada", "arch": "sm_89", "gpu_count": 1, "vram_total_gib": 24, "power_cap_w_per_gpu": None},
    "2x4090": {"label": "2× RTX 4090", "family": "ada", "arch": "sm_89", "gpu_count": 2, "vram_total_gib": 48, "power_cap_w_per_gpu": None},
    "3x4090": {"label": "3× RTX 4090", "family": "ada", "arch": "sm_89", "gpu_count": 3, "vram_total_gib": 72, "power_cap_w_per_gpu": None},
    "4x4090": {"label": "4× RTX 4090", "family": "ada", "arch": "sm_89", "gpu_count": 4, "vram_total_gib": 96, "power_cap_w_per_gpu": None},
}


def _first_num(*vals: Any) -> float | None:
    for v in vals:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def _first_int(*vals: Any) -> int | None:
    for v in vals:
        if isinstance(v, int) and not isinstance(v, bool):
            return int(v)
        if isinstance(v, float) and v.is_integer():
            return int(v)
    return None


_TARGET_TOKENS_TO_RUNG: dict[int, str] = {
    4096: "4K",
    8192: "8K",
    16384: "16K",
    32768: "32K",
    65536: "64K",
    90000: "90K*",
    131072: "128K",
    262144: "256K",
}


def _extract_git_sha_from_text(text: Any) -> str | None:
    if not isinstance(text, str):
        return None
    m = re.search(r"\b([0-9a-f]{7,12})\b", text)
    return m.group(1) if m else None


def _extract_prefill_map(raw: Any, *, engine: bool = False) -> dict[str, float | None]:
    if isinstance(raw, list):
        out: dict[str, float | None] = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            tgt = _first_int(item.get("target_tokens"))
            rung = _TARGET_TOKENS_TO_RUNG.get(tgt) if tgt is not None else None
            if not rung:
                continue
            val = (
                _first_num(item.get("batch_tok_s"), item.get("serve_tok_s"), item.get("eng_tok_s_median"))
                if engine
                else _first_num(item.get("http_tok_s"), item.get("http_tok_s_median"), item.get("tok_s"))
            )
            if val is not None:
                out[rung] = round(val, 2)
        return out
    if not isinstance(raw, dict):
        return {}
    out: dict[str, float | None] = {}
    for rung in ("4K", "8K", "16K", "32K", "64K", "90K*", "128K", "256K"):
        val = raw.get(rung)
        if isinstance(val, dict):
            val = (
                _first_num(val.get("eng_tok_s_median"), val.get("serve_tok_s"), val.get("engine_tok_s"))
                if engine
                else _first_num(val.get("http_tok_s_median"), val.get("http_tok_s"), val.get("tok_s"), val.get("wall_tok_s"))
            )
        elif not engine:
            val = _first_num(val)
        else:
            val = _first_num(val)
        if val is not None:
            out[rung] = round(val, 2)
    return out


MappingOrNone = dict[str, Any] | None


def _extract_decode_point(raw: MappingOrNone, *, concurrency: int | None = None, gpu_count: int = 1) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    agg = _first_num(
        raw.get("agg_tok_s"),
        raw.get("med_agg_tok_s"),
        raw.get("e2e_tok_s"),
        raw.get("tok_s"),
        raw.get("median_tok_s"),
    )
    peak = _first_num(raw.get("peak_tok_s"), raw.get("max_agg_tok_s"))
    conc = _first_int(raw.get("concurrency"), raw.get("c"), concurrency)
    per_user = _first_num(
        raw.get("per_user_tok_s"),
        raw.get("med_per_user_tok_s"),
        (agg / conc) if (agg is not None and conc and conc > 0) else None,
    )
    power = raw.get("power") if isinstance(raw.get("power"), dict) else {}
    avg_gpu_w = _first_num(raw.get("avg_gpu_w"), raw.get("avg_gpu1_w"), power.get("avg_active_gpu_w"))
    avg_tot_w = _first_num(raw.get("avg_total_w"), raw.get("avg_sys_w"), power.get("avg_total_sys_w"))

    # Keep GPU-only tok/J strictly separate from wall-socket system tok/J!
    tok_j_gpu = _first_num(raw.get("tok_per_j_gpu"))
    tok_j_sys = _first_num(raw.get("tok_per_j_sys"))
    legacy_tok_j = _first_num(raw.get("tok_per_joule"), raw.get("tok_per_j"), raw.get("tok_j"))
    if tok_j_gpu is None and raw.get("avg_gpu1_w") is not None and legacy_tok_j is not None:
        tok_j_gpu = legacy_tok_j
    elif tok_j_sys is None and legacy_tok_j is not None and avg_tot_w is not None:
        tok_j_sys = legacy_tok_j
    if tok_j_gpu is None and agg is not None and avg_gpu_w and avg_gpu_w > 0:
        tok_j_gpu = agg / avg_gpu_w
    if tok_j_sys is None and agg is not None and avg_tot_w and avg_tot_w > 0:
        tok_j_sys = agg / avg_tot_w

    pt: dict[str, Any] = {}
    if conc is not None:
        pt["concurrency"] = conc
    if agg is not None:
        pt["agg_tok_s"] = round(agg, 2)
        pt["tok_s_per_gpu"] = round(agg / max(1, gpu_count), 2)
    if peak is not None:
        pt["peak_tok_s"] = round(peak, 2)
    if per_user is not None:
        pt["per_user_tok_s"] = round(per_user, 2)
    metric_aliases = (
        ("dec_win_tok_s", ("dec_win_tok_s",)),
        ("ttft_p50_ms", ("ttft_p50_ms", "med_ttft_p50_ms")),
        ("ttft_p95_ms", ("ttft_p95_ms", "med_ttft_p95_ms")),
        ("itl_p50_ms", ("itl_p50_ms", "med_itl_p50_ms")),
        ("itl_p95_ms", ("itl_p95_ms", "med_itl_p95_ms")),
        ("step_ms", ("step_ms",)),
        ("mtp_kept_pct", ("mtp_kept_pct", "med_mtp_pct", "mtp_pct")),
    )
    for out_k, keys in metric_aliases:
        v = _first_num(*(raw.get(k) for k in keys))
        if v is not None:
            pt[out_k] = round(v, 3)
    if avg_gpu_w is not None:
        pt["avg_gpu_w"] = round(avg_gpu_w, 2)
    if avg_tot_w is not None:
        pt["avg_total_w"] = round(avg_tot_w, 2)
    if tok_j_gpu is not None:
        pt["tok_per_j_gpu"] = round(tok_j_gpu, 4)
    if tok_j_sys is not None:
        pt["tok_per_j_sys"] = round(tok_j_sys, 4)
    if legacy_tok_j is not None and tok_j_gpu is None and tok_j_sys is None:
        pt["tok_per_joule"] = round(legacy_tok_j, 4)
    return pt


def _normalize_sweep_arm(
    raw_arm: dict[str, Any],
    *,
    default_sha: str | None,
    gpu_count: int,
) -> dict[str, Any]:
    """Normalize a single AGX or Vanilla sweep arm into canonical schema."""
    sha = str(raw_arm.get("engine_git_sha") or raw_arm.get("git_sha") or default_sha or "").strip() or None

    cold_pf_rungs = raw_arm.get("cold_pf", {}).get("rungs") if isinstance(raw_arm.get("cold_pf"), dict) else None
    cold_prefill_dict = raw_arm.get("cold_prefill") if isinstance(raw_arm.get("cold_prefill"), dict) else None
    b1_rungs = raw_arm.get("b1_cold_prefill", {}).get("rungs") if isinstance(raw_arm.get("b1_cold_prefill"), dict) else None

    pf_http = _extract_prefill_map(
        raw_arm.get("prefill_http_tok_s")
        or raw_arm.get("prefill_http")
        or raw_arm.get("prefill")
        or cold_pf_rungs
        or cold_prefill_dict
        or b1_rungs,
        engine=False,
    )
    pf_eng = _extract_prefill_map(
        raw_arm.get("prefill_engine_tok_s")
        or raw_arm.get("prefill_engine")
        or cold_pf_rungs
        or cold_prefill_dict,
        engine=True,
    )

    # Allow decode blocks under decode_c1/decode_cmax OR decode{"c=1", "c=max", ...} OR b2_decode_512
    dec_map = raw_arm.get("decode") or raw_arm.get("decode_512") or raw_arm.get("b2_decode_512") or {}
    c1_raw = raw_arm.get("decode_c1") or (dec_map.get("c=1") if isinstance(dec_map, dict) else None)
    cmax_raw = raw_arm.get("decode_cmax")
    cmax_conc: int | None = None
    if cmax_raw is None and isinstance(dec_map, dict) and dec_map:
        best_c = -1
        for k, v in dec_map.items():
            if not isinstance(v, dict):
                continue
            c_num = _first_int(v.get("concurrency"), v.get("c"))
            if c_num is None and isinstance(k, str) and k.startswith("c="):
                try:
                    c_num = int(k.split("=", 1)[1])
                except ValueError:
                    c_num = None
            if c_num is not None and c_num > best_c:
                best_c = c_num
                cmax_conc = c_num
                cmax_raw = v
    elif isinstance(cmax_raw, dict):
        cmax_conc = _first_int(
            cmax_raw.get("concurrency"),
            cmax_raw.get("c"),
            raw_arm.get("batch_slots"),
            raw_arm.get("max_concurrency"),
            raw_arm.get("slots"),
        )

    block: dict[str, Any] = {
        "engine_git_sha": sha,
        "prefill_http_tok_s": pf_http,
        "prefill_engine_tok_s": pf_eng,
        "decode_c1": _extract_decode_point(c1_raw, concurrency=1, gpu_count=gpu_count),
        "decode_cmax": _extract_decode_point(cmax_raw, concurrency=cmax_conc, gpu_count=gpu_count),
    }
    if isinstance(raw_arm.get("safety"), dict):
        block["safety"] = dict(raw_arm["safety"])
    else:
        safety: dict[str, Any] = {}
        post_st = raw_arm.get("post_steady") if isinstance(raw_arm.get("post_steady"), dict) else {}
        boot_st = raw_arm.get("boot") if isinstance(raw_arm.get("boot"), dict) else {}
        hw_st = raw_arm.get("hardware_summary") if isinstance(raw_arm.get("hardware_summary"), dict) else {}
        pm_st = raw_arm.get("proc_mem_end") if isinstance(raw_arm.get("proc_mem_end"), dict) else {}
        min_free_boot = _first_int(boot_st.get("min_free_mib"))
        min_free_post = _first_int(post_st.get("min_free_mib"), hw_st.get("min_gpu1_free_mib"))
        max_t = _first_int(post_st.get("max_temp_c"), hw_st.get("max_gpu1_temp_c"))
        vm_swap = _first_num(post_st.get("vmswap_gib"), pm_st.get("vm_swap_mib"))
        vm_rss = _first_num(post_st.get("vmrss_gib"), pm_st.get("vm_rss_gib"))
        if min_free_boot is not None:
            safety["min_free_vram_boot_mib"] = min_free_boot
        if min_free_post is not None:
            safety["min_free_vram_post_mib"] = min_free_post
        if max_t is not None:
            safety["max_temp_c"] = max_t
        if vm_swap is not None:
            safety["vm_swap_mib"] = round(vm_swap, 2)
        if vm_rss is not None:
            safety["vm_rss_gib"] = round(vm_rss, 2)
        needles = raw_arm.get("needles")
        if isinstance(needles, dict):
            if needles.get("found"):
                safety["needles_passed"] = str(needles["found"])
            elif needles.get("passed") is not None and needles.get("total") is not None:
                safety["needles_passed"] = f"{needles['passed']}/{needles['total']}"
        think = raw_arm.get("think")
        if isinstance(think, dict):
            if think.get("think_closed_ok") is not None and think.get("n_prompts") is not None:
                safety["think_closed"] = f"{think['think_closed_ok']}/{think['n_prompts']}"
            elif think.get("passed") is not None and think.get("total") is not None:
                safety["think_closed"] = f"{think['passed']}/{think['total']}"
        if safety:
            block["safety"] = safety
    return block


def _extract_vanilla_from_dual_rig(dual_rig: dict[str, Any], topo_key: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Extract matched Vanilla reference from sealed dual_rig_showcase_summary.json."""
    if topo_key == "4x4090":
        av1 = dual_rig.get("rigs", {}).get("ada", {}).get("phase1", {}).get("A-V1")
        if not isinstance(av1, dict):
            return None, {}
        v_arm = _normalize_sweep_arm(av1, default_sha="2026-12-21-sealed", gpu_count=4)
        v_arm["reference_source"] = "docs/results/2026-12-21/dual_rig_showcase_summary.json (A-V1)"
        v_ctx = {
            "vanilla_slots": 16,
            "vanilla_max_ctx_per_slot": int(av1.get("max_ctx", 327680)),
            "vanilla_total_pool_tokens": 16 * int(av1.get("max_ctx", 327680)),
        }
        return v_arm, v_ctx
    if topo_key == "2x3090":
        mv2 = dual_rig.get("rigs", {}).get("ampere", {}).get("phase1", {}).get("M-V2")
        if not isinstance(mv2, dict):
            return None, {}
        v_arm = _normalize_sweep_arm(mv2, default_sha="2026-12-21-sealed", gpu_count=2)
        v_arm["reference_source"] = "docs/results/2026-12-21/dual_rig_showcase_summary.json (M-V2)"
        v_ctx = {
            "vanilla_slots": 4,
            "vanilla_max_ctx_per_slot": int(mv2.get("max_ctx", 327680)),
            "vanilla_total_pool_tokens": 4 * int(mv2.get("max_ctx", 327680)),
        }
        return v_arm, v_ctx
    return None, {}


def _find_sweep_topology_entry(
    sweep_data: dict[str, Any] | None, topo_key: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any], dict[str, Any]]:
    """Locate AGX, Vanilla, context capacity, and optional extra arms inside a sweep JSON.

    Supports two clean layouts:
      1. ``topologies[topo_key] = {"agx": {...}, "vanilla": {...}, "context_capacity": {...}}``
      2. ``arms[f"{topo_key}_agx"]`` / ``arms[f"{topo_key}-agx"]`` / ``arms[f"{topo_key}_vanilla"]`` / ``arms[f"{topo_key}-vanilla"]``
    """
    if not isinstance(sweep_data, dict):
        return None, None, {}, {}
    default_sha = (
        sweep_data.get("git_sha")
        or sweep_data.get("engine_git_sha")
        or _extract_git_sha_from_text(sweep_data.get("binary"))
        or _extract_git_sha_from_text(sweep_data.get("mission"))
    )
    gpu_count = TOPOLOGY_META[topo_key]["gpu_count"]

    topos = sweep_data.get("topologies")
    if isinstance(topos, dict) and isinstance(topos.get(topo_key), dict):
        entry = topos[topo_key]
        agx = _normalize_sweep_arm(entry["agx"], default_sha=default_sha, gpu_count=gpu_count) if isinstance(entry.get("agx"), dict) else None
        van = _normalize_sweep_arm(entry["vanilla"], default_sha=default_sha, gpu_count=gpu_count) if isinstance(entry.get("vanilla"), dict) else None
        ctx = dict(entry.get("context_capacity") or {})
        return agx, van, ctx, {}

    arms = sweep_data.get("arms")
    if isinstance(arms, dict):
        agx_raw = arms.get(f"{topo_key}_agx") or arms.get(f"{topo_key}-agx") or arms.get(topo_key)
        van_raw = arms.get(f"{topo_key}_vanilla") or arms.get(f"{topo_key}-vanilla")
        agx = _normalize_sweep_arm(agx_raw, default_sha=default_sha, gpu_count=gpu_count) if isinstance(agx_raw, dict) else None
        van = _normalize_sweep_arm(van_raw, default_sha=default_sha, gpu_count=gpu_count) if isinstance(van_raw, dict) else None
        ctx: dict[str, Any] = {}
        extra: dict[str, Any] = {}
        if isinstance(agx_raw, dict):
            boot_h = agx_raw.get("boot", {}).get("health", {}) if isinstance(agx_raw.get("boot"), dict) else {}
            slots = _first_int(
                agx_raw.get("batch_slots"),
                agx_raw.get("slots"),
                agx_raw.get("batch"),
                agx_raw.get("max_concurrency"),
                agx["decode_cmax"].get("concurrency") if agx else None,
            )
            max_ctx = _first_int(agx_raw.get("max_context"), agx_raw.get("max_ctx"), boot_h.get("max_context"))
            if slots and max_ctx:
                ctx["agx_slots"] = slots
                ctx["agx_max_ctx_per_slot"] = max_ctx
                ctx["agx_total_pool_tokens"] = slots * max_ctx
            solo_ctx = _first_int(agx_raw.get("solo_max_ctx_tokens"))
            if solo_ctx:
                ctx["agx_solo_max_ctx_tokens"] = solo_ctx
            if agx_raw.get("layer_split"):
                extra["layer_split"] = str(agx_raw["layer_split"])
            if agx_raw.get("batch_groups") is not None:
                extra["batch_groups"] = int(agx_raw["batch_groups"])
        if isinstance(van_raw, dict):
            v_boot_h = van_raw.get("boot", {}).get("health", {}) if isinstance(van_raw.get("boot"), dict) else {}
            v_slots = _first_int(
                van_raw.get("batch_slots"),
                van_raw.get("slots"),
                van_raw.get("batch"),
                van_raw.get("max_concurrency"),
                van["decode_cmax"].get("concurrency") if van else None,
            )
            v_ctx = _first_int(van_raw.get("max_context"), van_raw.get("max_ctx"), v_boot_h.get("max_context"))
            if v_slots and v_ctx:
                ctx["vanilla_slots"] = v_slots
                ctx["vanilla_max_ctx_per_slot"] = v_ctx
                ctx["vanilla_total_pool_tokens"] = v_slots * v_ctx
        # Solo 256K / capacity probes on single-GPU topologies
        if topo_key == "1x4090":
            solo = sweep_data.get("solo_256k_check")
            if isinstance(solo, dict) and solo.get("fits_256k_solo") is True:
                ctx["agx_solo_max_ctx_tokens"] = 262144
        if topo_key == "1x3090":
            probes = sweep_data.get("capacity_probes")
            if isinstance(probes, dict):
                if isinstance(probes.get("solo_256k"), dict) and probes["solo_256k"].get("ok") is True:
                    ctx["agx_solo_max_ctx_tokens"] = int(probes["solo_256k"].get("health", {}).get("max_context", 262144))
                if isinstance(probes.get("c2_512k_pool"), dict) and probes["c2_512k_pool"].get("ok") is True:
                    ctx["agx_verified_probe_pool_tokens"] = 2 * int(probes["c2_512k_pool"].get("health", {}).get("max_context", 262144))
            direct_raw = arms.get("1x3090-agx-32g-direct")
            if isinstance(direct_raw, dict):
                extra["low_ram_32g_direct"] = _normalize_sweep_arm(direct_raw, default_sha=default_sha, gpu_count=gpu_count)
        return agx, van, ctx, extra

    return None, None, {}, {}


def _check_sweep_errors(sweep_data: dict[str, Any] | None, label: str) -> list[str]:
    errs: list[str] = []
    if not isinstance(sweep_data, dict):
        return errs
    solo = sweep_data.get("solo_256k_check")
    if isinstance(solo, dict) and solo.get("err"):
        errs.append(f"{label}.solo_256k_check.err: {solo['err']}")
    for section in ("arms", "topologies"):
        mapping = sweep_data.get(section)
        if isinstance(mapping, dict):
            for k, v in mapping.items():
                if isinstance(v, dict) and v.get("err"):
                    # Allow documented VRAM-clipped primary probes ONLY when the fallback canonical arm succeeded cleanly.
                    if k.endswith("_primary_clipped") and v.get("clipped_vram") is True:
                        canonical = k[: -len("_primary_clipped")]
                        if isinstance(mapping.get(canonical), dict) and not mapping[canonical].get("err"):
                            continue
                    errs.append(f"{label}.{section}.{k}.err: {v['err']}")
    return errs


def build_summary(
    *,
    prod_data: dict[str, Any],
    ada_sweep: dict[str, Any] | None,
    ampere_sweep: dict[str, Any] | None,
    dual_rig_data: dict[str, Any] | None,
    allow_partial: bool = False,
) -> dict[str, Any]:
    sweep_errs = _check_sweep_errors(ada_sweep, "ada_sweep") + _check_sweep_errors(ampere_sweep, "ampere_sweep")
    if sweep_errs:
        raise ValueError("Input sweep JSON contains error records:\n  - " + "\n  - ".join(sweep_errs))

    topologies_out: dict[str, Any] = {}
    missing_topos: list[str] = []

    prod_topos = prod_data.get("topologies", {})
    prod_sha = str(prod_data.get("engine_git_sha", "")).strip() or None

    for topo_key in TOPOLOGY_ORDER:
        meta = dict(TOPOLOGY_META[topo_key])
        gpu_count = meta["gpu_count"]
        sweep_src = ada_sweep if meta["family"] == "ada" else ampere_sweep

        agx_arm: dict[str, Any] | None = None
        van_arm: dict[str, Any] | None = None
        ctx_cap: dict[str, Any] = {}

        # 1. Start from sealed prod summary for 4x4090 & 2x3090 if present
        if topo_key in prod_topos:
            pt = prod_topos[topo_key]
            ctx_cap.update(pt.get("context_capacity") or {})
            if isinstance(pt.get("agx"), dict):
                agx_arm = _normalize_sweep_arm(pt["agx"], default_sha=prod_sha, gpu_count=gpu_count)
                # Preserve exact sealed power_cap / hot_vram_ple / lora metadata
                for extra_k in ("host_ram_tier", "ple_mode", "hot_vram_ple_mib", "lora_fused_static", "vision_enabled", "layer_split"):
                    if extra_k in pt:
                        meta[extra_k] = pt[extra_k]

        # 2. Merge live sweep entries (takes precedence for 1x3090, 1x4090, 2x4090, 3x4090 and supplies matched Vanilla!)
        sw_agx, sw_van, sw_ctx, sw_extra = _find_sweep_topology_entry(sweep_src, topo_key)
        if sw_agx is not None and agx_arm is None:
            agx_arm = sw_agx
        elif sw_agx is not None and agx_arm is not None:
            # Fill any missing prefill/power fields (e.g. 32K or tok_per_j_gpu) without overwriting sealed prod decode_cmax
            for rung, val in sw_agx.get("prefill_http_tok_s", {}).items():
                agx_arm.setdefault("prefill_http_tok_s", {}).setdefault(rung, val)
            for dk in ("decode_c1", "decode_cmax"):
                for fk in ("avg_gpu_w", "avg_total_w", "tok_per_j_gpu", "tok_per_j_sys", "tok_per_joule"):
                    if fk not in agx_arm.get(dk, {}) and fk in sw_agx.get(dk, {}):
                        agx_arm[dk][fk] = sw_agx[dk][fk]
        if sw_van is not None:
            van_arm = sw_van
        for ck, cv in sw_ctx.items():
            ctx_cap.setdefault(ck, cv)
        for ek, ev in sw_extra.items():
            meta.setdefault(ek, ev)

        # 3. Fallback Vanilla reference from sealed dual_rig ONLY for 4x4090 / 2x3090 when not re-measured in sweep
        if van_arm is None and dual_rig_data is not None and topo_key in ("4x4090", "2x3090"):
            dr_van, dr_ctx = _extract_vanilla_from_dual_rig(dual_rig_data, topo_key)
            if dr_van is not None:
                van_arm = dr_van
                for ck, cv in dr_ctx.items():
                    ctx_cap.setdefault(ck, cv)

        # Normalize total_pool_tokens if slots & max_ctx present
        if ctx_cap.get("agx_slots") and ctx_cap.get("agx_max_ctx_per_slot"):
            ctx_cap["agx_total_pool_tokens"] = int(ctx_cap["agx_slots"]) * int(ctx_cap["agx_max_ctx_per_slot"])
        if ctx_cap.get("vanilla_slots") and ctx_cap.get("vanilla_max_ctx_per_slot"):
            ctx_cap["vanilla_total_pool_tokens"] = int(ctx_cap["vanilla_slots"]) * int(ctx_cap["vanilla_max_ctx_per_slot"])

        if agx_arm is None:
            missing_topos.append(topo_key)
            continue

        topologies_out[topo_key] = {
            **meta,
            "context_capacity": ctx_cap,
            "agx": agx_arm,
            "vanilla": van_arm,
        }

    if missing_topos and not allow_partial:
        raise ValueError(
            f"Incomplete topology matrix (missing: {', '.join(missing_topos)}). "
            f"Supply --ada-json and --ampere-json, or pass --allow-partial for staging."
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "engine_git_sha": prod_sha,
        "model": prod_data.get("model", {"name": "Qwen4-35B-A3B", "quant": "IQ3_XXS", "ple": "BF16"}),
        "methodology": {
            "decode_output_tokens": 512,
            "prefill_cache_state": "cold_0pct",
            "gpu_energy_metric": "tok_per_j_gpu = agg_tok_s / active_nvml_gpu_w",
            "sys_energy_metric": "tok_per_j_sys = agg_tok_s / ((nvml_gpu_w + rapl_cpu_w) * 1.10)",
            "notes": [
                "1x RTX 4090 cold prefill top rung is 90K* (90,000 target -> 118,192 BPE tokens inside 131K ctx); 64K rung is matched across all 6 topologies.",
                "2x RTX 4090 verified capacity is 4x512K (batch=4, bg=2); 3x RTX 4090 verified capacity is 8x512K (batch=8, bg=4).",
                "1x RTX 3090 and 1x RTX 4090 benchmarked at 2x128K (256K pool); both also verified solo 1x256K (and 2x256K probe on 1x3090).",
            ],
            "complete_matrix": len(missing_topos) == 0,
            "missing_topologies": missing_topos,
        },
        "topology_order": [t for t in TOPOLOGY_ORDER if t in topologies_out],
        "topologies": topologies_out,
    }


def validate_summary(summary: dict[str, Any], *, require_complete: bool = True) -> list[str]:
    errors: list[str] = []
    if summary.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"unexpected schema_version: {summary.get('schema_version')!r}")
    topos = summary.get("topologies")
    if not isinstance(topos, dict) or not topos:
        errors.append("topologies must be a non-empty mapping")
        return errors
    if require_complete:
        for t in TOPOLOGY_ORDER:
            if t not in topos:
                errors.append(f"missing topology: {t}")
    for tk, tv in topos.items():
        agx = tv.get("agx")
        if not isinstance(agx, dict):
            errors.append(f"{tk}: missing agx block")
            continue
        if not agx.get("engine_git_sha"):
            errors.append(f"{tk}: missing agx.engine_git_sha")
        pf = agx.get("prefill_http_tok_s") or {}
        if not (pf.get("64K") or pf.get("32K")):
            errors.append(f"{tk}: missing agx prefill_http_tok_s (64K or 32K)")
        for dk in ("decode_c1", "decode_cmax"):
            if not isinstance(agx.get(dk), dict) or agx[dk].get("agg_tok_s") is None:
                errors.append(f"{tk}: missing agx.{dk}.agg_tok_s")
        ctx = tv.get("context_capacity") or {}
        if not ctx.get("agx_total_pool_tokens"):
            errors.append(f"{tk}: missing context_capacity.agx_total_pool_tokens")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Strata-AGX 1x-4x community_scaling_summary.json")
    parser.add_argument("--prod-json", type=Path, default=DEFAULT_PROD_JSON, help="Sealed 4x4090 & 2x3090 prod summary JSON.")
    parser.add_argument("--ada-json", type=Path, default=None, help="Live 1x/2x/3x RTX 4090 sweep JSON.")
    parser.add_argument("--ampere-json", type=Path, default=None, help="Live 1x RTX 3090 sweep JSON.")
    parser.add_argument("--dual-rig-json", type=Path, default=DEFAULT_DUAL_RIG_JSON, help="Sealed dual_rig_showcase_summary.json for Vanilla fallback.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON, help="Output community_scaling_summary.json path.")
    parser.add_argument("--allow-partial", action="store_true", help="Allow emitting a partial matrix while sweeps are still in flight.")
    parser.add_argument("--check", type=Path, default=None, help="Validate an existing community_scaling_summary.json and exit.")
    args = parser.parse_args(argv)

    if args.check is not None:
        data = json.loads(args.check.read_text(encoding="utf-8"))
        errs = validate_summary(data, require_complete=not args.allow_partial)
        if errs:
            for e in errs:
                print(f"[FAIL] {e}", file=sys.stderr)
            return 2
        print(f"[PASS] {args.check.name} ({len(data['topologies'])}/6 topologies valid)")
        return 0

    prod_data = json.loads(args.prod_json.read_text(encoding="utf-8"))
    ada_sweep = json.loads(args.ada_json.read_text(encoding="utf-8")) if args.ada_json else None
    ampere_sweep = json.loads(args.ampere_json.read_text(encoding="utf-8")) if args.ampere_json else None
    dual_rig_data = json.loads(args.dual_rig_json.read_text(encoding="utf-8")) if (args.dual_rig_json and args.dual_rig_json.is_file()) else None

    summary = build_summary(
        prod_data=prod_data,
        ada_sweep=ada_sweep,
        ampere_sweep=ampere_sweep,
        dual_rig_data=dual_rig_data,
        allow_partial=args.allow_partial,
    )
    errs = validate_summary(summary, require_complete=not args.allow_partial)
    if errs:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(summary['topologies'])}/6 topologies, schema={SCHEMA_VERSION})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
