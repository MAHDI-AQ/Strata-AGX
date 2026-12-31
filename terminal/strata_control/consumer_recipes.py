"""Exact binary-MiB Qwen4-35B-A3B consumer and workstation GPU recipes (>= 12 GB only).

This module encodes verified binary-MiB VRAM budgets and Linux / Windows WDDM (including WSL2)
launch defaults for discrete NVIDIA GPUs with at least 11,264 MiB VRAM (12 GB nominal class).
8 GB GPUs (< 11,264 MiB) are intentionally skipped.

Verification honesty:
Only 24 GB single-card tiers (RTX 3090 sm_86, RTX 4090 sm_89) are marked ``hardware verified``.
All unowned 12/16/32/96 GB SKUs are marked ``pre-silicon verified`` until validated on physical
hardware.

Host RAM safety for BF16 PLE (~38.15 GiB):
When a consumer PC has < 48 GiB total RAM (e.g. a 32 GB workstation) or insufficient available
RAM for the BF16 PLE table plus OS headroom, ``select_ple_io_mode`` demotes ``--ple-io ram`` to
``--ple-io mmap`` to prevent out-of-memory kills. Hosts with >= 48 GiB total RAM and enough
available memory keep ``--ple-io ram`` untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from strata_control import qwen4_family, qwen4_fit

MIB = 1 << 20
GIB = 1 << 30

#: Hard minimum VRAM floor (binary MiB) matching serve.kqp_default.NV_KQP_HARD_MIN_MIB.
#: Nominal 12 GB cards report ~12,227-12,282 MiB; 8 GB cards report ~8,192 MiB and are skipped.
MIN_VRAM_MIB = 11 * 1024  # 11,264 MiB

#: Exact Qwen4-35B-A3B BF16 PLE shard size (bytes -> 39,063.36 MiB = 38.15 GiB).
BF16_PLE_BYTES = qwen4_family.GGUF_PLE_EXTRA["BF16"][1]
BF16_PLE_GIB = BF16_PLE_BYTES / GIB

#: Minimum total host RAM (GiB) required before keeping BF16 PLE locked in RAM (--ple-io ram).
#: 32 GB consumer PCs fall below this threshold and auto-demote to --ple-io mmap; 64 GB+ hosts keep ram.
BF16_PLE_RAM_MIN_TOTAL_GIB = 48.0
BF16_PLE_RAM_HEADROOM_GIB = 10.0

#: Fixed per-slot metadata/alignment overhead above raw KV + indexer + GDN state (MiB).
SLOT_MISC_OVERHEAD_MIB = 3

#: Reserve floors matching engine/include/strata/core/low_vram_rules.hpp.
LINUX_LOW_VRAM_12G_RESERVE_MIB = 550
LINUX_DEFAULT_RESERVE_MIB = 700
WDDM_FLOOR_10_TO_12G_MIB = 960
WDDM_FLOOR_16G_PLUS_MIB = 1280
WDDM_LATE_ALLOC_MIB = 192

#: Exact binary-MiB per-slot resident KV + indexer + GDN footprints (--kv q4_0).
KV_Q4_0_SLOT_MIB: dict[int, int] = {
    65536: 503,    # 360 KV + 80 indexer + 60 GDN + 3 overhead
    131072: 943,   # 720 KV + 160 indexer + 60 GDN + 3 overhead
    262144: 1823,  # 1440 KV + 320 indexer + 60 GDN + 3 overhead
    524288: 3583,  # 2880 KV + 640 indexer + 60 GDN + 3 overhead
}

Platform = Literal["linux", "wddm"]
VerificationStatus = Literal["hardware verified", "pre-silicon verified"]


def slot_footprint_mib(ctx_tokens: int, *, kv: str = "q4_0") -> int:
    """Return exact binary MiB per resident slot for KV + indexer + GDN + misc overhead."""
    if ctx_tokens <= 0:
        raise ValueError(f"ctx_tokens must be positive, got {ctx_tokens}")
    kv_b = qwen4_fit.kv_bytes_per_token(kv)
    idx_b = qwen4_fit.INDEXER_BYTES_PER_TOKEN
    gdn_b = qwen4_fit.GDN_STATE_BYTES
    raw_mib = (ctx_tokens * (kv_b + idx_b) + gdn_b) / MIB
    return int(round(raw_mib)) + SLOT_MISC_OVERHEAD_MIB


def vram_reserve_mib(vram_total_mib: int, platform: Platform) -> int:
    """Return engine VRAM reserve (MiB) consistent with low_vram_rules.hpp."""
    if platform == "wddm":
        floor = WDDM_FLOOR_16G_PLUS_MIB if vram_total_mib >= 15 * 1024 else WDDM_FLOOR_10_TO_12G_MIB
        return floor + WDDM_LATE_ALLOC_MIB
    if platform == "linux":
        return LINUX_LOW_VRAM_12G_RESERVE_MIB if vram_total_mib <= 12800 else LINUX_DEFAULT_RESERVE_MIB
    raise ValueError(f"Unsupported platform {platform!r}; expected 'linux' or 'wddm'")


def is_vram_supported(vram_total_mib: int) -> bool:
    """True when the GPU meets the >= 11,264 MiB (12 GB nominal) minimum; skips 8 GB cards."""
    return int(vram_total_mib) >= MIN_VRAM_MIB


def select_ple_io_mode(
    requested_ple_io: str,
    ple_kind: str,
    host_total_ram_gib: float,
    host_available_ram_gib: float | None = None,
    *,
    headroom_gib: float = BF16_PLE_RAM_HEADROOM_GIB,
) -> tuple[str, str | None]:
    """Choose safe --ple-io mode for consumer PCs without demoting >= 48 GiB BF16 PLE RAM hosts.

    Returns ``(effective_mode, reason_or_none)``.
    Only demotes ``"ram"`` -> ``"mmap"`` when locking the BF16 PLE table (~38.15 GiB) would
    risk OOM (total host RAM < 48 GiB, or available RAM < BF16_PLE_GIB + headroom_gib).
    """
    mode = str(requested_ple_io or "direct").strip().lower()
    kind = str(ple_kind or "").strip().upper()
    if mode != "ram" or kind != "BF16":
        return mode, None
    if host_total_ram_gib < BF16_PLE_RAM_MIN_TOTAL_GIB:
        return (
            "mmap",
            f"host total RAM {host_total_ram_gib:.1f} GiB < {BF16_PLE_RAM_MIN_TOTAL_GIB:.0f} GiB "
            f"required for BF16 PLE ({BF16_PLE_GIB:.2f} GiB); demoted --ple-io ram to mmap",
        )
    needed_gib = BF16_PLE_GIB + max(0.0, float(headroom_gib))
    if host_available_ram_gib is not None and host_available_ram_gib < needed_gib:
        return (
            "mmap",
            f"host available RAM {host_available_ram_gib:.1f} GiB < {needed_gib:.2f} GiB "
            f"(BF16 PLE {BF16_PLE_GIB:.2f} GiB + {headroom_gib:.1f} GiB headroom); demoted --ple-io ram to mmap",
        )
    return "ram", None


@dataclass(frozen=True)
class PlatformBudget:
    """Per-platform (Linux or WDDM/WSL2) safe slot and memory configuration."""

    max_slots: int
    kv_resident_tokens: int
    max_context_tokens: int
    expert_cache_mode: Literal["auto", "resident"]
    mtp_enabled: bool
    reserve_mib: int
    l2_hot_arena: bool
    skip_host_register_over_64mib: bool
    gdn_tc_tiles_per_head: int = 4

    @property
    def total_kv_mib(self) -> int:
        return self.max_slots * slot_footprint_mib(self.kv_resident_tokens, kv="q4_0")


@dataclass(frozen=True)
class ConsumerGpuRecipe:
    """Verified binary-MiB recipe entry for one discrete NVIDIA GPU SKU."""

    sku_id: str
    display_name: str
    arch: str
    cc: int
    sm_count: int
    l2_cache_mib: int
    vram_tier_gb: int
    vram_total_mib: int
    recommended_quant: str
    alt_quants: tuple[str, ...]
    trunk_mib: int
    mtp_mib: int
    linux: PlatformBudget
    wddm: PlatformBudget
    verification_status: VerificationStatus
    notes: str = ""

    def budget_for(self, platform: Platform) -> PlatformBudget:
        if platform == "linux":
            return self.linux
        if platform == "wddm":
            return self.wddm
        raise ValueError(f"Unsupported platform {platform!r}; expected 'linux' or 'wddm'")

    def build_cli_args(
        self,
        platform: Platform,
        *,
        host_total_ram_gib: float,
        host_available_ram_gib: float | None = None,
        ple_kind: str = "BF16",
        requested_ple_io: str = "ram",
    ) -> tuple[list[str], str | None]:
        """Build safe engine CLI flags and optional PLE demotion notice."""
        budget = self.budget_for(platform)
        ple_io, reason = select_ple_io_mode(
            requested_ple_io,
            ple_kind,
            host_total_ram_gib,
            host_available_ram_gib,
        )
        args = [
            "--max-context",
            str(budget.max_context_tokens),
            "--kv",
            "q4_0",
            "--kv-resident",
            str(budget.kv_resident_tokens),
            "--ple-io",
            ple_io,
            "--vram-reserve-mib",
            str(budget.reserve_mib),
        ]
        if budget.expert_cache_mode == "auto":
            args.extend(["--expert-cache", "auto"])
        if not budget.mtp_enabled:
            args.append("--no-mtp")
        return args, reason


def _q_trunk_mib(quant: str) -> int:
    row = qwen4_family.GGUF_QUANTS[quant]
    nbytes = row.get("trunk_view") or row["shard1"][1]
    return int(round(nbytes / MIB))


def _q_mtp_mib(quant: str) -> int:
    row = qwen4_family.GGUF_QUANTS[quant]
    return int(round(row.get("mtp_bytes", 576 * MIB) / MIB))


def _tier_12g(sku_id: str, display_name: str, arch: str, cc: int, sm: int, l2_mib: int, vram_mib: int) -> ConsumerGpuRecipe:
    return ConsumerGpuRecipe(
        sku_id=sku_id,
        display_name=display_name,
        arch=arch,
        cc=cc,
        sm_count=sm,
        l2_cache_mib=l2_mib,
        vram_tier_gb=12,
        vram_total_mib=vram_mib,
        recommended_quant="GSQ-RCO-Q2_K_XL",
        alt_quants=("UkisAI-GSQ-RCO-Q2_K_XL", "GSQ-RCO-IQ2_S", "AD-Uncensored-IQ2_XXS"),
        trunk_mib=_q_trunk_mib("GSQ-RCO-Q2_K_XL"),
        mtp_mib=_q_mtp_mib("GSQ-RCO-Q2_K_XL"),
        linux=PlatformBudget(
            max_slots=1,
            kv_resident_tokens=131072,
            max_context_tokens=131072,
            expert_cache_mode="auto",
            mtp_enabled=True,
            reserve_mib=vram_reserve_mib(vram_mib, "linux"),
            l2_hot_arena=False,
            skip_host_register_over_64mib=False,
        ),
        wddm=PlatformBudget(
            max_slots=1,
            kv_resident_tokens=65536,
            max_context_tokens=65536,
            expert_cache_mode="auto",
            mtp_enabled=False,
            reserve_mib=vram_reserve_mib(vram_mib, "wddm"),
            l2_hot_arena=False,
            skip_host_register_over_64mib=True,
        ),
        verification_status="pre-silicon verified",
        notes="12 GB tier uses --expert-cache auto; WDDM keeps MTP OFF (1x64K) and skips >64 MiB cudaHostRegister.",
    )


def _tier_16g(sku_id: str, display_name: str, arch: str, cc: int, sm: int, l2_mib: int, vram_mib: int) -> ConsumerGpuRecipe:
    return ConsumerGpuRecipe(
        sku_id=sku_id,
        display_name=display_name,
        arch=arch,
        cc=cc,
        sm_count=sm,
        l2_cache_mib=l2_mib,
        vram_tier_gb=16,
        vram_total_mib=vram_mib,
        recommended_quant="GSQ-RCO-Q3_K_XXS",
        alt_quants=("GSQ-RCO-IQ3_XXS", "UkisAI-GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S"),
        trunk_mib=_q_trunk_mib("GSQ-RCO-Q3_K_XXS"),
        mtp_mib=_q_mtp_mib("GSQ-RCO-Q3_K_XXS"),
        linux=PlatformBudget(
            max_slots=1,
            kv_resident_tokens=131072,
            max_context_tokens=262144,
            expert_cache_mode="auto",
            mtp_enabled=True,
            reserve_mib=vram_reserve_mib(vram_mib, "linux"),
            l2_hot_arena=False,
            skip_host_register_over_64mib=False,
        ),
        wddm=PlatformBudget(
            max_slots=1,
            kv_resident_tokens=65536,
            max_context_tokens=131072,
            expert_cache_mode="auto",
            mtp_enabled=True,
            reserve_mib=vram_reserve_mib(vram_mib, "wddm"),
            l2_hot_arena=False,
            skip_host_register_over_64mib=True,
        ),
        verification_status="pre-silicon verified",
        notes="16 GB tier keeps NTL=4 and l2_hot_arena=OFF by default (<=64 MiB L2).",
    )


def _tier_24g(sku_id: str, display_name: str, arch: str, cc: int, sm: int, l2_mib: int, vram_mib: int) -> ConsumerGpuRecipe:
    return ConsumerGpuRecipe(
        sku_id=sku_id,
        display_name=display_name,
        arch=arch,
        cc=cc,
        sm_count=sm,
        l2_cache_mib=l2_mib,
        vram_tier_gb=24,
        vram_total_mib=vram_mib,
        recommended_quant="GSQ-RCO-Q4_K_S",
        alt_quants=("GSQ-RCO-IQ3_S", "GSQ-RCO-Q3_K_XL", "UD-Q4_K_XL"),
        trunk_mib=_q_trunk_mib("GSQ-RCO-Q4_K_S"),
        mtp_mib=_q_mtp_mib("GSQ-RCO-Q4_K_S"),
        linux=PlatformBudget(
            max_slots=1,
            kv_resident_tokens=262144,
            max_context_tokens=262144,
            expert_cache_mode="auto",
            mtp_enabled=True,
            reserve_mib=vram_reserve_mib(vram_mib, "linux"),
            l2_hot_arena=False,
            skip_host_register_over_64mib=False,
        ),
        wddm=PlatformBudget(
            max_slots=1,
            kv_resident_tokens=131072,
            max_context_tokens=262144,
            expert_cache_mode="auto",
            mtp_enabled=True,
            reserve_mib=vram_reserve_mib(vram_mib, "wddm"),
            l2_hot_arena=False,
            skip_host_register_over_64mib=True,
        ),
        verification_status="hardware verified",
        notes="24 GB single-card recipe; l2_hot_arena remains opt-in (default OFF).",
    )


#: Canonical binary-MiB consumer and workstation GPU recipes (>= 12 GB only; skips 8 GB).
CONSUMER_GPU_RECIPES: dict[str, ConsumerGpuRecipe] = {
    # 12 GB tier (pre-silicon verified)
    "rtx_3080_12g": _tier_12g("rtx_3080_12g", "RTX 3080 12GB", "sm_86", 86, 70, 6, 12288),
    "rtx_3060_12g": _tier_12g("rtx_3060_12g", "RTX 3060 12GB", "sm_86", 86, 28, 3, 12282),
    "rtx_4070": _tier_12g("rtx_4070", "RTX 4070", "sm_89", 89, 46, 36, 12282),
    "rtx_4070_super": _tier_12g("rtx_4070_super", "RTX 4070 SUPER", "sm_89", 89, 56, 48, 12282),
    "rtx_5070": _tier_12g("rtx_5070", "RTX 5070", "sm_120", 120, 48, 48, 12227),
    # 16 GB tier (pre-silicon verified)
    "rtx_4070_ti_super": _tier_16g("rtx_4070_ti_super", "RTX 4070 Ti SUPER", "sm_89", 89, 66, 48, 16376),
    "rtx_4080": _tier_16g("rtx_4080", "RTX 4080", "sm_89", 89, 76, 64, 16376),
    "rtx_5070_ti": _tier_16g("rtx_5070_ti", "RTX 5070 Ti", "sm_120", 120, 70, 48, 16303),
    "rtx_5080": _tier_16g("rtx_5080", "RTX 5080", "sm_120", 120, 84, 64, 16303),
    # 24 GB tier (hardware verified)
    "rtx_3090": _tier_24g("rtx_3090", "RTX 3090", "sm_86", 86, 82, 6, 24576),
    "rtx_4090": _tier_24g("rtx_4090", "RTX 4090", "sm_89", 89, 128, 72, 24564),
    # 32 GB tier (pre-silicon verified)
    "rtx_5090": ConsumerGpuRecipe(
        sku_id="rtx_5090",
        display_name="RTX 5090",
        arch="sm_120",
        cc=120,
        sm_count=170,
        l2_cache_mib=96,
        vram_tier_gb=32,
        vram_total_mib=32607,
        recommended_quant="GSQ-RCO-Q4_K_S",
        alt_quants=("UD-Q4_K_XL", "GSQ-RCO-IQ3_S"),
        trunk_mib=_q_trunk_mib("GSQ-RCO-Q4_K_S"),
        mtp_mib=_q_mtp_mib("GSQ-RCO-Q4_K_S"),
        linux=PlatformBudget(
            max_slots=4,
            kv_resident_tokens=262144,
            max_context_tokens=262144,
            expert_cache_mode="resident",
            mtp_enabled=True,
            reserve_mib=vram_reserve_mib(32607, "linux"),
            l2_hot_arena=False,
            skip_host_register_over_64mib=False,
        ),
        wddm=PlatformBudget(
            max_slots=3,
            kv_resident_tokens=262144,
            max_context_tokens=262144,
            expert_cache_mode="resident",
            mtp_enabled=True,
            reserve_mib=vram_reserve_mib(32607, "wddm"),
            l2_hot_arena=False,
            skip_host_register_over_64mib=True,
        ),
        verification_status="pre-silicon verified",
        notes="100% resident Q4_K_S: 4x262K Linux / 3x262K WDDM; l2_hot_arena opt-in (default OFF).",
    ),
    # 96 GB tier (pre-silicon verified)
    "rtx_pro_6000": ConsumerGpuRecipe(
        sku_id="rtx_pro_6000",
        display_name="RTX PRO 6000 Blackwell",
        arch="sm_120",
        cc=120,
        sm_count=188,
        l2_cache_mib=128,
        vram_tier_gb=96,
        vram_total_mib=97887,
        recommended_quant="UD-Q8_K_XL",
        alt_quants=("UD-Q6_K_XL", "UD-Q4_K_XL", "GSQ-RCO-Q4_K_S"),
        trunk_mib=_q_trunk_mib("UD-Q8_K_XL"),
        mtp_mib=_q_mtp_mib("UD-Q8_K_XL"),
        linux=PlatformBudget(
            max_slots=14,
            kv_resident_tokens=524288,
            max_context_tokens=524288,
            expert_cache_mode="resident",
            mtp_enabled=True,
            reserve_mib=vram_reserve_mib(97887, "linux"),
            l2_hot_arena=False,
            skip_host_register_over_64mib=False,
        ),
        wddm=PlatformBudget(
            max_slots=12,
            kv_resident_tokens=524288,
            max_context_tokens=524288,
            expert_cache_mode="resident",
            mtp_enabled=True,
            reserve_mib=vram_reserve_mib(97887, "wddm"),
            l2_hot_arena=False,
            skip_host_register_over_64mib=True,
        ),
        verification_status="pre-silicon verified",
        notes="100% resident UD-Q8_K_XL: 14x524K Linux / 12x524K WDDM; exclude unquantized BF16 from l2_hot_arena.",
    ),
}


def recipe_for_vram_mib(vram_total_mib: int, *, arch: str | None = None) -> ConsumerGpuRecipe | None:
    """Return a representative recipe for a GPU's binary MiB capacity, or None for < 11,264 MiB (8 GB skip)."""
    mib = int(vram_total_mib)
    if not is_vram_supported(mib):
        return None
    if mib >= 80 * 1024:
        return CONSUMER_GPU_RECIPES["rtx_pro_6000"]
    if mib >= 30 * 1024:
        return CONSUMER_GPU_RECIPES["rtx_5090"]
    if mib >= 22 * 1024:
        return CONSUMER_GPU_RECIPES["rtx_3090" if arch == "sm_86" else "rtx_4090"]
    if mib >= 15 * 1024:
        if arch == "sm_120":
            return CONSUMER_GPU_RECIPES["rtx_5080"]
        return CONSUMER_GPU_RECIPES["rtx_4080"]
    if arch == "sm_120":
        return CONSUMER_GPU_RECIPES["rtx_5070"]
    if arch == "sm_89":
        return CONSUMER_GPU_RECIPES["rtx_4070"]
    return CONSUMER_GPU_RECIPES["rtx_3080_12g"]
