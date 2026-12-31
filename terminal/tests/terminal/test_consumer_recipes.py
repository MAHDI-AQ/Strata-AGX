"""Unit tests for binary-MiB consumer GPU recipes, 8 GB skip, and 32 GB PC PLE auto-demote."""

from __future__ import annotations

import pytest

from serve import kqp_default as kd
from strata_control import consumer_recipes as cr
from strata_control import qwen4_family

REQUIRED_SKUS = (
    "rtx_3080_12g",
    "rtx_4070_ti_super",
    "rtx_4080",
    "rtx_5070_ti",
    "rtx_5080",
    "rtx_3090",
    "rtx_4090",
    "rtx_5090",
    "rtx_pro_6000",
)


def test_min_vram_matches_kqp_hard_floor() -> None:
    assert cr.MIN_VRAM_MIB == 11264
    assert cr.MIN_VRAM_MIB == kd.NV_KQP_HARD_MIN_MIB
    assert all(v == 11264 for v in kd.NV_KQP_MIN_MIB.values())


def test_8gb_gpus_are_rejected() -> None:
    for mib in (0, 4096, 8192, 10240, 11263):
        assert not cr.is_vram_supported(mib)
        assert cr.recipe_for_vram_mib(mib) is None
    for mib in (11264, 12227, 12282, 12288, 16303, 16376, 24564, 24576, 32607, 97887):
        assert cr.is_vram_supported(mib)
        assert cr.recipe_for_vram_mib(mib) is not None


def test_slot_footprint_binary_mib_matches_spec() -> None:
    assert cr.slot_footprint_mib(65536, kv="q4_0") == 503
    assert cr.slot_footprint_mib(131072, kv="q4_0") == 943
    assert cr.slot_footprint_mib(262144, kv="q4_0") == 1823
    assert cr.slot_footprint_mib(524288, kv="q4_0") == 3583
    assert cr.KV_Q4_0_SLOT_MIB[131072] == 943
    assert cr.KV_Q4_0_SLOT_MIB[262144] == 1823
    assert cr.KV_Q4_0_SLOT_MIB[524288] == 3583


def test_all_required_skus_present_and_honestly_labeled() -> None:
    for sku in REQUIRED_SKUS:
        recipe = cr.CONSUMER_GPU_RECIPES[sku]
        assert recipe.vram_total_mib >= cr.MIN_VRAM_MIB
        assert recipe.recommended_quant in qwen4_family.GGUF_QUANTS
        assert recipe.trunk_mib > 0
        assert recipe.mtp_mib > 0
        if recipe.vram_tier_gb in (12, 16, 32, 96):
            assert recipe.verification_status == "pre-silicon verified", sku
        elif recipe.vram_tier_gb == 24:
            assert recipe.verification_status == "hardware verified", sku


def test_resident_vram_budgets_fit_strictly_within_binary_mib() -> None:
    for sku, recipe in cr.CONSUMER_GPU_RECIPES.items():
        for platform in ("linux", "wddm"):
            budget = recipe.budget_for(platform)
            assert budget.reserve_mib == cr.vram_reserve_mib(recipe.vram_total_mib, platform), (sku, platform)
            assert budget.gdn_tc_tiles_per_head == 4
            assert budget.l2_hot_arena is False  # opt-in default OFF
            if platform == "wddm":
                assert budget.skip_host_register_over_64mib is True
            if budget.expert_cache_mode == "resident":
                mtp = budget.mtp_enabled * recipe.mtp_mib
                total_used = recipe.trunk_mib + budget.total_kv_mib + mtp + budget.reserve_mib
                assert total_used <= recipe.vram_total_mib, (sku, platform, total_used, recipe.vram_total_mib)


def test_12gb_wddm_keeps_mtp_off_and_64k_kv() -> None:
    for sku in ("rtx_3080_12g", "rtx_3060_12g", "rtx_4070", "rtx_4070_super", "rtx_5070"):
        r = cr.CONSUMER_GPU_RECIPES[sku]
        assert r.wddm.max_slots == 1
        assert r.wddm.kv_resident_tokens == 65536
        assert r.wddm.mtp_enabled is False
        assert r.linux.kv_resident_tokens == 131072
        args, _ = r.build_cli_args("wddm", host_total_ram_gib=32.0)
        assert "--no-mtp" in args
        assert args[args.index("--ple-io") + 1] == "mmap"


def test_32gb_pc_auto_demotes_bf16_ple_to_mmap() -> None:
    mode, reason = cr.select_ple_io_mode("ram", "BF16", host_total_ram_gib=32.0)
    assert mode == "mmap"
    assert reason is not None and "32.0 GiB" in reason

    mode_low_total, reason_low = cr.select_ple_io_mode("ram", "BF16", host_total_ram_gib=47.9)
    assert mode_low_total == "mmap"
    assert reason_low is not None

    mode_low_avail, reason_avail = cr.select_ple_io_mode(
        "ram", "BF16", host_total_ram_gib=64.0, host_available_ram_gib=42.0
    )
    assert mode_low_avail == "mmap"
    assert reason_avail is not None


def test_64gb_plus_hosts_never_demote_bf16_ple_from_ram() -> None:
    for total_gib, avail_gib in ((64.0, 56.0), (128.0, 110.0), (256.0, 220.0), (512.0, 480.0)):
        mode, reason = cr.select_ple_io_mode("ram", "BF16", host_total_ram_gib=total_gib, host_available_ram_gib=avail_gib)
        assert mode == "ram", (total_gib, avail_gib)
        assert reason is None

    # Single-card 24 GB recipes on 128/256 GiB hosts keep --ple-io ram untouched.
    for sku in ("rtx_3090", "rtx_4090"):
        args, reason = cr.CONSUMER_GPU_RECIPES[sku].build_cli_args("linux", host_total_ram_gib=256.0, host_available_ram_gib=220.0)
        assert args[args.index("--ple-io") + 1] == "ram"
        assert reason is None


def test_ukisai_q2_k_xl_matches_gsq_rco_backends() -> None:
    assert qwen4_family.GGUF_QUANTS["UkisAI-GSQ-RCO-Q2_K_XL"]["backends"] == qwen4_family.GGUF_QUANTS["GSQ-RCO-Q2_K_XL"]["backends"]
    assert qwen4_family.GGUF_QUANTS["UkisAI-GSQ-RCO-Q2_K_XL"]["backends"] == ("cuda", "hip", "sycl")


def test_recipe_selection_by_vram_and_arch() -> None:
    assert cr.recipe_for_vram_mib(12282, arch="sm_89").sku_id == "rtx_4070"
    assert cr.recipe_for_vram_mib(12227, arch="sm_120").sku_id == "rtx_5070"
    assert cr.recipe_for_vram_mib(16376, arch="sm_89").sku_id == "rtx_4080"
    assert cr.recipe_for_vram_mib(16303, arch="sm_120").sku_id == "rtx_5080"
    assert cr.recipe_for_vram_mib(24576, arch="sm_86").sku_id == "rtx_3090"
    assert cr.recipe_for_vram_mib(24564, arch="sm_89").sku_id == "rtx_4090"
    assert cr.recipe_for_vram_mib(32607, arch="sm_120").sku_id == "rtx_5090"
    assert cr.recipe_for_vram_mib(97887, arch="sm_120").sku_id == "rtx_pro_6000"
