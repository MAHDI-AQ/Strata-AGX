// include/strata/agx/env.hpp - Centralized Strata-AGX environment flags and Ruling 4 default filter.
//
// All AGX-specific STRATA_* flags are parsed once into a cached struct here instead of scattering
// inline getenv() calls across upstream monoliths. Every performance flag defaults to 0 (opt-in).
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace strata::agx {

/// Centralized, lazily cached snapshot of Strata-AGX opt-in flags (all default off).
struct AgxFlags {
    // Allow upstream sm_89/sm_86 defaults without Ruling 4 filtering (A/B diagnostic only).
    bool allow_upstream_nv_defaults = false;

    // Lane A: prefill, GDN, MoE & FP8/DM16
    bool e4m3_async_dm16 = false;
    bool gdn_kgrp128 = false;
    bool gdn_bf16out = false;
    bool shexp_imma = false;
    bool hc_vec128_write = false;

    // Lane B: decode, verify, QSA, sampler, LoRA & PLE
    bool lora_static = false;
    bool ple_vram_cache = false;
    bool ple_postops_fast = false;
    bool topk64_zero_dram = false;
    bool dist_topk = false;
    bool q4_imma_v4 = false;
    bool tp_score1_i8 = false;
    bool boot_weight_crc = false;
    bool soa128_hc = false;

    // Lane C: conversation cache, SharedKv, MTP & program
    bool shared_kv_batch_prep = false;
    bool nvme_delta_v2 = false;
    bool merkle_cursor = false;
    bool mtp_group_dist = false;
    bool badmit_single_gpu_guard = false;
};

/// Returns the process-wide cached flag snapshot.
const AgxFlags& flags();

/// Re-reads environment variables (intended for unit tests only).
const AgxFlags& reload_flags_for_test();

/// Ruling 4 default filter: called via 1-line hook at the end of strata::core::nv_default_env().
/// Strips non-exact STRATA_NV8211=1 and AGX-rejected STRATA_GU_SWIGLU=1, STRATA_EXP_MODE=8,
/// STRATA_SIDE_MIXER=2 on sm_89 and sm_86 unless STRATA_ALLOW_UPSTREAM_NV_DEFAULTS=1 is set.
void filter_nv_defaults(std::vector<std::pair<std::string, std::string>>& out, int major, int minor);

}  // namespace strata::agx
