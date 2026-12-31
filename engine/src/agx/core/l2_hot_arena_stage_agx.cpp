// src/agx/core/l2_hot_arena_stage_agx.cpp - File-backed stage scanner for sm_89 L2HotArena.
//
// Auto-globbed into `strata_engine` via `agx_extensions.cmake`. Scans `<pack_dir>/index.txt`
// (Priority 2/3 WeightTable tensors) and `native_gguf_shards` (Priority 1 shexp projections)
// strictly when `STRATA_L2_HOT_ARENA=1` on Ada sm_89 (zero I/O and zero VRAM when OFF or on sm_86).

#include "strata/agx/l2_hot_arena.hpp"
#include "strata/agx/core_hooks.hpp"
#include "strata/agx/lora_static_merge_policy.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <climits>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace strata::agx {
namespace {

bool is_shexp_tensor_name(const std::string& name) noexcept {
    int64_t layer = -1;
    int sub = 0;
    return classify_l2_hot_tensor(name, layer, sub) == L2HotPriority::kShexp;
}

}  // namespace

bool l2_hot_arena_prepare_stage_files_agx(int device,
                                          int64_t lb,
                                          int64_t le,
                                          const std::string& pack_dir,
                                          const std::vector<std::string>& native_gguf_shards,
                                          const std::set<std::string>* skip) noexcept {
    if (!l2_hot_arena_env_enabled()) return false;
    if (!l2_hot_arena_device_eligible_agx(device)) {
        // Log clean no-op once via prepare_from_candidates with empty list? No, keep startup quiet/clean.
        return false;
    }

    try {
    std::vector<L2HotCandidate> cands;
    cands.reserve(256);

    // 1. Scan `<pack_dir>/index.txt` for Priority 2 (ffn_gate_inp) & Priority 3 (norms / small SSM).
    if (!pack_dir.empty()) {
        const std::string path = pack_dir + "/index.txt";
        if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
            char line[1024];
            while (std::fgets(line, sizeof line, f)) {
                if (line[0] == '#') continue;
                char name_buf[256] = {0};
                unsigned long long dst_bytes = 0;
                int f_id = 0, kind = 0;
                if (std::sscanf(line, "%255s %d %d %*llu %*llu %*llu %llu",
                                name_buf, &f_id, &kind, &dst_bytes) != 4) {
                    continue;
                }
                if (dst_bytes == 0ull) continue;
                const std::string name(name_buf);
                if (skip != nullptr && skip->count(name)) continue;
                int64_t layer = -1;
                int sub = 0;
                const L2HotPriority prio = classify_l2_hot_tensor(name, layer, sub);
                if (prio == L2HotPriority::kExclude || prio == L2HotPriority::kShexp) continue;
                if (lb >= 0 && le > lb && (layer < lb || layer >= le)) continue;
                cands.push_back(L2HotCandidate{name, static_cast<uint64_t>(dst_bytes), L2HotSourceKind::kWeightTable});
            }
            std::fclose(f);
        }
    }

    // 2. Scan native GGUF shards for Priority 1 shared experts (`ffn_{gate,up,down}_shexp.weight`).
    try {
        std::set<std::string> seen_native;
        for (const auto& shard : native_gguf_shards) {
            strata::GgufFile gguf(shard);
            for (const auto& tensor : gguf.tensors()) {
                if (!is_shexp_tensor_name(tensor.name)) continue;
                if (tensor.shape.size() != 2) continue;
                int64_t layer = -1;
                int sub = 0;
                (void) classify_l2_hot_tensor(tensor.name, layer, sub);
                if (lb >= 0 && le > lb && (layer < lb || layer >= le)) continue;
                if (!seen_native.insert(tensor.name).second) continue;

                const uint64_t ne0 = tensor.shape[0];
                const uint64_t ne1 = tensor.shape[1];
                if (ne0 == 0 || ne0 > static_cast<uint64_t>(INT_MAX) ||
                    ne1 == 0 || ne1 > static_cast<uint64_t>(INT_MAX)) {
                    continue;
                }
                uint64_t bytes = 0;
                bool use_packed = false;
                // Exclude unquantized BF16 packs (type 30) and LoRA-promoted shexp tensors from
                // L2HotArena so NativeDense::load never hits "native dense arena overflow" on LoRA
                // or unquantized (!ref.quantized()) BF16 packs.
                if (tensor.type == 30) {
                    continue;
                }
                const bool will_lora_promote = native_dense_will_lora_promote_q8_agx(
                    tensor.name, tensor.type, static_cast<int>(ne0), static_cast<int>(ne1));
                if (lora_l2_hot_arena_exclude(will_lora_promote, tensor.type)) {
                    continue;
                }
                if (strata::kernels::native_mmvq_supported(tensor.type)) {
                    bytes = strata::kernels::native_mmvq_weight_bytes(
                        tensor.type, static_cast<int>(ne0), static_cast<int>(ne1));
                    const bool do_inplace =
                        tensor.type == 8 &&
                        strata::kernels::native_q8_0_inplace_enabled() &&
                        strata::kernels::native_q8_0_inplace_eligible(static_cast<int>(ne0), static_cast<int>(ne1));
                    use_packed =
                        !do_inplace && tensor.type == 8 &&
                        strata::kernels::native_q8_0_packed_enabled() &&
                        strata::kernels::native_q8_0_packed_eligible(static_cast<int>(ne0), static_cast<int>(ne1));
                }
                if (bytes > 0u) {
                    cands.push_back(L2HotCandidate{
                        tensor.name,
                        bytes,
                        use_packed ? L2HotSourceKind::kNativePacked : L2HotSourceKind::kNativeData});
                }
            }
        }
    } catch (...) {
        // Non-fatal: proceed with any WeightTable candidates already collected (or fall back cleanly).
    }

    if (cands.empty()) return false;
    return l2_hot_arena_prepare_from_candidates_agx(device, lb, le, cands);
    } catch (...) {
        return false;
    }
}

}  // namespace strata::agx
