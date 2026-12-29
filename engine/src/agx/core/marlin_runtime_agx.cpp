// src/agx/core/marlin_runtime_agx.cpp - Boot-time eligibility planner & in-slot GPU D2D repacker
// for `STRATA_MARLIN_REPACK=1` (opt-in, default OFF) on NVIDIA sm_80+ (Ampere sm_86 / Ada sm_89).
//
// Replace-and-free sized-slot repack (zero shadow copy, zero extra H2D reads):
//   - Plans all trunk MoE layers whose (gu_type, d_type) are both in {Q4_K=12, IQ4_XS=23} at
//     q4_lite geometry (n_embd=2048, n_ff=512; 35/40 layers on Q4_K_S).
//   - Disables adaptive swaps and prefill slot borrowing (`no_prefill_borrow=true`), requires 100%
//     VRAM residency for every Marlin layer, repacks each expert in-slot via a single transient
//     ~1.8 MiB D2D buffer, verifies bit-exact CPU repack + lossless unpack round-trip on expert 0
//     of every Marlin layer, seals every ExpertCache, and populates the device slot registry.

#include "strata/agx/marlin_runtime_agx.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/marlin_repack_agx.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace strata::agx {
namespace {

struct ScopedCudaDevice {
    int prev = 0;
    bool switched = false;
    explicit ScopedCudaDevice(int target) noexcept {
        if (cudaGetDevice(&prev) != cudaSuccess) {
            (void) cudaGetLastError();
            prev = 0;
        }
        if (target >= 0 && target != prev) {
            if (cudaSetDevice(target) == cudaSuccess) {
                switched = true;
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    ~ScopedCudaDevice() noexcept {
        if (switched) {
            if (cudaSetDevice(prev) != cudaSuccess) (void) cudaGetLastError();
        }
    }
};

inline bool marlin_type_ok_runtime(int t) noexcept {
    return t == kMarlinTypeQ4K || t == kMarlinTypeIQ4XS;
}

inline const char* env_val(const char* name) noexcept {
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? v : nullptr;
}

inline bool env_is_zero(const char* name) noexcept {
    const char* v = env_val(name);
    return v != nullptr && v[0] == '0' && v[1] == '\0';
}

inline bool env_is_nonzero(const char* name) noexcept {
    const char* v = env_val(name);
    return v != nullptr && !(v[0] == '0' && v[1] == '\0');
}

inline bool env_is_one(const char* name) noexcept {
    const char* v = env_val(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

std::string check_marlin_env_conflicts() {
    if (env_is_nonzero("STRATA_MMQ_DIRECT")) return "STRATA_MMQ_DIRECT is on";
    if (env_is_nonzero("STRATA_MMQ_WS")) return "STRATA_MMQ_WS forces MMQ scratch path";
    if (env_is_zero("STRATA_PREFILL_MMQ")) return "STRATA_PREFILL_MMQ=0 disables fused native prefill";
    if (env_is_zero("STRATA_PF_FUSED_NATIVE")) return "STRATA_PF_FUSED_NATIVE=0 disables fused native prefill";
    if (env_is_zero("STRATA_PF_STAGED_FO")) return "STRATA_PF_STAGED_FO=0 bypasses fused native staged prefill";
    if (env_is_zero("STRATA_PREFILL_GROUP_GATHER")) return "STRATA_PREFILL_GROUP_GATHER=0";
    if (env_is_nonzero("STRATA_PF_GROUP_SCRATCH")) return "STRATA_PF_GROUP_SCRATCH bypasses fused native prefill";
    if (env_is_one("STRATA_PF_WMMA")) return "STRATA_PF_WMMA=1";
    if (env_is_one("STRATA_EXPERT_I8")) return "STRATA_EXPERT_I8=1";
    if (env_is_nonzero("STRATA_PF_FEWROWS")) return "STRATA_PF_FEWROWS is on";
    if (env_is_nonzero("STRATA_PREFILL_FEW_ROWS")) return "STRATA_PREFILL_FEW_ROWS is on";
    if (env_is_nonzero("STRATA_PREFILL_CPU_SHARE")) return "STRATA_PREFILL_CPU_SHARE is non-zero";
    if (env_is_nonzero("STRATA_FS_SLOTS")) return "STRATA_FS_SLOTS (Foresight) is on";
    if (env_is_nonzero("STRATA_KV_GROW")) return "STRATA_KV_GROW is on";
    if (env_is_one("STRATA_EXPERT_V2")) return "STRATA_EXPERT_V2=1";
    if (env_is_zero("STRATA_PF_FUSED")) return "STRATA_PF_FUSED=0";
    return {};
}

bool repack_cpu_one(int qt, const uint8_t* src, uint8_t* dst, int64_t rows, int64_t cols) noexcept {
    if (qt == kMarlinTypeQ4K) {
        return repack_q4_k_to_marlin_v2(src, reinterpret_cast<MarlinTileQ4K*>(dst), rows, cols);
    }
    if (qt == kMarlinTypeIQ4XS) {
        return repack_iq4_xs_to_marlin_v2(src, reinterpret_cast<MarlinTileIQ4XS*>(dst), rows, cols);
    }
    return false;
}

bool unpack_cpu_one(int qt, const uint8_t* src, uint8_t* dst, int64_t rows, int64_t cols) noexcept {
    if (qt == kMarlinTypeQ4K) {
        return unpack_marlin_v2_to_q4_k(reinterpret_cast<const MarlinTileQ4K*>(src), dst, rows, cols);
    }
    if (qt == kMarlinTypeIQ4XS) {
        return unpack_marlin_v2_to_iq4_xs(reinterpret_cast<const MarlinTileIQ4XS*>(src), dst, rows, cols);
    }
    return false;
}

}  // namespace

bool marlin_boot_plan_agx(const MarlinBootOpts& opts, int& adapt_swaps, int& peer_adapt_swaps,
                          bool& no_prefill_borrow) noexcept {
    if (!env().marlin_repack) {
        marlin_set_layers_agx({});
        return false;
    }

    auto refuse = [](const std::string& why) -> bool {
        std::fprintf(stderr,
                     "strata generate: WARNING: STRATA_MARLIN_REPACK is off for this start: %s; "
                     "expert slots stay raw GGUF blocks\n",
                     why.c_str());
        marlin_set_layers_agx({});
        return false;
    };

    if (opts.nibble_any_on) return refuse("STRATA_EXPERT_NIBBLE is already active");
    if (opts.kv_grow) return refuse("--kv-grow moves expert slots at raw GGUF size");
    if (opts.vram_elastic) return refuse("--vram-elastic refills slots with raw GGUF blobs");
    if (opts.peer_on) return refuse("--peer-device cache holds raw GGUF blobs");
    if (opts.any_remote_cache) return refuse("--expert-cache-device1..3 remote caches hold raw GGUF blobs");
    if (opts.no_capture) return refuse("--no-capture runs single-token layer path instead of verifier");
    if (opts.spec <= 0 && opts.batch < 2) return refuse("requires verifier path (--spec >= 1 or --batch >= 2)");
    if (!opts.has_expert_profile) return refuse("requires --expert-profile for 100% VRAM residency");
    if (opts.expert_cache == 0) return refuse("--expert-cache 0 leaves no VRAM slots to repack");

    const std::string env_why = check_marlin_env_conflicts();
    if (!env_why.empty()) return refuse(env_why);

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        (void) cudaGetLastError();
        return refuse("no CUDA device available");
    }
    for (int d = 0; d < dev_count; ++d) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return refuse("cannot query CUDA" + std::to_string(d) + " properties");
        }
        if (p.major < 8) {
            return refuse("CUDA" + std::to_string(d) + " (" + std::string(p.name) +
                          ") is compute capability " + std::to_string(p.major) + "." +
                          std::to_string(p.minor) + " (requires sm_80+)");
        }
    }

    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || lay.n_layers <= 0 || lay.fmt.size() < static_cast<size_t>(lay.n_layers)) {
        return refuse("requires a native GGUF expert pack");
    }
#if defined(STRATA_HAVE_Q4S)
    if (lay.sk) return refuse("Q4S variable-slab .strata packs are not eligible");
#endif

    std::vector<MarlinLayerSpec> specs(static_cast<size_t>(lay.n_layers));
    int64_t n_on = 0;
    uint64_t extra_bytes = 0;
    const int64_t stage_cap_mib = moe_kqp_marlin_env().marlin_stage_max_extra_mib;
    const uint64_t per_stage_extra_cap =
        (stage_cap_mib > 0) ? (static_cast<uint64_t>(stage_cap_mib) * 1048576ull) : ~static_cast<uint64_t>(0u);
    const int64_t est_stages = std::max<int64_t>(1, static_cast<int64_t>(dev_count));
    const int64_t layers_per_stage = std::max<int64_t>(1, (lay.n_layers + est_stages - 1) / est_stages);
    std::vector<uint64_t> stage_extra(static_cast<size_t>(est_stages), 0ull);

    for (int64_t l = 0; l < lay.n_layers; ++l) {
        const auto& f = lay.fmt[static_cast<size_t>(l)];
        MarlinLayerSpec sp{};
        sp.gu_type = f.gu_type;
        sp.d_type = f.d_type;
        sp.n_embd = f.n_embd;
        sp.n_ff = f.n_ff;
        sp.raw_bytes = lay.blob_bytes(l);
        sp.raw_up_off = f.up_off;
        sp.raw_down_off = f.down_off;
        sp.slot_bytes = sp.raw_bytes;

        const bool geom_ok = (f.n_embd == 2048 && f.n_ff == 512);
        const bool clean_ok = (!f.had_gu && !f.had_d && f.tail_off == 0);
        if (geom_ok && clean_ok && marlin_type_ok_runtime(f.gu_type) && marlin_type_ok_runtime(f.d_type)) {
            const uint64_t gu_pay = static_cast<uint64_t>(marlin_v2_payload_bytes(f.gu_type, f.n_ff, f.n_embd));
            const uint64_t dn_pay = static_cast<uint64_t>(marlin_v2_payload_bytes(f.d_type, f.n_embd, f.n_ff));
            const uint64_t raw_gu = static_cast<uint64_t>(marlin_v2_raw_bytes(f.gu_type, f.n_ff, f.n_embd));
            const uint64_t raw_dn = static_cast<uint64_t>(marlin_v2_raw_bytes(f.d_type, f.n_embd, f.n_ff));
            const bool offsets_match =
                (gu_pay > 0 && dn_pay > 0 && raw_gu > 0 && raw_dn > 0 &&
                 f.up_off == raw_gu && f.down_off == 2ull * raw_gu &&
                 sp.raw_bytes >= f.down_off + raw_dn);
            if (offsets_match) {
                const uint64_t slot_b = 2ull * gu_pay + dn_pay;
                const uint64_t raw_aligned = (sp.raw_bytes + 255ull) & ~255ull;
                const uint64_t marlin_aligned = (slot_b + 255ull) & ~255ull;
                const uint64_t delta_b = (marlin_aligned > raw_aligned)
                    ? ((marlin_aligned - raw_aligned) * static_cast<uint64_t>(lay.n_expert))
                    : 0ull;
                const size_t st_idx = static_cast<size_t>(std::min<int64_t>(est_stages - 1, l / layers_per_stage));
                if (stage_cap_mib <= 0 || (stage_extra[st_idx] + delta_b <= per_stage_extra_cap)) {
                    sp.on = true;
                    sp.marlin_up_off = gu_pay;
                    sp.marlin_down_off = 2ull * gu_pay;
                    sp.slot_bytes = slot_b;
                    stage_extra[st_idx] += delta_b;
                    extra_bytes += delta_b;
                    ++n_on;
                }
            }
        }
        specs[static_cast<size_t>(l)] = sp;
    }

    if (n_on == 0) {
        return refuse("no trunk MoE layer matches eligible (IQ4_XS/Q4_K, 2048x512) Marlin layout");
    }

    marlin_set_layers_agx(std::move(specs));
    adapt_swaps = 0;
    peer_adapt_swaps = 0;
    no_prefill_borrow = true;

    std::fprintf(stderr,
                 "strata generate: STRATA_MARLIN_REPACK=1: %lld of %lld layers planned for in-slot "
                 "Marlin repack (IQ4_XS/Q4_K), +%.1f MiB total VRAM (+48 KiB/expert), "
                 "adapt_swaps=0, no_prefill_borrow=1\n",
                 static_cast<long long>(n_on), static_cast<long long>(lay.n_layers),
                 static_cast<double>(extra_bytes) / 1048576.0);
    return true;
}

bool marlin_repack_all_caches_agx(const std::vector<MarlinStageCache>& caches,
                                  int64_t n_layers, int64_t n_expert, std::string& err) noexcept {
    if (!marlin_any_on_agx()) return true;
    if (n_layers <= 0 || n_expert <= 0) {
        err = "invalid model layer/expert counts";
        return false;
    }

    // Pass 1: Verify 100% VRAM residency and slot room across ALL Marlin layers BEFORE mutating any slot.
    std::vector<uint8_t> layer_covered(static_cast<size_t>(n_layers), 0u);
    for (const auto& sc : caches) {
        const int64_t lb = std::max<int64_t>(0, sc.lb);
        const int64_t le = std::min<int64_t>(n_layers, sc.le);
        for (int64_t l = lb; l < le; ++l) {
            if (!marlin_layer_on_agx(l)) continue;
            const MarlinLayerSpec& sp = marlin_layer_spec_agx(l);
            if (sc.cache == nullptr || !sc.cache->valid()) {
                err = "layer " + std::to_string(l) + " has no valid ExpertCache";
                return false;
            }
            int64_t missing = 0;
            int64_t first_missing = -1;
            for (int64_t e = 0; e < n_expert; ++e) {
                const int32_t slot = sc.cache->slot_of(l, e);
                if (slot == strata::core::kNotResident) {
                    if (first_missing < 0) first_missing = e;
                    ++missing;
                    continue;
                }
                if (sc.cache->slot_room(slot) < sp.slot_bytes) {
                    err = "layer " + std::to_string(l) + " expert " + std::to_string(e) +
                          " slot room " + std::to_string(sc.cache->slot_room(slot)) +
                          " < required Marlin bytes " + std::to_string(sp.slot_bytes);
                    return false;
                }
            }
            if (missing > 0) {
                err = "layer " + std::to_string(l) + " has " + std::to_string(missing) + " of " +
                      std::to_string(n_expert) + " experts non-resident in VRAM (first=" +
                      std::to_string(first_missing) + "); 100% residency required";
                return false;
            }
            layer_covered[static_cast<size_t>(l)] = 1u;
        }
    }
    for (int64_t l = 0; l < n_layers; ++l) {
        if (marlin_layer_on_agx(l) && layer_covered[static_cast<size_t>(l)] == 0u) {
            err = "Marlin layer " + std::to_string(l) + " is not owned by any stage ExpertCache";
            return false;
        }
    }

    // Pass 2: Per-GPU in-slot D2D repack + CPU bit-exact & lossless round-trip check + seal + registry.
    for (const auto& sc : caches) {
        if (sc.cache == nullptr || !sc.cache->valid()) continue;
        int real_dev = sc.dev;
        if (real_dev < 0) {
            if (cudaGetDevice(&real_dev) != cudaSuccess) {
                (void) cudaGetLastError();
                real_dev = 0;
            }
        }
        ScopedCudaDevice on_dev(real_dev);

        const int64_t lb = std::max<int64_t>(0, sc.lb);
        const int64_t le = std::min<int64_t>(n_layers, sc.le);

        uint64_t max_raw = 0;
        int64_t stage_layers = 0;
        for (int64_t l = lb; l < le; ++l) {
            if (!marlin_layer_on_agx(l)) continue;
            max_raw = std::max<uint64_t>(max_raw, marlin_layer_spec_agx(l).raw_bytes);
            ++stage_layers;
        }

        if (stage_layers == 0) {
            sc.cache->seal();
            marlin_register_device_slots_agx(real_dev, 0u, 0u, {});
            continue;
        }

        const auto t0 = std::chrono::steady_clock::now();
        uint8_t* d_tmp = nullptr;
        cudaStream_t stream = nullptr;
        auto cleanup = [&]() noexcept {
            if (d_tmp != nullptr) { (void) cudaFree(d_tmp); d_tmp = nullptr; }
            if (stream != nullptr) { (void) cudaStreamDestroy(stream); stream = nullptr; }
        };

        cudaError_t ce = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        if (ce != cudaSuccess) {
            err = std::string("CUDA") + std::to_string(real_dev) + " stream create failed: " + cudaGetErrorString(ce);
            cleanup();
            return false;
        }
        ce = cudaMalloc(&d_tmp, static_cast<size_t>(max_raw));
        if (ce != cudaSuccess) {
            err = std::string("CUDA") + std::to_string(real_dev) + " transient scratch alloc (" +
                  std::to_string(max_raw) + " B) failed: " + cudaGetErrorString(ce);
            cleanup();
            return false;
        }

        std::vector<std::pair<uintptr_t, int16_t>> stage_slots;
        stage_slots.reserve(static_cast<size_t>(stage_layers * n_expert));
        std::vector<uint8_t> h_raw, h_gpu_marlin, h_cpu_marlin, h_roundtrip;
        uintptr_t min_addr = ~static_cast<uintptr_t>(0u);
        uintptr_t max_end = 0u;
        int64_t repacked_slots = 0;

        for (int64_t l = lb; l < le; ++l) {
            if (!marlin_layer_on_agx(l)) continue;
            const MarlinLayerSpec& sp = marlin_layer_spec_agx(l);
            for (int64_t e = 0; e < n_expert; ++e) {
                const int32_t slot = sc.cache->slot_of(l, e);
                uint8_t* const slot_ptr = sc.cache->device_slot(slot);
                const uintptr_t addr = reinterpret_cast<uintptr_t>(slot_ptr);
                if (addr < min_addr) min_addr = addr;
                if (addr + static_cast<uintptr_t>(sp.slot_bytes) > max_end) {
                    max_end = addr + static_cast<uintptr_t>(sp.slot_bytes);
                }

                ce = cudaMemcpyAsync(d_tmp, slot_ptr, static_cast<size_t>(sp.raw_bytes),
                                     cudaMemcpyDeviceToDevice, stream);
                if (ce != cudaSuccess) {
                    err = "CUDA" + std::to_string(real_dev) + " D2D staging copy failed at L" +
                          std::to_string(l) + " E" + std::to_string(e) + ": " + cudaGetErrorString(ce);
                    cleanup();
                    return false;
                }
                const bool ok_g = cuda::marlin_repack_gpu_agx(
                    sp.gu_type, d_tmp, slot_ptr, sp.n_ff, sp.n_embd, stream, /*force_enable=*/true);
                const bool ok_u = ok_g && cuda::marlin_repack_gpu_agx(
                    sp.gu_type, d_tmp + sp.raw_up_off, slot_ptr + sp.marlin_up_off,
                    sp.n_ff, sp.n_embd, stream, /*force_enable=*/true);
                const bool ok_d = ok_u && cuda::marlin_repack_gpu_agx(
                    sp.d_type, d_tmp + sp.raw_down_off, slot_ptr + sp.marlin_down_off,
                    sp.n_embd, sp.n_ff, stream, /*force_enable=*/true);
                if (!ok_d) {
                    err = "CUDA" + std::to_string(real_dev) + " marlin_repack_gpu_agx failed at L" +
                          std::to_string(l) + " E" + std::to_string(e);
                    cleanup();
                    return false;
                }

                // Bit-exact GPU-vs-CPU repack + lossless round-trip verification on expert 0 of every Marlin layer.
                if (e == 0) {
                    ce = cudaStreamSynchronize(stream);
                    if (ce != cudaSuccess) {
                        err = "CUDA" + std::to_string(real_dev) + " sync failed at L" +
                              std::to_string(l) + " E0: " + cudaGetErrorString(ce);
                        cleanup();
                        return false;
                    }
                    h_raw.resize(static_cast<size_t>(sp.raw_bytes));
                    h_gpu_marlin.resize(static_cast<size_t>(sp.slot_bytes));
                    h_cpu_marlin.assign(static_cast<size_t>(sp.slot_bytes), 0u);
                    h_roundtrip.assign(static_cast<size_t>(sp.raw_bytes), 0u);
                    if (cudaMemcpy(h_raw.data(), d_tmp, h_raw.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
                        cudaMemcpy(h_gpu_marlin.data(), slot_ptr, h_gpu_marlin.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        err = "CUDA" + std::to_string(real_dev) + " D2H verify readback failed at L" + std::to_string(l);
                        cleanup();
                        return false;
                    }
                    const bool cpu_ok =
                        repack_cpu_one(sp.gu_type, h_raw.data(), h_cpu_marlin.data(), sp.n_ff, sp.n_embd) &&
                        repack_cpu_one(sp.gu_type, h_raw.data() + sp.raw_up_off,
                                       h_cpu_marlin.data() + sp.marlin_up_off, sp.n_ff, sp.n_embd) &&
                        repack_cpu_one(sp.d_type, h_raw.data() + sp.raw_down_off,
                                       h_cpu_marlin.data() + sp.marlin_down_off, sp.n_embd, sp.n_ff);
                    if (!cpu_ok || std::memcmp(h_gpu_marlin.data(), h_cpu_marlin.data(), h_gpu_marlin.size()) != 0) {
                        err = "CUDA" + std::to_string(real_dev) + " GPU vs CPU Marlin repack mismatch at L" +
                              std::to_string(l) + " E0";
                        cleanup();
                        return false;
                    }
                    const bool rt_ok =
                        unpack_cpu_one(sp.gu_type, h_gpu_marlin.data(), h_roundtrip.data(), sp.n_ff, sp.n_embd) &&
                        unpack_cpu_one(sp.gu_type, h_gpu_marlin.data() + sp.marlin_up_off,
                                       h_roundtrip.data() + sp.raw_up_off, sp.n_ff, sp.n_embd) &&
                        unpack_cpu_one(sp.d_type, h_gpu_marlin.data() + sp.marlin_down_off,
                                       h_roundtrip.data() + sp.raw_down_off, sp.n_embd, sp.n_ff);
                    const uint64_t check_raw = sp.raw_down_off +
                        static_cast<uint64_t>(marlin_v2_raw_bytes(sp.d_type, sp.n_embd, sp.n_ff));
                    if (!rt_ok || std::memcmp(h_roundtrip.data(), h_raw.data(), static_cast<size_t>(check_raw)) != 0) {
                        err = "CUDA" + std::to_string(real_dev) + " lossless Marlin unpack round-trip failed at L" +
                              std::to_string(l) + " E0";
                        cleanup();
                        return false;
                    }
                }

                stage_slots.emplace_back(addr, static_cast<int16_t>(l));
                ++repacked_slots;
            }
        }

        ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) {
            err = "CUDA" + std::to_string(real_dev) + " final repack sync failed: " + cudaGetErrorString(ce);
            cleanup();
            return false;
        }
        cleanup();

        sc.cache->seal();
        std::sort(stage_slots.begin(), stage_slots.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        marlin_register_device_slots_agx(real_dev, min_addr, max_end, std::move(stage_slots));

        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
                     "strata generate: STRATA_MARLIN_REPACK: CUDA%d: repacked %lld slots across %lld layers "
                     "in %.1f ms (bit-exact CPU round-trip verified; cache sealed)\n",
                     real_dev, static_cast<long long>(repacked_slots), static_cast<long long>(stage_layers), ms);
    }

    return true;
}

}  // namespace strata::agx
