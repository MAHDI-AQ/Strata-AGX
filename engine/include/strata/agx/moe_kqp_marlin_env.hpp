// include/strata/agx/moe_kqp_marlin_env.hpp - AGX opt-in env flags for MoE hybrid prefill
// dispatch, SH9 widening on sm_80+, Marlin decode/VRAM tuning, and routed-weight L2::evict_first.
//
// All defaults keep upstream v0.2.42 baseline 100% invariant unless explicitly enabled.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace strata::agx {

struct MoeKqpMarlinEnv {
    bool pf_moe_hybrid_dispatch = false;      // STRATA_PF_MOE_HYBRID_DISPATCH=1 (default 0)
    uint32_t pf_moe_2cta_pair_mask = 0u;      // STRATA_PF_MOE_2CTA_PAIR_MASK (default 0 = auto quant-pair crossover)
    int64_t pf_moe_hybrid_tr64_max_t = 1024;  // STRATA_PF_MOE_HYBRID_TR64_MAX_T (default 1024 tokens)
    int sh9_max_n = 0;                        // STRATA_SH9_MAX_N (default 0 = upstream; 1..32 = opt-in sm_80+ cap)
    bool sh9_ada_all = false;                 // STRATA_SH9_ADA_ALL=1 (default 0 = upstream)
    int marlin_direct_max_entries = 48;       // STRATA_MARLIN_DIRECT_MAX_ENTRIES (default 48 -> covers --spec 4 T=5)
    int marlin_swapab_min_cnt = 3;            // STRATA_MARLIN_SWAPAB_MIN_CNT (default 3, range 2..8)
    int64_t marlin_stage_max_extra_mib = 0;   // STRATA_MARLIN_STAGE_MAX_EXTRA_MIB (default 0 = unlimited; >0 caps per-stage extra bloat MiB)
    bool moe_ro_evict_first = false;          // STRATA_MOE_RO_EVICT_FIRST=1 (default 0 = upstream)
    bool l2_persist_any = false;              // true if STRATA_L2_PERSIST_MIB > 0 or STRATA_SM86_L2_PERSIST_MIB > 0
    bool pf_moe_i8_2cta_explicit_off = false; // true iff STRATA_PF_MOE_I8_2CTA is explicitly set to 0/false/no
    bool pf_moe_kscalar_v3 = false;           // STRATA_PF_MOE_KSCALAR_V3=1|2|3 (default 0 = off; 1/2=v3 BM=64 BN=64, 3=v4 3-bucket BN=128/64/32)
    int pf_moe_kscalar_v3_mode = 0;           // 0=off, 1|2=kscalar_v3, 3=kscalar_v4 Stage 1A (also STRATA_PF_MOE_KSCALAR_V4=1)
    bool pf_moe_ws = false;                   // STRATA_PF_MOE_WS=1 (default 0 = off; 2P/8C 320T warp-specialized kscalar_v3 fork)
    int moe_sh9_w32 = 0;                      // STRATA_MOE_SH9_W32=1|2 (default 0 = off; fused Q8_0 TC shared expert T<=32)
    bool router_fused_wide = false;           // STRATA_ROUTER_FUSED_WIDE=1 (default 0 = off; 256-expert fused router n=1..32)
    bool dense_q6k_nospill = false;           // STRATA_DENSE_Q6K_NOSPILL=1 (default 0 = off; 0-spill Q6_K/Q8_0 exact dense)
    bool t32_dense_2cta = false;              // STRATA_T32_DENSE_2CTA=1 (default 0 = off; 2-CTA/SM 512t T=17..32 Q8_0/Q6_K)
    bool marlin_m1_splitk2 = false;           // STRATA_MARLIN_M1_SPLITK2=1 (default 0 = off; Marlin M=1 GU split-K=2)
    bool pf_moe_kscalar_v3_bn128 = false;     // STRATA_PF_MOE_KSCALAR_V3_BN128=1 (default 0 = off; 2-stage <=48 KiB 2-CTA/SM BN=128 for cnt > 64)
    bool pf_moe_dm_cs = false;                // STRATA_PF_MOE_DM_CS=1 (default 0 = off; st.global.cs streaming stores on m.Dm)
};

namespace detail {

inline bool parse_env_bool_km(const char* name, bool def) noexcept {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
    return true;
}

inline int64_t parse_env_i64_km(const char* name, int64_t def) noexcept {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def;
    char* end = nullptr;
    const long long val = std::strtoll(v, &end, 0);
    return (end != v) ? static_cast<int64_t>(val) : def;
}

inline uint32_t parse_env_u32_km(const char* name, uint32_t def) noexcept {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(v, &end, 0);
    return (end != v) ? static_cast<uint32_t>(val) : def;
}

inline MoeKqpMarlinEnv load_moe_kqp_marlin_env() noexcept {
    MoeKqpMarlinEnv e{};
    e.pf_moe_hybrid_dispatch = parse_env_bool_km("STRATA_PF_MOE_HYBRID_DISPATCH", false);
    e.pf_moe_2cta_pair_mask = parse_env_u32_km("STRATA_PF_MOE_2CTA_PAIR_MASK", 0u);
    const int64_t tr64_t = parse_env_i64_km("STRATA_PF_MOE_HYBRID_TR64_MAX_T", 1024);
    e.pf_moe_hybrid_tr64_max_t = (tr64_t > 0) ? tr64_t : 1024;

    const int64_t sh9_n = parse_env_i64_km("STRATA_SH9_MAX_N", 0);
    if (sh9_n > 0) {
        e.sh9_max_n = static_cast<int>(sh9_n > 32 ? 32 : sh9_n);
    }
    e.sh9_ada_all = parse_env_bool_km("STRATA_SH9_ADA_ALL", false);

    const int64_t direct_ent = parse_env_i64_km("STRATA_MARLIN_DIRECT_MAX_ENTRIES", 48);
    if (direct_ent <= 0) {
        e.marlin_direct_max_entries = 8;
    } else if (direct_ent > 256) {
        e.marlin_direct_max_entries = 256;
    } else {
        e.marlin_direct_max_entries = static_cast<int>(direct_ent);
    }

    const int64_t min_cnt = parse_env_i64_km("STRATA_MARLIN_SWAPAB_MIN_CNT", 3);
    if (min_cnt < 2) e.marlin_swapab_min_cnt = 2;
    else if (min_cnt > 8) e.marlin_swapab_min_cnt = 8;
    else e.marlin_swapab_min_cnt = static_cast<int>(min_cnt);

    const int64_t cap_mib = parse_env_i64_km("STRATA_MARLIN_STAGE_MAX_EXTRA_MIB", 0);
    e.marlin_stage_max_extra_mib = (cap_mib > 0) ? cap_mib : 0;

    e.moe_ro_evict_first = parse_env_bool_km("STRATA_MOE_RO_EVICT_FIRST", false);
    e.l2_persist_any = (parse_env_i64_km("STRATA_L2_PERSIST_MIB", 0) > 0) ||
                       (parse_env_i64_km("STRATA_SM86_L2_PERSIST_MIB", 0) > 0) ||
                       parse_env_bool_km("STRATA_VULCAN_L2_PERSIST", false);
    if (const char* v2 = std::getenv("STRATA_PF_MOE_I8_2CTA"); v2 && v2[0]) {
        e.pf_moe_i8_2cta_explicit_off = !parse_env_bool_km("STRATA_PF_MOE_I8_2CTA", true);
    }
    {
        int64_t kv3_raw = 0;
        if (const char* kv3_s = std::getenv("STRATA_PF_MOE_KSCALAR_V3"); kv3_s && kv3_s[0]) {
            if (kv3_s[0] == 't' || kv3_s[0] == 'T' || kv3_s[0] == 'y' || kv3_s[0] == 'Y') {
                kv3_raw = 1;
            } else if (kv3_s[0] == 'f' || kv3_s[0] == 'F' || kv3_s[0] == 'n' || kv3_s[0] == 'N') {
                kv3_raw = 0;
            } else {
                kv3_raw = parse_env_i64_km("STRATA_PF_MOE_KSCALAR_V3", 0);
            }
        }
        if (kv3_raw < 3 && parse_env_bool_km("STRATA_PF_MOE_KSCALAR_V4", false)) {
            kv3_raw = 3;
        }
        e.pf_moe_kscalar_v3_mode = (kv3_raw >= 3) ? 3 : (kv3_raw >= 2 ? 2 : (kv3_raw == 1 ? 1 : 0));
        e.pf_moe_kscalar_v3 = (e.pf_moe_kscalar_v3_mode >= 1);
    }
    e.pf_moe_ws = parse_env_bool_km("STRATA_PF_MOE_WS", false);
    const int64_t sh9_w32_raw = parse_env_i64_km("STRATA_MOE_SH9_W32", 0);
    e.moe_sh9_w32 = (sh9_w32_raw <= 0) ? 0 : (sh9_w32_raw >= 2 ? 2 : 1);
    e.router_fused_wide = parse_env_bool_km("STRATA_ROUTER_FUSED_WIDE", false);
    e.dense_q6k_nospill = parse_env_bool_km("STRATA_DENSE_Q6K_NOSPILL", false);
    e.t32_dense_2cta = parse_env_bool_km("STRATA_T32_DENSE_2CTA", false);
    e.marlin_m1_splitk2 = parse_env_bool_km("STRATA_MARLIN_M1_SPLITK2", false);
    e.pf_moe_kscalar_v3_bn128 = parse_env_bool_km("STRATA_PF_MOE_KSCALAR_V3_BN128", false);
    e.pf_moe_dm_cs = parse_env_bool_km("STRATA_PF_MOE_DM_CS", false);
    return e;
}

inline std::mutex& moe_kqp_marlin_env_mu() noexcept {
    static std::mutex mu;
    return mu;
}

inline std::atomic<bool>& moe_kqp_marlin_env_inited() noexcept {
    static std::atomic<bool> inited{false};
    return inited;
}

inline MoeKqpMarlinEnv& moe_kqp_marlin_env_storage() noexcept {
    static MoeKqpMarlinEnv val{};
    return val;
}

}  // namespace detail

inline const MoeKqpMarlinEnv& moe_kqp_marlin_env() noexcept {
    if (!detail::moe_kqp_marlin_env_inited().load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(detail::moe_kqp_marlin_env_mu());
        if (!detail::moe_kqp_marlin_env_inited().load(std::memory_order_relaxed)) {
            detail::moe_kqp_marlin_env_storage() = detail::load_moe_kqp_marlin_env();
            detail::moe_kqp_marlin_env_inited().store(true, std::memory_order_release);
        }
    }
    return detail::moe_kqp_marlin_env_storage();
}

inline void reset_moe_kqp_marlin_env_for_tests() noexcept {
    std::lock_guard<std::mutex> lk(detail::moe_kqp_marlin_env_mu());
    detail::moe_kqp_marlin_env_storage() = detail::load_moe_kqp_marlin_env();
    detail::moe_kqp_marlin_env_inited().store(true, std::memory_order_release);
}

// Effective SH9 max-n override for sm_80+ (returns 0 when neither opt-in flag is set).
inline int sh9_agx_opt_max_n() noexcept {
    const auto& e = moe_kqp_marlin_env();
    if (e.sh9_max_n > 0) return e.sh9_max_n;
    if (e.sh9_ada_all) return 16;
    return 0;
}

inline bool sh9_agx_sm80_opt_in() noexcept {
    return sh9_agx_opt_max_n() > 0;
}

inline bool moe_ro_evict_first_enabled() noexcept {
    return moe_kqp_marlin_env().moe_ro_evict_first;
}

inline bool moe_kscalar_pf_l2_allowed() noexcept {
    const auto& e = moe_kqp_marlin_env();
    return !e.l2_persist_any && !e.moe_ro_evict_first;
}

inline bool pf_moe_kscalar_v3_enabled() noexcept {
    return moe_kqp_marlin_env().pf_moe_kscalar_v3;
}

inline int pf_moe_kscalar_v3_mode() noexcept {
    return moe_kqp_marlin_env().pf_moe_kscalar_v3_mode;
}

inline bool pf_moe_kscalar_v4_enabled() noexcept {
    return moe_kqp_marlin_env().pf_moe_kscalar_v3_mode >= 3;
}

inline bool pf_moe_ws_enabled() noexcept {
    return moe_kqp_marlin_env().pf_moe_ws;
}

inline int moe_sh9_w32_mode() noexcept {
    return moe_kqp_marlin_env().moe_sh9_w32;
}

inline bool router_fused_wide_enabled() noexcept {
    return moe_kqp_marlin_env().router_fused_wide;
}

inline int moe_lfuse_agx_max_n() noexcept {
    const auto& e = moe_kqp_marlin_env();
    return (e.moe_sh9_w32 > 0 || e.router_fused_wide) ? 32 : 16;
}

inline bool dense_q6k_nospill_enabled() noexcept {
    return moe_kqp_marlin_env().dense_q6k_nospill;
}

inline bool t32_dense_2cta_enabled() noexcept {
    return moe_kqp_marlin_env().t32_dense_2cta;
}

inline bool marlin_m1_splitk2_enabled() noexcept {
    return moe_kqp_marlin_env().marlin_m1_splitk2;
}

inline bool pf_moe_kscalar_v3_bn128_enabled() noexcept {
    return moe_kqp_marlin_env().pf_moe_kscalar_v3_bn128;
}

inline bool pf_moe_dm_cs_enabled() noexcept {
    return moe_kqp_marlin_env().pf_moe_dm_cs;
}

#if defined(__CUDACC__) && !defined(__HIPCC__)

// Verified identical PTX createpolicy.fractional descriptors on NVIDIA sm_86 and sm_89:
//   createpolicy.fractional.L2::evict_normal.b64 %0, 1.0 -> 0x16f0000000000000ULL
//   createpolicy.fractional.L2::evict_first.b64  %0, 1.0 -> 0x12f0000000000000ULL
// Passing a constant-bank uint64_t policy directly into L2::cache_hint compiles to a single
// ULDC.64 UR*, c[0x3][...] + desc[UR*] with 0 branches, 0 extra GPRs, and 0 stack spill growth.
inline constexpr uint64_t kAgxL2EvictNormalPol = 0x16f0000000000000ULL;
inline constexpr uint64_t kAgxL2EvictFirstPol  = 0x12f0000000000000ULL;

namespace detail {
template <typename SymTag>
inline std::atomic<int>* agx_ro_ef_synced_dev_arr() noexcept {
    static std::atomic<int> synced_dev[64]{};  // 0 = unset/normal, 1 = synced normal, 2 = synced evict_first
    return synced_dev;
}
}  // namespace detail

// Host-side one-time (per device, stream-async & graph-capture-safe) sync of a TU-local __constant__ uint64_t policy.
template <typename SymTag>
inline void agx_sync_ro_ef_const_symbol(const uint64_t& dev_sym, cudaStream_t stream = nullptr) noexcept {
    static constexpr uint64_t kPols[2] = { kAgxL2EvictNormalPol, kAgxL2EvictFirstPol };
    const int want = moe_ro_evict_first_enabled() ? 1 : 0;
    const uint64_t* pol_ptr = &kPols[want];
    std::atomic<int>* synced_dev = detail::agx_ro_ef_synced_dev_arr<SymTag>();
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return;
    }
    const int target_state = want ? 2 : 1;
    const int cur = synced_dev[dev].load(std::memory_order_acquire);
    if (cur == target_state || (cur == 0 && want == 0)) return;
    // Never issue cudaMemcpyToSymbolAsync during CUDA Graph stream capture.
    // Query ONLY a non-null target stream (never legacy stream 0 / nullptr, which can trigger
    // cudaErrorStreamCaptureImplicit when another non-blocking stream on this thread is capturing).
    if (stream != nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_st);
        if (cap_err != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return;
        }
    }
    (void) cudaGetLastError();
    const cudaError_t err = stream
        ? cudaMemcpyToSymbolAsync(dev_sym, pol_ptr, sizeof(uint64_t), 0, cudaMemcpyHostToDevice, stream)
        : cudaMemcpyToSymbol(dev_sym, pol_ptr, sizeof(uint64_t), 0, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        if (stream == nullptr) (void) cudaStreamSynchronize(nullptr);
        synced_dev[dev].store(target_state, std::memory_order_release);
    } else {
        (void) cudaGetLastError();
    }
}

// Multi-GPU pre-capture sync across all visible CUDA devices (PP4 safe: ensures GPUs 1..N-1 are synced
// before their first native_expert_grouped call happens inside cudaStreamBeginCapture!).
template <typename SymTag>
inline void agx_sync_ro_ef_all_devices(const uint64_t& dev_sym) noexcept {
    const int want = moe_ro_evict_first_enabled() ? 1 : 0;
    const uint64_t pol = want ? kAgxL2EvictFirstPol : kAgxL2EvictNormalPol;
    std::atomic<int>* synced_dev = detail::agx_ro_ef_synced_dev_arr<SymTag>();
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        (void) cudaGetLastError();
        return;
    }
    if (n_dev > 64) n_dev = 64;
    const int target_state = want ? 2 : 1;
    bool need_any = false;
    for (int d = 0; d < n_dev; ++d) {
        const int cur = synced_dev[d].load(std::memory_order_acquire);
        if (!(cur == target_state || (cur == 0 && want == 0))) {
            need_any = true;
            break;
        }
    }
    if (!need_any) return;
    int prev_dev = 0;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    (void) cudaGetLastError();
    for (int d = 0; d < n_dev; ++d) {
        const int cur = synced_dev[d].load(std::memory_order_acquire);
        if (cur == target_state || (cur == 0 && want == 0)) continue;
        if (cudaSetDevice(d) == cudaSuccess) {
            if (cudaMemcpyToSymbol(dev_sym, &pol, sizeof(uint64_t), 0, cudaMemcpyHostToDevice) == cudaSuccess) {
                (void) cudaStreamSynchronize(nullptr);
                synced_dev[d].store(target_state, std::memory_order_release);
            } else {
                (void) cudaGetLastError();
            }
        } else {
            (void) cudaGetLastError();
        }
    }
    if (have_prev) {
        (void) cudaSetDevice(prev_dev);
        (void) cudaGetLastError();
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// On sm_80..sm_89, pass the verified constant-bank policy directly (ULDC.64 UR*, 0 branches, 0 spills).
// On sm_90+ (Hopper/Blackwell forward-compat), materialize the policy via official createpolicy PTX.
__device__ __forceinline__ uint64_t agx_resolve_ro_ef_pol(uint64_t pol) {
#if __CUDA_ARCH__ < 900
    return pol;
#else
    uint64_t p_norm, p_ef;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(p_norm));
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p_ef));
    return (pol == kAgxL2EvictFirstPol) ? p_ef : p_norm;
#endif
}

__device__ __forceinline__ void agx_cp16_ro_ef(void* dst, const void* src, uint64_t pol) {
    (void) pol;
    const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(sm), "l"(src) : "memory");
}

__device__ __forceinline__ int agx_ld_ro_ef_b4(const void* x, int i32, uint64_t pol) {
    const int* p = reinterpret_cast<const int*>(x) + i32;
    const uint64_t p_eff = agx_resolve_ro_ef_pol(pol);
    uint32_t v;
    asm("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;\n"
        : "=r"(v) : "l"(p), "l"(p_eff));
    return static_cast<int>(v);
}

template <int OFF_B>
__device__ __forceinline__ int agx_ld_ro_ef_b4_at(const void* base, uint64_t pol) {
    const uint64_t p_eff = agx_resolve_ro_ef_pol(pol);
    uint32_t v;
    if constexpr (OFF_B == 0) {
        asm("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;\n" : "=r"(v) : "l"(base), "l"(p_eff));
    } else {
        asm("ld.global.nc.L2::cache_hint.u32 %0, [%1+%3], %2;\n" : "=r"(v) : "l"(base), "l"(p_eff), "n"(OFF_B));
    }
    return static_cast<int>(v);
}

__device__ __forceinline__ int agx_ld_ro_ef_b2(const void* x, int i32, uint64_t pol) {
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(x) + 2 * i32;
    const uint64_t p_eff = agx_resolve_ro_ef_pol(pol);
    uint16_t lo, hi;
    asm("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;\n"
        : "=h"(lo) : "l"(x16 + 0), "l"(p_eff));
    asm("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;\n"
        : "=h"(hi) : "l"(x16 + 1), "l"(p_eff));
    return static_cast<int>(static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16));
}

__device__ __forceinline__ int agx_ld_ro_ef_b2_or_b4(const void* x, int i32, uint64_t pol) {
    if ((reinterpret_cast<uintptr_t>(x) & 3u) == 0u) return agx_ld_ro_ef_b4(x, i32, pol);
    return agx_ld_ro_ef_b2(x, i32, pol);
}

#else

__device__ __forceinline__ int agx_ld_ro_ef_b4(const void* x, int i32, uint64_t) {
    return reinterpret_cast<const int*>(x)[i32];
}
template <int OFF_B>
__device__ __forceinline__ int agx_ld_ro_ef_b4_at(const void* base, uint64_t) {
    return reinterpret_cast<const int*>(reinterpret_cast<const uint8_t*>(base) + OFF_B)[0];
}
__device__ __forceinline__ int agx_ld_ro_ef_b2(const void* x, int i32, uint64_t) {
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(x) + 2 * i32;
    return static_cast<int>(static_cast<uint32_t>(x16[0]) | (static_cast<uint32_t>(x16[1]) << 16));
}
__device__ __forceinline__ int agx_ld_ro_ef_b2_or_b4(const void* x, int i32, uint64_t) {
    return ((reinterpret_cast<uintptr_t>(x) & 3u) == 0u) ? agx_ld_ro_ef_b4(x, i32, 0ULL) : agx_ld_ro_ef_b2(x, i32, 0ULL);
}

#endif  // __CUDA_ARCH__ >= 800

#define STRATA_AGX_DEF_DEC_RO_EF()                                                                                 \
    __device__ __constant__ uint64_t g_agx_dec_ro_ef = strata::agx::kAgxL2EvictNormalPol;                          \
    struct AgxDecRoEfTag {};                                                                                       \
    __device__ __forceinline__ int ld_ro_ef_b4(const void* x, int i) { return strata::agx::agx_ld_ro_ef_b4(x, i, g_agx_dec_ro_ef); } \
    template<int O> __device__ __forceinline__ int ld_ro_ef_b4_at(const void* x) { return strata::agx::agx_ld_ro_ef_b4_at<O>(x, g_agx_dec_ro_ef); } \
    __device__ __forceinline__ int ld_ro_ef_b24(const void* x, int i) { return strata::agx::agx_ld_ro_ef_b2_or_b4(x, i, g_agx_dec_ro_ef); }

#else

template <typename SymTag>
inline void agx_sync_ro_ef_const_symbol(const uint64_t&, void* = nullptr) noexcept {}
template <typename SymTag>
inline void agx_sync_ro_ef_all_devices(const uint64_t&) noexcept {}

#endif  // __CUDACC__ && !__HIPCC__

}  // namespace strata::agx
