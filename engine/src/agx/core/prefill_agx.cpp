// engine/src/agx/core/prefill_agx.cpp - Lane A Prefill host orchestration sidecar.
//
// Houses:
//   - PF_ASYNC_PP4 staged prefill async D2H/H2D side streams + event-only handoff (B-17)
//   - Optional partial-P2P stage handoff probe (STRATA_PARTIAL_P2P=1)
//   - GDN_BF16OUT QKV/Z BF16-output projection helper (clamped strictly to T >= 256)
//   - Per-Prefill* lifecycle table cleanup on Prefill::~Prefill()
//
// Strictly gated behind STRATA_AGX_EXT (q4_lite only -> flash_next 0-byte / 0-symbol diff).

#ifdef STRATA_AGX_EXT

#include "strata/agx/dispatch_prefill.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/ext_prefill.hpp"

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
#include <cuda_runtime.h>
#define STRATA_AGX_PREFILL_CUDA 1
#endif

#include <atomic>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace strata::agx::prefill {
namespace {

std::mutex g_pf_mu;
std::unordered_map<const void*, std::unique_ptr<PrefillLaneAState>> g_pf_states;

PrefillLaneAState* get_or_create_state(const void* key, int device) {
    std::lock_guard<std::mutex> lk(g_pf_mu);
    auto& slot = g_pf_states[key];
    if (!slot) {
        slot = std::make_unique<PrefillLaneAState>();
        slot->device = device;
    }
    return slot.get();
}

PrefillLaneAState* find_state(const void* key) {
    std::lock_guard<std::mutex> lk(g_pf_mu);
    auto it = g_pf_states.find(key);
    return it == g_pf_states.end() ? nullptr : it->second.get();
}

#ifdef STRATA_AGX_PREFILL_CUDA

bool ensure_stream(void*& st, int device, std::string& err, const char* label) {
    if (st != nullptr) return true;
    int prev = 0;
    (void) cudaGetDevice(&prev);
    if (device >= 0 && cudaSetDevice(device) != cudaSuccess) {
        err = std::string("agx prefill: cudaSetDevice failed for ") + label;
        return false;
    }
    cudaStream_t cs = nullptr;
    const cudaError_t e = cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking);
    if (device >= 0 && prev != device) (void) cudaSetDevice(prev);
    if (e != cudaSuccess) {
        err = std::string("agx prefill: create stream failed for ") + label + ": " + cudaGetErrorString(e);
        return false;
    }
    st = cs;
    return true;
}

bool ensure_event(void*& ev, int device, std::string& err, const char* label) {
    if (ev != nullptr) return true;
    int prev = 0;
    (void) cudaGetDevice(&prev);
    if (device >= 0 && cudaSetDevice(device) != cudaSuccess) {
        err = std::string("agx prefill: cudaSetDevice failed for ") + label;
        return false;
    }
    cudaEvent_t ce = nullptr;
    const cudaError_t e = cudaEventCreateWithFlags(&ce, cudaEventDisableTiming);
    if (device >= 0 && prev != device) (void) cudaSetDevice(prev);
    if (e != cudaSuccess) {
        err = std::string("agx prefill: create event failed for ") + label + ": " + cudaGetErrorString(e);
        return false;
    }
    ev = ce;
    return true;
}

bool probe_partial_p2p(PrefillLaneAState& st, int src_dev, int dst_dev) {
    if (!flags().partial_p2p || src_dev < 0 || dst_dev < 0 || src_dev == dst_dev) return false;
    if (st.peer_probed && st.peer_dev == dst_dev) return st.peer_ok;
    st.peer_probed = true;
    st.peer_dev = dst_dev;
    st.peer_ok = false;
    int can01 = 0, can10 = 0;
    if (cudaDeviceCanAccessPeer(&can01, src_dev, dst_dev) != cudaSuccess ||
        cudaDeviceCanAccessPeer(&can10, dst_dev, src_dev) != cudaSuccess ||
        !can01 || !can10) {
        (void) cudaGetLastError();
        return false;
    }
    int prev = 0;
    (void) cudaGetDevice(&prev);
    (void) cudaSetDevice(src_dev);
    cudaError_t pe0 = cudaDeviceEnablePeerAccess(dst_dev, 0);
    if (pe0 == cudaErrorPeerAccessAlreadyEnabled) (void) cudaGetLastError();
    (void) cudaSetDevice(dst_dev);
    cudaError_t pe1 = cudaDeviceEnablePeerAccess(src_dev, 0);
    if (pe1 == cudaErrorPeerAccessAlreadyEnabled) (void) cudaGetLastError();
    (void) cudaSetDevice(prev);
    st.peer_ok = (pe0 == cudaSuccess || pe0 == cudaErrorPeerAccessAlreadyEnabled) &&
                 (pe1 == cudaSuccess || pe1 == cudaErrorPeerAccessAlreadyEnabled);
    return st.peer_ok;
}

void destroy_state(PrefillLaneAState& st) noexcept {
    int prev = 0;
    (void) cudaGetDevice(&prev);
    if (st.device >= 0) (void) cudaSetDevice(st.device);
    for (int i = 0; i < kMaxAsyncRingWins; ++i) {
        if (st.comp_done_ev[i]) (void) cudaEventDestroy(static_cast<cudaEvent_t>(st.comp_done_ev[i]));
        if (st.d2h_done_ev[i]) (void) cudaEventDestroy(static_cast<cudaEvent_t>(st.d2h_done_ev[i]));
        if (st.h2d_done_ev[i]) (void) cudaEventDestroy(static_cast<cudaEvent_t>(st.h2d_done_ev[i]));
        if (st.recv_consumed_ev[i]) (void) cudaEventDestroy(static_cast<cudaEvent_t>(st.recv_consumed_ev[i]));
    }
    if (st.d2h_stream) (void) cudaStreamDestroy(static_cast<cudaStream_t>(st.d2h_stream));
    if (st.h2d_stream) (void) cudaStreamDestroy(static_cast<cudaStream_t>(st.h2d_stream));
    if (st.device >= 0 && prev != st.device) (void) cudaSetDevice(prev);
}

#endif  // STRATA_AGX_PREFILL_CUDA

}  // namespace

void prefill_destroy(const void* prefill_key) noexcept {
#ifdef STRATA_AGX_PREFILL_CUDA
    std::unique_ptr<PrefillLaneAState> owned;
    {
        std::lock_guard<std::mutex> lk(g_pf_mu);
        auto it = g_pf_states.find(prefill_key);
        if (it == g_pf_states.end()) return;
        owned = std::move(it->second);
        g_pf_states.erase(it);
    }
    if (owned) destroy_state(*owned);
#else
    (void) prefill_key;
#endif
}

void try_gdn_bf16out_qkvz(const void* gemm_key, void* stream, uint16_t* scratch, int64_t scratch_elems,
                          bool f16_io, bool kva_state_only, bool kva_gdn_norm, bool loop_on,
                          int64_t T, int64_t C, int64_t ZV, int64_t N,
                          const uint16_t* mixed_h, int wqkv_type, const void* wqkv_data,
                          int wg_type, const void* wg_data,
                          float* qkv_buf, float* z_buf, const void* conv_w,
                          const void* hbuf, const void* state, const void* y_buf,
                          bool& qkv_is_bf16, bool& z_is_bf16) {
#ifdef STRATA_AGX_PREFILL_CUDA
    if (!gdn_bf16out_effective(T) || f16_io || kva_state_only || loop_on) return;
    if (!mixed_h || !wqkv_data || !wg_data || !qkv_buf || !z_buf) return;
    if (!gdn_conv_recurrence_fused_bf16_ready(qkv_buf, conv_w, hbuf, state, y_buf, T)) return;
    qkv_is_bf16 = try_gemm_native_i8_bf16_out(
        gemm_key, stream, scratch, scratch_elems,
        mixed_h, wqkv_type, wqkv_data,
        reinterpret_cast<uint16_t*>(qkv_buf), T, C, N);
    if (qkv_is_bf16 && (!kva_state_only || kva_gdn_norm)) {
        z_is_bf16 = try_gemm_native_i8_bf16_out(
            gemm_key, stream, scratch, scratch_elems,
            mixed_h, wg_type, wg_data,
            reinterpret_cast<uint16_t*>(z_buf), T, ZV, N);
    }
#else
    (void) gemm_key; (void) stream; (void) scratch; (void) scratch_elems;
    (void) f16_io; (void) kva_state_only; (void) kva_gdn_norm; (void) loop_on;
    (void) T; (void) C; (void) ZV; (void) N; (void) mixed_h;
    (void) wqkv_type; (void) wqkv_data; (void) wg_type; (void) wg_data;
    (void) qkv_buf; (void) z_buf; (void) conv_w; (void) hbuf; (void) state; (void) y_buf;
    (void) qkv_is_bf16; (void) z_is_bf16;
#endif
}

int64_t resolve_pp4_micro_chunk(int64_t n, int64_t chunk_size, bool is_first, bool has_next,
                                bool fused_bufs, int64_t stream_all_min_tok, int64_t tail_room_tok) noexcept {
    const auto& fl = flags();
    const int64_t micro_cfg = fl.pf_micro_chunk;
    if (!is_first || !has_next || micro_cfg <= 0 || chunk_size <= 0) return chunk_size;
    if (n < 4096 || micro_cfg >= chunk_size) return chunk_size;
    const int64_t eff = micro_cfg;
    if (fused_bufs) {
        const int64_t rem = n % eff;
        if ((eff < stream_all_min_tok && eff > tail_room_tok) ||
            (rem > 0 && rem < stream_all_min_tok && rem > tail_room_tok)) {
            return chunk_size;
        }
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "strata prefill: PP4 micro-chunking enabled (STRATA_QWEN4_PF_MICRO_CHUNK=%lld, "
                     "ACTIVE=%lld, adaptive=%d, chunk %lld -> %lld)\n",
                     (long long) micro_cfg, (long long) fl.pf_micro_chunk_active,
                     fl.adaptive_byield ? 1 : 0, (long long) chunk_size, (long long) eff);
    }
    return eff;
}

bool try_async_pp4_recv(const void* prefill_key, int device, void* compute_stream,
                        float* dst_R, const float* hand_in, const void* hand_ev,
                        int hand_pieces, int64_t c0, int64_t T, int64_t n, int64_t D,
                        bool& ok_out, std::string& err) {
#ifdef STRATA_AGX_PREFILL_CUDA
    const auto& fl = flags();
    const bool active = fl.pf_async_pp4 || fl.pf_pipeline_overlap || (fl.pf_async_ring_wins >= 2);
    if (!active || hand_in == nullptr || hand_ev == nullptr || hand_pieces != 0) return false;
    if (hand_in == dst_R || T < 512) return false;
    (void) n;

    PrefillLaneAState* st = get_or_create_state(prefill_key, device);
    if (!ensure_stream(st->h2d_stream, device, err, "h2d_side")) {
        ok_out = false;
        return true;
    }
    const int rx_slot = (st->pending_rx_slot >= 0 && st->pending_rx_slot < kMaxAsyncRingWins)
                            ? st->pending_rx_slot
                            : 0;
    if (!ensure_event(st->h2d_done_ev[rx_slot], device, err, "h2d_done")) {
        ok_out = false;
        return true;
    }

    auto h2d = static_cast<cudaStream_t>(st->h2d_stream);
    auto cs = static_cast<cudaStream_t>(compute_stream);
    auto d2h_ev = static_cast<cudaEvent_t>(const_cast<void*>(hand_ev));
    auto h2d_ev = static_cast<cudaEvent_t>(st->h2d_done_ev[rx_slot]);

    cudaError_t e = cudaStreamWaitEvent(h2d, d2h_ev, 0);
    if (e == cudaSuccess) {
        e = cudaMemcpyAsync(dst_R, hand_in + static_cast<size_t>(c0) * static_cast<size_t>(D),
                            static_cast<size_t>(T) * static_cast<size_t>(D) * sizeof(float),
                            cudaMemcpyHostToDevice, h2d);
    }
    if (e == cudaSuccess) e = cudaEventRecord(h2d_ev, h2d);
    if (e == cudaSuccess) e = cudaStreamWaitEvent(cs, h2d_ev, 0);
    if (e != cudaSuccess) {
        err = std::string("prefill: async PP4 H2D hand-off failed: ") + cudaGetErrorString(e);
        ok_out = false;
        return true;
    }
    if (!st->logged_banner) {
        st->logged_banner = true;
        std::fprintf(stderr, "strata prefill: async PP4 chunk hand-off enabled (STRATA_QWEN4_PF_ASYNC_PP4=1)\n");
    }
    ok_out = true;
    return true;
#else
    (void) prefill_key; (void) device; (void) compute_stream;
    (void) dst_R; (void) hand_in; (void) hand_ev; (void) hand_pieces;
    (void) c0; (void) T; (void) n; (void) D; (void) ok_out; (void) err;
    return false;
#endif
}

bool try_async_pp4_send(const void* prefill_key, const void* next_key,
                        int src_device, int dst_device, void* compute_stream,
                        const float* src_R, float* dst_R_peer, float* host_slot,
                        int64_t T, int64_t D, bool sync_needed,
                        const void*& out_ev, bool& used_p2p, bool& ok_out, std::string& err) {
#ifdef STRATA_AGX_PREFILL_CUDA
    const auto& fl = flags();
    const bool active = fl.pf_async_pp4 || fl.pf_pipeline_overlap || (fl.pf_async_ring_wins >= 2);
    if (!active || T < 512 || host_slot == nullptr) return false;

    PrefillLaneAState* st = get_or_create_state(prefill_key, src_device);
    const int wins = (fl.pf_async_ring_wins >= 2) ? fl.pf_async_ring_wins : 2;
    const int slot = st->tx_slot % wins;
    st->tx_slot = (slot + 1) % wins;

    if (!ensure_stream(st->d2h_stream, src_device, err, "d2h_side") ||
        !ensure_event(st->comp_done_ev[slot], src_device, err, "comp_done") ||
        !ensure_event(st->d2h_done_ev[slot], src_device, err, "d2h_done")) {
        ok_out = false;
        return true;
    }

    auto cs = static_cast<cudaStream_t>(compute_stream);
    auto d2h = static_cast<cudaStream_t>(st->d2h_stream);
    auto comp_ev = static_cast<cudaEvent_t>(st->comp_done_ev[slot]);
    auto d2h_ev = static_cast<cudaEvent_t>(st->d2h_done_ev[slot]);

    const size_t bytes = static_cast<size_t>(T) * static_cast<size_t>(D) * sizeof(float);
    used_p2p = (dst_R_peer != nullptr) && probe_partial_p2p(*st, src_device, dst_device);

    cudaError_t e = cudaEventRecord(comp_ev, cs);
    if (e == cudaSuccess) e = cudaStreamWaitEvent(d2h, comp_ev, 0);
    if (e == cudaSuccess) {
        if (used_p2p) {
            e = cudaMemcpyPeerAsync(dst_R_peer, dst_device, src_R, src_device, bytes, d2h);
        } else {
            e = cudaMemcpyAsync(host_slot, src_R, bytes, cudaMemcpyDeviceToHost, d2h);
        }
    }
    if (e == cudaSuccess) e = cudaEventRecord(d2h_ev, d2h);
    if (e == cudaSuccess && sync_needed) e = cudaEventSynchronize(comp_ev);
    if (e != cudaSuccess) {
        err = std::string("prefill: async PP4 send failed: ") + cudaGetErrorString(e);
        ok_out = false;
        return true;
    }
    out_ev = st->d2h_done_ev[slot];
    if (next_key != nullptr) {
        PrefillLaneAState* nst = get_or_create_state(next_key, dst_device);
        nst->pending_rx_slot = slot;
        nst->pending_rx_ev = st->d2h_done_ev[slot];
        nst->pending_rx_host = host_slot;
        nst->pending_rx_rows = T;
    } else {
        (void) find_state(prefill_key);
    }
    ok_out = true;
    return true;
#else
    (void) prefill_key; (void) next_key; (void) src_device; (void) dst_device;
    (void) compute_stream; (void) src_R; (void) dst_R_peer; (void) host_slot;
    (void) T; (void) D; (void) sync_needed; (void) out_ev; (void) used_p2p;
    (void) ok_out; (void) err;
    return false;
#endif
}

}  // namespace strata::agx::prefill

#endif  // STRATA_AGX_EXT
