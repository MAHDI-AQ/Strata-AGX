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

#include "strata/agx/cuda/handoff_bf16.cuh"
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

bool ensure_scratch(void*& ptr, size_t& cap, size_t need, int device, void* sync_stream,
                    std::string& err, const char* label) {
    if (ptr != nullptr && cap >= need) return true;
    int prev = 0;
    (void) cudaGetDevice(&prev);
    if (device >= 0 && cudaSetDevice(device) != cudaSuccess) {
        err = std::string("agx prefill: cudaSetDevice failed for ") + label;
        return false;
    }
    constexpr size_t kGuardBytes = size_t(128) << 20;
    size_t free_b = 0, total_b = 0;
    bool ok = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) && (free_b >= need + kGuardBytes);
    void* next_ptr = nullptr;
    if (ok) {
        if (cudaMalloc(&next_ptr, need) == cudaSuccess) {
            if (ptr != nullptr) {
                if (sync_stream != nullptr) {
                    (void) cudaStreamSynchronize(static_cast<cudaStream_t>(sync_stream));
                }
                (void) cudaFree(ptr);
            }
            ptr = next_ptr;
            cap = need;
        } else {
            (void) cudaGetLastError();
            ok = false;
        }
    } else {
        (void) cudaGetLastError();
    }
    if (device >= 0 && prev != device) (void) cudaSetDevice(prev);
    if (!ok) {
        err = std::string("agx prefill: insufficient VRAM for ") + label;
        return false;
    }
    return true;
}

void destroy_state(PrefillLaneAState& st) noexcept {
    int prev = 0;
    (void) cudaGetDevice(&prev);
    if (st.device >= 0) (void) cudaSetDevice(st.device);
    if (st.d2h_stream) (void) cudaStreamSynchronize(static_cast<cudaStream_t>(st.d2h_stream));
    if (st.h2d_stream) (void) cudaStreamSynchronize(static_cast<cudaStream_t>(st.h2d_stream));
    for (int i = 0; i < kMaxAsyncRingWins; ++i) {
        if (st.pack_dev[i]) (void) cudaFree(st.pack_dev[i]);
        if (st.unpack_dev[i]) (void) cudaFree(st.unpack_dev[i]);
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
    (void) hand_ev;
    (void) hand_pieces;
    if (hand_in == nullptr) return false;
    PrefillLaneAState::PendingRxEntry rx{};
    PrefillLaneAState* st = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_pf_mu);
        auto it = g_pf_states.find(prefill_key);
        if (it == g_pf_states.end() || !it->second) return false;
        st = it->second.get();
        int match = -1;
        for (int i = 0; i < kMaxAsyncRingWins; ++i) {
            if (st->pending_rx[i].valid && st->pending_rx[i].ev != nullptr &&
                st->pending_rx[i].host == hand_in) {
                match = i;
                break;
            }
        }
        if (match < 0) return false;
        rx = st->pending_rx[match];
        // Consume immediately so stale entries never replay.
        st->pending_rx[match] = {};
    }

    if (c0 != 0 || T != n || T != rx.rows) {
        if (rx.fmt == 1 || rx.fmt == 2 || rx.p2p || rx.fmt == 3) {
            err = "prefill: async PP4 hand-off shape mismatch (refusing raw FP32 fallback)";
            ok_out = false;
            return true;
        }
        return false;
    }

    const int rx_slot = (rx.slot >= 0 && rx.slot < kMaxAsyncRingWins) ? rx.slot : 0;
    const int fmt = rx.fmt;
    const bool was_p2p = rx.p2p;
    auto d2h_ev = static_cast<cudaEvent_t>(rx.ev);

    auto cs = static_cast<cudaStream_t>(compute_stream);
    if (was_p2p || fmt == 3 || hand_in == dst_R) {
        const cudaError_t e = cudaStreamWaitEvent(cs, d2h_ev, 0);
        if (e != cudaSuccess) {
            err = std::string("prefill: async PP4 P2P wait failed: ") + cudaGetErrorString(e);
            ok_out = false;
            return true;
        }
        ok_out = true;
        return true;
    }

    if (!ensure_stream(st->h2d_stream, device, err, "h2d_side") ||
        !ensure_event(st->h2d_done_ev[rx_slot], device, err, "h2d_done")) {
        ok_out = false;
        return true;
    }
    auto h2d = static_cast<cudaStream_t>(st->h2d_stream);
    auto h2d_ev = static_cast<cudaEvent_t>(st->h2d_done_ev[rx_slot]);

    cudaError_t e = cudaStreamWaitEvent(h2d, d2h_ev, 0);
    if (e == cudaSuccess) {
        const int64_t count = T * D;
        if (fmt == 2) {
            if ((D % strata::kernels::cuda::kHandoffQ8BlockElems) != 0) {
                err = "prefill: async PP4 Q8_0 hand-off requires D divisible by 32";
                ok_out = false;
                return true;
            }
            const size_t q8_bytes = static_cast<size_t>(T) * strata::kernels::cuda::handoff_q8_row_bytes(D);
            if (!ensure_scratch(st->unpack_dev[rx_slot], st->unpack_dev_bytes[rx_slot], q8_bytes,
                                device, st->h2d_stream, err, "handoff_q8_unpack")) {
                ok_out = false;
                return true;
            }
            e = cudaMemcpyAsync(st->unpack_dev[rx_slot], hand_in, q8_bytes, cudaMemcpyHostToDevice, h2d);
            if (e == cudaSuccess) {
                strata::kernels::cuda::unpack_activations_q8_0(
                    static_cast<const uint8_t*>(st->unpack_dev[rx_slot]), dst_R, count, h2d);
                e = cudaGetLastError();
            }
        } else if (fmt == 1) {
            const size_t bf16_bytes = static_cast<size_t>(count) * sizeof(uint16_t);
            if (!ensure_scratch(st->unpack_dev[rx_slot], st->unpack_dev_bytes[rx_slot], bf16_bytes,
                                device, st->h2d_stream, err, "handoff_bf16_unpack")) {
                ok_out = false;
                return true;
            }
            e = cudaMemcpyAsync(st->unpack_dev[rx_slot], hand_in, bf16_bytes, cudaMemcpyHostToDevice, h2d);
            if (e == cudaSuccess) {
                strata::kernels::cuda::unpack_activations_bf16(
                    static_cast<const uint16_t*>(st->unpack_dev[rx_slot]), dst_R, count, h2d);
                e = cudaGetLastError();
            }
        } else {
            e = cudaMemcpyAsync(dst_R, hand_in, static_cast<size_t>(count) * sizeof(float),
                                cudaMemcpyHostToDevice, h2d);
        }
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
        const char* fmt_name = (fmt == 2) ? "q8_0" : ((fmt == 1) ? "bf16" : "fp32");
        std::fprintf(stderr, "strata prefill: async PP4 chunk hand-off enabled (fmt=%s)\n", fmt_name);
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
    const bool active = fl.pf_async_pp4 || fl.pf_pipeline_overlap ||
                        (fl.pf_async_ring_wins >= 2) || fl.handoff_q8 || fl.handoff_bf16;
    if (!active || T < 512 || host_slot == nullptr || next_key == nullptr) return false;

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

    const int64_t count = T * D;
    const size_t fp32_bytes = static_cast<size_t>(count) * sizeof(float);
    used_p2p = (dst_R_peer != nullptr) && probe_partial_p2p(*st, src_device, dst_device);

    int fmt = 0;  // 0=FP32, 1=BF16, 2=Q8_0, 3=P2P-direct
    size_t xfer_bytes = fp32_bytes;
    if (used_p2p) {
        fmt = 3;
    } else if (fl.handoff_q8 && (D % strata::kernels::cuda::kHandoffQ8BlockElems == 0)) {
        const size_t q8_bytes = static_cast<size_t>(T) * strata::kernels::cuda::handoff_q8_row_bytes(D);
        std::string sc_err;
        if (ensure_scratch(st->pack_dev[slot], st->pack_dev_bytes[slot], q8_bytes,
                           src_device, st->d2h_stream, sc_err, "handoff_q8_pack")) {
            fmt = 2;
            xfer_bytes = q8_bytes;
        }
    } else if (fl.handoff_bf16) {
        const size_t bf16_bytes = static_cast<size_t>(count) * sizeof(uint16_t);
        std::string sc_err;
        if (ensure_scratch(st->pack_dev[slot], st->pack_dev_bytes[slot], bf16_bytes,
                           src_device, st->d2h_stream, sc_err, "handoff_bf16_pack")) {
            fmt = 1;
            xfer_bytes = bf16_bytes;
        }
    }

    cudaError_t e = cudaSuccess;
    if (fmt == 1 || fmt == 2) {
        // Ensure prior D2H reading pack_dev[slot] finished before packing the new chunk on cs.
        if (st->pack_in_flight[slot]) {
            e = cudaStreamWaitEvent(cs, d2h_ev, 0);
        }
        if (e == cudaSuccess) {
            if (fmt == 2) {
                strata::kernels::cuda::pack_activations_q8_0(
                    src_R, static_cast<uint8_t*>(st->pack_dev[slot]), count, cs);
            } else {
                strata::kernels::cuda::pack_activations_bf16(
                    src_R, static_cast<uint16_t*>(st->pack_dev[slot]), count, cs);
            }
            e = cudaGetLastError();
        }
    }
    if (e == cudaSuccess) e = cudaEventRecord(comp_ev, cs);
    if (e == cudaSuccess) e = cudaStreamWaitEvent(d2h, comp_ev, 0);
    if (e == cudaSuccess) {
        if (fmt == 3) {
            e = cudaMemcpyPeerAsync(dst_R_peer, dst_device, src_R, src_device, fp32_bytes, d2h);
        } else if (fmt == 1 || fmt == 2) {
            e = cudaMemcpyAsync(host_slot, st->pack_dev[slot], xfer_bytes, cudaMemcpyDeviceToHost, d2h);
        } else {
            e = cudaMemcpyAsync(host_slot, src_R, fp32_bytes, cudaMemcpyDeviceToHost, d2h);
        }
    }
    if (e == cudaSuccess) e = cudaEventRecord(d2h_ev, d2h);
    if (e == cudaSuccess) {
        st->pack_in_flight[slot] = true;
        // For compressed paths (fmt 1/2), src_R is already consumed on cs before comp_ev, so
        // on_stage_chunk only needs comp_ev (D2H overlaps with next chunk!).
        // For raw FP32/P2P paths reading src_R directly on d2h, wait for d2h_ev so next chunk
        // cannot overwrite src_R mid-copy.
        if (fmt == 0 || fmt == 3) {
            e = cudaEventSynchronize(d2h_ev);
        } else if (sync_needed) {
            e = cudaEventSynchronize(comp_ev);
        }
    }
    if (e != cudaSuccess) {
        err = std::string("prefill: async PP4 send failed: ") + cudaGetErrorString(e);
        ok_out = false;
        return true;
    }

    if (!st->logged_tx_banner) {
        st->logged_tx_banner = true;
        const char* fmt_name = (fmt == 3) ? "p2p" : ((fmt == 2) ? "q8_0" : ((fmt == 1) ? "bf16" : "fp32"));
        std::fprintf(stderr,
                     "strata prefill: async PP4 ring enabled (STRATA_QWEN4_PF_ASYNC_RING_WINS=%d, handoff=%s)\n",
                     wins, fmt_name);
        if (fl.pf_pipeline_overlap) {
            std::fprintf(stderr, "strata prefill: PP4 pipeline overlap enabled (STRATA_QWEN4_PF_PIPELINE_OVERLAP=1)\n");
        }
    }

    // Leave out_ev null so caller does NOT alias our owned event into m.p2p_ev (avoids double-destroy).
    // Publish keyed by host_slot under g_pf_mu so sending chunk k+1 never clobbers chunk k's pending token.
    out_ev = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_pf_mu);
        auto& nslot = g_pf_states[next_key];
        if (!nslot) {
            nslot = std::make_unique<PrefillLaneAState>();
            nslot->device = dst_device;
        }
        PrefillLaneAState* nst = nslot.get();
        int dst_idx = -1;
        for (int i = 0; i < kMaxAsyncRingWins; ++i) {
            if (nst->pending_rx[i].valid && nst->pending_rx[i].host == host_slot) {
                dst_idx = i;
                break;
            }
            if (!nst->pending_rx[i].valid && dst_idx < 0) {
                dst_idx = i;
            }
        }
        if (dst_idx < 0) {
            err = "prefill: async PP4 pending hand-off queue full";
            ok_out = false;
            return true;
        }
        nst->pending_rx[dst_idx] = {true, slot, st->d2h_done_ev[slot], host_slot, T, fmt, (fmt == 3)};
    }
    used_p2p = false;  // Keep upstream P2P branch skipped; recv consumes pending_rx via GPU event wait.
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
