#include "strata/core/native_head.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/core/on_device.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/sampler.hpp"
#include <mutex>
#include <unordered_map>
#endif
#include "strata/core/boot_weight_crc.hpp"
#include "strata/core/env_flag.hpp"
#include "strata/core/spill_gate.hpp"
#include "strata/core/run_manifest.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_mmvq_il_v2.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/vhead_bitplane.hpp"
#include "strata/platform/memory.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <vector>

namespace strata::core {

namespace {
struct ScopedDev {
#ifdef STRATA_Q4_OPT
    OnDevice on;
    explicit ScopedDev(int dev) : on(dev) {}
#else
    int prev = -1;
    bool switched = false;
    explicit ScopedDev(int dev) {
        if (dev >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
            cudaSetDevice(dev);
            switched = true;
        }
    }
    ~ScopedDev() { if (switched) (void) cudaSetDevice(prev); }
#endif
};

void ck_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
}  // namespace

NativeHead::~NativeHead() {
    unload();
}

#ifdef STRATA_RTX30_CUDA
bool NativeHead::ensure_bitplane(uint64_t min_free_bytes) const {
    if (bitplane_ != nullptr) return true;
    if (host_ != nullptr || weights_ == nullptr) return false;
    if (!(type_ == 8 || type_ == 12 || type_ == 13 || type_ == 14)) return false;
    if (type_ == 14 && strata::kernels::native_q6_k_packed_enabled()) return false;
    const char* env_vh = std::getenv("STRATA_VHEAD_BITPLANE");
    if (env_vh != nullptr && env_vh[0] == '0') return false;
    if (!strata::kernels::vhead_bitplane_supported()) return false;
    ScopedDev on_dev(device_);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > min_free_bytes) {
        bitplane_ = strata::kernels::vhead_bitplane_create(type_, weights_, n_in_, n_out_);
        if (bitplane_ != nullptr) {
            std::fprintf(stderr, "strata: exact bit-plane LM head enabled (%s, +%.1f MiB VRAM; STRATA_VHEAD_BITPLANE=0 disables)\n",
                         strata::gguf_type_name((uint32_t) type_),
                         (double) strata::kernels::vhead_bitplane_bytes(bitplane_) / (1024.0 * 1024.0));
            return true;
        }
    } else {
        (void) cudaGetLastError();
    }
    return false;
}

#endif  // STRATA_RTX30_CUDA
void NativeHead::unload() {
    if (device_ >= 0 && boot_weight_crc_enabled()) boot_crc_clear_holder(device_, "head");
    free_native_head_fp8(fp8_);
    if (bitplane_) { strata::kernels::vhead_bitplane_destroy(bitplane_); bitplane_ = nullptr; }
#ifdef STRATA_Q4_OPT
    if (device_ >= 0) {
        ScopedDev on0(device_);
        if (dist_host_busy_ && ev_dist_host_done_) {
            (void) cudaEventSynchronize((cudaEvent_t) ev_dist_host_done_);
            (void) cudaGetLastError();
            dist_host_busy_ = false;
        }
        for (int s = 0; s < kZdPenRingSlots; ++s) {
            if (zd_pen_slot_busy_[s] && ev_zd_pen_slot_done_[s]) {
                (void) cudaEventSynchronize((cudaEvent_t) ev_zd_pen_slot_done_[s]);
                (void) cudaGetLastError();
                zd_pen_slot_busy_[s] = false;
            }
        }
    }
    if (peer_device_ >= 0 && peer_stream_) {
        ScopedDev on1(peer_device_);
        (void) cudaStreamSynchronize((cudaStream_t) peer_stream_);
        (void) cudaGetLastError();
    }
#endif
    if (peer_device_ >= 0) {
        ScopedDev on1(peer_device_);
        if (ev_done_) cudaEventDestroy((cudaEvent_t) ev_done_);
        if (peer_stream_) cudaStreamDestroy((cudaStream_t) peer_stream_);
        if (peer_weights_) cudaFree(peer_weights_);
        if (peer_xq_) cudaFree(peer_xq_);
        if (peer_xil_) cudaFree(peer_xil_);
        if (peer_logits_) cudaFree(peer_logits_);
        if (peer_arg_scratch_) cudaFree(peer_arg_scratch_);
#ifdef STRATA_Q4_OPT
        if (peer_host_bounce_) {
            if (peer_meta_buf_) cudaFree(peer_meta_buf_);
        } else {
            if (peer_max_val_) cudaFree(peer_max_val_);
            if (peer_max_idx_) cudaFree(peer_max_idx_);
            if (peer_nf_) cudaFree(peer_nf_);
        }
        if (dist_peer_cand_) cudaFree(dist_peer_cand_);
        if (dist_peer_rows_) cudaFree(dist_peer_rows_);
        if (dist_peer_hist_) cudaFree(dist_peer_hist_);
        if (zd_pen_peer_) cudaFree(zd_pen_peer_);
        if (ev_zd_pen_peer_) cudaEventDestroy((cudaEvent_t) ev_zd_pen_peer_);
#else
        if (peer_max_val_) cudaFree(peer_max_val_);
        if (peer_max_idx_) cudaFree(peer_max_idx_);
        if (peer_nf_) cudaFree(peer_nf_);
#endif
        (void) cudaGetLastError();
    }
    if (device_ >= 0) {
        ScopedDev on0(device_);
        if (ev_in_) cudaEventDestroy((cudaEvent_t) ev_in_);
        if (max_val0_) cudaFree(max_val0_);
        if (max_idx0_) cudaFree(max_idx0_);
#ifdef STRATA_Q4_OPT
        if (peer_host_bounce_) {
            if (meta_buf0_) cudaFree(meta_buf0_);
        } else {
            if (max_val1_) cudaFree(max_val1_);
            if (max_idx1_) cudaFree(max_idx1_);
            if (nf1_) cudaFree(nf1_);
        }
        if (ev_dist_host_done_) cudaEventDestroy((cudaEvent_t) ev_dist_host_done_);
        if (dist_cand0_) cudaFree(dist_cand0_);
        if (dist_cand1_) cudaFree(dist_cand1_);
        if (dist_rows0_) cudaFree(dist_rows0_);
        if (zd_pen0_) cudaFree(zd_pen0_);
        if (ev_zd_pen_prev_) cudaEventDestroy((cudaEvent_t) ev_zd_pen_prev_);
        for (int s = 0; s < kZdPenRingSlots; ++s) {
            if (ev_zd_pen_slot_done_[s]) cudaEventDestroy((cudaEvent_t) ev_zd_pen_slot_done_[s]);
        }
#else
        if (max_val1_) cudaFree(max_val1_);
        if (max_idx1_) cudaFree(max_idx1_);
        if (nf1_) cudaFree(nf1_);
#endif
        if (weights_) strata::kernels::native_q6_k_unpack(weights_);
        if (weights_) strata::kernels::native_q8_0_sm60_release(weights_);
        if (scratch_) cudaFree(scratch_);
        if (host_) cudaFreeHost(host_);   // the mapped-host fallback (weights_ is its device alias)
        else if (weights_) cudaFree(weights_);
        (void) cudaGetLastError();
    } else {
        if (weights_) strata::kernels::native_q6_k_unpack(weights_);
        if (weights_) strata::kernels::native_q8_0_sm60_release(weights_);
        if (scratch_) cudaFree(scratch_);
        if (host_) cudaFreeHost(host_);
        else if (weights_) cudaFree(weights_);
    }
    scratch_ = nullptr;
    weights_ = nullptr;
    host_ = nullptr;
    peer_device_ = -1;
    split_rows0_ = split_rows1_ = max_split_t_ = 0;
    peer_weights_ = peer_stream_ = ev_in_ = ev_done_ = nullptr;
    peer_xq_ = peer_xil_ = peer_arg_scratch_ = nullptr;
    peer_logits_ = max_val0_ = max_val1_ = peer_max_val_ = nullptr;
    max_idx0_ = max_idx1_ = peer_max_idx_ = nullptr;
    nf1_ = peer_nf_ = nullptr;
#ifdef STRATA_Q4_OPT
    if (peer_host_bounce_ && peer_device_ >= 0 && peer_device_ != device_) {
        qwen4_set_split_head_peer_vram_bytes(peer_device_, 0);
    }
    if (h_xq_) cudaFreeHost(h_xq_);
    if (h_meta_buf_) cudaFreeHost(h_meta_buf_);
    if (h_peer_logits_) cudaFreeHost(h_peer_logits_);
    if (h_dist_peer_cand_) cudaFreeHost(h_dist_peer_cand_);
    if (h_dist_rows0_) cudaFreeHost(h_dist_rows0_);
    if (h_dist_peer_rows_) cudaFreeHost(h_dist_peer_rows_);
    if (h_dist_peer_hist_) cudaFreeHost(h_dist_peer_hist_);
    if (h_zd_pen_ring_) cudaFreeHost(h_zd_pen_ring_);
    peer_host_bounce_ = false;
    h_xq_ = h_meta_buf_ = meta_buf0_ = peer_meta_buf_ = nullptr;
    meta_buf_bytes_ = 0;
    h_peer_logits_ = nullptr;
    dist_cand0_ = dist_cand1_ = dist_peer_cand_ = h_dist_peer_cand_ = nullptr;
    dist_cand_rows_cap_ = 0;
    dist_nb0_cap_ = dist_nb1_cap_ = 0;
    dist_rows0_ = dist_peer_rows_ = h_dist_rows0_ = h_dist_peer_rows_ = nullptr;
    dist_rows_cap_ = 0;
    dist_peer_hist_ = h_dist_peer_hist_ = nullptr;
    dist_hist_cap_ = 0;
    ev_dist_host_done_ = nullptr;
    dist_host_busy_ = false;
    zd_pen0_ = zd_pen_peer_ = h_zd_pen_ring_ = nullptr;
    ev_zd_pen_prev_ = ev_zd_pen_peer_ = nullptr;
    for (int s = 0; s < kZdPenRingSlots; ++s) {
        ev_zd_pen_slot_done_[s] = nullptr;
        zd_pen_slot_busy_[s] = false;
    }
    zd_pen_ring_idx_ = 0;
    zd_pen_staged_t_ = 0;
    zd_pen_staged_params_mask_ = 0u;
    for (auto& sig : zd_pen_staged_sig_) sig = {};
    zd_pen_device_zeroed_ = false;
    (void) cudaGetLastError();
#endif
    bytes_ = 0;
    n_in_ = n_out_ = 0;
    type_ = -1;
    device_ = -1;
}

#ifdef STRATA_Q4_OPT
bool NativeHead::init_host_bounce_split_from_raw(int dev0, int peer_device, const uint8_t* raw, int type, int n_in,
                                                 int n_out, uint64_t bytes, bool allow_same_device) {
#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
    if (dev0 < 0 || peer_device < 0 || (!allow_same_device && peer_device == dev0) || raw == nullptr || n_in <= 0 ||
        n_out < 2 || (n_in % 256) != 0 || bytes == 0) {
        return false;
    }
    const int rows0 = n_out / 2;
    const int rows1 = n_out - rows0;
    const uint64_t row_b = bytes / (uint64_t) n_out;
    const uint64_t bytes0 = (uint64_t) rows0 * row_b;
    const uint64_t bytes1 = (uint64_t) rows1 * row_b;
    const int qcols = (int) strata::kernels::kVerifyMaxT;
    const int max_st = std::max((int) strata::kernels::kVerifyLongT, qcols);
    const size_t q8_cap = (size_t) strata::kernels::native_q8_1_bytes(n_in, qcols);
    const size_t peer_logits_bytes = (size_t) max_st * (size_t) rows1 * sizeof(float);
    auto up256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
    const size_t off_val = 0u;
    const size_t off_idx = up256((size_t) max_st * sizeof(float));
    const size_t off_nf = off_idx + up256((size_t) max_st * sizeof(int32_t));
    const size_t meta_b = off_nf + up256((size_t) max_st * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t));

    size_t peer_fb_before = 0;
    if (!allow_same_device) {
        ScopedDev on1(peer_device);
        size_t fb = 0, tb = 0;
        const size_t peer_need = (size_t) bytes1 + peer_logits_bytes + (600ull << 20);
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb < peer_need) {
            (void) cudaGetLastError();
            return false;
        }
        peer_fb_before = fb;
    }

    ScopedDev on0(dev0);
    bool ok0 = false, ok1 = false, okh = false;
    cudaEvent_t ein = nullptr, edone = nullptr;
    cudaStream_t ps = nullptr;
    device_ = dev0;
    peer_device_ = peer_device;
    peer_host_bounce_ = true;
    meta_buf_bytes_ = meta_b;

    ok0 = cudaMalloc(&weights_, bytes0) == cudaSuccess &&
          cudaMalloc(&scratch_, strata::kernels::native_q8_1_bytes(n_in, 1)) == cudaSuccess &&
          cudaEventCreateWithFlags(&ein, cudaEventDisableTiming) == cudaSuccess &&
          cudaMalloc((void**) &max_val0_, (size_t) max_st * sizeof(float)) == cudaSuccess &&
          cudaMalloc((void**) &max_idx0_, (size_t) max_st * sizeof(int32_t)) == cudaSuccess &&
          cudaMalloc((void**) &meta_buf0_, meta_b) == cudaSuccess;
    ev_in_ = ein;
    if (ok0) {
        max_val1_ = reinterpret_cast<float*>(meta_buf0_ + off_val);
        max_idx1_ = reinterpret_cast<int32_t*>(meta_buf0_ + off_idx);
        nf1_ = reinterpret_cast<uint32_t*>(meta_buf0_ + off_nf);
        ok0 = cudaMemset(meta_buf0_, 0, meta_b) == cudaSuccess;
    }

    if (ok0) {
        okh = cudaHostAlloc((void**) &h_xq_, q8_cap, cudaHostAllocPortable) == cudaSuccess &&
              cudaHostAlloc((void**) &h_meta_buf_, meta_b, cudaHostAllocPortable) == cudaSuccess &&
              cudaHostAlloc((void**) &h_peer_logits_, peer_logits_bytes, cudaHostAllocPortable) == cudaSuccess;
    }

    if (ok0 && okh) {
        ScopedDev on1(peer_device);
        int lo_p = 0, hi_p = 0;
        bool ok_stream = false;
        if (cudaDeviceGetStreamPriorityRange(&lo_p, &hi_p) == cudaSuccess && hi_p < lo_p)
            ok_stream = cudaStreamCreateWithPriority(&ps, cudaStreamNonBlocking, hi_p) == cudaSuccess;
        else
            ok_stream = cudaStreamCreateWithFlags(&ps, cudaStreamNonBlocking) == cudaSuccess;
        ok1 = ok_stream &&
              cudaMalloc(&peer_weights_, bytes1) == cudaSuccess &&
              cudaEventCreateWithFlags(&edone, cudaEventDisableTiming) == cudaSuccess &&
              cudaMalloc((void**) &peer_xq_, q8_cap) == cudaSuccess &&
              cudaMalloc((void**) &peer_xil_, strata::kernels::native_q8_1_il_bytes(n_in, std::max(4, qcols))) == cudaSuccess &&
              cudaMalloc((void**) &peer_logits_, peer_logits_bytes) == cudaSuccess &&
              cudaMalloc((void**) &peer_arg_scratch_, strata::kernels::argmax_rows_scratch_bytes(max_st)) == cudaSuccess &&
              cudaMalloc((void**) &peer_meta_buf_, meta_b) == cudaSuccess;
        peer_stream_ = ps;
        ev_done_ = edone;
        if (ok1) {
            peer_max_val_ = reinterpret_cast<float*>(peer_meta_buf_ + off_val);
            peer_max_idx_ = reinterpret_cast<int32_t*>(peer_meta_buf_ + off_idx);
            peer_nf_ = reinterpret_cast<uint32_t*>(peer_meta_buf_ + off_nf);
            ok1 = cudaMemset(peer_arg_scratch_, 0, strata::kernels::argmax_rows_scratch_bytes(max_st)) == cudaSuccess &&
                  cudaMemset(peer_meta_buf_, 0, meta_b) == cudaSuccess;
        }
    }

    if (ok0 && okh && ok1) {
        ok0 = cudaMemcpy(weights_, raw, bytes0, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaDeviceSynchronize() == cudaSuccess;
        if (ok0) {
            ScopedDev on1(peer_device);
            ok1 = cudaMemcpy(peer_weights_, raw + bytes0, bytes1, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaDeviceSynchronize() == cudaSuccess;
        }
    }

    if (ok0 && okh && ok1) {
        split_rows0_ = rows0;
        split_rows1_ = rows1;
        max_split_t_ = max_st;
        bytes_ = bytes;
        n_in_ = n_in;
        n_out_ = n_out;
        type_ = type;
        if (!allow_same_device && peer_device != dev0) {
            ScopedDev on1(peer_device);
            size_t fb_after = 0, tb_after = 0;
            uint64_t delta = bytes1 + peer_logits_bytes + (8ull << 20);
            if (cudaMemGetInfo(&fb_after, &tb_after) == cudaSuccess && peer_fb_before > fb_after) {
                delta = (uint64_t) (peer_fb_before - fb_after);
            } else {
                (void) cudaGetLastError();
            }
            qwen4_set_split_head_peer_vram_bytes(peer_device, delta);
        }
        return true;
    }
    (void) cudaGetLastError();
    unload();
    return false;
#else
    (void) dev0; (void) peer_device; (void) raw; (void) type; (void) n_in; (void) n_out; (void) bytes; (void) allow_same_device;
    return false;
#endif
}
#endif

bool NativeHead::load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err,
                      int peer_device) {
    if (loaded()) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard holds it (shard 2
        // of Unsloth's UD-Q4_K_XL, whose shard 1 holds no tensor).  GgufModel refuses a duplicate across shards.
        const strata::GgufModel model(shards);
        err = strata::check_engine_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const strata::TensorInfo* tensor = model.find("output.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        if (!tensor || !strata::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const uint64_t bytes = strata::kernels::native_mmvq_weight_bytes((int) tensor->type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || bytes > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        void* weights = nullptr;
        void* scratch = nullptr;
        void* host = nullptr;
        int dev0 = -1;
        if (cudaGetDevice(&dev0) != cudaSuccess) { (void) cudaGetLastError(); dev0 = -1; }
        const bool ask_host = std::getenv("STRATA_HEAD_HOST") != nullptr;
#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
        const char* sp = std::getenv("STRATA_PEER_HEAD_SPLIT");
        const char* np = std::getenv("STRATA_PEER_NO_P2P");
        if (sp != nullptr && std::atoi(sp) != 0 && peer_device >= 0 && peer_device != dev0 && dev0 >= 0 && !ask_host &&
            !strata::kernels::native_q6_k_packed_enabled() && !(tensor->type == 8 && strata::core::env_flag_is_exact_1(std::getenv("STRATA_Q8_SM60"))) &&
            n_out >= 2 && !(np != nullptr && std::atoi(np) != 0)) {
            int p01 = 0, p10 = 0;
            cudaDeviceCanAccessPeer(&p01, dev0, peer_device);
            cudaDeviceCanAccessPeer(&p10, peer_device, dev0);
            if (p01 && p10) {
                cudaError_t e0 = cudaDeviceEnablePeerAccess(peer_device, 0);
                if (e0 == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); e0 = cudaSuccess; }
                cudaError_t e1 = cudaSuccess;
                {
                    ScopedDev on1(peer_device);
                    e1 = cudaDeviceEnablePeerAccess(dev0, 0);
                    if (e1 == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); e1 = cudaSuccess; }
                }
                if (e0 == cudaSuccess && e1 == cudaSuccess) {
                    const int rows0 = (int) (n_out / 2), rows1 = (int) (n_out - rows0);
                    const uint64_t row_b = bytes / (uint64_t) n_out;
                    const uint64_t bytes0 = (uint64_t) rows0 * row_b, bytes1 = (uint64_t) rows1 * row_b;
                    const int qcols = (int) strata::kernels::kVerifyMaxT;
                    const int max_st = std::max((int) strata::kernels::kVerifyLongT, qcols);
                    bool ok0 = false, ok1 = false;
                    cudaEvent_t ein = nullptr, edone = nullptr;
                    cudaStream_t ps = nullptr;
                    device_ = dev0;
                    peer_device_ = peer_device;
                    ok0 = cudaMalloc(&weights_, bytes0) == cudaSuccess &&
                          cudaMalloc(&scratch_, strata::kernels::native_q8_1_bytes((int) n_in, 1)) == cudaSuccess &&
                          cudaEventCreateWithFlags(&ein, cudaEventDisableTiming) == cudaSuccess &&
                          cudaMalloc((void**) &max_val0_, (size_t) max_st * sizeof(float)) == cudaSuccess &&
                          cudaMalloc((void**) &max_idx0_, (size_t) max_st * sizeof(int32_t)) == cudaSuccess &&
                          cudaMalloc((void**) &max_val1_, (size_t) max_st * sizeof(float)) == cudaSuccess &&
                          cudaMalloc((void**) &max_idx1_, (size_t) max_st * sizeof(int32_t)) == cudaSuccess &&
                          cudaMalloc((void**) &nf1_, (size_t) max_st * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t)) == cudaSuccess;
                    ev_in_ = ein;
                    if (ok0) {
                        ScopedDev on1(peer_device);
                        ok1 = cudaMalloc(&peer_weights_, bytes1) == cudaSuccess &&
                              cudaStreamCreateWithFlags(&ps, cudaStreamNonBlocking) == cudaSuccess &&
                              cudaEventCreateWithFlags(&edone, cudaEventDisableTiming) == cudaSuccess &&
                              cudaMalloc((void**) &peer_xq_, strata::kernels::native_q8_1_bytes((int) n_in, qcols)) == cudaSuccess &&
                              cudaMalloc((void**) &peer_xil_, strata::kernels::native_q8_1_il_bytes((int) n_in, std::max(4, qcols))) == cudaSuccess &&
                              cudaMalloc((void**) &peer_logits_, (size_t) max_st * (size_t) rows1 * sizeof(float)) == cudaSuccess &&
                              cudaMalloc((void**) &peer_arg_scratch_, strata::kernels::argmax_rows_scratch_bytes(max_st)) == cudaSuccess &&
                              cudaMalloc((void**) &peer_max_val_, (size_t) max_st * sizeof(float)) == cudaSuccess &&
                              cudaMalloc((void**) &peer_max_idx_, (size_t) max_st * sizeof(int32_t)) == cudaSuccess &&
                              cudaMalloc((void**) &peer_nf_, (size_t) max_st * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t)) == cudaSuccess;
                        peer_stream_ = ps;
                        ev_done_ = edone;
                        if (ok1) ok1 = cudaMemset(peer_arg_scratch_, 0, strata::kernels::argmax_rows_scratch_bytes(max_st)) == cudaSuccess;
                    }
                    if (ok0 && ok1) {
                        const auto* raw = static_cast<const uint8_t*>(gguf.tensor_data(*tensor));
                        strata::platform::advise_willneed(raw, bytes);
                        ok0 = cudaMemcpy(weights_, raw, bytes0, cudaMemcpyHostToDevice) == cudaSuccess;
                        if (ok0) {
                            ScopedDev on1(peer_device);
                            ok1 = cudaMemcpy(peer_weights_, raw + bytes0, bytes1, cudaMemcpyHostToDevice) == cudaSuccess;
                        }
                    }
                    if (ok0 && ok1) {
                        split_rows0_ = rows0;
                        split_rows1_ = rows1;
                        max_split_t_ = max_st;
                        bytes_ = bytes;
                        n_in_ = (int) n_in;
                        n_out_ = (int) n_out;
                        type_ = (int) tensor->type;
                        std::fprintf(stderr,
                                     "strata generate: STRATA_PEER_HEAD_SPLIT=1: split output head (%s) across GPU %d (%d rows, %.1f MiB) "
                                     "and peer GPU %d (%d rows, %.1f MiB) over P2P\n",
                                     strata::gguf_type_name(tensor->type), dev0, rows0, (double) bytes0 / 1048576.0,
                                     peer_device, rows1, (double) bytes1 / 1048576.0);
                        return true;
                    }
                    (void) cudaGetLastError();
                    unload();
                    std::fprintf(stderr, "strata generate: STRATA_PEER_HEAD_SPLIT=1 fell back to single-GPU output head (P2P allocation failed)\n");
                }
            }
        }
#ifdef STRATA_Q4_OPT
        {
            const bool ask_fp8_split = native_head_fp8_enabled() ||
                (std::getenv("STRATA_LM_HEAD_FP8") != nullptr && std::getenv("STRATA_LM_HEAD_FP8")[0] != '0') ||
                (std::getenv("STRATA_NATIVE_HEAD_FP8") != nullptr && std::getenv("STRATA_NATIVE_HEAD_FP8")[0] != '0');
            if (qwen4_split_head_host_enabled() && peer_device >= 0 && peer_device != dev0 && dev0 >= 0 && !ask_host &&
                !ask_fp8_split && !strata::kernels::native_q6_k_packed_enabled() &&
                !(tensor->type == 8 && std::getenv("STRATA_Q8_SM60") != nullptr) && n_out >= 2) {
                const auto* raw = static_cast<const uint8_t*>(gguf.tensor_data(*tensor));
                strata::platform::advise_willneed(raw, bytes);
                if (init_host_bounce_split_from_raw(dev0, peer_device, raw, (int) tensor->type, (int) n_in, (int) n_out, bytes)) {
                    const uint64_t row_b = bytes / (uint64_t) n_out;
                    std::fprintf(stderr,
                                 "strata generate: STRATA_QWEN4_SPLIT_HEAD_HOST=1: split output head (%s) across GPU %d (%d rows, %.1f MiB) "
                                 "and peer GPU %d (%d rows, %.1f MiB) via pinned host bounce (no P2P)\n",
                                 strata::gguf_type_name(tensor->type), dev0, split_rows0_,
                                 (double) ((uint64_t) split_rows0_ * row_b) / 1048576.0,
                                 peer_device, split_rows1_,
                                 (double) ((uint64_t) split_rows1_ * row_b) / 1048576.0);
                    return true;
                }
                std::fprintf(stderr,
                             "strata generate: STRATA_QWEN4_SPLIT_HEAD_HOST=1 fell back to single-GPU output head (peer GPU %d headroom/alloc)\n",
                             peer_device);
            }
        }
#endif
#else
        (void) peer_device;
#endif
        // SHORT OF VRAM: the head in mapped pinned host memory.  The head (about 0.4 GiB) is the one buffer a card that holds its sessions and weights but not this can
        // spill whole; every logits row then reads it over PCIe (about 18 ms per row at 28 GB/s), so decode is slower, but the start works.  Taken only when the
        // allocation in VRAM fails (or STRATA_HEAD_HOST=1 asks for it); the GEMV kernels read the same pointer either way.  Q5_K and the plain MMVQ types: the
        // repacked Q6_K / SM60 layouts rewrite the weights in place and stay in VRAM.
        cudaError_t status = ask_host ? cudaErrorMemoryAllocation : cudaMalloc(&weights, bytes);
        bool discrete = false;
        { int d = 0; cudaDeviceProp pr{}; if (cudaGetDevice(&d) == cudaSuccess && cudaGetDeviceProperties(&pr, d) == cudaSuccess) discrete = strata::spill_allowed(strata::kSpillMetalBuild, pr.integrated != 0); else (void) cudaGetLastError(); }
        if (status != cudaSuccess && discrete && std::getenv("STRATA_HEAD_HOST_OFF") == nullptr && !strata::kernels::native_q6_k_packed_enabled()) {
            (void) cudaGetLastError();
            void* hp = nullptr;
            void* dp = nullptr;
            if (cudaHostAlloc(&hp, bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess && cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess) {
                std::memcpy(hp, gguf.tensor_data(*tensor), bytes);
                host = hp;
                weights = dp;
                status = cudaSuccess;
                std::fprintf(stderr, "strata generate: short of GPU memory: the output head (%llu MiB) stays in pinned host memory and is read over PCIe for every logits row: "
                                     "decode is slower%s", (unsigned long long) (bytes >> 20), "\n");
            } else {
                if (hp) cudaFreeHost(hp);
                (void) cudaGetLastError();
            }
        }
        if (status == cudaSuccess)
            status = cudaMalloc(&scratch, strata::kernels::native_q8_1_bytes((int) n_in, 1));
        strata::platform::advise_willneed(gguf.tensor_data(*tensor), bytes);
        if (status == cudaSuccess && host == nullptr)
            status = cudaMemcpy(weights, gguf.tensor_data(*tensor), bytes, cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
            if (host) cudaFreeHost(host);
            weights = host ? nullptr : weights;
            if (scratch) cudaFree(scratch);
            if (weights) cudaFree(weights);
            err = std::string("native head upload: ") + cudaGetErrorString(status);
            return false;
        }
        weights_ = weights;
        host_ = host;
        { int d = -1; if (cudaGetDevice(&d) == cudaSuccess) device_ = d; }
        scratch_ = scratch;
        bytes_ = bytes;
        n_in_ = (int) n_in;
        n_out_ = (int) n_out;
        type_ = (int) tensor->type;
        if (type_ == 14 && strata::kernels::native_q6_k_packed_enabled())   // STRATA_Q6_PACKED=1
            strata::kernels::native_q6_k_pack(weights_, n_in_, n_out_, "output head");
        bool packed_sm60 = false;
        if (type_ == 8)   // STRATA_Q8_SM60=1 (a no-op otherwise); the MTP draft head reads the same matrix
            packed_sm60 = strata::kernels::native_q8_0_sm60_pack(weights_, n_in_, n_out_, "output head");
        if (host_ == nullptr && boot_weight_crc_enabled()) {
            const bool repacked_q6k = (type_ == 14 && strata::kernels::native_q6_k_packed_enabled());
            if (!repacked_q6k && !packed_sm60) {
                boot_crc_record(device_, "head", "output.weight", weights_, bytes_, gguf.tensor_data(*tensor));
            }
        }
        if (host_ == nullptr && (type_ == 8 || type_ == 12 || type_ == 13 || type_ == 14) &&
            strata::kernels::vhead_bitplane_enabled() &&
            !(type_ == 14 && strata::kernels::native_q6_k_packed_enabled())) {
#ifdef STRATA_RTX30_CUDA
            (void) ensure_bitplane(1536ull << 20);
#else  // not STRATA_RTX30_CUDA: the base text
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (1536ull << 20)) {
                bitplane_ = strata::kernels::vhead_bitplane_create(type_, weights_, n_in_, n_out_);
                if (bitplane_ != nullptr) {
                    std::fprintf(stderr, "strata: exact bit-plane LM head enabled (%s, +%.1f MiB VRAM; STRATA_VHEAD_BITPLANE=0 disables)\n",
                                 strata::gguf_type_name((uint32_t) type_),
                                 (double) strata::kernels::vhead_bitplane_bytes(bitplane_) / (1024.0 * 1024.0));
                }
            } else {
                (void) cudaGetLastError();
            }
#endif  // STRATA_RTX30_CUDA
        }
        if (strata::core::manifest::enabled()) {   // STRATA_MANIFEST: what the head holds and where
            namespace mf = strata::core::manifest;
            mf::instance().tensors("head", strata::gguf_type_name((uint32_t) type_), 1, bytes);
            mf::instance().path("head", "output.weight", true,
                                host_ != nullptr ? "held in mapped pinned host memory (short of VRAM or STRATA_HEAD_HOST)" : "held in VRAM",
                                std::string("type ") + strata::gguf_type_name((uint32_t) type_) +
                                    (type_ == 14 && strata::kernels::native_q6_k_packed_enabled() ? ", repacked (STRATA_Q6_PACKED)" : "") +
                                    (type_ == 8 && strata::core::env_flag_is_exact_1(std::getenv("STRATA_Q8_SM60")) ? ", repacked (STRATA_Q8_SM60)" : ""));
        }
        const bool ask_fp8 = native_head_fp8_enabled() ||
            (std::getenv("STRATA_LM_HEAD_FP8") != nullptr && std::getenv("STRATA_LM_HEAD_FP8")[0] != '0') ||
            (std::getenv("STRATA_NATIVE_HEAD_FP8") != nullptr && std::getenv("STRATA_NATIVE_HEAD_FP8")[0] != '0');
        if (ask_fp8) {
            std::string fp8_err;
            if (!init_native_head_fp8(fp8_, gguf.tensor_data(*tensor), (int) tensor->type, (int) n_in, (int) n_out, device_, fp8_err)) {
                std::fprintf(stderr, "strata head: FP8 acceleration initialization warning: %s (falling back to native MMVQ)\n", fp8_err.c_str());
            }
        }

        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::to_host(std::string& err) {
    if (is_split() || weights_ == nullptr || host_ != nullptr || (type_ == 14 && strata::kernels::native_q6_k_packed_enabled()) || (type_ == 8 && strata::core::env_flag_is_exact_1(std::getenv("STRATA_Q8_SM60")))) return false;   // (repacked/split stays in VRAM)
    if (bitplane_) { strata::kernels::vhead_bitplane_destroy(bitplane_); bitplane_ = nullptr; }
    { int d = 0; cudaDeviceProp pr{}; if (cudaGetDevice(&d) != cudaSuccess || cudaGetDeviceProperties(&pr, d) != cudaSuccess || !strata::spill_allowed(strata::kSpillMetalBuild, pr.integrated != 0)) { (void) cudaGetLastError(); return false; } }   // (Q6_K / Q8_0 may be repacked in place: those stay)
    void* hp = nullptr;
    void* dp = nullptr;
    if (cudaHostAlloc(&hp, bytes_, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "native head: no pinned host memory for the head";
        return false;
    }
    if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess || cudaMemcpy(hp, weights_, bytes_, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFreeHost(hp);
        err = "native head: the head could not be moved to host memory";
        return false;
    }
    if (device_ >= 0 && boot_weight_crc_enabled()) boot_crc_clear_holder(device_, "head");
    cudaFree(weights_);
    weights_ = dp;
    host_ = hp;
    return true;
}

bool NativeHead::run(const float* mixed, float* logits, void* stream, std::string& err) const {
    if (fp8_.enabled) {
        return run_native_head_fp8(fp8_, mixed, logits, nullptr, 1, stream, err);
    }
    if (!loaded() || !mixed || !logits || !stream) {
        err = "native head requires loaded weights, device buffers and an explicit stream";
        return false;
    }
    try {
        if (is_split()) {
            auto cs0 = static_cast<cudaStream_t>(stream);
            auto ps = static_cast<cudaStream_t>(peer_stream_);
            strata::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, cs0);
#ifdef STRATA_Q4_OPT
            if (peer_host_bounce_) {
                const size_t q8_1 = (size_t) strata::kernels::native_q8_1_bytes(n_in_, 1);
                const size_t pl_b = (size_t) split_rows1_ * sizeof(float);
                ck_cuda(cudaMemcpyAsync(h_xq_, scratch_, q8_1, cudaMemcpyDeviceToHost, cs0), "native head host d2h q8");
                ck_cuda(cudaEventRecord((cudaEvent_t) ev_in_, cs0), "native head ev_in");
                {
                    ScopedDev on1(peer_device_);
                    ck_cuda(cudaStreamWaitEvent(ps, (cudaEvent_t) ev_in_, 0), "native head wait ev_in");
                    ck_cuda(cudaMemcpyAsync(peer_xq_, h_xq_, q8_1, cudaMemcpyHostToDevice, ps), "native head host h2d q8");
                    strata::kernels::native_mmvq(type_, peer_weights_, peer_xq_, peer_logits_, n_in_, split_rows1_, 1, ps);
                    ck_cuda(cudaMemcpyAsync(h_peer_logits_, peer_logits_, pl_b, cudaMemcpyDeviceToHost, ps), "native head host d2h logits");
                    ck_cuda(cudaEventRecord((cudaEvent_t) ev_done_, ps), "native head ev_done");
                }
                strata::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, split_rows0_, 1, cs0);
                ck_cuda(cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_done_, 0), "native head wait ev_done");
                ck_cuda(cudaMemcpyAsync(logits + split_rows0_, h_peer_logits_, pl_b, cudaMemcpyHostToDevice, cs0), "native head host h2d logits");
                return true;
            }
#endif
            ck_cuda(cudaEventRecord((cudaEvent_t) ev_in_, cs0), "native head ev_in");
            {
                ScopedDev on1(peer_device_);
                ck_cuda(cudaStreamWaitEvent(ps, (cudaEvent_t) ev_in_, 0), "native head wait ev_in");
                ck_cuda(cudaMemcpyPeerAsync(peer_xq_, peer_device_, scratch_, device_,
                                            (size_t) strata::kernels::native_q8_1_bytes(n_in_, 1), ps),
                        "native head push q8");
                strata::kernels::native_mmvq(type_, peer_weights_, peer_xq_, peer_logits_, n_in_, split_rows1_, 1, ps);
                ck_cuda(cudaMemcpyPeerAsync(logits + split_rows0_, device_, peer_logits_, peer_device_,
                                            (size_t) split_rows1_ * sizeof(float), ps),
                        "native head pull logits");
                ck_cuda(cudaEventRecord((cudaEvent_t) ev_done_, ps), "native head ev_done");
            }
            strata::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, split_rows0_, 1, cs0);
            ck_cuda(cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_done_, 0), "native head wait ev_done");
            return true;
        }
        if (type_ == 13) {
            strata::kernels::native_q5_k_f32(weights_, mixed, scratch_, logits, n_in_, n_out_, 1, stream);
        } else {
            strata::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            strata::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head launch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

bool NativeHead::run_fp8(const float* mixed, float* logits, int32_t* out_tokens, int T, void* stream, std::string& err,
                         float temperature, bool spec_gumbel, uint64_t seed, uint64_t counter, bool requires_dram_logits) const {
    if (!fp8_.enabled) {
        err = "NativeHead::run_fp8: FP8 head is not enabled";
        return false;
    }
    return run_native_head_fp8(fp8_, mixed, logits, out_tokens, T, stream, err, temperature, spec_gumbel, seed, counter, requires_dram_logits);
}
bool NativeHead::gather_rows(const int32_t* vocab_host, int64_t n_rows, int dst_dev, uint8_t* dst, std::string& err) const {
    if (!is_split() || vocab_host == nullptr || n_rows <= 0 || dst == nullptr) {
        err = "native head gather_rows: split head not active or invalid arguments";
        return false;
    }
    const size_t rb = row_bytes();
    std::vector<int32_t> id0, id1;
    std::vector<int64_t> pos0, pos1;
    id0.reserve((size_t) n_rows);
    id1.reserve((size_t) n_rows);
    pos0.reserve((size_t) n_rows);
    pos1.reserve((size_t) n_rows);
    for (int64_t i = 0; i < n_rows; ++i) {
        const int32_t id = vocab_host[i];
        if (id < 0 || id >= n_out_) {
            err = "native head gather_rows: vocabulary id out of range";
            return false;
        }
        if (id < split_rows0_) {
            id0.push_back(id);
            pos0.push_back(i);
        } else {
            id1.push_back(id - split_rows0_);
            pos1.push_back(i);
        }
    }
    auto gather_half = [&](int dev, const void* wsrc, const std::vector<int32_t>& ids, const std::vector<int64_t>& pos,
                           std::vector<uint8_t>& h_dst) -> bool {
        if (ids.empty()) return true;
        ScopedDev on_dev(dev);
        int32_t* dv = nullptr;
        uint8_t* tmp = nullptr;
        const size_t bytes = ids.size() * rb;
        if (cudaMalloc((void**) &dv, ids.size() * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void**) &tmp, bytes) != cudaSuccess) {
            if (dv) cudaFree(dv);
            if (tmp) cudaFree(tmp);
            (void) cudaGetLastError();
            err = "native head gather_rows: device temporary allocation failed";
            return false;
        }
        std::vector<uint8_t> h_tmp(bytes);
        const bool ok = cudaMemcpy(dv, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess;
        if (ok) {
            strata::kernels::gather_rows((const uint8_t*) wsrc, (int64_t) rb, dv, (int64_t) ids.size(), tmp, nullptr);
        }
        const bool ok2 = ok && cudaDeviceSynchronize() == cudaSuccess &&
                           cudaMemcpy(h_tmp.data(), tmp, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
        cudaFree(dv);
        cudaFree(tmp);
        if (!ok2) {
            (void) cudaGetLastError();
            err = "native head gather_rows: device gather failed";
            return false;
        }
        for (size_t k = 0; k < ids.size(); ++k)
            std::memcpy(h_dst.data() + (size_t) pos[k] * rb, h_tmp.data() + k * rb, rb);
        return true;
    };
    std::vector<uint8_t> h_dst((size_t) n_rows * rb);
    if (!gather_half(device_, weights_, id0, pos0, h_dst)) return false;
    if (!gather_half(peer_device_, peer_weights_, id1, pos1, h_dst)) return false;
    ScopedDev on_dst(dst_dev);
    if (cudaMemcpy(dst, h_dst.data(), (size_t) n_rows * rb, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "native head gather_rows: destination upload failed";
        return false;
    }
    return true;
}

void NativeHead::run_verify_split(const void* xq, void* xil, float* head_logits_dev0, int h0, int HT, bool use_il,
                                  void* arg_scratch0, int32_t* m_out_row, uint32_t* m_nf_row, void* stream0
#ifdef STRATA_Q4_OPT
                                  , bool skip_argmax, bool zero_dram_topk, bool* zero_dram_used
#endif
                                  ) const {
#ifdef STRATA_Q4_OPT
    if (zero_dram_used != nullptr) *zero_dram_used = false;
#endif
    if (!is_split() || HT <= 0) throw std::runtime_error("run_verify_split: split head not active");
    auto cs0 = static_cast<cudaStream_t>(stream0);
    auto ps = static_cast<cudaStream_t>(peer_stream_);
    const size_t q8_bytes = (size_t) strata::kernels::native_q8_1_bytes(n_in_, HT);

#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
    if (zero_dram_topk && qwen4_split_head_zero_dram_enabled() && supports_zero_dram_topk() &&
        h0 >= 0 && HT >= 1 && HT <= 16 && (h0 + HT) <= max_split_t_) {
        const int nb0 = (split_rows0_ + strata::kernels::kDistSplitBlockSpan - 1) / strata::kernels::kDistSplitBlockSpan;
        const int nb1 = (split_rows1_ + strata::kernels::kDistSplitBlockSpan - 1) / strata::kernels::kDistSplitBlockSpan;
        constexpr int kStride = strata::kernels::kDistSplitMaxK;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(cs0, &cap_st) == cudaSuccess &&
                                cap_st != cudaStreamCaptureStatusNone);
        bool bufs_ok = (dist_cand0_ != nullptr && dist_cand1_ != nullptr && dist_peer_cand_ != nullptr &&
                        dist_rows0_ != nullptr && h_dist_rows0_ != nullptr && ev_dist_host_done_ != nullptr &&
                        zd_pen0_ != nullptr && zd_pen_peer_ != nullptr && h_zd_pen_ring_ != nullptr &&
                        ev_zd_pen_prev_ != nullptr && ev_zd_pen_peer_ != nullptr &&
                        (!peer_host_bounce_ || h_dist_peer_cand_ != nullptr) &&
                        dist_cand_rows_cap_ >= (size_t) (h0 + HT) &&
                        dist_rows_cap_ >= (size_t) (h0 + HT) &&
                        dist_nb0_cap_ >= nb0 && dist_nb1_cap_ >= nb1);
        bool kern_ok = false;
        if (bufs_ok) {
            ScopedDev on0_chk(device_);
            const bool r0 = strata::kernels::dense_i8_tc_bm64_topk64_ready(type_, n_in_, split_rows0_, HT);
            bool r1 = false;
            if (r0) {
                ScopedDev on1_chk(peer_device_);
                r1 = strata::kernels::dense_i8_tc_bm64_topk64_ready(type_, n_in_, split_rows1_, HT);
            }
            kern_ok = r0 && r1;
        }
        if ((!bufs_ok || !kern_ok) && !capturing) {
            if (prepare_zero_dram_topk(h0 + HT)) {
                bufs_ok = true;
                kern_ok = true;
            }
        }
        if (bufs_ok && kern_ok) {
            const size_t cand0_off = (size_t) h0 * (size_t) nb0 * (size_t) kStride;
            const size_t cand1_off = (size_t) h0 * (size_t) nb1 * (size_t) kStride;
            const size_t peer_cand_bytes = (size_t) HT * (size_t) nb1 * (size_t) kStride * sizeof(int2);
            auto* const c0 = static_cast<int2*>(dist_cand0_) + cand0_off;
            auto* const c1 = static_cast<int2*>(dist_cand1_) + cand1_off;
            auto* const pc = static_cast<int2*>(dist_peer_cand_) + cand1_off;
            const auto* const pen0 = static_cast<const strata::kernels::Topk64PenaltyTable*>(zd_pen0_);
            const auto* const pen1 = static_cast<const strata::kernels::Topk64PenaltyTable*>(zd_pen_peer_);
            const bool same_dev = (peer_device_ == device_);
            if (peer_host_bounce_) {
                const size_t off_idx = ((size_t) max_split_t_ * sizeof(float) + 255u) & ~size_t(255u);
                const size_t off_nf = off_idx + (((size_t) max_split_t_ * sizeof(int32_t) + 255u) & ~size_t(255u));
                const size_t nf_copy_bytes = (size_t) HT * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t);
                auto* const hc1 = static_cast<int2*>(h_dist_peer_cand_) + cand1_off;
                ck_cuda(cudaMemcpyAsync(h_xq_, xq, q8_bytes, cudaMemcpyDeviceToHost, cs0), "split head zd host d2h xq");
                ck_cuda(cudaEventRecord((cudaEvent_t) ev_in_, cs0), "split head zd ev_in");
                {
                    ScopedDev on1(peer_device_);
                    ck_cuda(cudaStreamWaitEvent(ps, (cudaEvent_t) ev_in_, 0), "split head zd peer wait");
                    ck_cuda(cudaMemcpyAsync(peer_xq_, h_xq_, q8_bytes, cudaMemcpyHostToDevice, ps), "split head zd host h2d xq");
                    if (!strata::kernels::dense_i8_tc_bm64_topk64_mmvq(
                            type_, peer_weights_, peer_xq_, pc, m_nf_row != nullptr ? peer_nf_ : nullptr,
                            n_in_, split_rows1_, split_rows0_, HT, kStride, ps, n_out_, pen1, h0)) {
                        throw std::runtime_error("run_verify_split: zero-dram topk64 peer launch failed");
                    }
                    ck_cuda(cudaMemcpyAsync(hc1, pc, peer_cand_bytes, cudaMemcpyDeviceToHost, ps),
                            "split head zd host d2h cand");
                    if (m_nf_row != nullptr) {
                        ck_cuda(cudaMemcpyAsync(h_meta_buf_ + off_nf, peer_meta_buf_ + off_nf, nf_copy_bytes,
                                                cudaMemcpyDeviceToHost, ps),
                                "split head zd host d2h nf");
                    }
                    ck_cuda(cudaEventRecord((cudaEvent_t) ev_done_, ps), "split head zd ev_done");
                }
                if (same_dev) {
                    ck_cuda(cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_done_, 0), "split head zd same-dev wait");
                }
                if (!strata::kernels::dense_i8_tc_bm64_topk64_mmvq(
                        type_, weights_, xq, c0, m_nf_row,
                        n_in_, split_rows0_, 0, HT, kStride, cs0, n_out_, pen0, h0)) {
                    throw std::runtime_error("run_verify_split: zero-dram topk64 dev0 launch failed");
                }
                if (!same_dev) {
                    ck_cuda(cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_done_, 0), "split head zd join ev_done");
                }
                ck_cuda(cudaMemcpyAsync(c1, hc1, peer_cand_bytes, cudaMemcpyHostToDevice, cs0),
                        "split head zd host h2d cand");
                if (m_nf_row != nullptr) {
                    ck_cuda(cudaMemcpyAsync(meta_buf0_ + off_nf, h_meta_buf_ + off_nf, nf_copy_bytes,
                                            cudaMemcpyHostToDevice, cs0),
                            "split head zd host h2d nf");
                    strata::kernels::or_u32_rows(m_nf_row, nf1_, HT * strata::kernels::kNonfiniteBlocks, cs0);
                }
            } else {
                ck_cuda(cudaEventRecord((cudaEvent_t) ev_in_, cs0), "split head zd ev_in");
                {
                    ScopedDev on1(peer_device_);
                    ck_cuda(cudaStreamWaitEvent(ps, (cudaEvent_t) ev_in_, 0), "split head zd peer wait");
                    ck_cuda(cudaMemcpyAsync(peer_xq_, xq, q8_bytes, cudaMemcpyDefault, ps), "split head zd peer xq");
                    if (!strata::kernels::dense_i8_tc_bm64_topk64_mmvq(
                            type_, peer_weights_, peer_xq_, pc, m_nf_row != nullptr ? peer_nf_ : nullptr,
                            n_in_, split_rows1_, split_rows0_, HT, kStride, ps, n_out_, pen1, h0)) {
                        throw std::runtime_error("run_verify_split: zero-dram topk64 peer launch failed");
                    }
                    ck_cuda(cudaMemcpyAsync(c1, pc, peer_cand_bytes, cudaMemcpyDefault, ps),
                            "split head zd p2p cand");
                    if (m_nf_row != nullptr) {
                        ck_cuda(cudaMemcpyAsync(nf1_, peer_nf_,
                                                (size_t) HT * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t),
                                                cudaMemcpyDefault, ps),
                                "split head zd nf1");
                    }
                    ck_cuda(cudaEventRecord((cudaEvent_t) ev_done_, ps), "split head zd ev_done");
                }
                if (same_dev) {
                    ck_cuda(cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_done_, 0), "split head zd same-dev wait");
                }
                if (!strata::kernels::dense_i8_tc_bm64_topk64_mmvq(
                        type_, weights_, xq, c0, m_nf_row,
                        n_in_, split_rows0_, 0, HT, kStride, cs0, n_out_, pen0, h0)) {
                    throw std::runtime_error("run_verify_split: zero-dram topk64 dev0 launch failed");
                }
                if (!same_dev) {
                    ck_cuda(cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_done_, 0), "split head zd join ev_done");
                }
                if (m_nf_row != nullptr) {
                    strata::kernels::or_u32_rows(m_nf_row, nf1_, HT * strata::kernels::kNonfiniteBlocks, cs0);
                }
            }
            if (zero_dram_used != nullptr) *zero_dram_used = true;
            return;
        }
    }
#endif
    if (head_logits_dev0 == nullptr) throw std::runtime_error("run_verify_split: head_logits_dev0 is null");

#ifdef STRATA_Q4_OPT
    if (peer_host_bounce_) {
        const size_t off_idx = ((size_t) max_split_t_ * sizeof(float) + 255u) & ~size_t(255u);
        const size_t off_nf = off_idx + (((size_t) max_split_t_ * sizeof(int32_t) + 255u) & ~size_t(255u));
        const size_t nf_copy_bytes = (size_t) HT * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t);
        const size_t meta_copy_bytes = (m_nf_row != nullptr)
                                           ? meta_buf_bytes_
                                           : (off_idx + (size_t) HT * sizeof(int32_t));
        ck_cuda(cudaMemcpyAsync(h_xq_, xq, q8_bytes, cudaMemcpyDeviceToHost, cs0), "split head host d2h xq");
        ck_cuda(cudaEventRecord((cudaEvent_t) ev_in_, cs0), "split head ev_in");
        {
            ScopedDev on1(peer_device_);
            ck_cuda(cudaStreamWaitEvent(ps, (cudaEvent_t) ev_in_, 0), "split head peer wait");
            ck_cuda(cudaMemcpyAsync(peer_xq_, h_xq_, q8_bytes, cudaMemcpyHostToDevice, ps), "split head host h2d xq");
            float* const pl = peer_logits_ + (size_t) h0 * (size_t) split_rows1_;
            const bool il1 = use_il && strata::kernels::native_mmvq_il_supported(type_, HT, split_rows1_);
            if (il1) {
                if (HT >= 2) strata::kernels::native_q8_1_interleave(peer_xq_, peer_xil_, n_in_, HT, ps);
                strata::kernels::native_mmvq_il_v2_dispatch(type_, peer_weights_, peer_xq_, peer_xil_, pl, n_in_, split_rows1_, HT, ps);
            } else {
                strata::kernels::native_mmvq(type_, peer_weights_, peer_xq_, pl, n_in_, split_rows1_, HT, ps);
            }
            if (!skip_argmax) {
                strata::kernels::argmax_rows_val_idx(pl, HT, split_rows1_, split_rows0_, peer_arg_scratch_, peer_max_val_,
                                                     peer_max_idx_, ps);
            }
            if (m_nf_row != nullptr)
                strata::kernels::logits_nonfinite_rows(pl, HT, split_rows1_, peer_nf_, ps);
            if (!skip_argmax) {
                ck_cuda(cudaMemcpyAsync(h_meta_buf_, peer_meta_buf_, meta_copy_bytes, cudaMemcpyDeviceToHost, ps),
                        "split head host d2h meta");
            } else if (m_nf_row != nullptr) {
                ck_cuda(cudaMemcpyAsync(h_meta_buf_ + off_nf, peer_meta_buf_ + off_nf, nf_copy_bytes,
                                        cudaMemcpyDeviceToHost, ps),
                        "split head host d2h nf");
            }
            ck_cuda(cudaEventRecord((cudaEvent_t) ev_done_, ps), "split head ev_done");
        }

        float* const hl0 = head_logits_dev0 + (size_t) h0 * (size_t) split_rows0_;
        const bool il0 = use_il && strata::kernels::native_mmvq_il_supported(type_, HT, split_rows0_);
        if (il0) {
            if (HT >= 2) strata::kernels::native_q8_1_interleave(xq, xil, n_in_, HT, cs0);
            strata::kernels::native_mmvq_il_v2_dispatch(type_, weights_, xq, xil, hl0, n_in_, split_rows0_, HT, cs0);
        } else {
            strata::kernels::native_mmvq(type_, weights_, xq, hl0, n_in_, split_rows0_, HT, cs0);
        }
        if (!skip_argmax) {
            strata::kernels::argmax_rows_val_idx(hl0, HT, split_rows0_, 0, arg_scratch0, max_val0_, max_idx0_, cs0);
        }
        if (m_nf_row != nullptr)
            strata::kernels::logits_nonfinite_rows(hl0, HT, split_rows0_, m_nf_row, cs0);
        ck_cuda(cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_done_, 0), "split head join ev_done");
        if (!skip_argmax) {
            ck_cuda(cudaMemcpyAsync(meta_buf0_, h_meta_buf_, meta_copy_bytes, cudaMemcpyHostToDevice, cs0),
                    "split head host h2d meta");
            strata::kernels::argmax_merge_halves(max_val0_, max_idx0_, max_val1_, max_idx1_, HT, m_out_row, cs0);
        } else if (m_nf_row != nullptr) {
            ck_cuda(cudaMemcpyAsync(meta_buf0_ + off_nf, h_meta_buf_ + off_nf, nf_copy_bytes,
                                    cudaMemcpyHostToDevice, cs0),
                    "split head host h2d nf");
        }
        if (m_nf_row != nullptr)
            strata::kernels::or_u32_rows(m_nf_row, nf1_, HT * strata::kernels::kNonfiniteBlocks, cs0);
        return;
    }
#endif

    ck_cuda(cudaEventRecord((cudaEvent_t) ev_in_, cs0), "split head ev_in");
    {
        ScopedDev on1(peer_device_);
        ck_cuda(cudaStreamWaitEvent(ps, (cudaEvent_t) ev_in_, 0), "split head peer wait");
        ck_cuda(cudaMemcpyAsync(peer_xq_, xq, q8_bytes, cudaMemcpyDefault, ps), "split head peer xq");
        float* const pl = peer_logits_ + (size_t) h0 * (size_t) split_rows1_;
        const bool il1 = use_il && strata::kernels::native_mmvq_il_supported(type_, HT, split_rows1_);
        if (il1) {
            if (HT >= 2) strata::kernels::native_q8_1_interleave(peer_xq_, peer_xil_, n_in_, HT, ps);
            strata::kernels::native_mmvq_il_v2_dispatch(type_, peer_weights_, peer_xq_, peer_xil_, pl, n_in_, split_rows1_, HT, ps);
        } else {
            strata::kernels::native_mmvq(type_, peer_weights_, peer_xq_, pl, n_in_, split_rows1_, HT, ps);
        }
#ifdef STRATA_Q4_OPT
        if (!skip_argmax)
#endif
            strata::kernels::argmax_rows_val_idx(pl, HT, split_rows1_, split_rows0_, peer_arg_scratch_, peer_max_val_,
                                                 peer_max_idx_, ps);
        if (m_nf_row != nullptr)
            strata::kernels::logits_nonfinite_rows(pl, HT, split_rows1_, peer_nf_, ps);
#ifdef STRATA_Q4_OPT
        if (!skip_argmax)
#endif
        {
            ck_cuda(cudaMemcpyAsync(max_val1_, peer_max_val_, (size_t) HT * sizeof(float), cudaMemcpyDefault, ps),
                    "split head max_val1");
            ck_cuda(cudaMemcpyAsync(max_idx1_, peer_max_idx_, (size_t) HT * sizeof(int32_t), cudaMemcpyDefault, ps),
                    "split head max_idx1");
        }
        if (m_nf_row != nullptr)
            ck_cuda(cudaMemcpyAsync(nf1_, peer_nf_, (size_t) HT * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t),
                                    cudaMemcpyDefault, ps),
                    "split head nf1");
        ck_cuda(cudaEventRecord((cudaEvent_t) ev_done_, ps), "split head ev_done");
    }

    float* const hl0 = head_logits_dev0 + (size_t) h0 * (size_t) split_rows0_;
    const bool il0 = use_il && strata::kernels::native_mmvq_il_supported(type_, HT, split_rows0_);
    if (il0) {
        if (HT >= 2) strata::kernels::native_q8_1_interleave(xq, xil, n_in_, HT, cs0);
        strata::kernels::native_mmvq_il_v2_dispatch(type_, weights_, xq, xil, hl0, n_in_, split_rows0_, HT, cs0);
    } else {
        strata::kernels::native_mmvq(type_, weights_, xq, hl0, n_in_, split_rows0_, HT, cs0);
    }
#ifdef STRATA_Q4_OPT
    if (!skip_argmax)
#endif
        strata::kernels::argmax_rows_val_idx(hl0, HT, split_rows0_, 0, arg_scratch0, max_val0_, max_idx0_, cs0);
    if (m_nf_row != nullptr)
        strata::kernels::logits_nonfinite_rows(hl0, HT, split_rows0_, m_nf_row, cs0);
    ck_cuda(cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_done_, 0), "split head join ev_done");
#ifdef STRATA_Q4_OPT
    if (!skip_argmax)
#endif
        strata::kernels::argmax_merge_halves(max_val0_, max_idx0_, max_val1_, max_idx1_, HT, m_out_row, cs0);
    if (m_nf_row != nullptr)
        strata::kernels::or_u32_rows(m_nf_row, nf1_, HT * strata::kernels::kNonfiniteBlocks, cs0);
}

void NativeHead::materialize_logits(float* head_logits_dev0, int T, void* stream0) const {
    if (!is_split() || head_logits_dev0 == nullptr || T <= 0 || T > max_split_t_) return;
    auto cs0 = static_cast<cudaStream_t>(stream0);
#ifdef STRATA_Q4_OPT
    if (peer_host_bounce_) {
        auto ps = static_cast<cudaStream_t>(peer_stream_);
        (void) cudaEventRecord((cudaEvent_t) ev_in_, cs0);
        {
            ScopedDev on1(peer_device_);
            (void) cudaStreamWaitEvent(ps, (cudaEvent_t) ev_in_, 0);
            (void) cudaMemcpyAsync(h_peer_logits_, peer_logits_,
                                   (size_t) T * (size_t) split_rows1_ * sizeof(float),
                                   cudaMemcpyDeviceToHost, ps);
            (void) cudaEventRecord((cudaEvent_t) ev_done_, ps);
        }
        for (int t = T - 1; t >= 1; --t) {
            (void) cudaMemcpyAsync(head_logits_dev0 + (size_t) t * (size_t) n_out_,
                                   head_logits_dev0 + (size_t) t * (size_t) split_rows0_,
                                   (size_t) split_rows0_ * sizeof(float), cudaMemcpyDeviceToDevice, cs0);
        }
        (void) cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_done_, 0);
        (void) cudaMemcpy2DAsync(head_logits_dev0 + (size_t) split_rows0_,
                                 (size_t) n_out_ * sizeof(float),
                                 h_peer_logits_,
                                 (size_t) split_rows1_ * sizeof(float),
                                 (size_t) split_rows1_ * sizeof(float),
                                 (size_t) T,
                                 cudaMemcpyHostToDevice, cs0);
        return;
    }
#endif
    for (int t = T - 1; t >= 1; --t) {
        cudaMemcpyAsync(head_logits_dev0 + (size_t) t * (size_t) n_out_,
                        head_logits_dev0 + (size_t) t * (size_t) split_rows0_,
                        (size_t) split_rows0_ * sizeof(float), cudaMemcpyDeviceToDevice, cs0);
    }
    for (int t = 0; t < T; ++t) {
        cudaMemcpyAsync(head_logits_dev0 + (size_t) t * (size_t) n_out_ + (size_t) split_rows0_,
                        peer_logits_ + (size_t) t * (size_t) split_rows1_,
                        (size_t) split_rows1_ * sizeof(float), cudaMemcpyDefault, cs0);
    }
}

#ifdef STRATA_Q4_OPT
bool NativeHead::supports_zero_dram_topk() const noexcept {
#if defined(__HIPCC__) || defined(STRATA_GPU_METAL)
    return false;
#else
    if (!is_split() || (type_ != 14 && type_ != 13) || n_in_ <= 0 || (n_in_ % 256) != 0) return false;
    if (split_rows0_ <= 0 || split_rows1_ <= 0) return false;
    const int nb0 = (split_rows0_ + strata::kernels::kDistSplitBlockSpan - 1) / strata::kernels::kDistSplitBlockSpan;
    const int nb1 = (split_rows1_ + strata::kernels::kDistSplitBlockSpan - 1) / strata::kernels::kDistSplitBlockSpan;
    return nb0 >= 1 && nb1 >= 1 && (nb0 + nb1) <= strata::kernels::kDistSplitMaxBlocks;
#endif
}

bool NativeHead::prepare_zero_dram_topk(int max_t) const {
#if defined(__HIPCC__) || defined(STRATA_GPU_METAL)
    (void) max_t;
    return false;
#else
    if (!qwen4_split_head_zero_dram_enabled() || !supports_zero_dram_topk()) return false;
    if (max_t <= 0 || max_t > max_split_t_ || max_t > 16) return false;
    const int nb0 = (split_rows0_ + strata::kernels::kDistSplitBlockSpan - 1) / strata::kernels::kDistSplitBlockSpan;
    const int nb1 = (split_rows1_ + strata::kernels::kDistSplitBlockSpan - 1) / strata::kernels::kDistSplitBlockSpan;
    const int want_t = std::min(std::max(max_t, max_split_t_), 16);
    if (!ensure_dist_topk_buffers(want_t, nb0, nb1, 0)) return false;
    bool ok0 = false, ok1 = false;
    {
        ScopedDev on0(device_);
        ok0 = strata::kernels::dense_i8_tc_bm64_topk64_prepare(type_, n_in_, split_rows0_, want_t);
    }
    if (ok0) {
        ScopedDev on1(peer_device_);
        ok1 = strata::kernels::dense_i8_tc_bm64_topk64_prepare(type_, n_in_, split_rows1_, want_t);
    }
    return ok0 && ok1;
#endif
}

void NativeHead::run_split_argmax(const float* head_logits_dev0, int T, void* arg_scratch0, int32_t* out_dev,
                                  void* stream0) const {
    if (!is_split() || head_logits_dev0 == nullptr || out_dev == nullptr || T <= 0 || T > max_split_t_) return;
    auto cs0 = static_cast<cudaStream_t>(stream0);
    auto ps = static_cast<cudaStream_t>(peer_stream_);
    ScopedDev on0(device_);
    if (peer_host_bounce_) {
        const size_t off_idx = ((size_t) max_split_t_ * sizeof(float) + 255u) & ~size_t(255u);
        const size_t meta_copy_bytes = off_idx + (size_t) T * sizeof(int32_t);
        ck_cuda(cudaEventRecord((cudaEvent_t) ev_in_, cs0), "split argmax ev_in");
        {
            ScopedDev on1(peer_device_);
            ck_cuda(cudaStreamWaitEvent(ps, (cudaEvent_t) ev_in_, 0), "split argmax peer wait");
            strata::kernels::argmax_rows_val_idx(peer_logits_, T, split_rows1_, split_rows0_, peer_arg_scratch_,
                                                 peer_max_val_, peer_max_idx_, ps);
            ck_cuda(cudaMemcpyAsync(h_meta_buf_, peer_meta_buf_, meta_copy_bytes, cudaMemcpyDeviceToHost, ps),
                    "split argmax host d2h meta");
            ck_cuda(cudaEventRecord((cudaEvent_t) ev_done_, ps), "split argmax ev_done");
        }
        strata::kernels::argmax_rows_val_idx(head_logits_dev0, T, split_rows0_, 0, arg_scratch0, max_val0_, max_idx0_, cs0);
        ck_cuda(cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_done_, 0), "split argmax join ev_done");
        ck_cuda(cudaMemcpyAsync(meta_buf0_, h_meta_buf_, meta_copy_bytes, cudaMemcpyHostToDevice, cs0),
                "split argmax host h2d meta");
        strata::kernels::argmax_merge_halves(max_val0_, max_idx0_, max_val1_, max_idx1_, T, out_dev, cs0);
        return;
    }
    ck_cuda(cudaEventRecord((cudaEvent_t) ev_in_, cs0), "split argmax ev_in");
    {
        ScopedDev on1(peer_device_);
        ck_cuda(cudaStreamWaitEvent(ps, (cudaEvent_t) ev_in_, 0), "split argmax peer wait");
        strata::kernels::argmax_rows_val_idx(peer_logits_, T, split_rows1_, split_rows0_, peer_arg_scratch_,
                                             peer_max_val_, peer_max_idx_, ps);
        ck_cuda(cudaMemcpyAsync(max_val1_, peer_max_val_, (size_t) T * sizeof(float), cudaMemcpyDefault, ps),
                "split argmax max_val1");
        ck_cuda(cudaMemcpyAsync(max_idx1_, peer_max_idx_, (size_t) T * sizeof(int32_t), cudaMemcpyDefault, ps),
                "split argmax max_idx1");
        ck_cuda(cudaEventRecord((cudaEvent_t) ev_done_, ps), "split argmax ev_done");
    }
    strata::kernels::argmax_rows_val_idx(head_logits_dev0, T, split_rows0_, 0, arg_scratch0, max_val0_, max_idx0_, cs0);
    ck_cuda(cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_done_, 0), "split argmax join ev_done");
    strata::kernels::argmax_merge_halves(max_val0_, max_idx0_, max_val1_, max_idx1_, T, out_dev, cs0);
}

bool NativeHead::ensure_dist_topk_buffers(int n_rows, int nb0, int nb1, size_t hist_elems) const {
#if defined(__HIPCC__) || defined(STRATA_GPU_METAL)
    (void) n_rows; (void) nb0; (void) nb1; (void) hist_elems;
    return false;
#else
    if (!is_split() || n_rows <= 0 || nb0 <= 0 || nb1 <= 0) return false;
    ScopedDev on0(device_);
    if (dist_host_busy_ && ev_dist_host_done_ != nullptr) {
        const cudaError_t q = cudaEventQuery((cudaEvent_t) ev_dist_host_done_);
        if (q == cudaErrorNotReady) {
            if (cudaEventSynchronize((cudaEvent_t) ev_dist_host_done_) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        } else if (q != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        dist_host_busy_ = false;
    }

    if (ev_dist_host_done_ == nullptr) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        ev_dist_host_done_ = ev;
    }

    const size_t want_rows = (size_t) std::max(n_rows, std::max(max_split_t_, 16));
    if (dist_cand_rows_cap_ < want_rows || dist_nb0_cap_ < nb0 || dist_nb1_cap_ < nb1) {
        if (dist_cand0_) { cudaFree(dist_cand0_); dist_cand0_ = nullptr; }
        if (dist_cand1_) { cudaFree(dist_cand1_); dist_cand1_ = nullptr; }
        if (h_dist_peer_cand_) { cudaFreeHost(h_dist_peer_cand_); h_dist_peer_cand_ = nullptr; }
        {
            ScopedDev on1(peer_device_);
            if (dist_peer_cand_) { cudaFree(dist_peer_cand_); dist_peer_cand_ = nullptr; }
        }
        dist_cand_rows_cap_ = 0;
        dist_nb0_cap_ = dist_nb1_cap_ = 0;
        const size_t bytes0 = want_rows * (size_t) nb0 * (size_t) strata::kernels::kDistSplitMaxK * sizeof(int2);
        const size_t bytes1 = want_rows * (size_t) nb1 * (size_t) strata::kernels::kDistSplitMaxK * sizeof(int2);
        bool ok = cudaMalloc(&dist_cand0_, bytes0) == cudaSuccess &&
                  cudaMalloc(&dist_cand1_, bytes1) == cudaSuccess &&
                  cudaHostAlloc(&h_dist_peer_cand_, bytes1, cudaHostAllocPortable) == cudaSuccess;
        if (ok) {
            ScopedDev on1(peer_device_);
            ok = cudaMalloc(&dist_peer_cand_, bytes1) == cudaSuccess;
        }
        if (!ok) {
            (void) cudaGetLastError();
            if (dist_cand0_) { cudaFree(dist_cand0_); dist_cand0_ = nullptr; }
            if (dist_cand1_) { cudaFree(dist_cand1_); dist_cand1_ = nullptr; }
            if (h_dist_peer_cand_) { cudaFreeHost(h_dist_peer_cand_); h_dist_peer_cand_ = nullptr; }
            {
                ScopedDev on1(peer_device_);
                if (dist_peer_cand_) { cudaFree(dist_peer_cand_); dist_peer_cand_ = nullptr; }
            }
            return false;
        }
        dist_cand_rows_cap_ = want_rows;
        dist_nb0_cap_ = nb0;
        dist_nb1_cap_ = nb1;
    }

    if (dist_rows_cap_ < want_rows) {
        if (dist_rows0_) { cudaFree(dist_rows0_); dist_rows0_ = nullptr; }
        if (h_dist_rows0_) { cudaFreeHost(h_dist_rows0_); h_dist_rows0_ = nullptr; }
        if (h_dist_peer_rows_) { cudaFreeHost(h_dist_peer_rows_); h_dist_peer_rows_ = nullptr; }
        {
            ScopedDev on1(peer_device_);
            if (dist_peer_rows_) { cudaFree(dist_peer_rows_); dist_peer_rows_ = nullptr; }
        }
        dist_rows_cap_ = 0;
        const size_t rbytes = want_rows * sizeof(strata::kernels::SamplerSlotRow);
        bool ok = cudaMalloc(&dist_rows0_, rbytes) == cudaSuccess &&
                  cudaHostAlloc(&h_dist_rows0_, rbytes, cudaHostAllocPortable) == cudaSuccess &&
                  cudaHostAlloc(&h_dist_peer_rows_, rbytes, cudaHostAllocPortable) == cudaSuccess;
        if (ok) {
            ScopedDev on1(peer_device_);
            ok = cudaMalloc(&dist_peer_rows_, rbytes) == cudaSuccess;
        }
        if (!ok) {
            (void) cudaGetLastError();
            if (dist_rows0_) { cudaFree(dist_rows0_); dist_rows0_ = nullptr; }
            if (h_dist_rows0_) { cudaFreeHost(h_dist_rows0_); h_dist_rows0_ = nullptr; }
            if (h_dist_peer_rows_) { cudaFreeHost(h_dist_peer_rows_); h_dist_peer_rows_ = nullptr; }
            {
                ScopedDev on1(peer_device_);
                if (dist_peer_rows_) { cudaFree(dist_peer_rows_); dist_peer_rows_ = nullptr; }
            }
            return false;
        }
        dist_rows_cap_ = want_rows;
    }

    if (hist_elems > 0 && dist_hist_cap_ < hist_elems) {
        if (h_dist_peer_hist_) { cudaFreeHost(h_dist_peer_hist_); h_dist_peer_hist_ = nullptr; }
        {
            ScopedDev on1(peer_device_);
            if (dist_peer_hist_) { cudaFree(dist_peer_hist_); dist_peer_hist_ = nullptr; }
        }
        dist_hist_cap_ = 0;
        const size_t want_hist = std::max(hist_elems, want_rows * 256u);
        const size_t hbytes = want_hist * sizeof(int32_t);
        bool ok = cudaHostAlloc((void**) &h_dist_peer_hist_, hbytes, cudaHostAllocPortable) == cudaSuccess;
        if (ok) {
            ScopedDev on1(peer_device_);
            ok = cudaMalloc((void**) &dist_peer_hist_, hbytes) == cudaSuccess;
        }
        if (!ok) {
            (void) cudaGetLastError();
            if (h_dist_peer_hist_) { cudaFreeHost(h_dist_peer_hist_); h_dist_peer_hist_ = nullptr; }
            {
                ScopedDev on1(peer_device_);
                if (dist_peer_hist_) { cudaFree(dist_peer_hist_); dist_peer_hist_ = nullptr; }
            }
            return false;
        }
        dist_hist_cap_ = want_hist;
    }

    if (zd_pen0_ == nullptr || zd_pen_peer_ == nullptr || h_zd_pen_ring_ == nullptr ||
        ev_zd_pen_prev_ == nullptr || ev_zd_pen_peer_ == nullptr || ev_zd_pen_slot_done_[0] == nullptr) {
        const size_t pbytes = sizeof(strata::kernels::Topk64PenaltyTable);
        bool ok = true;
        if (zd_pen0_ == nullptr) {
            ok = ok && cudaMalloc(&zd_pen0_, pbytes) == cudaSuccess &&
                 cudaMemset(zd_pen0_, 0, pbytes) == cudaSuccess;
        }
        if (ok && h_zd_pen_ring_ == nullptr) {
            ok = cudaHostAlloc(&h_zd_pen_ring_, (size_t) kZdPenRingSlots * pbytes, cudaHostAllocPortable) == cudaSuccess;
            if (ok) std::memset(h_zd_pen_ring_, 0, (size_t) kZdPenRingSlots * pbytes);
        }
        if (ok && ev_zd_pen_prev_ == nullptr) {
            cudaEvent_t ev = nullptr;
            ok = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
            if (ok) ev_zd_pen_prev_ = ev;
        }
        for (int s = 0; ok && s < kZdPenRingSlots; ++s) {
            if (ev_zd_pen_slot_done_[s] == nullptr) {
                cudaEvent_t ev = nullptr;
                ok = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
                if (ok) ev_zd_pen_slot_done_[s] = ev;
            }
        }
        if (ok) {
            ScopedDev on1(peer_device_);
            if (zd_pen_peer_ == nullptr) {
                ok = cudaMalloc(&zd_pen_peer_, pbytes) == cudaSuccess &&
                     cudaMemset(zd_pen_peer_, 0, pbytes) == cudaSuccess;
            }
            if (ok && ev_zd_pen_peer_ == nullptr) {
                cudaEvent_t ev = nullptr;
                ok = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
                if (ok) ev_zd_pen_peer_ = ev;
            }
        }
        if (!ok) {
            (void) cudaGetLastError();
            return false;
        }
        zd_pen_device_zeroed_ = true;
    }
    return true;
#endif
}

bool NativeHead::stage_zero_dram_penalties(const strata::kernels::SamplerParams* params_host,
                                           const int32_t* const* row_hists_host,
                                           const int* row_hist_lens,
                                           int T, void* stream0) const {
#if defined(__HIPCC__) || defined(STRATA_GPU_METAL)
    (void) params_host; (void) row_hists_host; (void) row_hist_lens; (void) T; (void) stream0;
    return false;
#else
    if (!is_split() || T < 1 || T > max_split_t_ || T > strata::kernels::kTopk64MaxPenRows) return false;
    auto cs0 = static_cast<cudaStream_t>(stream0);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs0, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false;
    }
    if (zd_pen0_ == nullptr || zd_pen_peer_ == nullptr || h_zd_pen_ring_ == nullptr ||
        ev_zd_pen_prev_ == nullptr || ev_zd_pen_peer_ == nullptr || ev_zd_pen_slot_done_[0] == nullptr) {
        if (!prepare_zero_dram_topk(T)) return false;
    }

    uint32_t active_mask = 0u;
    uint32_t params_mask = 0u;
    ZdPenRowSig sigs[strata::kernels::kTopk64MaxPenRows] = {};
    strata::kernels::Topk64PenaltyTable tmp{};
    if (params_host != nullptr) {
        for (int t = 0; t < T; ++t) {
            const auto& sp = params_host[t];
            const bool pen = sp.penalty_last_n > 0 &&
                             (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
            if (!pen) continue;
            if (sp.penalty_last_n > strata::kernels::kTopk64MaxPenEntries) return false;
            params_mask |= (1u << t);
            sigs[t] = {sp.penalty_last_n, sp.penalty_repeat, sp.penalty_freq, sp.penalty_present};
            const int32_t* hptr = (row_hists_host != nullptr) ? row_hists_host[t] : nullptr;
            const int hlen = (row_hist_lens != nullptr) ? row_hist_lens[t] : 0;
            if (strata::kernels::pack_topk64_penalty_row(hptr, hlen, sp.penalty_last_n, sp.penalty_repeat,
                                                         sp.penalty_freq, sp.penalty_present, n_out_,
                                                         tmp.rows[t])) {
                active_mask |= (1u << t);
            }
        }
    }
    tmp.active_mask = active_mask;

    if (active_mask == 0u && zd_pen_device_zeroed_) {
        zd_pen_staged_t_ = T;
        zd_pen_staged_params_mask_ = params_mask;
        for (int t = 0; t < T; ++t) zd_pen_staged_sig_[t] = sigs[t];
        return true;
    }

    ScopedDev on0(device_);
    const int slot = zd_pen_ring_idx_;
    zd_pen_ring_idx_ = (zd_pen_ring_idx_ + 1) % kZdPenRingSlots;
    if (zd_pen_slot_busy_[slot] && ev_zd_pen_slot_done_[slot] != nullptr) {
        const cudaError_t q = cudaEventQuery((cudaEvent_t) ev_zd_pen_slot_done_[slot]);
        if (q == cudaErrorNotReady) {
            if (cudaEventSynchronize((cudaEvent_t) ev_zd_pen_slot_done_[slot]) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        } else if (q != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        zd_pen_slot_busy_[slot] = false;
    }

    auto* const ring = static_cast<strata::kernels::Topk64PenaltyTable*>(h_zd_pen_ring_);
    const size_t copy_bytes =
        (active_mask == 0u)
            ? offsetof(strata::kernels::Topk64PenaltyTable, rows)
            : (offsetof(strata::kernels::Topk64PenaltyTable, rows) +
               (size_t) T * sizeof(strata::kernels::Topk64PenaltyRow));
    std::memcpy(&ring[slot], &tmp, copy_bytes);

    if (cudaMemcpyAsync(zd_pen0_, &ring[slot], copy_bytes, cudaMemcpyHostToDevice, cs0) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (peer_device_ == device_) {
        if (cudaMemcpyAsync(zd_pen_peer_, &ring[slot], copy_bytes, cudaMemcpyHostToDevice, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    } else {
        auto ps = static_cast<cudaStream_t>(peer_stream_);
        if (cudaEventRecord((cudaEvent_t) ev_zd_pen_prev_, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        {
            ScopedDev on1(peer_device_);
            if (cudaStreamWaitEvent(ps, (cudaEvent_t) ev_zd_pen_prev_, 0) != cudaSuccess ||
                cudaMemcpyAsync(zd_pen_peer_, &ring[slot], copy_bytes, cudaMemcpyHostToDevice, ps) != cudaSuccess ||
                cudaEventRecord((cudaEvent_t) ev_zd_pen_peer_, ps) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
        if (cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_zd_pen_peer_, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (cudaEventRecord((cudaEvent_t) ev_zd_pen_slot_done_[slot], cs0) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    zd_pen_slot_busy_[slot] = true;
    zd_pen_device_zeroed_ = (active_mask == 0u);
    zd_pen_staged_t_ = T;
    zd_pen_staged_params_mask_ = params_mask;
    for (int t = 0; t < T; ++t) zd_pen_staged_sig_[t] = sigs[t];
    return true;
#endif
}

bool NativeHead::stage_zero_dram_penalties_from_dev_hist(const strata::kernels::SamplerParams& sp,
                                                         const int32_t* dev0_hist, int hist_len,
                                                         int T, void* stream0) const {
#if defined(__HIPCC__) || defined(STRATA_GPU_METAL)
    (void) sp; (void) dev0_hist; (void) hist_len; (void) T; (void) stream0;
    return false;
#else
    if (!is_split() || T < 1 || T > max_split_t_ || T > strata::kernels::kTopk64MaxPenRows) return false;
    const bool pen = sp.penalty_last_n > 0 &&
                     (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
    if (!pen) return stage_zero_dram_penalties(nullptr, nullptr, nullptr, T, stream0);
    if (sp.penalty_last_n > strata::kernels::kTopk64MaxPenEntries || dev0_hist == nullptr || hist_len <= 0) {
        return false;
    }
    const int take = std::min(sp.penalty_last_n, hist_len);
    int32_t hbuf[strata::kernels::kTopk64MaxPenRows * strata::kernels::kTopk64MaxPenEntries];
    auto cs0 = static_cast<cudaStream_t>(stream0);
    ScopedDev on0(device_);
    if (cudaMemcpy2DAsync(hbuf, (size_t) take * sizeof(int32_t),
                          dev0_hist + (hist_len - take), (size_t) hist_len * sizeof(int32_t),
                          (size_t) take * sizeof(int32_t), (size_t) T,
                          cudaMemcpyDeviceToHost, cs0) != cudaSuccess ||
        cudaStreamSynchronize(cs0) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    strata::kernels::SamplerParams params[strata::kernels::kTopk64MaxPenRows]{};
    const int32_t* ptrs[strata::kernels::kTopk64MaxPenRows]{};
    int lens[strata::kernels::kTopk64MaxPenRows]{};
    for (int t = 0; t < T; ++t) {
        params[t] = sp;
        ptrs[t] = hbuf + (size_t) t * (size_t) take;
        lens[t] = take;
    }
    return stage_zero_dram_penalties(params, ptrs, lens, T, stream0);
#endif
}

bool NativeHead::run_dist_split_part_halves(const float* head_logits_dev0, int T,
                                            const strata::kernels::SamplerSlotRow* rows_host, int n_rows,
                                            const int32_t* host_hist, const int32_t* dev0_hist_base, int hist_stride,
                                            int& nb0_out, int& nb1_out, int& k_stride_out, void* stream0) const {
#if defined(__HIPCC__) || defined(STRATA_GPU_METAL)
    (void) head_logits_dev0; (void) T; (void) rows_host; (void) n_rows;
    (void) host_hist; (void) dev0_hist_base; (void) hist_stride;
    (void) nb0_out; (void) nb1_out; (void) k_stride_out; (void) stream0;
    return false;
#else
    if (head_logits_dev0 == nullptr) {
        // Precomputed Zero-DRAM Top-64 candidates (with any penalty_last_n <= 64 already applied
        // inside dense_i8_tc_bm64_topk64_mmvq) are resident in dist_cand0_ and dist_cand1_ on device_.
        if (!is_split() || rows_host == nullptr || T <= 0 || T > max_split_t_ ||
            n_rows != T || n_rows < 1 || n_rows > strata::kernels::kDistSplitMaxRows ||
            n_rows > strata::kernels::kTopk64MaxPenRows) {
            return false;
        }
        strata::kernels::SamplerSlotRow clean_rows[strata::kernels::kTopk64MaxPenRows]{};
        for (int i = 0; i < n_rows; ++i) {
            const auto& r = rows_host[i];
            if (r.logits_row != i || r.params.logit_bias != nullptr) return false;
            const bool pen = r.params.penalty_last_n > 0 &&
                             (r.params.penalty_repeat != 1.0f || r.params.penalty_freq != 0.0f ||
                              r.params.penalty_present != 0.0f);
            if (pen) {
                if (r.params.penalty_last_n > strata::kernels::kTopk64MaxPenEntries) return false;
                if (i >= zd_pen_staged_t_ || ((zd_pen_staged_params_mask_ & (1u << i)) == 0u)) return false;
                const auto& sig = zd_pen_staged_sig_[i];
                if (sig.penalty_last_n != r.params.penalty_last_n ||
                    sig.penalty_repeat != r.params.penalty_repeat ||
                    sig.penalty_freq != r.params.penalty_freq ||
                    sig.penalty_present != r.params.penalty_present) {
                    return false;
                }
            } else {
                if (i < zd_pen_staged_t_ && ((zd_pen_staged_params_mask_ & (1u << i)) != 0u)) return false;
            }
            clean_rows[i] = r;
            clean_rows[i].params.penalty_last_n = 0;
            clean_rows[i].history = nullptr;
            clean_rows[i].history_len = 0;
        }
        int nb0 = 0, nb1 = 0, k_min = 0;
        if (!strata::kernels::sample_dist_split_supported(split_rows0_, split_rows1_, clean_rows, n_rows, nb0, nb1,
                                                          k_min, stream0)) {
            return false;
        }
        if (dist_cand0_ == nullptr || dist_cand1_ == nullptr ||
            dist_cand_rows_cap_ < (size_t) T || dist_nb0_cap_ < nb0 || dist_nb1_cap_ < nb1 ||
            dist_rows0_ == nullptr || h_dist_rows0_ == nullptr || dist_rows_cap_ < (size_t) n_rows ||
            ev_dist_host_done_ == nullptr) {
            return false;
        }
        ScopedDev on0(device_);
        if (dist_host_busy_) {
            const cudaError_t q = cudaEventQuery((cudaEvent_t) ev_dist_host_done_);
            if (q == cudaErrorNotReady) {
                if (cudaEventSynchronize((cudaEvent_t) ev_dist_host_done_) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
            } else if (q != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            dist_host_busy_ = false;
        }
        auto* h_r0 = static_cast<strata::kernels::SamplerSlotRow*>(h_dist_rows0_);
        for (int i = 0; i < n_rows; ++i) h_r0[i] = clean_rows[i];
        auto cs0 = static_cast<cudaStream_t>(stream0);
        const size_t rows_bytes = (size_t) n_rows * sizeof(strata::kernels::SamplerSlotRow);
        if (cudaMemcpyAsync(dist_rows0_, h_dist_rows0_, rows_bytes, cudaMemcpyHostToDevice, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        nb0_out = nb0;
        nb1_out = nb1;
        k_stride_out = strata::kernels::kDistSplitMaxK;
        return true;
    }
    if (!is_split() || rows_host == nullptr || T <= 0 || T > max_split_t_ ||
        n_rows < 1 || n_rows > strata::kernels::kDistSplitMaxRows) {
        return false;
    }
    int nb0 = 0, nb1 = 0, k_stride = 0;
    if (!strata::kernels::sample_dist_split_supported(split_rows0_, split_rows1_, rows_host, n_rows, nb0, nb1,
                                                      k_stride, stream0)) {
        return false;
    }
    size_t hist_elems = 0;
    for (int i = 0; i < n_rows; ++i) {
        const auto& r = rows_host[i];
        if (r.logits_row < 0 || r.logits_row >= T) return false;
        if (r.params.penalty_last_n > 0) {
            if (r.history == nullptr || r.history_len <= 0 || dev0_hist_base == nullptr) return false;
            const std::ptrdiff_t off = r.history - dev0_hist_base;
            if (off < 0) return false;
            const size_t end = (size_t) off + (size_t) r.history_len;
            if (end > hist_elems) hist_elems = end;
        }
    }
    if (hist_elems > 0 && host_hist != nullptr) {
        if (hist_stride <= 0 || hist_elems > (size_t) T * (size_t) hist_stride) return false;
    }
    if (!ensure_dist_topk_buffers(n_rows, nb0, nb1, hist_elems)) return false;

    auto* h_r0 = static_cast<strata::kernels::SamplerSlotRow*>(h_dist_rows0_);
    auto* h_r1 = static_cast<strata::kernels::SamplerSlotRow*>(h_dist_peer_rows_);
    for (int i = 0; i < n_rows; ++i) {
        h_r0[i] = rows_host[i];
        h_r1[i] = rows_host[i];
        if (rows_host[i].params.penalty_last_n > 0 && rows_host[i].history != nullptr && rows_host[i].history_len > 0) {
            const std::ptrdiff_t off = rows_host[i].history - dev0_hist_base;
            h_r1[i].history = dist_peer_hist_ + off;
        } else {
            h_r1[i].history = nullptr;
            h_r1[i].history_len = 0;
        }
    }
    const size_t hist_bytes = hist_elems * sizeof(int32_t);
    if (hist_bytes > 0 && host_hist != nullptr) {
        std::memcpy(h_dist_peer_hist_, host_hist, hist_bytes);
    }

    auto cs0 = static_cast<cudaStream_t>(stream0);
    auto ps = static_cast<cudaStream_t>(peer_stream_);
    const size_t rows_bytes = (size_t) n_rows * sizeof(strata::kernels::SamplerSlotRow);
    const size_t peer_cand_bytes = (size_t) n_rows * (size_t) nb1 * (size_t) k_stride * sizeof(int2);

    auto drain_on_error = [&](bool peer_started) {
        (void) cudaGetLastError();
        if (peer_started) {
            ScopedDev on1_sync(peer_device_);
            (void) cudaStreamSynchronize(ps);
            (void) cudaGetLastError();
        }
        {
            ScopedDev on0_sync(device_);
            (void) cudaStreamSynchronize(cs0);
            (void) cudaGetLastError();
        }
        dist_host_busy_ = false;
    };

    ScopedDev on0(device_);
    if (cudaMemcpyAsync(dist_rows0_, h_dist_rows0_, rows_bytes, cudaMemcpyHostToDevice, cs0) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (hist_bytes > 0 && host_hist == nullptr && peer_host_bounce_) {
        if (cudaMemcpyAsync(h_dist_peer_hist_, dev0_hist_base, hist_bytes, cudaMemcpyDeviceToHost, cs0) != cudaSuccess) {
            drain_on_error(false);
            return false;
        }
    }
    if (cudaEventRecord((cudaEvent_t) ev_in_, cs0) != cudaSuccess) {
        drain_on_error(false);
        return false;
    }

    {
        ScopedDev on1(peer_device_);
        if (cudaStreamWaitEvent(ps, (cudaEvent_t) ev_in_, 0) != cudaSuccess ||
            cudaMemcpyAsync(dist_peer_rows_, h_dist_peer_rows_, rows_bytes, cudaMemcpyHostToDevice, ps) != cudaSuccess) {
            drain_on_error(true);
            return false;
        }
        if (hist_bytes > 0) {
            const cudaError_t he = (host_hist != nullptr || peer_host_bounce_)
                                       ? cudaMemcpyAsync(dist_peer_hist_, h_dist_peer_hist_, hist_bytes,
                                                         cudaMemcpyHostToDevice, ps)
                                       : cudaMemcpyAsync(dist_peer_hist_, dev0_hist_base, hist_bytes,
                                                         cudaMemcpyDefault, ps);
            if (he != cudaSuccess) {
                drain_on_error(true);
                return false;
            }
        }
        if (!strata::kernels::sample_dist_split_part_slots(
                peer_logits_, split_rows1_, split_rows0_, n_out_,
                static_cast<const strata::kernels::SamplerSlotRow*>(dist_peer_rows_), n_rows, k_stride, nb1,
                dist_peer_cand_, ps)) {
            drain_on_error(true);
            return false;
        }
        const cudaError_t ce = peer_host_bounce_
                                   ? cudaMemcpyAsync(h_dist_peer_cand_, dist_peer_cand_, peer_cand_bytes,
                                                     cudaMemcpyDeviceToHost, ps)
                                   : cudaMemcpyAsync(dist_cand1_, dist_peer_cand_, peer_cand_bytes,
                                                     cudaMemcpyDefault, ps);
        if (ce != cudaSuccess || cudaEventRecord((cudaEvent_t) ev_done_, ps) != cudaSuccess) {
            drain_on_error(true);
            return false;
        }
    }

    if (!strata::kernels::sample_dist_split_part_slots(
            head_logits_dev0, split_rows0_, 0, n_out_,
            static_cast<const strata::kernels::SamplerSlotRow*>(dist_rows0_), n_rows, k_stride, nb0,
            dist_cand0_, cs0)) {
        drain_on_error(true);
        return false;
    }
    if (cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_done_, 0) != cudaSuccess) {
        drain_on_error(true);
        return false;
    }
    if (peer_host_bounce_) {
        if (cudaMemcpyAsync(dist_cand1_, h_dist_peer_cand_, peer_cand_bytes, cudaMemcpyHostToDevice, cs0) != cudaSuccess) {
            drain_on_error(true);
            return false;
        }
    }
    nb0_out = nb0;
    nb1_out = nb1;
    k_stride_out = k_stride;
    return true;
#endif
}

bool NativeHead::sample_split_dist_topk_slots(const float* head_logits_dev0, int T,
                                              const strata::kernels::SamplerSlotRow* rows_host, int n_rows,
                                              const int32_t* host_hist, const int32_t* dev0_hist_base, int hist_stride,
                                              int32_t* out_dev, void* stream0, void* merged_topk_out) const {
    if (out_dev == nullptr) return false;
    int nb0 = 0, nb1 = 0, k_stride = 0;
    if (!run_dist_split_part_halves(head_logits_dev0, T, rows_host, n_rows, host_hist, dev0_hist_base, hist_stride,
                                    nb0, nb1, k_stride, stream0)) {
        return false;
    }
    ScopedDev on0(device_);
    auto cs0 = static_cast<cudaStream_t>(stream0);
    const bool ok = strata::kernels::sample_dist_split_merge_slots(
        dist_cand0_, nb0, dist_cand1_, nb1, k_stride, n_out_,
        static_cast<const strata::kernels::SamplerSlotRow*>(dist_rows0_), n_rows, out_dev, stream0, merged_topk_out);
    if (!ok || cudaEventRecord((cudaEvent_t) ev_dist_host_done_, cs0) != cudaSuccess) {
        (void) cudaGetLastError();
        {
            ScopedDev on1_sync(peer_device_);
            if (peer_stream_) (void) cudaStreamSynchronize((cudaStream_t) peer_stream_);
            (void) cudaGetLastError();
        }
        (void) cudaStreamSynchronize(cs0);
        (void) cudaGetLastError();
        dist_host_busy_ = false;
        return false;
    }
    dist_host_busy_ = true;
    return true;
}

bool NativeHead::sample_split_dist_topk_uniform(const float* head_logits_dev0, int T,
                                                const int32_t* dev0_hist, int hist_len,
                                                const strata::kernels::SamplerParams& p, int32_t* out_dev,
                                                void* stream0, void* merged_topk_out) const {
    if (T <= 0 || T > max_split_t_ || T > strata::kernels::kDistSplitMaxRows) return false;
    strata::kernels::SamplerSlotRow rows[strata::kernels::kDistSplitMaxRows]{};
    const bool pen = p.penalty_last_n > 0 &&
                     (p.penalty_repeat != 1.0f || p.penalty_freq != 0.0f || p.penalty_present != 0.0f);
    for (int t = 0; t < T; ++t) {
        rows[t].params = p;
        rows[t].params.counter = p.counter + (uint64_t) t;
        if (!pen) rows[t].params.penalty_last_n = 0;
        rows[t].history = (pen && dev0_hist != nullptr && hist_len > 0) ? (dev0_hist + (size_t) t * (size_t) hist_len) : nullptr;
        rows[t].history_len = (pen && dev0_hist != nullptr && hist_len > 0) ? hist_len : 0;
        rows[t].logits_row = t;
        rows[t].out_idx = t;
    }
    return sample_split_dist_topk_slots(head_logits_dev0, T, rows, T, nullptr, dev0_hist, hist_len, out_dev, stream0,
                                        merged_topk_out);
}

bool NativeHead::sample_split_dist_topk_spec(const float* head_logits_dev0, int T,
                                             const int32_t* dev0_hist, int hist_len,
                                             const strata::kernels::SamplerParams& p,
                                             const int32_t* dtok, const int32_t* qbuf, int n_q, bool augmented,
                                             int32_t* out_dev, void* stream0) const {
    if (out_dev == nullptr || T <= 0 || T > max_split_t_ || T > strata::kernels::kDistSplitMaxRows ||
        p.greedy || p.temperature <= 0.0f || p.logit_bias != nullptr || p.top_k > strata::kernels::kDistSplitMaxK) {
        return false;
    }
    if (augmented && (n_q < 0 || n_q > T || (n_q > 0 && qbuf == nullptr) || (T > 1 && dtok == nullptr))) {
        return false;
    }
    strata::kernels::SamplerSlotRow rows[strata::kernels::kDistSplitMaxRows]{};
    const bool pen = p.penalty_last_n > 0 &&
                     (p.penalty_repeat != 1.0f || p.penalty_freq != 0.0f || p.penalty_present != 0.0f);
    for (int t = 0; t < T; ++t) {
        rows[t].params = p;
        rows[t].params.counter = p.counter + (uint64_t) t;
        if (!pen) rows[t].params.penalty_last_n = 0;
        rows[t].history = (pen && dev0_hist != nullptr && hist_len > 0) ? (dev0_hist + (size_t) t * (size_t) hist_len) : nullptr;
        rows[t].history_len = (pen && dev0_hist != nullptr && hist_len > 0) ? hist_len : 0;
        rows[t].logits_row = t;
        rows[t].out_idx = t;
    }
    int nb0 = 0, nb1 = 0, k_stride = 0;
    if (!run_dist_split_part_halves(head_logits_dev0, T, rows, T, nullptr, dev0_hist, hist_len,
                                    nb0, nb1, k_stride, stream0)) {
        return false;
    }
    ScopedDev on0(device_);
    auto cs0 = static_cast<cudaStream_t>(stream0);
    const bool ok = strata::kernels::sample_dist_split_merge_spec(
        dist_cand0_, nb0, dist_cand1_, nb1, k_stride, n_out_, p, T, dtok, qbuf, n_q, augmented, out_dev, stream0);
    if (!ok || cudaEventRecord((cudaEvent_t) ev_dist_host_done_, cs0) != cudaSuccess) {
        (void) cudaGetLastError();
        {
            ScopedDev on1_sync(peer_device_);
            if (peer_stream_) (void) cudaStreamSynchronize((cudaStream_t) peer_stream_);
            (void) cudaGetLastError();
        }
        (void) cudaStreamSynchronize(cs0);
        (void) cudaGetLastError();
        dist_host_busy_ = false;
        return false;
    }
    dist_host_busy_ = true;
    return true;
}
#endif

// ================================ plan v0.3 P6: THE NATIVE EMBEDDING ================================

namespace {
const NativeEmbed* g_embed = nullptr;
}
#ifdef STRATA_Q4_OPT
namespace {
constexpr uint64_t kEmbedInVramGuardBytes = (uint64_t) 1536 << 20;   // 1.5 GiB free VRAM headroom guard (3090-safe)

bool embed_in_vram_enabled() {
    if (!q4_opt_enabled()) return false;
    const char* v = std::getenv("STRATA_EMBED_IN_VRAM");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

struct EmbedPeerHostFallback {
    void* host_ptr = nullptr;
    const void* dev_aliases[16]{};
};
std::mutex g_embed_peer_host_mu;
std::unordered_map<const NativeEmbed*, EmbedPeerHostFallback> g_embed_peer_host;
}  // namespace
#endif

void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }

NativeEmbed::~NativeEmbed() {
#ifdef STRATA_Q4_OPT
    EmbedPeerHostFallback peer_fb{};
    {
        std::lock_guard<std::mutex> lk(g_embed_peer_host_mu);
        auto it = g_embed_peer_host.find(this);
        if (it != g_embed_peer_host.end()) {
            peer_fb = it->second;
            g_embed_peer_host.erase(it);
        }
    }
#endif
    if (host_ == nullptr && boot_weight_crc_enabled()) {
        for (int d = 0; d < kMaxDevices; ++d) {
#ifdef STRATA_Q4_OPT
            if (dev_weights_[d] != nullptr && dev_weights_[d] != peer_fb.dev_aliases[d]) boot_crc_clear_holder(d, "embed");
#else
            if (dev_weights_[d] != nullptr) boot_crc_clear_holder(d, "embed");
#endif
        }
        if (primary_dev_ >= 0) boot_crc_clear_holder(primary_dev_, "embed");
    }
    free_native_embed_fp8(fp8_);
    if (host_) {
        cudaFreeHost(host_);
    } else {
        bool freed_primary = false;
        for (int d = 0; d < kMaxDevices; ++d) {
            if (dev_weights_[d] != nullptr) {
#ifdef STRATA_Q4_OPT
                if (peer_fb.dev_aliases[d] != nullptr && dev_weights_[d] == peer_fb.dev_aliases[d]) {
                    dev_weights_[d] = nullptr;
                    continue;
                }
#endif
                if (dev_weights_[d] == dev_) freed_primary = true;
                int prev = 0;
                cudaGetDevice(&prev);
#ifdef STRATA_Q4_OPT
                (void) tls_cuda_set_device_force(d);
#else
                cudaSetDevice(d);
#endif
                cudaFree(const_cast<void*>(dev_weights_[d]));
#ifdef STRATA_Q4_OPT
                (void) tls_cuda_set_device_force(prev);
#else
                cudaSetDevice(prev);
#endif
                dev_weights_[d] = nullptr;
            }
        }
        if (dev_ && !freed_primary) cudaFree(const_cast<void*>(dev_));
    }
#ifdef STRATA_Q4_OPT
    if (peer_fb.host_ptr != nullptr) {
        cudaFreeHost(peer_fb.host_ptr);
    }
#endif
}

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, std::string& err) {
    try {
        const strata::GgufModel model(shards);
        // --embd-gguf's one-tensor file (tools/embd_bf16_pack.py) says "strata-embd": only its tensor is checked
        const strata::MetaValue* arch = model.meta().get("general.architecture");
        err = arch != nullptr && arch->s == "strata-embd" ? std::string() : strata::check_engine_architecture(model.meta());
        if (!err.empty()) { err = "native embedding: " + err; return false; }
        size_t at = 0;
        const strata::TensorInfo* t = model.find("token_embd.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !strata::kernels::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        row_ = strata::kernels::iq_row_bytes((int) t->type, n_embd);
        bytes_ = (uint64_t) row_ * (uint64_t) n_vocab;
        // the table is copied out of the mapping below: a truncated shard must be an error, not a read past EOF
        if (!model.in_bounds(*t, at) || strata::tensor_payload_bytes(*t) != bytes_) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(bytes_) +
                  " B (" + gguf.path() + ")";
            bytes_ = 0;
            return false;
        }
        strata::platform::advise_willneed(gguf.tensor_data(*t), bytes_);   // copied out of the mapping below
        // STRATA_EMBED_VRAM=1: the table in the current device's VRAM instead of mapped host memory. The same
        // bytes, read by the same gather kernels through dev_ (bitwise the same rows); what changes is where a
        // prompt's scattered row reads go: over a PCIe Gen2 x4 link they cost more than the table's size in VRAM
        // is worth. Taken only with the table plus 512 MiB free; otherwise, or when the upload fails, the mapped
        // placement below is used as before (and the fallback is said).
#ifdef STRATA_Q4_OPT
        if (embed_in_vram_enabled()) {
            size_t free_b = 0, total_b = 0;
            const bool have_free = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
            void* d = nullptr;
            if (have_free && (uint64_t) free_b >= kEmbedInVramGuardBytes &&
                (uint64_t) free_b - kEmbedInVramGuardBytes >= bytes_ &&
                cudaMalloc(&d, bytes_) == cudaSuccess) {
                if (cudaMemcpy(d, gguf.tensor_data(*t), bytes_, cudaMemcpyHostToDevice) == cudaSuccess) {
                    std::fprintf(stderr, "strata: native embedding: STRATA_EMBED_IN_VRAM=1: %llu MiB placed in VRAM "
                                         "(%llu MiB were free, %llu MiB guard)\n",
                                 (unsigned long long) (bytes_ >> 20), (unsigned long long) (free_b >> 20),
                                 (unsigned long long) (kEmbedInVramGuardBytes >> 20));
                    int cur_dev = 0;
                    cudaGetDevice(&cur_dev);
                    primary_dev_ = cur_dev;
                    if (cur_dev >= 0 && cur_dev < kMaxDevices) dev_weights_[cur_dev] = d;
                    if (boot_weight_crc_enabled()) boot_crc_record(cur_dev, "embed", "token_embd", d, bytes_, gguf.tensor_data(*t));
                    dev_ = d;   // host_ stays null: the destructor frees dev_weights_
                    type_ = (int) t->type;
                    n_embd_ = n_embd;
                    n_vocab_ = n_vocab;
                    return true;
                }
                (void) cudaFree(d);
            }
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata: native embedding: STRATA_EMBED_IN_VRAM=1 not taken (%llu MiB free, needs "
                                 "%llu MiB plus %llu MiB guard): kept in mapped host memory\n",
                         (unsigned long long) (have_free ? free_b >> 20 : 0), (unsigned long long) (bytes_ >> 20),
                         (unsigned long long) (kEmbedInVramGuardBytes >> 20));
        } else
#endif
        if (const char* ev = std::getenv("STRATA_EMBED_VRAM"); ev != nullptr && ev[0] == '1') {
            size_t free_b = 0, total_b = 0;
            const bool have_free = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
            void* d = nullptr;
            if (have_free && (uint64_t) free_b > bytes_ + ((uint64_t) 512 << 20) &&
                cudaMalloc(&d, bytes_) == cudaSuccess) {
                if (cudaMemcpy(d, gguf.tensor_data(*t), bytes_, cudaMemcpyHostToDevice) == cudaSuccess) {
                    std::fprintf(stderr, "strata: native embedding: STRATA_EMBED_VRAM=1: %llu MiB placed in VRAM "
                                         "(%llu MiB were free)\n",
                                 (unsigned long long) (bytes_ >> 20), (unsigned long long) (free_b >> 20));
                    int cur_dev = 0;
                    cudaGetDevice(&cur_dev);
                    primary_dev_ = cur_dev;
                    if (cur_dev >= 0 && cur_dev < kMaxDevices) dev_weights_[cur_dev] = d;
                    if (boot_weight_crc_enabled()) boot_crc_record(cur_dev, "embed", "token_embd", d, bytes_, gguf.tensor_data(*t));
                    dev_ = d;   // host_ stays null: the destructor frees dev_weights_
                    type_ = (int) t->type;
                    n_embd_ = n_embd;
                    n_vocab_ = n_vocab;
                    return true;
                }
                (void) cudaFree(d);
            }
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata: native embedding: STRATA_EMBED_VRAM=1 not taken (%llu MiB free, the table "
                                 "needs %llu MiB plus 512 MiB): kept in mapped host memory\n",
                         (unsigned long long) (have_free ? free_b >> 20 : 0), (unsigned long long) (bytes_ >> 20));
        }
        cudaError_t host_err = cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped | cudaHostAllocPortable);
        if (host_err != cudaSuccess) {
            // Under WSL2 the driver's pinned/mapped host budget (~1 GiB) can be spent by the GPU contexts
            // themselves (three cards). The table is only gathered from, so keep it in the current device's VRAM
            // instead: it costs its size there and reads faster than over PCIe.
            cudaGetLastError();
            host_ = nullptr;
            void* d = nullptr;
            if (cudaMalloc(&d, bytes_) != cudaSuccess ||
                cudaMemcpy(d, gguf.tensor_data(*t), bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (d) cudaFree(d);
                cudaGetLastError();
                err = "native embedding: cannot pin " + std::to_string(bytes_ >> 20) + " MiB: " +
                      cudaGetErrorString(host_err) + ", nor place it in VRAM";
                return false;
            }
            std::fprintf(stderr, "strata: native embedding: cannot pin %llu MiB, kept in VRAM instead\n",
                         (unsigned long long) (bytes_ >> 20));
            int cur_dev = 0;
            cudaGetDevice(&cur_dev);
            primary_dev_ = cur_dev;
            if (cur_dev >= 0 && cur_dev < kMaxDevices) dev_weights_[cur_dev] = d;
            if (boot_weight_crc_enabled()) boot_crc_record(cur_dev, "embed", "token_embd", d, bytes_, gguf.tensor_data(*t));
            dev_ = d;
        } else {
            std::memcpy(host_, gguf.tensor_data(*t), bytes_);
            void* d = nullptr;
#if defined(STRATA_USE_HIP)
            // #325: the Windows HIP stack can refuse the device alias of a mapped allocation (and, when it gives
            // one, it is the host address itself - unified addressing; kernels read it correctly there, a
            // device-to-device copy into it does not land: tests/hip/mapped_alias). The table is only gathered from,
            // so without an alias it goes into VRAM like the unpinnable case above, instead of failing the start.
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess || d == nullptr) {
                cudaGetLastError();
                d = nullptr;
                if (cudaMalloc(&d, bytes_) != cudaSuccess ||
                    cudaMemcpy(d, gguf.tensor_data(*t), bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                    if (d) cudaFree(d);
                    cudaGetLastError();
                    err = "native embedding: no device alias for the mapped table, and no VRAM to copy it into";
                    return false;
                }
                int cur_dev = 0;
                cudaGetDevice(&cur_dev);
                if (boot_weight_crc_enabled()) boot_crc_record(cur_dev, "embed", "token_embd", d, bytes_, gguf.tensor_data(*t));
                cudaFreeHost(host_);   // the destructor frees dev_ when host_ is null
                host_ = nullptr;
                std::fprintf(stderr, "strata: native embedding: no device alias for the mapped table, kept in VRAM\n");
            }
#else
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess) {
                err = "native embedding: no device alias for the mapped table";
                return false;
            }
#endif
            dev_ = d;
        }
        type_ = (int) t->type;
        n_embd_ = n_embd;
        n_vocab_ = n_vocab;

        const bool ask_fp8 = native_embed_fp8_enabled() ||
            (std::getenv("STRATA_NATIVE_EMBED_FP8") != nullptr && std::getenv("STRATA_NATIVE_EMBED_FP8")[0] != '0');
        if (ask_fp8) {
            std::string fp8_err;
            int cur_dev = 0;
            cudaGetDevice(&cur_dev);
            if (!init_native_embed_fp8(fp8_, gguf.tensor_data(*t), (int) t->type, (int) n_embd, (int) n_vocab, nullptr, cur_dev, fp8_err)) {
                std::fprintf(stderr, "strata embed: FP8 acceleration initialization warning: %s (falling back to native IQ)\n", fp8_err.c_str());
            }
        }

        return true;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

const void* NativeEmbed::device_ptr(int dev) const {
    if (host_ != nullptr) return dev_;
    if (dev >= 0 && dev < kMaxDevices && dev_weights_[dev] != nullptr) return dev_weights_[dev];
    return dev_;
}

bool NativeEmbed::ensure_device(int dev, std::string& err) const {
    if (host_ != nullptr || dev_ == nullptr) return true;
    if (dev < 0 || dev >= kMaxDevices) {
        err = "native embedding: device index out of range (" + std::to_string(dev) + ")";
        return false;
    }
    if (dev_weights_[dev] != nullptr) return true;
    if (primary_dev_ < 0 || primary_dev_ >= kMaxDevices || dev_weights_[primary_dev_] == nullptr) {
        err = "native embedding: primary device replica missing";
        return false;
    }
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
#ifdef STRATA_Q4_OPT
    (void) tls_cuda_set_device_force(dev);
#else
    cudaSetDevice(dev);
#endif
    size_t free_b = 0, total_b = 0;
#ifdef STRATA_Q4_OPT
    const bool use_guard_fb = embed_in_vram_enabled();
    const uint64_t guard_b = use_guard_fb ? kEmbedInVramGuardBytes : ((uint64_t) 512 << 20);
    const bool have_peer_free = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
    if (!have_peer_free || (uint64_t) free_b < guard_b || (uint64_t) free_b - guard_b < bytes_) {
#else
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
        (uint64_t) free_b <= bytes_ + ((uint64_t) 512 << 20)) {
#endif
        cudaGetLastError();
#ifdef STRATA_Q4_OPT
        if (use_guard_fb && dev >= 0 && dev < 16 &&
            primary_dev_ >= 0 && primary_dev_ < kMaxDevices && dev_weights_[primary_dev_] != nullptr) {
            std::lock_guard<std::mutex> lk(g_embed_peer_host_mu);
            auto& entry = g_embed_peer_host[this];
            const void* mapped_dp = nullptr;
            if (entry.host_ptr == nullptr) {
                void* hp = nullptr;
                void* dp = nullptr;
                if (cudaHostAlloc(&hp, bytes_, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                    cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess) {
                    (void) tls_cuda_set_device_force(primary_dev_);
                    if (cudaMemcpy(hp, dev_weights_[primary_dev_], bytes_, cudaMemcpyDeviceToHost) == cudaSuccess) {
                        entry.host_ptr = hp;
                        entry.dev_aliases[dev] = dp;
                        mapped_dp = dp;
                    } else {
                        cudaGetLastError();
                        cudaFreeHost(hp);
                    }
                } else {
                    if (hp) cudaFreeHost(hp);
                    cudaGetLastError();
                }
            } else {
                void* dp = nullptr;
                if (cudaHostGetDevicePointer(&dp, entry.host_ptr, 0) == cudaSuccess) {
                    entry.dev_aliases[dev] = dp;
                    mapped_dp = dp;
                } else {
                    cudaGetLastError();
                }
            }
            if (entry.host_ptr == nullptr) g_embed_peer_host.erase(this);
            (void) tls_cuda_set_device_force(prev_dev);
            if (mapped_dp != nullptr) {
                dev_weights_[dev] = mapped_dp;
                std::fprintf(stderr, "strata: native embedding: STRATA_EMBED_IN_VRAM=1 CUDA%d below %llu MiB guard "
                                     "(%llu MiB free): mapped host fallback on CUDA%d (CUDA%d remains in VRAM)\n",
                             dev, (unsigned long long) (guard_b >> 20),
                             (unsigned long long) (have_peer_free ? free_b >> 20 : 0), dev, primary_dev_);
                return true;
            }
            err = "native embedding: insufficient VRAM on CUDA" + std::to_string(dev) +
                  " and mapped host fallback failed for " + std::to_string(bytes_ >> 20) + " MiB";
            return false;
        }
        (void) tls_cuda_set_device_force(prev_dev);
#else
        cudaSetDevice(prev_dev);
#endif
        err = "native embedding: insufficient VRAM on CUDA" + std::to_string(dev) + " to replicate " +
              std::to_string(bytes_ >> 20) + " MiB";
        return false;
    }
    std::vector<uint8_t> staging((size_t) bytes_);
#ifdef STRATA_Q4_OPT
    (void) tls_cuda_set_device_force(primary_dev_);
#else
    cudaSetDevice(primary_dev_);
#endif
    if (cudaMemcpy(staging.data(), dev_weights_[primary_dev_], bytes_, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
#ifdef STRATA_Q4_OPT
        (void) tls_cuda_set_device_force(prev_dev);
#else
        cudaSetDevice(prev_dev);
#endif
        err = "native embedding: D2H staging from CUDA" + std::to_string(primary_dev_) + " failed";
        return false;
    }
#ifdef STRATA_Q4_OPT
    (void) tls_cuda_set_device_force(dev);
#else
    cudaSetDevice(dev);
#endif
    void* d_new = nullptr;
    if (cudaMalloc(&d_new, bytes_) != cudaSuccess ||
        cudaMemcpy(d_new, staging.data(), bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
        if (d_new) cudaFree(d_new);
        cudaGetLastError();
#ifdef STRATA_Q4_OPT
        (void) tls_cuda_set_device_force(prev_dev);
#else
        cudaSetDevice(prev_dev);
#endif
        err = "native embedding: H2D replication to CUDA" + std::to_string(dev) + " failed";
        return false;
    }
    if (boot_weight_crc_enabled()) boot_crc_record(dev, "embed", "token_embd", d_new, bytes_, staging.data());
    dev_weights_[dev] = d_new;
    std::fprintf(stderr, "strata: native embedding: STRATA_EMBED_VRAM=1 replicated %llu MiB to CUDA%d (%llu MiB free)\n",
                 (unsigned long long) (bytes_ >> 20), dev, (unsigned long long) ((free_b - bytes_) >> 20));
#ifdef STRATA_Q4_OPT
    (void) tls_cuda_set_device_force(prev_dev);
#else
    cudaSetDevice(prev_dev);
#endif
    return true;
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    int dev = 0;
    if (host_ == nullptr) cudaGetDevice(&dev);
    const void* ptr = device_ptr(dev);
    strata::kernels::iq_embed_rows(type_, ptr, row_, tokens, n_tok, n_embd_, out, stream);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    int dev = 0;
    if (host_ == nullptr) cudaGetDevice(&dev);
    const void* ptr = device_ptr(dev);
    strata::kernels::iq_dequant_f32(type_, (const uint8_t*) ptr + (size_t) token * row_, n_embd_, out, stream);
}

bool NativeEmbed::run_fused_hc(const int32_t* tokens, int32_t num_tokens, void* out_main, void* out_res, void* out_hc, void* stream, std::string& err) const {
    if (!fp8_.enabled) {
        err = "NativeEmbed::run_fused_hc: FP8 embedding is not enabled";
        return false;
    }
    return run_native_embed_fp8(fp8_, tokens, num_tokens, out_main, out_res, out_hc, stream, err);
}

}  // namespace strata::core
