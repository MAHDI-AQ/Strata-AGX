// Parity, concurrency, and micro-benchmark test for:
//   1. STRATA_QWEN4_PF_CKPT_ASYNC_D2H=1 (AsyncStageCheckpointCapturer: 0-ULP bitwise parity,
//      overwrite-after-capture race immunity, back-to-back lap, 4-stage concurrent capture,
//      and drain_and_discard / release teardown safety).
//   2. STRATA_QWEN4_PA_F16TC_FAST=1 (prompt_attn_q4_f16tc_kernel<GATE, ROT_OUT, OZAKI=false>:
//      ungated, gated, and gated+fwht256 ROT_OUT parity across tail and full shapes, plus
//      optional --bench timing on RTX 4090).

#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool ok, const std::string& label) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
    }
}

void cuda_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

#if (defined(STRATA_AGX_EXT) || defined(STRATA_Q4_OPT)) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)

struct MockStageSession {
    int dev = 0;
    strata::core::ModelGeometry g{};
    strata::core::SessionState ss{};
    std::vector<strata::core::QsaState> qsa_vec;
    strata::core::ConversationStateSizes z{};
    size_t n_qsa = 0;

    void init(int device, int64_t gdn_rows, int64_t qsa_rows, bool with_ple) {
        dev = device;
        cuda_ok(cudaSetDevice(dev), "setDevice");
        g = strata::core::ModelGeometry{};
        g.n_embd = 2048;
        g.n_layers = 40;
        g.qsa_interval = 4;
        g.ssm_state_size = 128;
        g.ssm_k_heads = 16;
        g.ssm_v_heads = 32;
        g.ssm_d_conv = 4;
        g.ssm_conv_channels = 8192;
        g.ssm_value_dim = 4096;
        g.n_head = 16;
        g.n_head_kv = 2;
        g.head_dim = 256;
        g.idx_q_heads = 4;
        g.idx_key_dim = 128;
        g.hc = 4;
        g.hc_lr = 16;
        g.n_expert = 256;
        g.n_ff = 512;

        ss = strata::core::SessionState{};
        ss.max_cells = 4096;
        ss.layer_lo = 0;
        ss.layer_hi = g.n_layers;
        ss.gdn_alloc = gdn_rows;
        ss.qsa_ord0 = 0;
        ss.qsa_alloc = qsa_rows;
        n_qsa = (size_t) qsa_rows;
        qsa_vec.assign(n_qsa, strata::core::QsaState{});
        ss.qsa_states = n_qsa > 0 ? qsa_vec.data() : nullptr;

        std::string err;
        if (!strata::core::conversation_session_sizes(g, ss, z, err)) {
            std::fprintf(stderr, "conversation_session_sizes failed: %s\n", err.c_str());
            std::exit(1);
        }
        if (z.gdn > 0) cuda_ok(cudaMalloc(&ss.gdn_state, z.gdn), "malloc gdn_state");
        if (with_ple && z.ple > 0) cuda_ok(cudaMalloc(&ss.ple_hist, z.ple), "malloc ple_hist");
        const int64_t block = strata::kernels::qsa_real_shapes().idx_block;
        const int64_t pooled_rows = ss.max_cells / block + 2;
        for (size_t j = 0; j < n_qsa; ++j) {
            auto& st = qsa_vec[j];
            st.max_cells = ss.max_cells;
            st.idx_pooled_rows = pooled_rows;
            st.idx_pooled_fp16 = false;
            cuda_ok(cudaMalloc(&st.idx_tail, z.tail), "malloc idx_tail");
            cuda_ok(cudaMalloc(&st.idx_dead, z.dead), "malloc idx_dead");
            cuda_ok(cudaMalloc(&st.idx_block_pos, z.block_pos), "malloc idx_block_pos");
            cuda_ok(cudaMalloc(&st.idx_pooled, (size_t) pooled_rows * (size_t) g.idx_key_dim * sizeof(float)), "malloc idx_pooled");
            cuda_ok(cudaMemset(st.idx_pooled, 0, (size_t) pooled_rows * (size_t) g.idx_key_dim * sizeof(float)), "zero idx_pooled");
        }
    }

    void fill_pattern(uint8_t salt, cudaStream_t cs) {
        cuda_ok(cudaSetDevice(dev), "fill setDevice");
        auto make_buf = [salt](size_t n, uint8_t tag) {
            std::vector<uint8_t> b(n);
            for (size_t i = 0; i < n; ++i) {
                b[i] = static_cast<uint8_t>((salt * 31u + tag * 17u + i * 13u + (i >> 9)) & 0xFFu);
            }
            return b;
        };
        if (z.gdn > 0) {
            auto v = make_buf(z.gdn, 1);
            cuda_ok(cudaMemcpyAsync(ss.gdn_state, v.data(), v.size(), cudaMemcpyHostToDevice, cs), "fill gdn");
        }
        if (ss.ple_hist && z.ple > 0) {
            auto v = make_buf(z.ple, 2);
            cuda_ok(cudaMemcpyAsync(ss.ple_hist, v.data(), v.size(), cudaMemcpyHostToDevice, cs), "fill ple");
        }
        for (size_t j = 0; j < n_qsa; ++j) {
            auto vt = make_buf(z.tail, static_cast<uint8_t>(10 + j));
            auto vd = make_buf(z.dead, static_cast<uint8_t>(40 + j));
            auto vb = make_buf(z.block_pos, static_cast<uint8_t>(70 + j));
            cuda_ok(cudaMemcpyAsync(qsa_vec[j].idx_tail, vt.data(), vt.size(), cudaMemcpyHostToDevice, cs), "fill tail");
            cuda_ok(cudaMemcpyAsync(qsa_vec[j].idx_dead, vd.data(), vd.size(), cudaMemcpyHostToDevice, cs), "fill dead");
            cuda_ok(cudaMemcpyAsync(qsa_vec[j].idx_block_pos, vb.data(), vb.size(), cudaMemcpyHostToDevice, cs), "fill block_pos");
        }
        cuda_ok(cudaStreamSynchronize(cs), "fill sync");
    }

    void poison_async(uint8_t byte_val, cudaStream_t cs) {
        cuda_ok(cudaSetDevice(dev), "poison setDevice");
        if (z.gdn > 0) cuda_ok(cudaMemsetAsync(ss.gdn_state, byte_val, z.gdn, cs), "poison gdn");
        if (ss.ple_hist && z.ple > 0) cuda_ok(cudaMemsetAsync(ss.ple_hist, byte_val, z.ple, cs), "poison ple");
        for (size_t j = 0; j < n_qsa; ++j) {
            cuda_ok(cudaMemsetAsync(qsa_vec[j].idx_tail, byte_val, z.tail, cs), "poison tail");
            cuda_ok(cudaMemsetAsync(qsa_vec[j].idx_dead, byte_val, z.dead, cs), "poison dead");
            cuda_ok(cudaMemsetAsync(qsa_vec[j].idx_block_pos, byte_val, z.block_pos, cs), "poison block_pos");
        }
    }

    ~MockStageSession() {
        (void) cudaSetDevice(dev);
        if (ss.gdn_state) (void) cudaFree(ss.gdn_state);
        if (ss.ple_hist) (void) cudaFree(ss.ple_hist);
        for (auto& st : qsa_vec) {
            if (st.idx_tail) (void) cudaFree(st.idx_tail);
            if (st.idx_dead) (void) cudaFree(st.idx_dead);
            if (st.idx_block_pos) (void) cudaFree(st.idx_block_pos);
            if (st.idx_pooled) (void) cudaFree(st.idx_pooled);
        }
    }
};

bool ckpt_equal(const strata::core::ConversationCheckpoint& a, const strata::core::ConversationCheckpoint& b) {
    return a.ids == b.ids && a.gdn == b.gdn && a.ple == b.ple &&
           a.tails == b.tails && a.dead == b.dead && a.block_pos == b.block_pos;
}

void test_async_stage_ckpt(int dev, bool sanitizer_mode) {
    size_t fb_diag = 0, tb_diag = 0;
    (void) cudaMemGetInfo(&fb_diag, &tb_diag);
    std::printf("[TEST] AsyncStageCkpt AsyncStageCheckpointCapturer (sanitizer_mode=%d, free_vram=%.1f MiB / %.1f MiB)\n",
                sanitizer_mode ? 1 : 0, (double) fb_diag / (1024.0 * 1024.0), (double) tb_diag / (1024.0 * 1024.0));
    cuda_ok(cudaSetDevice(dev), "ckpt setDevice");
    cudaStream_t cs = nullptr;
    cuda_ok(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "create cs");

    // 9 GDN layers (~19.76 MiB -> 5x 4 MiB D2H slices!) on full run, 3 GDN layers (~6.6 MiB -> 2x 4 MiB slices) under sanitizer
    const int64_t gdn_rows = sanitizer_mode ? 3 : 9;
    const int64_t qsa_rows = 3;
    MockStageSession s;
    s.init(dev, gdn_rows, qsa_rows, true);
    s.fill_pattern(0x11, cs);

    std::vector<int32_t> ids1(128);
    for (int i = 0; i < 128; ++i) ids1[(size_t) i] = i + 1;

    // 1A. Reference synchronous save vs AsyncStageCheckpointCapturer + immediate overwrite-after-capture on cs
    strata::core::ConversationCheckpoint ref1;
    ref1.ids = ids1;
    std::string err;
    cuda_ok(cudaDeviceSynchronize(), "ref sync");
    check(strata::core::conversation_checkpoint_save(ref1, s.ss, s.g, err), "ref1 sync save: " + err);
    strata::core::conversation_checkpoint_join(ref1.gdn.data());

    strata::core::AsyncStageCheckpointCapturer cap;
    std::shared_ptr<strata::core::AsyncStageCheckpointPart> p1;
    bool fb = false;
    const bool ok_cap1 = cap.capture_async(dev, cs, s.ss, s.g, ids1, p1, fb, err) && !fb && p1 != nullptr;
    check(ok_cap1, "capture_async p1: " + err);
    // Immediately poison live GPU state on cs WITHOUT host sync — proves D2D snapshotted before next micro-chunk!
    s.poison_async(0xA5, cs);
    const bool ok_mat1 = p1 != nullptr && cap.materialize(p1, err);
    check(ok_mat1, "materialize p1: " + err);
    if (ok_mat1) check(ckpt_equal(p1->ckpt, ref1), "p1 bitwise 0-ULP identical to ref1 despite immediate cs overwrite");
    cuda_ok(cudaStreamSynchronize(cs), "post-poison sync");

    // 1B. Round-trip checkpoint_restore into a fresh session and re-verify
    MockStageSession restored;
    restored.init(dev, gdn_rows, qsa_rows, true);
    restored.poison_async(0x5A, cs);
    cuda_ok(cudaStreamSynchronize(cs), "restored poison sync");
    if (p1 != nullptr) {
        const bool ok_rst = strata::core::conversation_checkpoint_restore(p1->ckpt, restored.ss, restored.g, err);
        check(ok_rst, "restore from async ckpt: " + err);
    }
    strata::core::ConversationCheckpoint check_rt;
    check_rt.ids = ids1;
    check(strata::core::conversation_checkpoint_save(check_rt, restored.ss, restored.g, err),
          "resave restored session: " + err);
    strata::core::conversation_checkpoint_join(check_rt.gdn.data());
    check(ckpt_equal(check_rt, ref1), "restore round-trip bitwise 0-ULP identical");

    // 1C. Back-to-back lap: capture pA then capture pB BEFORE materialize(pA)
    s.fill_pattern(0x22, cs);
    strata::core::ConversationCheckpoint refA;
    refA.ids = ids1;
    check(strata::core::conversation_checkpoint_save(refA, s.ss, s.g, err), "refA save");
    strata::core::conversation_checkpoint_join(refA.gdn.data());

    std::shared_ptr<strata::core::AsyncStageCheckpointPart> pA, pB;
    check(cap.capture_async(dev, cs, s.ss, s.g, ids1, pA, fb, err) && !fb, "capture pA");
    s.fill_pattern(0x77, cs);
    std::vector<int32_t> ids2(256);
    for (int i = 0; i < 256; ++i) ids2[(size_t) i] = i + 100;
    strata::core::ConversationCheckpoint refB;
    refB.ids = ids2;
    check(strata::core::conversation_checkpoint_save(refB, s.ss, s.g, err), "refB save");
    strata::core::conversation_checkpoint_join(refB.gdn.data());

    check(cap.capture_async(dev, cs, s.ss, s.g, ids2, pB, fb, err) && !fb, "capture pB (laps pA)");
    s.poison_async(0xEE, cs);
    check(cap.materialize(pA, err), "materialize lapped pA: " + err);
    check(cap.materialize(pB, err), "materialize pB: " + err);
    check(ckpt_equal(pA->ckpt, refA), "lapped pA bitwise 0-ULP identical");
    check(ckpt_equal(pB->ckpt, refB), "pB bitwise 0-ULP identical");
    cuda_ok(cudaStreamSynchronize(cs), "lap sync");

    // 1D. Drain & discard cancellation safety
    s.fill_pattern(0x33, cs);
    std::shared_ptr<strata::core::AsyncStageCheckpointPart> pDrop;
    check(cap.capture_async(dev, cs, s.ss, s.g, ids1, pDrop, fb, err) && !fb, "capture pDrop");
    s.poison_async(0xCC, cs);
    cap.drain_and_discard();
    check(!cap.materialize(pDrop, err), "discarded part refuses materialize cleanly");
    cuda_ok(cudaStreamSynchronize(cs), "discard sync");

    // 1E. 4-stage concurrent PP4 thread test (zero shared mutex contention across stages)
    constexpr int kStages = 4;
    std::vector<std::unique_ptr<MockStageSession>> st_sess(kStages);
    std::vector<std::unique_ptr<strata::core::AsyncStageCheckpointCapturer>> st_caps(kStages);
    std::vector<cudaStream_t> st_cs(kStages, nullptr);
    std::vector<strata::core::ConversationCheckpoint> st_refs(kStages);
    std::vector<std::shared_ptr<strata::core::AsyncStageCheckpointPart>> st_parts(kStages);
    for (int k = 0; k < kStages; ++k) {
        st_sess[k] = std::make_unique<MockStageSession>();
        st_sess[k]->init(dev, sanitizer_mode ? 2 : 3, 2, k == 0);
        st_caps[k] = std::make_unique<strata::core::AsyncStageCheckpointCapturer>();
        cuda_ok(cudaStreamCreateWithFlags(&st_cs[k], cudaStreamNonBlocking), "stage cs");
        st_sess[k]->fill_pattern(static_cast<uint8_t>(0x40 + k * 9), st_cs[k]);
        st_refs[k].ids = ids1;
        std::string rerr;
        check(strata::core::conversation_checkpoint_save(st_refs[k], st_sess[k]->ss, st_sess[k]->g, rerr),
              "stage ref save " + std::to_string(k));
        strata::core::conversation_checkpoint_join(st_refs[k].gdn.data());
    }
    std::vector<std::thread> workers;
    std::vector<int> cap_ok(kStages, 0);
    for (int k = 0; k < kStages; ++k) {
        workers.emplace_back([&, k] {
            bool lfb = false;
            std::string lerr;
            cap_ok[k] = (st_caps[k]->capture_async(dev, st_cs[k], st_sess[k]->ss, st_sess[k]->g, ids1,
                                                   st_parts[k], lfb, lerr) && !lfb) ? 1 : 0;
            st_sess[k]->poison_async(static_cast<uint8_t>(0x90 + k), st_cs[k]);
        });
    }
    for (auto& th : workers) th.join();
    for (int k = 0; k < kStages; ++k) {
        check(cap_ok[k] != 0, "concurrent stage capture " + std::to_string(k));
        std::string merr;
        check(st_caps[k]->materialize(st_parts[k], merr), "concurrent stage materialize " + std::to_string(k) + ": " + merr);
        check(ckpt_equal(st_parts[k]->ckpt, st_refs[k]), "concurrent stage bitwise 0-ULP " + std::to_string(k));
        cuda_ok(cudaStreamSynchronize(st_cs[k]), "stage cs sync");
        st_caps[k]->release();
        cuda_ok(cudaStreamDestroy(st_cs[k]), "stage cs destroy");
    }

    // 1F. Cross-stream wait_snapshot_ready() + immediate overwrite on a separate decode stream + SHORT_CKPT_GATE bounds
    {
        cudaStream_t ver_stream = nullptr;
        cuda_ok(cudaStreamCreateWithFlags(&ver_stream, cudaStreamNonBlocking), "create ver_stream");
        s.fill_pattern(0x44, cs);
        strata::core::ConversationCheckpoint ref_cross;
        ref_cross.ids = ids1;
        cuda_ok(cudaStreamSynchronize(cs), "cross pre-ref sync");
        check(strata::core::conversation_checkpoint_save(ref_cross, s.ss, s.g, err), "ref_cross sync save: " + err);
        strata::core::conversation_checkpoint_join(ref_cross.gdn.data());

        std::shared_ptr<strata::core::AsyncStageCheckpointPart> pCross;
        bool fb_c = false;
        check(cap.capture_async(dev, cs, s.ss, s.g, ids1, pCross, fb_c, err) && !fb_c && pCross != nullptr,
              "capture_async cross-stream: " + err);
        // Wait ONLY for D2D snapshot ready (zero cudaDeviceSynchronize, zero D2H wait), then immediately mutate
        // source VRAM on a DIFFERENT stream (ver_stream) while sliced D2H runs concurrently on copy_stream!
        check(cap.wait_snapshot_ready(err), "wait_snapshot_ready: " + err);
        s.poison_async(0x99, ver_stream);
        cuda_ok(cudaStreamSynchronize(ver_stream), "ver_stream sync");
        check(cap.materialize(pCross, err), "materialize cross-stream: " + err);
        if (pCross != nullptr) {
            check(ckpt_equal(pCross->ckpt, ref_cross), "cross-stream wait_snapshot_ready 0-ULP identical");
        }
        cudaStreamDestroy(ver_stream);

        // Verify SHORT_CKPT_GATE threshold math (max(conversation_cache_min_tokens, 512))
        check(strata::core::qwen4_short_ckpt_min_tokens(0) == 512, "short_ckpt_min_tokens(0) == 512");
        check(strata::core::qwen4_short_ckpt_min_tokens(256) == 512, "short_ckpt_min_tokens(256) == 512");
        check(strata::core::qwen4_short_ckpt_min_tokens(512) == 512, "short_ckpt_min_tokens(512) == 512");
        check(strata::core::qwen4_short_ckpt_min_tokens(1024) == 1024, "short_ckpt_min_tokens(1024) == 1024");
        check(!strata::core::qwen4_short_ckpt_should_skip(false, 115, 512), "gate_off never skips short prompt");
        check(strata::core::qwen4_short_ckpt_should_skip(true, 115, 0), "gate_on skips 115 < 512");
        check(strata::core::qwen4_short_ckpt_should_skip(true, 511, 512), "gate_on skips 511 < 512");
        check(!strata::core::qwen4_short_ckpt_should_skip(true, 512, 512), "gate_on keeps 512 >= 512");
        check(strata::core::qwen4_short_ckpt_should_skip(true, 1023, 1024), "gate_on skips 1023 < 1024");
        check(!strata::core::qwen4_short_ckpt_should_skip(true, 1024, 1024), "gate_on keeps 1024 >= 1024");
    }

    // 1G. Bounded K=2 shared capturer pool reuse across >= 4 BADMIT slots + release() returning 0 steady-state buffers
    // Mirrors BADMIT capturing kSlots (>= 4) slots through only K=2 shared AsyncStageCheckpointCapturers (round-robin),
    // verifying flush_pending_locked() materializes prior shared_ptr parts safely before reuse, discard_if_pending()
    // never clobbers a newer slot's in-flight capture on the same capturer, 0-ULP parity holds across all kept slots,
    // and release() drops allocated_bytes() / is_allocated() back to 0 steady-state buffers.
    {
        constexpr int kPool = 2;
        const int kSlots = sanitizer_mode ? 4 : 6;
        std::vector<std::unique_ptr<MockStageSession>> slot_sess((size_t) kSlots);
        std::vector<std::unique_ptr<strata::core::AsyncStageCheckpointCapturer>> pool_caps((size_t) kPool);
        std::vector<size_t> pool_refs((size_t) kPool, 0);
        std::vector<strata::core::ConversationCheckpoint> slot_refs((size_t) kSlots);
        std::vector<std::shared_ptr<strata::core::AsyncStageCheckpointPart>> slot_parts((size_t) kSlots);
        std::vector<cudaStream_t> slot_ver_streams((size_t) kSlots, nullptr);
        std::vector<cudaEvent_t> slot_prefill_done((size_t) kSlots, nullptr);
        for (int p = 0; p < kPool; ++p) {
            pool_caps[(size_t) p] = std::make_unique<strata::core::AsyncStageCheckpointCapturer>();
            check(!pool_caps[(size_t) p]->is_allocated() && pool_caps[(size_t) p]->allocated_bytes() == 0,
                  "K=2 pool capturer starts with 0 allocated bytes " + std::to_string(p));
        }
        for (int b = 0; b < kSlots; ++b) {
            slot_sess[(size_t) b] = std::make_unique<MockStageSession>();
            slot_sess[(size_t) b]->init(dev, sanitizer_mode ? 2 : 3, 2, true);
            cuda_ok(cudaStreamCreateWithFlags(&slot_ver_streams[(size_t) b], cudaStreamNonBlocking), "slot ver stream");
            cuda_ok(cudaEventCreateWithFlags(&slot_prefill_done[(size_t) b], cudaEventDisableTiming), "slot prefill ev");
            slot_sess[(size_t) b]->fill_pattern(static_cast<uint8_t>(0x60 + b * 11), cs);
            slot_refs[(size_t) b].ids = ids1;
            std::string rerr;
            check(strata::core::conversation_checkpoint_save(slot_refs[(size_t) b], slot_sess[(size_t) b]->ss,
                                                             slot_sess[(size_t) b]->g, rerr),
                  "badmit slot ref save " + std::to_string(b));
            strata::core::conversation_checkpoint_join(slot_refs[(size_t) b].gdn.data());
        }
        // Enqueue ALL kSlots captures through only K=2 shared capturers (each capturer reused >= 2 times).
        for (int b = 0; b < kSlots; ++b) {
            const int p = b % kPool;
            bool fb_b = false;
            std::string berr;
            check(pool_caps[(size_t) p]->capture_async(dev, cs, slot_sess[(size_t) b]->ss, slot_sess[(size_t) b]->g,
                                                       ids1, slot_parts[(size_t) b], fb_b, berr) &&
                      !fb_b && slot_parts[(size_t) b] != nullptr,
                  "badmit K=2 capture_async slot " + std::to_string(b) + ": " + berr);
            ++pool_refs[(size_t) p];
            if ((b & 1) == 0) {
                // Even slots mirror pf_noblock_sync_on: record ev_prefill_done on cs after D2D and gate ver_stream on it.
                cuda_ok(cudaEventRecord(slot_prefill_done[(size_t) b], cs), "record ev_prefill_done");
                cuda_ok(cudaStreamWaitEvent(slot_ver_streams[(size_t) b], slot_prefill_done[(size_t) b], 0),
                        "ver wait ev_prefill_done");
            } else {
                // Odd slots mirror !pf_noblock_sync_on: host wait_snapshot_ready() (D2D only, never D2H).
                check(pool_caps[(size_t) p]->wait_snapshot_ready(berr),
                      "badmit K=2 wait_snapshot_ready slot " + std::to_string(b) + ": " + berr);
            }
            // Immediately mutate source VRAM on a separate decode stream while sliced D2H is still in flight!
            slot_sess[(size_t) b]->poison_async(static_cast<uint8_t>(0xB0 + b), slot_ver_streams[(size_t) b]);
        }
        // Discarding an earlier already-materialized slot (slot 0 on pool 0) must NOT clobber slot (kSlots-2)
        // which is currently in flight on pool 0!
        pool_caps[0]->discard_if_pending(slot_parts[0]);
        --pool_refs[0];
        check(pool_caps[0]->has_pending(), "discard_if_pending on earlier slot preserves newer in-flight capture");
        // Slot 0 was already materialized by flush_pending_locked() when slot 2 reused pool 0.
        check(slot_parts[0]->materialized && slot_parts[0]->ok && ckpt_equal(slot_parts[0]->ckpt, slot_refs[0]),
              "earlier slot 0 remained 0-ULP materialized across pool 0 reuse");

        for (int b = 0; b < kSlots; ++b) {
            cuda_ok(cudaStreamSynchronize(slot_ver_streams[(size_t) b]), "sync slot ver stream");
            if (b > 0) {
                const int p = b % kPool;
                std::string merr;
                check(pool_caps[(size_t) p]->materialize(slot_parts[(size_t) b], merr),
                      "badmit K=2 materialize slot " + std::to_string(b) + ": " + merr);
                if (slot_parts[(size_t) b] != nullptr) {
                    check(ckpt_equal(slot_parts[(size_t) b]->ckpt, slot_refs[(size_t) b]),
                          "badmit K=2 slot 0-ULP identical " + std::to_string(b));
                }
                --pool_refs[(size_t) p];
                if (pool_refs[(size_t) p] == 0) {
                    pool_caps[(size_t) p]->release();
                }
            }
            cuda_ok(cudaEventDestroy(slot_prefill_done[(size_t) b]), "destroy slot prefill ev");
            cuda_ok(cudaStreamDestroy(slot_ver_streams[(size_t) b]), "destroy slot ver stream");
        }
        for (int p = 0; p < kPool; ++p) {
            check(pool_refs[(size_t) p] == 0 && !pool_caps[(size_t) p]->has_pending() &&
                      !pool_caps[(size_t) p]->is_allocated() && pool_caps[(size_t) p]->allocated_bytes() == 0,
                  "K=2 pool capturer released to 0 steady-state buffers " + std::to_string(p));
        }

        // 1H. Free-VRAM reserve guard forces clean sync fallback with 0 bytes allocated when reserve exceeds free VRAM.
        strata::core::AsyncStageCheckpointCapturer guard_cap;
        size_t fb_guard = 0, tb_guard = 0;
        cuda_ok(cudaMemGetInfo(&fb_guard, &tb_guard), "cudaMemGetInfo guard");
        guard_cap.set_min_free_vram_bytes(tb_guard);  // impossible to leave >= total VRAM free
        std::shared_ptr<strata::core::AsyncStageCheckpointPart> p_guard;
        bool fb_flag = false;
        std::string gerr;
        check(!guard_cap.capture_async(dev, cs, slot_sess[0]->ss, slot_sess[0]->g, ids1, p_guard, fb_flag, gerr) &&
                  fb_flag && p_guard == nullptr && !guard_cap.is_allocated() && guard_cap.allocated_bytes() == 0,
              "VRAM reserve guard falls back to sync with 0 bytes allocated");
    }

    cap.release();
    cuda_ok(cudaStreamDestroy(cs), "destroy cs");
    std::printf("[PASS] AsyncStageCkpt checks complete\n");
}

// =========================================================================
// FastF16TcPA: Q4_0 FP16-TC Fast (OZAKI=false) parity & micro-benchmark
// =========================================================================

struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18, "block_q4_0 is 18 bytes");

void fwht256_cpu(float* x) {
    for (int i = 0; i < 256; ++i) x[i] *= (1.0f / 16.0f);
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float u = x[i + j], v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
}

void dequant_q4_0_row(const uint8_t* row, float* out) {
    for (int b = 0; b < 8; ++b) {
        const auto* blk = reinterpret_cast<const BlockQ4_0*>(row + b * 18);
        const float d = __half2float(__ushort_as_half(blk->d));
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = blk->qs[j];
            const int lo = (int) (byte & 0x0Fu) - 8;
            const int hi = (int) (byte >> 4) - 8;
            out[b * 32 + j] = d * (float) lo;
            out[b * 32 + 16 + j] = d * (float) hi;
        }
    }
}

void test_pa_f16tc_fast(int dev, bool sanitizer_mode, bool bench_mode) {
    std::printf("[TEST] FastF16TcPA prompt_attn_q4_f16tc_kernel (FAST=%s, FP16_TC=%s, sanitizer=%d, bench=%d)\n",
                std::getenv("STRATA_QWEN4_PA_F16TC_FAST") ? std::getenv("STRATA_QWEN4_PA_F16TC_FAST") : "unset",
                std::getenv("STRATA_QWEN4_PA_FP16_TC") ? std::getenv("STRATA_QWEN4_PA_FP16_TC") : "unset",
                sanitizer_mode ? 1 : 0, bench_mode ? 1 : 0);
    cuda_ok(cudaSetDevice(dev), "pa setDevice");

    constexpr int64_t n_head = 16;
    constexpr int64_t n_kv = 2;
    constexpr int64_t G = 8;
    constexpr int64_t HD = 256;
    constexpr int64_t page_size = 64;
    constexpr int64_t row_bytes = 144;

    const int64_t n_q = bench_mode ? 2048 : (sanitizer_mode ? 260 : 261);  // >= 256 & non-multiple of V3_WARPS=4!
    const int64_t cap = bench_mode ? 2048 : (sanitizer_mode ? 64 : 520);
    const int64_t n_cells = bench_mode ? 2048 : (sanitizer_mode ? 64 : 520);
    const int64_t n_pages = (n_cells + page_size - 1) / page_size;
    const int64_t total_rows = n_pages * n_kv * page_size;

    std::mt19937 rng(20261214u);
    std::uniform_real_distribution<float> dist_q(-1.5f, 1.5f);
    std::uniform_real_distribution<float> dist_d(0.01f, 0.25f);
    std::uniform_int_distribution<int> dist_b(0, 255);

    std::vector<float> h_q((size_t) (n_q * n_head * HD));
    std::vector<float> h_qf((size_t) (n_q * n_head * 2 * HD));
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = dist_q(rng);
    for (int64_t qi = 0; qi < n_q; ++qi) {
        for (int64_t h = 0; h < n_head; ++h) {
            for (int64_t d = 0; d < HD; ++d) {
                h_qf[(size_t) (qi * n_head * 2 * HD + h * 2 * HD + d)] = h_q[(size_t) (qi * n_head * HD + h * HD + d)];
                h_qf[(size_t) (qi * n_head * 2 * HD + h * 2 * HD + HD + d)] = dist_q(rng);
            }
        }
    }

    std::vector<uint8_t> h_kq4((size_t) (total_rows * row_bytes));
    std::vector<uint8_t> h_vq4((size_t) (total_rows * row_bytes));
    for (int64_t r = 0; r < total_rows; ++r) {
        for (int b = 0; b < 8; ++b) {
            auto* kb = reinterpret_cast<BlockQ4_0*>(h_kq4.data() + r * row_bytes + b * 18);
            auto* vb = reinterpret_cast<BlockQ4_0*>(h_vq4.data() + r * row_bytes + b * 18);
            kb->d = __half_as_ushort(__float2half_rn(dist_d(rng)));
            vb->d = __half_as_ushort(__float2half_rn(dist_d(rng)));
            for (int j = 0; j < 16; ++j) {
                kb->qs[j] = static_cast<uint8_t>(dist_b(rng));
                vb->qs[j] = static_cast<uint8_t>(dist_b(rng));
            }
        }
    }

    std::vector<int32_t> h_pt((size_t) n_pages);
    for (int64_t pg = 0; pg < n_pages; ++pg) h_pt[(size_t) pg] = static_cast<int32_t>(n_pages - 1 - pg);  // reversed pages

    // Mix of exact multiples and awkward tail lengths (0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, cap)
    const int tail_widths[] = {0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, (int) cap};
    std::vector<int32_t> h_steps((size_t) (n_q * strata::kernels::kStepCount), 0);
    std::vector<int32_t> h_ids((size_t) (n_q * cap), -1);
    for (int64_t qi = 0; qi < n_q; ++qi) {
        const int w = bench_mode ? (int) cap : std::min<int>((int) cap, tail_widths[qi % (sizeof(tail_widths) / sizeof(int))]);
        h_steps[(size_t) (qi * strata::kernels::kStepCount + strata::kernels::kStepWidth)] = w;
        for (int c = 0; c < w; ++c) {
            h_ids[(size_t) (qi * cap + c)] = static_cast<int32_t>((c * 7 + qi * 3) % n_cells);
        }
    }

    float *d_q = nullptr, *d_qf = nullptr, *d_attn = nullptr;
    uint16_t *d_o16 = nullptr;
    uint8_t *d_kq4 = nullptr, *d_vq4 = nullptr;
    int32_t *d_ids = nullptr, *d_steps = nullptr, *d_pt = nullptr;
    cuda_ok(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "d_q");
    cuda_ok(cudaMalloc(&d_qf, h_qf.size() * sizeof(float)), "d_qf");
    cuda_ok(cudaMalloc(&d_attn, h_q.size() * sizeof(float)), "d_attn");
    cuda_ok(cudaMalloc(&d_o16, h_q.size() * sizeof(uint16_t)), "d_o16");
    cuda_ok(cudaMalloc(&d_kq4, h_kq4.size()), "d_kq4");
    cuda_ok(cudaMalloc(&d_vq4, h_vq4.size()), "d_vq4");
    cuda_ok(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)), "d_ids");
    cuda_ok(cudaMalloc(&d_steps, h_steps.size() * sizeof(int32_t)), "d_steps");
    cuda_ok(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)), "d_pt");

    cuda_ok(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D q");
    cuda_ok(cudaMemcpy(d_qf, h_qf.data(), h_qf.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D qf");
    cuda_ok(cudaMemcpy(d_kq4, h_kq4.data(), h_kq4.size(), cudaMemcpyHostToDevice), "H2D kq4");
    cuda_ok(cudaMemcpy(d_vq4, h_vq4.data(), h_vq4.size(), cudaMemcpyHostToDevice), "H2D vq4");
    cuda_ok(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D ids");
    cuda_ok(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D steps");
    cuda_ok(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D pt");

    strata::kernels::QsaAttnPools pools{};
    pools.k_q4 = d_kq4;
    pools.v_q4 = d_vq4;
    pools.page_table = d_pt;

    strata::kernels::QsaShapes shapes{};
    shapes.n_head = n_head;
    shapes.n_head_kv = n_kv;
    shapes.head_dim = HD;
    shapes.page_size = page_size;

    cudaStream_t st = nullptr;
    cuda_ok(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "pa stream");

    if (bench_mode) {
        // Warmup + timed 50 iterations on gated+rot_out (the exact production Qwen4 cold-prefill kernel!)
        for (int i = 0; i < 10; ++i) {
            check(strata::kernels::qsa_prompt_attn_batch_gated(d_q, pools, d_ids, d_steps, cap, shapes,
                                                               d_qf, d_o16, n_head * HD, n_q, st, nullptr, true),
                  "bench warmup launch");
        }
        cuda_ok(cudaStreamSynchronize(st), "bench warmup sync");
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        cuda_ok(cudaEventCreate(&e0), "e0");
        cuda_ok(cudaEventCreate(&e1), "e1");
        constexpr int kIters = 50;
        cuda_ok(cudaEventRecord(e0, st), "rec e0");
        for (int i = 0; i < kIters; ++i) {
            strata::kernels::qsa_prompt_attn_batch_gated(d_q, pools, d_ids, d_steps, cap, shapes,
                                                         d_qf, d_o16, n_head * HD, n_q, st, nullptr, true);
        }
        cuda_ok(cudaEventRecord(e1, st), "rec e1");
        cuda_ok(cudaEventSynchronize(e1), "sync e1");
        float ms = 0.0f;
        cuda_ok(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        std::printf("[BENCH] n_q=%lld cap=%lld gated+rot_out avg=%.3f ms (%.1f us)\n",
                    (long long) n_q, (long long) cap, ms / kIters, (ms / kIters) * 1000.0f);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    } else {
        // 1. Ungated FP32
        cuda_ok(cudaMemsetAsync(d_attn, 0, h_q.size() * sizeof(float), st), "zero attn");
        check(strata::kernels::qsa_prompt_attn_batch(d_q, pools, d_ids, d_steps, cap, shapes, d_attn, n_q, st),
              "qsa_prompt_attn_batch launch");
        std::vector<float> h_attn(h_q.size());
        cuda_ok(cudaMemcpyAsync(h_attn.data(), d_attn, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "D2H attn");
        cuda_ok(cudaStreamSynchronize(st), "sync ungated");

        // 2. Gated FP16 (ROT_OUT=false)
        cuda_ok(cudaMemsetAsync(d_o16, 0, h_q.size() * sizeof(uint16_t), st), "zero o16 gated");
        check(strata::kernels::qsa_prompt_attn_batch_gated(d_q, pools, d_ids, d_steps, cap, shapes,
                                                           d_qf, d_o16, n_head * HD, n_q, st, nullptr, false),
              "qsa_prompt_attn_batch_gated (rot_out=false) launch");
        std::vector<uint16_t> h_o16_gated(h_q.size());
        cuda_ok(cudaMemcpyAsync(h_o16_gated.data(), d_o16, h_q.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, st), "D2H o16 gated");
        cuda_ok(cudaStreamSynchronize(st), "sync gated");

        // 3. Gated + FWHT256 FP16 (ROT_OUT=true — exercises S.w[warp].ep epilogue!)
        cuda_ok(cudaMemsetAsync(d_o16, 0, h_q.size() * sizeof(uint16_t), st), "zero o16 rot");
        check(strata::kernels::qsa_prompt_attn_batch_gated(d_q, pools, d_ids, d_steps, cap, shapes,
                                                           d_qf, d_o16, n_head * HD, n_q, st, nullptr, true),
              "qsa_prompt_attn_batch_gated (rot_out=true) launch");
        std::vector<uint16_t> h_o16_rot(h_q.size());
        cuda_ok(cudaMemcpyAsync(h_o16_rot.data(), d_o16, h_q.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, st), "D2H o16 rot");
        cuda_ok(cudaStreamSynchronize(st), "sync rot");

        // Exact FP32 reference check across representative queries covering every tail width + last query (n_q - 1)
        const float scale = 1.0f / std::sqrt((float) HD);
        std::vector<int64_t> check_qs;
        for (int64_t qi = 0; qi < std::min<int64_t>(n_q, 12); ++qi) check_qs.push_back(qi);
        check_qs.push_back(n_q - 1);

        double err2_u = 0.0, ref2_u = 0.0, max_u = 0.0;
        double err2_g = 0.0, ref2_g = 0.0, max_g = 0.0;
        double err2_r = 0.0, ref2_r = 0.0, max_r = 0.0;
        std::vector<float> krow(HD), vrow(HD);

        for (int64_t qi : check_qs) {
            const int w = h_steps[(size_t) (qi * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
            for (int64_t kvh = 0; kvh < n_kv; ++kvh) {
                for (int64_t gh = 0; gh < G; ++gh) {
                    const int64_t h = kvh * G + gh;
                    const float* qr = &h_q[(size_t) (qi * n_head * HD + h * HD)];
                    std::vector<float> scores((size_t) w, -INFINITY);
                    float mx = -INFINITY;
                    for (int c = 0; c < w; ++c) {
                        const int cell = h_ids[(size_t) (qi * cap + c)];
                        const int pg = h_pt[(size_t) (cell / page_size)];
                        const int64_t row_id = (pg * n_kv + kvh) * page_size + (cell % page_size);
                        dequant_q4_0_row(h_kq4.data() + row_id * row_bytes, krow.data());
                        double dot = 0.0;
                        for (int d = 0; d < HD; ++d) dot += (double) qr[d] * (double) krow[(size_t) d];
                        scores[(size_t) c] = (float) (dot * scale);
                        if (scores[(size_t) c] > mx) mx = scores[(size_t) c];
                    }
                    std::vector<double> acc((size_t) HD, 0.0);
                    double lsum = 0.0;
                    for (int c = 0; c < w; ++c) {
                        const double p = std::exp((double) scores[(size_t) c] - (double) mx);
                        lsum += p;
                        const int cell = h_ids[(size_t) (qi * cap + c)];
                        const int pg = h_pt[(size_t) (cell / page_size)];
                        const int64_t row_id = (pg * n_kv + kvh) * page_size + (cell % page_size);
                        dequant_q4_0_row(h_vq4.data() + row_id * row_bytes, vrow.data());
                        for (int d = 0; d < HD; ++d) acc[(size_t) d] += p * (double) vrow[(size_t) d];
                    }
                    std::vector<float> ref_out((size_t) HD, 0.0f);
                    if (lsum > 0.0) {
                        for (int d = 0; d < HD; ++d) ref_out[(size_t) d] = (float) (acc[(size_t) d] / lsum);
                    }
                    std::vector<float> ref_rot = ref_out;
                    fwht256_cpu(ref_rot.data());

                    const float* gate = &h_qf[(size_t) (qi * n_head * 2 * HD + h * 2 * HD + HD)];
                    for (int d = 0; d < HD; ++d) {
                        const size_t idx = (size_t) (qi * n_head * HD + h * HD + d);
                        const float gu = h_attn[idx];
                        const double du = (double) gu - (double) ref_out[(size_t) d];
                        err2_u += du * du;
                        ref2_u += (double) ref_out[(size_t) d] * (double) ref_out[(size_t) d];
                        max_u = std::max(max_u, std::abs(du));

                        const float sig = 1.0f / (1.0f + std::exp(-gate[d]));
                        const float ref_g = __half2float(__float2half_rn(ref_out[(size_t) d] * sig));
                        const float got_g = __half2float(__ushort_as_half(h_o16_gated[idx]));
                        const double dg = (double) got_g - (double) ref_g;
                        err2_g += dg * dg;
                        ref2_g += (double) ref_g * (double) ref_g;
                        max_g = std::max(max_g, std::abs(dg));

                        const float ref_r = __half2float(__float2half_rn(ref_rot[(size_t) d] * sig));
                        const float got_r = __half2float(__ushort_as_half(h_o16_rot[idx]));
                        const double dr = (double) got_r - (double) ref_r;
                        err2_r += dr * dr;
                        ref2_r += (double) ref_r * (double) ref_r;
                        max_r = std::max(max_r, std::abs(dr));
                    }
                }
            }
        }
        const double rel_u = std::sqrt(err2_u / std::max(ref2_u, 1e-30));
        const double rel_g = std::sqrt(err2_g / std::max(ref2_g, 1e-30));
        const double rel_r = std::sqrt(err2_r / std::max(ref2_r, 1e-30));
        std::printf("[PARITY] ungated rel_rms=%.6e max_abs=%.6e\n", rel_u, max_u);
        std::printf("[PARITY] gated   rel_rms=%.6e max_abs=%.6e\n", rel_g, max_g);
        std::printf("[PARITY] rot_out rel_rms=%.6e max_abs=%.6e\n", rel_r, max_r);
        check(rel_u <= 2e-3, "ungated rel_rms <= 2e-3");
        check(rel_g <= 2e-3, "gated rel_rms <= 2e-3");
        check(rel_r <= 2e-3, "gated+rot_out rel_rms <= 2e-3");
    }

    cudaStreamDestroy(st);
    cudaFree(d_q); cudaFree(d_qf); cudaFree(d_attn); cudaFree(d_o16);
    cudaFree(d_kq4); cudaFree(d_vq4); cudaFree(d_ids); cudaFree(d_steps); cudaFree(d_pt);
}
#endif

}  // namespace

int main(int argc, char** argv) {
#if !(defined(STRATA_AGX_EXT) || defined(STRATA_Q4_OPT)) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    (void) argc; (void) argv;
    std::printf("SKIP: requires CUDA build with STRATA_Q4_OPT\n");
    return 77;
#else
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    bool bench = false;
    bool san = false;
    bool only_pa = false;
    bool only_ckpt = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
        else if (std::strcmp(argv[i], "--sanitizer") == 0) san = true;
        else if (std::strcmp(argv[i], "--only-pa") == 0) only_pa = true;
        else if (std::strcmp(argv[i], "--only-ckpt") == 0) only_ckpt = true;
    }
    if (!only_pa && !bench) test_async_stage_ckpt(0, san);
    if (!only_ckpt) test_pa_f16tc_fast(0, san, bench);

    std::printf("TOTAL checks=%d failures=%d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
#endif
}
