// CPU-only ASan/UBSan-safe regression test for distinct host_cpu_base vs host_device_base aliases
// (WSL2 /dev/dxg WDDM cudaHostRegister mapped host pointers, where cudaHostGetDevicePointer returns
// a GPU-only virtual address not mapped in CPU address space) and ConversationCache::take() shared-owner safety.
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cuda_runtime.h>
#include <sys/mman.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

struct AliasMapping {
    uint8_t* alias_lo = nullptr;
    uint8_t* alias_hi = nullptr;
    uint8_t* cpu_base = nullptr;
};

std::mutex g_alias_mu;
std::vector<AliasMapping> g_aliases;
std::atomic<int> g_mock_copy_calls{0};
std::atomic<int> g_mock_writes_to_alias{0};

struct ScopedAliasGuard {
    void* guard_ptr = nullptr;
    size_t bytes = 0;

    ScopedAliasGuard(uint8_t* cpu_base, size_t n) : bytes(((n + 4095u) / 4096u) * 4096u) {
        if (bytes == 0) bytes = 4096u;
        guard_ptr = ::mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (guard_ptr == MAP_FAILED) {
            std::perror("mmap PROT_NONE");
            std::exit(2);
        }
        std::lock_guard<std::mutex> lk(g_alias_mu);
        g_aliases.push_back({static_cast<uint8_t*>(guard_ptr), static_cast<uint8_t*>(guard_ptr) + bytes, cpu_base});
    }
    ~ScopedAliasGuard() {
        {
            std::lock_guard<std::mutex> lk(g_alias_mu);
            for (auto it = g_aliases.begin(); it != g_aliases.end(); ++it) {
                if (it->alias_lo == static_cast<uint8_t*>(guard_ptr)) {
                    g_aliases.erase(it);
                    break;
                }
            }
        }
        if (guard_ptr && guard_ptr != MAP_FAILED) ::munmap(guard_ptr, bytes);
    }
    uint8_t* alias() const noexcept { return static_cast<uint8_t*>(guard_ptr); }
};

void* translate_ptr(void* p) {
    auto* u = static_cast<uint8_t*>(p);
    std::lock_guard<std::mutex> lk(g_alias_mu);
    for (const auto& m : g_aliases) {
        if (u >= m.alias_lo && u < m.alias_hi) {
            return m.cpu_base + static_cast<size_t>(u - m.alias_lo);
        }
    }
    return p;
}

const void* translate_ptr_c(const void* p) {
    auto* u = static_cast<const uint8_t*>(p);
    std::lock_guard<std::mutex> lk(g_alias_mu);
    for (const auto& m : g_aliases) {
        if (u >= m.alias_lo && u < m.alias_hi) {
            return m.cpu_base + static_cast<size_t>(u - m.alias_lo);
        }
    }
    return p;
}

int g_checks = 0;
void check(bool ok, const char* label) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL [%d]: %s\n", g_checks, label);
        std::exit(1);
    }
}

void fill_pattern(std::vector<uint8_t>& buf, uint8_t salt) {
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<uint8_t>((i * 131u + salt) & 0xffu);
    }
}

void fill_conv_buf(strata::core::ConversationBuffer& buf, size_t n, uint8_t salt) {
    buf.resize_for_overwrite(n);
    (void) buf.visit(0, n, [&](uint8_t* p, size_t len, size_t at) {
        for (size_t i = 0; i < len; ++i) p[i] = static_cast<uint8_t>(((at + i) * 131u + salt) & 0xffu);
        return true;
    });
}

}  // namespace

extern "C" cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    g_mock_copy_calls.fetch_add(1, std::memory_order_relaxed);
    void* td = translate_ptr(dst);
    if (td != dst) g_mock_writes_to_alias.fetch_add(1, std::memory_order_relaxed);
    if (n) std::memcpy(td, translate_ptr_c(src), n);
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
    return __wrap_cudaMemcpy(dst, src, n, cudaMemcpyDefault);
}
extern "C" cudaError_t __wrap_cudaGetDevice(int* dev) { *dev = 0; return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaSetDevice(int) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) {
    *s = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(1));
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaDeviceSynchronize() { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaGetLastError() { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaPeekAtLastError() { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaPointerGetAttributes(cudaPointerAttributes* attr, const void* ptr) {
    std::memset(attr, 0, sizeof(*attr));
    auto* u = static_cast<const uint8_t*>(ptr);
    std::lock_guard<std::mutex> lk(g_alias_mu);
    for (const auto& m : g_aliases) {
        if (u >= m.alias_lo && u < m.alias_hi) {
            attr->type = cudaMemoryTypeHost;
            attr->device = 0;
            attr->devicePointer = const_cast<void*>(ptr);
            attr->hostPointer = m.cpu_base + static_cast<size_t>(u - m.alias_lo);
            return cudaSuccess;
        }
    }
    attr->type = cudaMemoryTypeUnregistered;
    return cudaSuccess;
}

using namespace strata::core;

namespace {

ModelGeometry make_geom() {
    ModelGeometry g{};
    g.n_layers = 4;
    g.n_expert = 256;
    g.ssm_state_size = 2;
    g.ssm_v_heads = 2;
    g.ssm_conv_channels = 8;
    g.n_head_kv = 4;
    g.head_dim = 256;
    g.idx_key_dim = 128;
    return g;
}

struct HostAliasFixture {
    QsaState st{};
    int64_t page_size = 0;
    std::array<size_t, 4> part_cap{};
    std::array<size_t, 4> part_off{};
    std::vector<uint8_t> cpu_backing;
    std::unique_ptr<ScopedAliasGuard> guard;
    std::array<std::vector<uint8_t>, 4> vram_parts;
    std::vector<float> idx_pooled;
    std::vector<int32_t> page_table, slot_block, slot_stamp, slot_ref, miss_block, miss_slot, ctl;

    HostAliasFixture(const ModelGeometry& g, int kv_mode, int format, bool with_host) {
        page_size = strata::kernels::qsa_real_shapes().page_size;
        st.kv_mode = kv_mode;
        st.n_pages = 8;
        st.n_slots = 4;
        st.max_cells = st.n_pages * page_size;
        st.idx_pooled_rows = (kv_mode == 2) ? 2 : (st.max_cells / strata::kernels::qsa_real_shapes().idx_block + 2);
        st.kv_int8 = (format == 1);
        st.kv_q4 = (format == 2);

        const size_t per = (format == 2) ? static_cast<size_t>(strata::kernels::kv_q4_bytes_per_head(static_cast<int>(g.head_dim)))
                                         : static_cast<size_t>(g.head_dim) * (format == 1 ? 1u : 2u);
        const size_t rows = static_cast<size_t>(st.max_cells) * static_cast<size_t>(g.n_head_kv);
        const size_t scale_bytes = (format == 1) ? rows * static_cast<size_t>(g.head_dim / 64) * 2u : 0u;
        part_cap = {rows * per, rows * per, scale_bytes, scale_bytes};

        size_t total = 0;
        for (size_t i = 0; i < 4; ++i) {
            total = (total + 255u) & ~size_t(255u);
            part_off[i] = total;
            total += part_cap[i];
        }
        const size_t alloc_bytes = ((total + 4095u) / 4096u) * 4096u;
        for (size_t i = 0; i < 4; ++i) {
            vram_parts[i].assign(part_cap[i], 0x11);
        }
        if (format == 2) {
            st.k_q4 = vram_parts[0].data();
            st.v_q4 = vram_parts[1].data();
        } else if (format == 1) {
            st.k_q = reinterpret_cast<int8_t*>(vram_parts[0].data());
            st.v_q = reinterpret_cast<int8_t*>(vram_parts[1].data());
            st.k_scale = reinterpret_cast<uint16_t*>(vram_parts[2].data());
            st.v_scale = reinterpret_cast<uint16_t*>(vram_parts[3].data());
        } else {
            st.k_pool = reinterpret_cast<uint16_t*>(vram_parts[0].data());
            st.v_pool = reinterpret_cast<uint16_t*>(vram_parts[1].data());
        }

        idx_pooled.assign(static_cast<size_t>(st.idx_pooled_rows) * static_cast<size_t>(g.idx_key_dim), 0.0f);
        st.idx_pooled = idx_pooled.data();
        st.idx_pooled_allocation = st.idx_pooled;
        st.idx_pooled_allocation_bytes = idx_pooled.size() * sizeof(float);

        page_table.assign(static_cast<size_t>(st.n_pages), 0);
        st.page_table = page_table.data();
        if (kv_mode == 1) {
            slot_block.assign(static_cast<size_t>(st.n_slots), 0);
            slot_stamp.assign(static_cast<size_t>(st.n_slots), 0);
            slot_ref.assign(static_cast<size_t>(st.n_slots), 0);
            miss_block.assign(static_cast<size_t>(st.n_slots), 0);
            miss_slot.assign(static_cast<size_t>(st.n_slots), 0);
            ctl.assign(static_cast<size_t>(strata::kernels::kKvCtlInts), 0);
            st.map.page_table = page_table.data();
            st.map.n_blocks = st.n_pages;
            st.map.n_slots = st.n_slots;
            st.map.slot_block = slot_block.data();
            st.map.slot_stamp = slot_stamp.data();
            st.map.slot_ref = slot_ref.data();
            st.map.miss_block = miss_block.data();
            st.map.miss_slot = miss_slot.data();
            st.map.ctl = ctl.data();
        }

        if (with_host) {
            cpu_backing.assign(alloc_bytes, 0xCC);
            guard = std::make_unique<ScopedAliasGuard>(cpu_backing.data(), alloc_bytes);
            uint8_t* a = guard->alias();
            st.host_base = cpu_backing.data();
            st.host_bytes = alloc_bytes;
            st.host_cpu_base = cpu_backing.data();
            st.host_device_base = a;
            st.host_allocation_bytes = alloc_bytes;
            if (format == 2) {
                st.host.k_q4 = a + part_off[0];
                st.host.v_q4 = a + part_off[1];
            } else if (format == 1) {
                st.host.k_q = reinterpret_cast<int8_t*>(a + part_off[0]);
                st.host.v_q = reinterpret_cast<int8_t*>(a + part_off[1]);
                st.host.k_scale = reinterpret_cast<uint16_t*>(a + part_off[2]);
                st.host.v_scale = reinterpret_cast<uint16_t*>(a + part_off[3]);
            } else {
                st.host.k_pool = reinterpret_cast<uint16_t*>(a + part_off[0]);
                st.host.v_pool = reinterpret_cast<uint16_t*>(a + part_off[1]);
            }
        }
    }

    ConversationKv make_image(const ModelGeometry& g, int64_t upto, bool index, uint8_t salt, bool with_shared_prefix) const {
        const int64_t cells = ((upto + page_size - 1) / page_size) * page_size;
        const size_t per = st.kv_q4 ? static_cast<size_t>(strata::kernels::kv_q4_bytes_per_head(static_cast<int>(g.head_dim)))
                                    : static_cast<size_t>(g.head_dim) * (st.kv_int8 ? 1u : 2u);
        const size_t data_bytes = static_cast<size_t>(cells) * static_cast<size_t>(g.n_head_kv) * per;
        const size_t scale_bytes = st.kv_int8 ? static_cast<size_t>(cells) * static_cast<size_t>(g.n_head_kv) * static_cast<size_t>(g.head_dim / 64) * 2u : 0u;
        const int64_t idx_blk = strata::kernels::qsa_real_shapes().idx_block;
        const int64_t pooled_rows = index ? (upto / idx_blk + 1) : 0;
        const size_t pooled_bytes = static_cast<size_t>(pooled_rows) * static_cast<size_t>(g.idx_key_dim) * sizeof(float);

        ConversationKv kv{};
        kv.format = qsa_kv_format(st);
        kv.cells = cells;
        kv.heads = g.n_head_kv;
        kv.head_dim = g.head_dim;
        kv.page_size = page_size;
        kv.pooled_rows = pooled_rows;
        kv.idx_dim = g.idx_key_dim;

        auto init_buf = [&](ConversationBuffer& dst, size_t n, uint8_t s) {
            if (n == 0) return;
#ifdef STRATA_Q4_OPT
            if (with_shared_prefix && n >= 1024) {
                const size_t pfx = n / 2;
                auto base = std::make_shared<ConversationBuffer>();
                fill_conv_buf(*base, pfx, s);
                check(dst.attach_shared_prefix(base, pfx, n), "attach_shared_prefix");
                check(dst.visit(pfx, n - pfx, [&](uint8_t* p, size_t len, size_t at) {
                    for (size_t i = 0; i < len; ++i) p[i] = static_cast<uint8_t>(((at + i) * 131u + s) & 0xffu);
                    return true;
                }), "fill tail after shared prefix");
                return;
            }
#endif
            (void) with_shared_prefix;
            fill_conv_buf(dst, n, s);
        };
        init_buf(kv.k, data_bytes, salt);
        init_buf(kv.v, data_bytes, static_cast<uint8_t>(salt + 17));
        init_buf(kv.k_scale, scale_bytes, static_cast<uint8_t>(salt + 33));
        init_buf(kv.v_scale, scale_bytes, static_cast<uint8_t>(salt + 49));
        init_buf(kv.pooled, pooled_bytes, static_cast<uint8_t>(salt + 65));
        return kv;
    }

    bool verify_cpu_matches(const ConversationKv& kv, size_t prefix_ratio_num = 1, size_t prefix_ratio_den = 1) const {
        const std::array<const ConversationBuffer*, 4> bufs = {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale};
        for (size_t p = 0; p < 4; ++p) {
            const size_t check_n = (bufs[p]->size() * prefix_ratio_num) / prefix_ratio_den;
            if (check_n == 0) continue;
            std::vector<uint8_t> expect(check_n);
            if (!bufs[p]->read(expect.data(), 0, check_n)) return false;
            if (std::memcmp(cpu_backing.data() + part_off[p], expect.data(), check_n) != 0) return false;
        }
        return true;
    }
};

void test_distinct_alias_restore_and_save() {
    const ModelGeometry g = make_geom();
    std::string err;

    // 1. Exact crash scenario: kv_mode=2 (MTP draft ring) across Q4_0, INT8, BF16, with PROT_NONE device alias.
    for (int fmt : {2, 1, 0}) {
        for (bool shared_pfx : {false, true}) {
            HostAliasFixture fx(g, /*kv_mode=*/2, fmt, /*with_host=*/true);
            const int64_t upto = 2 * fx.page_size;
            ConversationKv img = fx.make_image(g, upto, /*index=*/false, static_cast<uint8_t>(11 + fmt * 7), shared_pfx);
            g_mock_writes_to_alias.store(0);
            check(conversation_kv_restore(img, fx.st, g, upto, false, err), "kv_mode=2 restore with PROT_NONE alias");
            check(fx.verify_cpu_matches(img), "kv_mode=2 restored bytes match cpu_backing bit-for-bit");
            check(g_mock_writes_to_alias.load() == 0, "kv_mode=2 restore used CPU host_cpu_base memcpy (0 CUDA writes to alias)");

            // Prefix restore (half the cells): must write only prefix into cpu_backing and leave tail untouched!
            std::fill(fx.cpu_backing.begin(), fx.cpu_backing.end(), 0xEE);
            const int64_t half_upto = fx.page_size;
            check(conversation_kv_restore_prefix(img, fx.st, g, upto, half_upto, false, err),
                  "kv_mode=2 restore_prefix with PROT_NONE alias");
            check(fx.verify_cpu_matches(img, 1, 2), "kv_mode=2 restore_prefix bytes match cpu_backing");
            const size_t half_k = img.k.size() / 2;
            check(fx.cpu_backing[fx.part_off[0] + half_k] == 0xEE, "kv_mode=2 restore_prefix preserves tail sentinel");

            // Save back from PROT_NONE alias (tests BOTH host_staged_fallback_copy AND STRATA_PARK_HOST_MEMCPY=1!)
            fill_pattern(fx.cpu_backing, static_cast<uint8_t>(77 + fmt));
            ConversationKv saved{};
            check(conversation_kv_save(saved, fx.st, g, upto, false, err), "kv_mode=2 save with PROT_NONE alias");
            check(fx.verify_cpu_matches(saved), "kv_mode=2 saved bytes match cpu_backing bit-for-bit");
        }
    }

    // 2. Streamed kv_mode=1 with PROT_NONE alias (both restore, restore_prefix, and save).
    for (int fmt : {2, 1, 0}) {
        HostAliasFixture fx(g, /*kv_mode=*/1, fmt, /*with_host=*/true);
        const int64_t upto = 3 * fx.page_size;
        ConversationKv img = fx.make_image(g, upto, /*index=*/true, static_cast<uint8_t>(41 + fmt * 5), false);
        check(conversation_kv_restore(img, fx.st, g, upto, true, err), "kv_mode=1 restore with PROT_NONE alias");
        check(fx.verify_cpu_matches(img), "kv_mode=1 restored bytes match cpu_backing");

        ConversationKv saved{};
        check(conversation_kv_save(saved, fx.st, g, upto, true, err), "kv_mode=1 save with PROT_NONE alias");
        check(fx.verify_cpu_matches(saved), "kv_mode=1 saved bytes match cpu_backing");
    }

    // 3. kv_mode=1 with !st.host.present() (VRAM-only streamed): MUST NOT enter CPU host_spans even if STRATA_PARK_HOST_MEMCPY=1!
    {
        HostAliasFixture fx(g, /*kv_mode=*/1, /*format=*/2, /*with_host=*/false);
        const int64_t upto = 2 * fx.page_size; // <= n_slots * page_size (4 pages)
        ConversationKv img = fx.make_image(g, upto, /*index=*/true, 91, false);
        g_mock_copy_calls.store(0);
        check(conversation_kv_restore(img, fx.st, g, upto, true, err), "kv_mode=1 !host.present restore falls back safely");
        check(g_mock_copy_calls.load() > 0, "kv_mode=1 !host.present restore used CUDA transfer");
        ConversationKv saved{};
        g_mock_copy_calls.store(0);
        check(conversation_kv_save(saved, fx.st, g, upto, true, err), "kv_mode=1 !host.present save falls back safely");
        check(g_mock_copy_calls.load() > 0, "kv_mode=1 !host.present save used CUDA transfer");
    }

    // 4. Missing host_cpu_base (single_host == false test fixture / unknown alias): MUST fall back to transfer(), ZERO SIGSEGV!
    {
        HostAliasFixture fx(g, /*kv_mode=*/2, /*format=*/2, /*with_host=*/true);
        fx.st.host_base = nullptr;
        fx.st.host_bytes = 0;
        fx.st.host_cpu_base = nullptr;
        fx.st.host_device_base = nullptr;
        fx.st.host_allocation_bytes = 0;
        const int64_t upto = 2 * fx.page_size;
        ConversationKv img = fx.make_image(g, upto, /*index=*/false, 53, false);
        g_mock_writes_to_alias.store(0);
        check(conversation_kv_restore(img, fx.st, g, upto, false, err), "null host_cpu_base falls back to transfer()");
        check(g_mock_writes_to_alias.load() >= 2, "null host_cpu_base invoked wrapped cudaMemcpyAsync to alias");
        check(fx.verify_cpu_matches(img), "null host_cpu_base fallback restored bytes via mock CUDA");
    }

    // 5. Concurrent multi-stage restore (2 threads simulating conv_restore_threads / badmit_setup_threads)
    {
        HostAliasFixture fx0(g, /*kv_mode=*/2, /*format=*/2, /*with_host=*/true);
        HostAliasFixture fx1(g, /*kv_mode=*/2, /*format=*/2, /*with_host=*/true);
        const int64_t upto = 2 * fx0.page_size;
        const ConversationKv img0 = fx0.make_image(g, upto, false, 19, true);
        const ConversationKv img1 = fx1.make_image(g, upto, false, 83, true);
        for (int iter = 0; iter < 16; ++iter) {
            std::atomic<bool> ok0{false}, ok1{false};
            std::thread t0([&] {
                std::string e;
                ok0.store(conversation_kv_restore(img0, fx0.st, g, upto, false, e));
            });
            std::thread t1([&] {
                std::string e;
                ok1.store(conversation_kv_restore(img1, fx1.st, g, upto, false, e));
            });
            t0.join();
            t1.join();
            check(ok0.load() && ok1.load(), "concurrent dual-stage kv_mode=2 PROT_NONE restore");
            check(fx0.verify_cpu_matches(img0) && fx1.verify_cpu_matches(img1), "concurrent restore byte parity");
        }
    }
}

void test_conversation_cache_take_shared_owner_safety() {
    auto shared = std::make_shared<SavedConversation>();
    shared->nvme_key = "shared-owner-key";
    shared->live.ids = {1, 2, 3, 4, 5, 6, 7, 8};
    shared->live.gdn.assign(1024, 0x3C);
    ConversationKv kv{};
    fill_conv_buf(kv.k, 4096, 0x21);
    fill_conv_buf(kv.v, 4096, 0x42);
    shared->kv.push_back(std::move(kv));

    ConversationCache cache(size_t(64) << 20, 4);
    check(cache.put_shared(shared), "put_shared installs co-owned conversation");
    check(shared.use_count() == 2, "co-owner + cache hold 2 refs");

    SavedConversation taken = cache.take(0);
    // Mutate/destroy taken buffers aggressively: co-owner `shared` must stay 100% intact!
    taken.kv[0].k.resize(0);
    taken.kv[0].v.resize(0);
    taken.live.gdn.clear();

    check(shared->kv.size() == 1 && shared->kv[0].k.size() == 4096 && shared->kv[0].v.size() == 4096,
          "co-owner KV buffers intact after ConversationCache::take()");
    std::vector<uint8_t> k_back(4096), v_back(4096);
    check(shared->kv[0].k.read(k_back.data(), 0, 4096) && shared->kv[0].v.read(v_back.data(), 0, 4096),
          "co-owner KV buffers readable after take()");
    for (size_t i = 0; i < 4096; ++i) {
        check(k_back[i] == static_cast<uint8_t>((i * 131u + 0x21u) & 0xffu) &&
              v_back[i] == static_cast<uint8_t>((i * 131u + 0x42u) & 0xffu),
              "co-owner KV bytes bit-exact after take()");
    }
    check(shared->live.gdn.size() == 1024 && shared->live.gdn[0] == 0x3C,
          "co-owner GDN bytes intact after take()");
}

}  // namespace

int main() {
    test_distinct_alias_restore_and_save();
    test_conversation_cache_take_shared_owner_safety();
    std::printf("host_alias_kv_restore_test: %d checks PASSED (STRATA_PARK_HOST_MEMCPY=%s)\n",
                g_checks, std::getenv("STRATA_PARK_HOST_MEMCPY") ? std::getenv("STRATA_PARK_HOST_MEMCPY") : "0");
    return 0;
}
