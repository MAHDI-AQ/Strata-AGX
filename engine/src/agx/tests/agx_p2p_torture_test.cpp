// src/agx/tests/agx_p2p_torture_test.cpp - Concurrent 128 KiB + 64 MiB P2P DMA & CRC32 Torture Gate.
//
// Standalone multi-GPU qualification binary for BAR1-P2P (and optional PinnedBounceRing fallback):
//   - Hammers every enabled hop pair bidirectionally and concurrently for `--duration-sec` (default 60s)
//     mixing decode-sized (128 KiB) and prefill-sized (64 MiB) DMA transfers.
//   - Verifies bitwise IEEE 802.3 CRC32 integrity across rotating non-repeating payloads (poison-guarded).
//   - Snapshots Linux sysfs PCIe AER counters across all GPUs & parent bridges before/after the soak.
//   - Enforces strict Anti-Xid teardown (joins all threads, syncs all streams/devices, frees all buffers).

#include "strata/agx/env.hpp"
#include "strata/agx/partial_p2p.hpp"
#include "strata/agx/pinned_bounce_ring.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/p2p_safe.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <climits>
#include <unistd.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

uint32_t g_crc32_table[256]{};
std::once_flag g_crc32_once;

void init_crc32_table() {
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        g_crc32_table[i] = c;
    }
}

uint32_t compute_crc32(const uint8_t* data, size_t n) noexcept {
    std::call_once(g_crc32_once, init_crc32_table);
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c = g_crc32_table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

void fill_pattern(uint8_t* buf, size_t bytes, uint64_t seed) noexcept {
    uint64_t x = seed ^ 0x9E3779B97F4A7C15ull;
    const size_t n8 = bytes / 8u;
    uint64_t* p8 = reinterpret_cast<uint64_t*>(buf);
    for (size_t i = 0; i < n8; ++i) {
        // SplitMix64 fast deterministic non-repeating pattern (catches stride/offset/DMA aliasing)
        x += 0x9E3779B97F4A7C15ull;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        p8[i] = z ^ (z >> 31);
    }
    for (size_t i = n8 * 8u; i < bytes; ++i) {
        buf[i] = static_cast<uint8_t>((x >> ((i & 7u) * 8u)) ^ (i * 131u));
    }
}

struct AerCounters {
    uint64_t correctable = 0;
    uint64_t nonfatal = 0;
    uint64_t fatal = 0;
};

#if defined(__linux__)
uint64_t read_aer_file_total(const std::string& path) {
    std::ifstream f(path);
    if (!f) return 0;
    std::string line;
    uint64_t sum = 0;
    while (std::getline(f, line)) {
        std::istringstream iss(line);
        std::string key;
        uint64_t val = 0;
        if (iss >> key >> val) {
            if (key.rfind("TOTAL_", 0) == 0) return val;
            sum += val;
        }
    }
    return sum;
}

std::vector<std::string> pci_device_and_bridges(const std::string& bdf_lower) {
    std::vector<std::string> out;
    if (bdf_lower.empty()) return out;
    std::string sys = "/sys/bus/pci/devices/" + bdf_lower;
    char resolved[PATH_MAX] = {};
    if (!realpath(sys.c_str(), resolved)) {
        out.push_back(bdf_lower);
        return out;
    }
    std::string s(resolved);
    size_t pos = 0;
    while (pos < s.size()) {
        size_t nxt = s.find('/', pos);
        if (nxt == std::string::npos) nxt = s.size();
        const std::string tok = s.substr(pos, nxt - pos);
        if (tok.size() == 12 && tok[4] == ':' && tok[7] == ':' && tok[10] == '.') {
            out.push_back(tok);
        }
        pos = nxt + 1;
    }
    return out;
}

std::map<std::string, AerCounters> snapshot_sysfs_aer(const std::vector<std::string>& gpu_bdfs) {
    std::map<std::string, AerCounters> snap;
    for (const auto& bdf : gpu_bdfs) {
        for (const auto& node : pci_device_and_bridges(bdf)) {
            if (snap.count(node)) continue;
            const std::string base = "/sys/bus/pci/devices/" + node + "/";
            AerCounters c{};
            c.correctable = read_aer_file_total(base + "aer_dev_correctable");
            c.nonfatal = read_aer_file_total(base + "aer_dev_nonfatal");
            c.fatal = read_aer_file_total(base + "aer_dev_fatal");
            snap[node] = c;
        }
    }
    return snap;
}
#else
std::map<std::string, AerCounters> snapshot_sysfs_aer(const std::vector<std::string>&) {
    return {};
}
#endif

struct PairSpec {
    int hop_bit = -1;
    int dev_a = 0;
    int dev_b = 1;
    bool use_p2p = false;
};

struct DirStats {
    int hop_bit = -1;
    int src_dev = 0;
    int dst_dev = 0;
    bool use_p2p = false;
    uint64_t small_iters = 0;
    uint64_t large_iters = 0;
    uint64_t small_bytes_total = 0;
    uint64_t large_bytes_total = 0;
    double small_sec_total = 0.0;
    double large_sec_total = 0.0;
    std::vector<double> small_us_samples;
    uint64_t crc_checks = 0;
    uint64_t crc_failures = 0;
    uint64_t cuda_errors = 0;
    std::string first_error;
};

struct StartGate {
    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0;
    int target = 0;
    bool go = false;

    void wait_ready() {
        std::unique_lock<std::mutex> lk(mu);
        ++arrived;
        if (arrived >= target) {
            go = true;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return go; });
        }
    }
};

struct Options {
    int duration_sec = 60;
    size_t small_bytes = size_t(128) << 10;   // 128 KiB (decode handoff)
    size_t large_bytes = size_t(64) << 20;    // 64 MiB  (prefill handoff)
    int verify_large_every = 4;               // bitwise CRC32 every Nth 64 MiB copy + first & last
    uint32_t hop_mask = 0xFu;
    bool hop_mask_cli = false;
    bool all_pairs = false;
    bool allow_host_bounce = false;
    bool require_p2p = false;
    bool strict_aer = false;
    bool check_sysfs = true;
};

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s [options]\n"
                 "  --duration-sec <N>        Soak duration in seconds (default: 60)\n"
                 "  --small-kib <N>           Small payload KiB (default: 128)\n"
                 "  --large-mib <N>           Large payload MiB (default: 64)\n"
                 "  --hop-mask <hex|dec>      Bitmask (0:0->1, 1:1->2, 2:2->3, 3:3<->0; default env or 0xF)\n"
                 "  --pairs <stages|all>      Test stage hops from mask or all N*(N-1)/2 pairs (default: stages)\n"
                 "  --verify-large-every <N>  Full 64 MiB CRC32 cadence (default: 4; 1 = every copy)\n"
                 "  --allow-host-bounce       Allow PinnedBounceRing fallback on non-P2P pairs\n"
                 "  --require-p2p             Fail if any enabled pair cannot run direct BAR1-P2P\n"
                 "  --strict-aer              Fail on any correctable PCIe AER delta (nonfatal/fatal always fail)\n"
                 "  --no-sysfs                Skip Linux sysfs PCIe AER checks\n",
                 argv0);
}

bool parse_args(int argc, char** argv, Options& opt) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing argument for %s\n", name);
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (a == "--duration-sec") {
            const char* v = need_val("--duration-sec");
            if (!v) return false;
            opt.duration_sec = std::max(1, std::atoi(v));
        } else if (a == "--small-kib") {
            const char* v = need_val("--small-kib");
            if (!v) return false;
            opt.small_bytes = static_cast<size_t>(std::max(1, std::atoi(v))) << 10;
        } else if (a == "--large-mib") {
            const char* v = need_val("--large-mib");
            if (!v) return false;
            opt.large_bytes = static_cast<size_t>(std::max(1, std::atoi(v))) << 20;
        } else if (a == "--hop-mask") {
            const char* v = need_val("--hop-mask");
            if (!v) return false;
            opt.hop_mask = static_cast<uint32_t>(std::strtoull(v, nullptr, 0));
            opt.hop_mask_cli = true;
        } else if (a == "--pairs") {
            const char* v = need_val("--pairs");
            if (!v) return false;
            if (std::strcmp(v, "all") == 0) opt.all_pairs = true;
            else if (std::strcmp(v, "stages") == 0) opt.all_pairs = false;
            else {
                std::fprintf(stderr, "Invalid --pairs value: %s\n", v);
                return false;
            }
        } else if (a == "--verify-large-every") {
            const char* v = need_val("--verify-large-every");
            if (!v) return false;
            opt.verify_large_every = std::max(1, std::atoi(v));
        } else if (a == "--allow-host-bounce") {
            opt.allow_host_bounce = true;
        } else if (a == "--require-p2p") {
            opt.require_p2p = true;
        } else if (a == "--strict-aer") {
            opt.strict_aer = true;
        } else if (a == "--no-sysfs") {
            opt.check_sysfs = false;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            return false;
        }
    }
    return true;
}

std::string gpu_bdf_lower(int dev) {
    char bdf[64] = {};
    if (cudaDeviceGetPCIBusId(bdf, sizeof(bdf), dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return {};
    }
    for (char* p = bdf; *p; ++p) *p = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
    return std::string(bdf);
}

void run_direction_worker(const Options& opt, int hop_bit, int src_dev, int dst_dev, bool use_p2p,
                          uint64_t seed_base, StartGate& gate, std::atomic<bool>& abort_flag,
                          Clock::time_point deadline, DirStats& st) {
    st.hop_bit = hop_bit;
    st.src_dev = src_dev;
    st.dst_dev = dst_dev;
    st.use_p2p = use_p2p;

    constexpr int kSlots = 4;
    uint8_t* d_src_small[kSlots]{};
    uint8_t* d_src_large[kSlots]{};
    uint8_t* d_dst_small = nullptr;
    uint8_t* d_dst_large = nullptr;
    uint8_t* h_verify_small = nullptr;
    uint8_t* h_verify_large = nullptr;
    uint32_t crc_small[kSlots]{};
    uint32_t crc_large[kSlots]{};
    cudaStream_t src_stream = nullptr;
    cudaStream_t dst_stream = nullptr;

    auto record_err = [&](const std::string& msg) {
        ++st.cuda_errors;
        if (st.first_error.empty()) st.first_error = msg;
        abort_flag.store(true, std::memory_order_release);
    };

    auto cleanup = [&]() {
        if (src_stream) {
            const strata::core::OnDevice on_s(src_dev);
            (void) cudaStreamSynchronize(src_stream);
            (void) cudaStreamDestroy(src_stream);
            src_stream = nullptr;
        }
        if (dst_stream) {
            const strata::core::OnDevice on_d(dst_dev);
            (void) cudaStreamSynchronize(dst_stream);
            (void) cudaStreamDestroy(dst_stream);
            dst_stream = nullptr;
        }
        {
            const strata::core::OnDevice on_s(src_dev);
            for (int k = 0; k < kSlots; ++k) {
                if (d_src_small[k]) { (void) cudaFree(d_src_small[k]); d_src_small[k] = nullptr; }
                if (d_src_large[k]) { (void) cudaFree(d_src_large[k]); d_src_large[k] = nullptr; }
            }
        }
        {
            const strata::core::OnDevice on_d(dst_dev);
            if (d_dst_small) { (void) cudaFree(d_dst_small); d_dst_small = nullptr; }
            if (d_dst_large) { (void) cudaFree(d_dst_large); d_dst_large = nullptr; }
        }
        if (h_verify_small) { (void) cudaFreeHost(h_verify_small); h_verify_small = nullptr; }
        if (h_verify_large) { (void) cudaFreeHost(h_verify_large); h_verify_large = nullptr; }
    };

    // Allocate streams, pinned verify buffers, and 4 rotating pre-CRC'd patterns on src_dev.
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_verify_small), opt.small_bytes, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void**>(&h_verify_large), opt.large_bytes, cudaHostAllocPortable) != cudaSuccess) {
        record_err(std::string("cudaHostAlloc verify failed: ") + cudaGetErrorString(cudaGetLastError()));
        gate.wait_ready();
        cleanup();
        return;
    }

    {
        const strata::core::OnDevice on_s(src_dev);
        if (cudaStreamCreateWithFlags(&src_stream, cudaStreamNonBlocking) != cudaSuccess) {
            record_err(std::string("src stream create failed: ") + cudaGetErrorString(cudaGetLastError()));
            gate.wait_ready();
            cleanup();
            return;
        }
        for (int k = 0; k < kSlots; ++k) {
            if (cudaMalloc(reinterpret_cast<void**>(&d_src_small[k]), opt.small_bytes) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&d_src_large[k]), opt.large_bytes) != cudaSuccess) {
                record_err(std::string("src cudaMalloc failed: ") + cudaGetErrorString(cudaGetLastError()));
                gate.wait_ready();
                cleanup();
                return;
            }
            fill_pattern(h_verify_small, opt.small_bytes, seed_base + static_cast<uint64_t>(k) * 17u + 1u);
            crc_small[k] = compute_crc32(h_verify_small, opt.small_bytes);
            if (cudaMemcpy(d_src_small[k], h_verify_small, opt.small_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                record_err("src small H2D init failed");
                gate.wait_ready();
                cleanup();
                return;
            }
            fill_pattern(h_verify_large, opt.large_bytes, seed_base + static_cast<uint64_t>(k) * 31u + 99u);
            crc_large[k] = compute_crc32(h_verify_large, opt.large_bytes);
            if (cudaMemcpy(d_src_large[k], h_verify_large, opt.large_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                record_err("src large H2D init failed");
                gate.wait_ready();
                cleanup();
                return;
            }
        }
    }
    {
        const strata::core::OnDevice on_d(dst_dev);
        if (cudaStreamCreateWithFlags(&dst_stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&d_dst_small), opt.small_bytes) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&d_dst_large), opt.large_bytes) != cudaSuccess) {
            record_err(std::string("dst alloc/stream failed: ") + cudaGetErrorString(cudaGetLastError()));
            gate.wait_ready();
            cleanup();
            return;
        }
    }

    // Synchronize all concurrent workers to blast the PCIe fabric simultaneously.
    gate.wait_ready();

    auto do_copy = [&](void* dst, const void* src, size_t bytes, std::string& err) -> bool {
        if (use_p2p) {
            const strata::core::OnDevice on_s(src_dev);
            const cudaError_t e1 = cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, src_stream);
            const cudaError_t e2 = (e1 == cudaSuccess) ? cudaStreamSynchronize(src_stream) : e1;
            if (e2 != cudaSuccess) {
                (void) cudaGetLastError();
                err = std::string("cudaMemcpyPeerAsync failed: ") + cudaGetErrorString(e2);
                return false;
            }
            return true;
        }
        if (!strata::agx::global_pinned_bounce_ring().copy_d2d_staged(
                src_dev, src, dst_dev, dst, bytes, src_stream, dst_stream, err)) {
            return false;
        }
        const strata::core::OnDevice on_d(dst_dev);
        const cudaError_t se = cudaStreamSynchronize(dst_stream);
        if (se != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("bounce dst sync failed: ") + cudaGetErrorString(se);
            return false;
        }
        return true;
    };

    auto verify_buf = [&](const uint8_t* d_dst, uint8_t* h_tmp, size_t bytes, uint32_t expected_crc,
                          const char* tag, uint64_t iter) -> bool {
        const strata::core::OnDevice on_d(dst_dev);
        std::memset(h_tmp, 0x5A, std::min<size_t>(bytes, 4096u));
        const cudaError_t e = cudaMemcpy(h_tmp, d_dst, bytes, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            record_err(std::string("verify D2H (") + tag + ") failed: " + cudaGetErrorString(e));
            return false;
        }
        const uint32_t got = compute_crc32(h_tmp, bytes);
        ++st.crc_checks;
        if (got != expected_crc) {
            ++st.crc_failures;
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "CRC32 MISMATCH GPU%d->GPU%d %s iter=%llu bytes=%zu expected=0x%08x got=0x%08x",
                          src_dev, dst_dev, tag, static_cast<unsigned long long>(iter), bytes,
                          expected_crc, got);
            if (st.first_error.empty()) st.first_error = msg;
            abort_flag.store(true, std::memory_order_release);
            return false;
        }
        return true;
    };

    uint64_t iter = 0;
    int last_large_slot = 0;
    bool last_large_verified = true;

    while (!abort_flag.load(std::memory_order_acquire)) {
        const auto now = Clock::now();
        if (iter > 0 && now >= deadline) break;
        const int slot = static_cast<int>(iter & (kSlots - 1));

        // 1) 128 KiB decode-sized transfer (100% bitwise CRC32 verified every iteration!)
        {
            const auto t0 = Clock::now();
            std::string cerr;
            if (!do_copy(d_dst_small, d_src_small[slot], opt.small_bytes, cerr)) {
                record_err(cerr);
                break;
            }
            const auto t1 = Clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            st.small_sec_total += sec;
            st.small_bytes_total += opt.small_bytes;
            ++st.small_iters;
            if (st.small_us_samples.size() < 200000u) {
                st.small_us_samples.push_back(sec * 1e6);
            }
            if (!verify_buf(d_dst_small, h_verify_small, opt.small_bytes, crc_small[slot], "128KiB", iter)) {
                break;
            }
        }

        // 2) 64 MiB prefill-sized transfer (full-duplex bandwidth + periodic + first/last CRC32)
        {
            const auto t0 = Clock::now();
            std::string cerr;
            if (!do_copy(d_dst_large, d_src_large[slot], opt.large_bytes, cerr)) {
                record_err(cerr);
                break;
            }
            const auto t1 = Clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            st.large_sec_total += sec;
            st.large_bytes_total += opt.large_bytes;
            ++st.large_iters;
            last_large_slot = slot;
            if (iter == 0 || (iter % static_cast<uint64_t>(opt.verify_large_every)) == 0) {
                if (!verify_buf(d_dst_large, h_verify_large, opt.large_bytes, crc_large[slot], "64MiB", iter)) {
                    break;
                }
                last_large_verified = true;
            } else {
                last_large_verified = false;
            }
        }

        ++iter;
    }

    // Always verify final 64 MiB buffer before teardown so tail corruption can never slip through.
    if (!abort_flag.load(std::memory_order_acquire) && st.large_iters > 0 && !last_large_verified) {
        (void) verify_buf(d_dst_large, h_verify_large, opt.large_bytes, crc_large[last_large_slot], "64MiB-final", iter);
    }

    cleanup();
}

double percentile(std::vector<double> vals, double pct) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t idx = std::min(vals.size() - 1u, static_cast<size_t>(pct * static_cast<double>(vals.size() - 1u)));
    return vals[idx];
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parse_args(argc, argv, opt)) return 2;

    if (!opt.hop_mask_cli && strata::agx::env().p2p_hop_mask_set) {
        opt.hop_mask = strata::agx::env().p2p_hop_mask;
    }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
        std::fprintf(stderr, "[ERROR] agx_p2p_torture_test requires >= 2 CUDA GPUs (found %d)\n", ndev);
        return 2;
    }

    std::vector<std::string> bdfs(static_cast<size_t>(ndev));
    std::printf("=== agx_p2p_torture_test (duration=%ds small=%zuKiB large=%zuMiB mask=0x%x mode=%s) ===\n",
                opt.duration_sec, opt.small_bytes >> 10, opt.large_bytes >> 20, opt.hop_mask,
                opt.all_pairs ? "all" : "stages");
    for (int d = 0; d < ndev; ++d) {
        cudaDeviceProp prop{};
        (void) cudaGetDeviceProperties(&prop, d);
        bdfs[static_cast<size_t>(d)] = gpu_bdf_lower(d);
        const bool strict_iommu =
#if defined(__linux__)
            strata::core::detail::linux_bdf_strict_iommu(bdfs[static_cast<size_t>(d)]);
#else
            false;
#endif
        std::printf("  GPU%d: %s  BDF=%s  VRAM=%.1f GiB  strict_iommu=%s\n",
                    d, prop.name, bdfs[static_cast<size_t>(d)].c_str(),
                    static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                    strict_iommu ? "STRICT(BLOCKED)" : "ok");
    }

    std::printf("  cudaDeviceCanAccessPeer matrix:\n     ");
    for (int j = 0; j < ndev; ++j) std::printf(" %2d", j);
    std::printf("\n");
    for (int i = 0; i < ndev; ++i) {
        std::printf("  %2d:", i);
        for (int j = 0; j < ndev; ++j) {
            int can = 0;
            if (i != j) (void) cudaDeviceCanAccessPeer(&can, i, j);
            std::printf(" %2d", can);
        }
        std::printf("\n");
    }

    // Build target pair list.
    std::vector<PairSpec> pairs;
    if (opt.all_pairs) {
        int bit = 0;
        for (int i = 0; i < ndev; ++i) {
            for (int j = i + 1; j < ndev; ++j) {
                pairs.push_back(PairSpec{bit++, i, j, false});
            }
        }
    } else {
        if (!opt.hop_mask_cli && !strata::agx::env().p2p_hop_mask_set && ndev == 2) {
            opt.hop_mask = 0x1u;
        }
        if ((opt.hop_mask & 0x1u) && ndev >= 2) pairs.push_back(PairSpec{0, 0, 1, false});
        if ((opt.hop_mask & 0x2u) && ndev >= 3) pairs.push_back(PairSpec{1, 1, 2, false});
        if ((opt.hop_mask & 0x4u) && ndev >= 4) pairs.push_back(PairSpec{2, 2, 3, false});
        if ((opt.hop_mask & 0x8u) && ndev >= 4) pairs.push_back(PairSpec{3, 3, 0, false});
    }

    if (pairs.empty()) {
        std::fprintf(stderr, "[ERROR] No pairs selected for mask=0x%x on %d GPUs\n", opt.hop_mask, ndev);
        return 2;
    }

    // Probe & enable P2P strictly for selected pairs (fail-closed under strict IOMMU!).
    for (auto& p : pairs) {
#if defined(__linux__)
        const bool strict = strata::core::detail::linux_bdf_strict_iommu(bdfs[static_cast<size_t>(p.dev_a)]) ||
                            strata::core::detail::linux_bdf_strict_iommu(bdfs[static_cast<size_t>(p.dev_b)]);
#else
        const bool strict = false;
#endif
        int can01 = 0, can10 = 0;
        if (!strict &&
            cudaDeviceCanAccessPeer(&can01, p.dev_a, p.dev_b) == cudaSuccess &&
            cudaDeviceCanAccessPeer(&can10, p.dev_b, p.dev_a) == cudaSuccess &&
            can01 != 0 && can10 != 0) {
            cudaError_t e0 = cudaSuccess, e1 = cudaSuccess;
            {
                const strata::core::OnDevice on_a(p.dev_a);
                e0 = cudaDeviceEnablePeerAccess(p.dev_b, 0);
                if (e0 == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); e0 = cudaSuccess; }
            }
            {
                const strata::core::OnDevice on_b(p.dev_b);
                e1 = cudaDeviceEnablePeerAccess(p.dev_a, 0);
                if (e1 == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); e1 = cudaSuccess; }
            }
            p.use_p2p = (e0 == cudaSuccess && e1 == cudaSuccess);
        }
        std::printf("  pair hop=%d GPU%d<->GPU%d: %s%s\n",
                    p.hop_bit, p.dev_a, p.dev_b,
                    p.use_p2p ? "DIRECT_BAR1_P2P" : "NO_P2P",
                    strict ? " (blocked by strict IOMMU)" : "");
        if (!p.use_p2p && (opt.require_p2p || !opt.allow_host_bounce)) {
            std::fprintf(stderr, "[FAIL] Pair GPU%d<->GPU%d lacks direct P2P (pass --allow-host-bounce to test bounce ring)\n",
                         p.dev_a, p.dev_b);
            return 1;
        }
    }

    const auto aer_before = opt.check_sysfs ? snapshot_sysfs_aer(bdfs) : std::map<std::string, AerCounters>{};

    // Launch 2 bidirectional workers per enabled pair simultaneously.
    const size_t n_workers = pairs.size() * 2u;
    std::vector<DirStats> stats(n_workers);
    StartGate gate;
    gate.target = static_cast<int>(n_workers);
    std::atomic<bool> abort_flag{false};
    const auto t_start = Clock::now();
    const auto deadline = t_start + std::chrono::seconds(opt.duration_sec);

    std::vector<std::thread> threads;
    threads.reserve(n_workers);
    for (size_t i = 0; i < pairs.size(); ++i) {
        const PairSpec& p = pairs[i];
        threads.emplace_back(run_direction_worker, std::cref(opt), p.hop_bit, p.dev_a, p.dev_b, p.use_p2p,
                             uint64_t(0x10000001ull) + i * 1000u, std::ref(gate), std::ref(abort_flag),
                             deadline, std::ref(stats[2u * i]));
        threads.emplace_back(run_direction_worker, std::cref(opt), p.hop_bit, p.dev_b, p.dev_a, p.use_p2p,
                             uint64_t(0x20000002ull) + i * 1000u, std::ref(gate), std::ref(abort_flag),
                             deadline, std::ref(stats[2u * i + 1u]));
    }
    for (auto& th : threads) th.join();
    const double wall_sec = std::chrono::duration<double>(Clock::now() - t_start).count();

    // Anti-Xid clean shutdown before sysfs AER diff & exit.
    strata::agx::global_pinned_bounce_ring().shutdown();
    for (int d = 0; d < ndev; ++d) {
        const strata::core::OnDevice on_d(d);
        (void) cudaDeviceSynchronize();
    }

    const auto aer_after = opt.check_sysfs ? snapshot_sysfs_aer(bdfs) : std::map<std::string, AerCounters>{};
    uint64_t aer_corr_delta = 0, aer_nonfatal_delta = 0, aer_fatal_delta = 0;
    for (const auto& kv : aer_after) {
        const auto it = aer_before.find(kv.first);
        const AerCounters prev = (it != aer_before.end()) ? it->second : AerCounters{};
        const uint64_t dc = (kv.second.correctable >= prev.correctable) ? (kv.second.correctable - prev.correctable) : 0;
        const uint64_t dn = (kv.second.nonfatal >= prev.nonfatal) ? (kv.second.nonfatal - prev.nonfatal) : 0;
        const uint64_t df = (kv.second.fatal >= prev.fatal) ? (kv.second.fatal - prev.fatal) : 0;
        aer_corr_delta += dc;
        aer_nonfatal_delta += dn;
        aer_fatal_delta += df;
        if (dc || dn || df) {
            std::printf("  [AER DELTA] %s: corr=+%llu nonfatal=+%llu fatal=+%llu\n",
                        kv.first.c_str(), static_cast<unsigned long long>(dc),
                        static_cast<unsigned long long>(dn), static_cast<unsigned long long>(df));
        }
    }

    uint64_t total_crc_checks = 0, total_crc_fail = 0, total_cuda_err = 0;
    double agg_large_gbps = 0.0;
    std::printf("\n--- Per-Direction Concurrent Torture Results (wall=%.2fs) ---\n", wall_sec);
    for (const auto& s : stats) {
        const double sm_p50 = percentile(s.small_us_samples, 0.50);
        const double sm_p99 = percentile(s.small_us_samples, 0.99);
        const double lg_gbps = (s.large_sec_total > 0.0)
                                   ? (static_cast<double>(s.large_bytes_total) / 1e9) / s.large_sec_total
                                   : 0.0;
        agg_large_gbps += lg_gbps;
        total_crc_checks += s.crc_checks;
        total_crc_fail += s.crc_failures;
        total_cuda_err += s.cuda_errors;
        std::printf("  hop=%d GPU%d->GPU%d [%s]: 128KiB=%llu (p50=%.1fus p99=%.1fus) | 64MiB=%llu (%.2f GB/s) | crc=%llu fail=%llu err=%llu\n",
                    s.hop_bit, s.src_dev, s.dst_dev, s.use_p2p ? "BAR1-P2P" : "BOUNCE",
                    static_cast<unsigned long long>(s.small_iters), sm_p50, sm_p99,
                    static_cast<unsigned long long>(s.large_iters), lg_gbps,
                    static_cast<unsigned long long>(s.crc_checks),
                    static_cast<unsigned long long>(s.crc_failures),
                    static_cast<unsigned long long>(s.cuda_errors));
        if (!s.first_error.empty()) {
            std::fprintf(stderr, "    ERROR: %s\n", s.first_error.c_str());
        }
    }

    const bool aer_fail = (aer_fatal_delta > 0) || (aer_nonfatal_delta > 0) || (opt.strict_aer && aer_corr_delta > 0);
    const bool pass = (total_crc_fail == 0) && (total_cuda_err == 0) && !aer_fail && (total_crc_checks > 0);

    std::printf("TORTURE_JSON {\"verdict\":\"%s\",\"wall_sec\":%.2f,\"hop_mask\":\"0x%x\",\"pairs\":%zu,"
                "\"agg_large_gbps\":%.2f,\"crc_checks\":%llu,\"crc_failures\":%llu,\"cuda_errors\":%llu,"
                "\"aer_corr_delta\":%llu,\"aer_nonfatal_delta\":%llu,\"aer_fatal_delta\":%llu}\n",
                pass ? "PASS" : "FAIL", wall_sec, opt.hop_mask, pairs.size(), agg_large_gbps,
                static_cast<unsigned long long>(total_crc_checks),
                static_cast<unsigned long long>(total_crc_fail),
                static_cast<unsigned long long>(total_cuda_err),
                static_cast<unsigned long long>(aer_corr_delta),
                static_cast<unsigned long long>(aer_nonfatal_delta),
                static_cast<unsigned long long>(aer_fatal_delta));

    return pass ? 0 : 1;
}
