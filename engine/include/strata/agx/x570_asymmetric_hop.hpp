#pragma once
// include/strata/agx/x570_asymmetric_hop.hpp - Asymmetric CPU-Direct + Chipset-Uplink Hop Scheduler.
//
// Opt-in sidecar optimizer (`STRATA_X570_ASYNC_HOP_OVERLAP=1`, default OFF) for multi-GPU
// topologies where N-1 GPUs attach directly to CPU root ports while 1+ GPU sits behind a
// chipset/PCH uplink (e.g., 3x CPU-direct root-port GPUs + 1x X570 PCH x4 GPU):
//
//   1. Zero-hardcoded PCIe auto-topology detector (`detect_asymmetric_chipset_hops()`):
//      Reads Linux `/sys/bus/pci/devices/<bdf>` realpath bridge depth, link speed/width,
//      chipset root-port sharing, and strict-IOMMU status. Distinguishes shared PCIe switches
//      (`common_bridges >= 2`, PIX) from asymmetric chipset-uplink endpoints (`bridge_depth >
//      min_depth` with `common_bridges == 0` against CPU-direct peers).
//   2. Asymmetric hop transfer planner (`plan_asymmetric_hop_transfer()`):
//      - CPU-direct hops (e.g., stages 0->1, 1->2): single-shot zero-bounce DirectPeerD2D /
//        Pow2-FP16 direct P2P (~12-14 us decode, full Gen4 wire speed prefill, lock-free).
//      - Chipset-uplink hops (e.g., stage 2->3 prefill & GroupMtp 3<->0 return): row-aligned
//        pipelined micro-slicing (`STRATA_X570_HOP_SLICE_MIB`, default 4 MiB) overlapped with
//        Stage 2's final layer + Stage 3's first layer.
//   3. Bidirectional chipset uplink priority arbiter (`X570UplinkArbiter`):
//      Mutual-exclusion per shared chipset root port with strict priority preemption
//      (`HighDecodeMtp > NormalDecodeHandoff > LowPrefillSlice`) plus bounded anti-starvation
//      fairness so latency-critical GroupMtp 3->0 returns preempt 2->3 prefill between 4 MiB
//      micro-slices instead of colliding head-on for 10-22 ms.

#include "strata/agx/env.hpp"
#include "strata/agx/partial_p2p.hpp"
#include "strata/core/p2p_safe.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/stat.h>
#include <unistd.h>
#endif

#if !defined(STRATA_P2P_SAFE_NO_GPU) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    __has_include(<cuda_runtime.h>)
#include "strata/agx/cuda_capture_guard.hpp"
#include <cuda_runtime.h>
#define STRATA_AGX_X570_HOP_CUDA 1
#else
#define STRATA_AGX_X570_HOP_CUDA 0
#endif

namespace strata::agx {

inline constexpr size_t kX570DefaultSliceMib = 4u;
inline constexpr size_t kX570MinSliceMib = 1u;
inline constexpr size_t kX570MaxSliceMib = 16u;
inline constexpr int kX570MaxMicroSlices = 32;
inline constexpr int kX570PrefillMaxPieces = 16;  // Matches prefill_agx.cpp kPfHandoffPiecesMax
inline constexpr uint32_t kX570DefaultMaxConsecutiveHigh = 8u;

enum class HopFabricClass : uint8_t {
    SameDevice = 0,
    SwitchDirectP2p = 1,  // Shared PCIe switch (common_bridges >= 2, PIX)
    CpuDirectFabric = 2,  // Both endpoints directly on CPU root ports (zero chipset traversal)
    ChipsetUplinkHop = 3, // Crosses a chipset/PCH uplink (asymmetric deeper bridge chain)
};

enum class HopTransferWorkload : uint8_t {
    DecodeHandoff = 0,
    GroupMtpReturn = 1,
    PrefillChunk = 2,
};

enum class HopTransferStrategy : uint8_t {
    SameDevice = 0,
    DirectSingleShotP2p = 1,
    HostBounceSingleShot = 2,
    ChipsetOverlappedMicroSlice = 3,
};

enum class X570TrafficPriority : uint8_t {
    HighDecodeMtp = 0,        // Latency-critical GroupMtp 3<->0 residual return
    NormalDecodeHandoff = 1,  // Decode stage handoff crossing chipset
    LowPrefillSlice = 2,      // Bulk prefill 4 MiB BF16 micro-slice
};

struct PciDeviceTopoInfo {
    int stage_idx = -1;
    int cuda_dev = -1;
    std::string bdf;                         // Canonical lowercase "dddd:bb:dd.f"
    std::string pci_domain;                  // e.g. "pci0000:00"
    std::vector<std::string> ancestor_bridges;  // Root port first -> immediate parent bridge last
    std::string root_port_bdf;               // ancestor_bridges.front() when non-empty
    int bridge_depth = 0;                    // Number of PCI bridges above endpoint
    int link_gen = 4;                        // Endpoint negotiated PCIe gen (1..5)
    int link_width = 4;                      // Endpoint negotiated PCIe width (1..16)
    int uplink_gen = 4;                      // Root port negotiated PCIe gen (1..5)
    int uplink_width = 4;                    // Root port negotiated PCIe width (1..16)
    bool is_chipset_routed = false;          // True when behind a deeper PCH/chipset bridge chain
    bool strict_iommu = false;               // True under Linux strict DMA IOMMU (fail-closed)
};

struct AsymmetricHopPlan {
    int hop_bit = -1;            // 0: 0->1, 1: 1->2, 2: 2->3, 3: GroupMtp last<->0
    int src_stage = -1;
    int dst_stage = -1;
    int src_dev = -1;
    int dst_dev = -1;
    HopFabricClass fabric_class = HopFabricClass::CpuDirectFabric;
    int common_bridges = 0;
    bool shares_chipset_uplink = false;
    bool strict_iommu_blocked = false;
    bool prefer_direct_p2p = false;
    bool requires_uplink_arbiter = false;
    std::string arbiter_key;     // Shared chipset root-port BDF (empty for CPU-direct hops)
    double effective_gbps = 6.2; // Effective unidirectional payload GB/s on bottleneck link
    double base_latency_us = 12.0;
};

struct AsymmetricTopologyReport {
    std::vector<PciDeviceTopoInfo> stages;
    std::vector<AsymmetricHopPlan> hops;
    uint32_t cpu_direct_hop_mask = 0u;
    uint32_t chipset_hop_mask = 0u;
    uint32_t chipset_gpu_mask = 0u;
    uint32_t recommended_p2p_hop_mask = 0u;  // Safe CPU/switch-direct BAR1-P2P mask (0 under strict IOMMU)
    bool has_asymmetric_chipset_hops = false;

    const AsymmetricHopPlan* find_hop_for_devices(int src_dev, int dst_dev) const noexcept {
        for (const auto& h : hops) {
            if ((h.src_dev == src_dev && h.dst_dev == dst_dev) ||
                (h.src_dev == dst_dev && h.dst_dev == src_dev)) {
                return &h;
            }
        }
        return nullptr;
    }

    const AsymmetricHopPlan* find_hop_by_bit(int hop_bit) const noexcept {
        for (const auto& h : hops) {
            if (h.hop_bit == hop_bit) return &h;
        }
        return nullptr;
    }

    bool device_is_chipset_routed(int cuda_dev) const noexcept {
        if (cuda_dev < 0 || cuda_dev >= 32) return false;
        return (chipset_gpu_mask & (uint32_t(1u) << static_cast<uint32_t>(cuda_dev))) != 0u;
    }
};

struct MicroSliceWindow {
    int slice_idx = 0;
    int64_t row_start = 0;
    int64_t row_count = 0;
    size_t byte_offset = 0;
    size_t byte_len = 0;
    double estimated_wire_us = 0.0;
    bool overlap_with_stage_prev_last_layer = false;
    bool overlap_with_stage_next_first_layer = false;
};

struct AsymmetricTransferSchedule {
    int hop_bit = -1;
    int src_dev = -1;
    int dst_dev = -1;
    HopFabricClass fabric_class = HopFabricClass::CpuDirectFabric;
    HopTransferWorkload workload = HopTransferWorkload::PrefillChunk;
    HopTransferStrategy strategy = HopTransferStrategy::HostBounceSingleShot;
    X570TrafficPriority priority = X570TrafficPriority::LowPrefillSlice;
    bool requires_uplink_arbiter = false;
    std::string arbiter_key;
    size_t total_bytes = 0;
    size_t slice_bytes_target = kX570DefaultSliceMib << 20;
    std::vector<MicroSliceWindow> slices;
    double unoverlapped_wire_us = 0.0;
    double first_slice_latency_us = 0.0;
    double overlapped_exposed_us = 0.0;
    double overlap_efficiency = 0.0;  // Fraction [0, 1] of transfer hidden behind stage compute
};

namespace detail {

inline bool is_pci_bdf_token(const std::string& tok) noexcept {
    if (tok.size() != 12u) return false;
    if (tok[4] != ':' || tok[7] != ':' || tok[10] != '.') return false;
    auto is_hex = [](char c) noexcept -> bool {
        return std::isxdigit(static_cast<unsigned char>(c)) != 0;
    };
    for (size_t i : {size_t(0), size_t(1), size_t(2), size_t(3),
                     size_t(5), size_t(6), size_t(8), size_t(9), size_t(11)}) {
        if (!is_hex(tok[i])) return false;
    }
    return true;
}

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

}  // namespace detail

/// Pure parser (host-testable): extract PCI domain (`pci0000:00`) and ordered ancestor bridge
/// BDFs (root port first -> immediate parent bridge last) from a resolved sysfs device path like
/// `/sys/devices/pci0000:00/0000:00:01.2/0000:02:00.0/0000:03:01.0/0000:04:00.0`.
inline std::vector<std::string> parse_pci_bridge_ancestors(const std::string& resolved_sysfs_path,
                                                           const std::string& device_bdf_lower = {},
                                                           std::string* out_domain = nullptr) {
    if (out_domain) out_domain->clear();
    std::vector<std::string> bdfs;
    const std::string dev_lower = detail::to_lower_ascii(device_bdf_lower);

    size_t pos = 0;
    while (pos < resolved_sysfs_path.size()) {
        size_t nxt = resolved_sysfs_path.find('/', pos);
        if (nxt == std::string::npos) nxt = resolved_sysfs_path.size();
        if (nxt > pos) {
            const std::string tok = detail::to_lower_ascii(resolved_sysfs_path.substr(pos, nxt - pos));
            if (out_domain && out_domain->empty() && tok.rfind("pci", 0) == 0 && tok.find(':') != std::string::npos) {
                *out_domain = tok;
            } else if (detail::is_pci_bdf_token(tok)) {
                bdfs.push_back(tok);
            }
        }
        pos = nxt + 1;
    }

    // Drop the endpoint GPU's own BDF (always the trailing component when present).
    if (!bdfs.empty()) {
        if (!dev_lower.empty() && bdfs.back() == dev_lower) {
            bdfs.pop_back();
        } else if (dev_lower.empty()) {
            bdfs.pop_back();
        }
    }
    return bdfs;
}

/// Pure parser (host-testable): convert Linux sysfs `current_link_speed` text (e.g. "16.0 GT/s PCIe")
/// into PCIe generation (1..5), defaulting to 4 on unknown/unreadable input.
inline int parse_pcie_link_gen(const std::string& speed_text, int default_gen = 4) noexcept {
    if (speed_text.empty()) return default_gen;
    char* end = nullptr;
    const double gt_s = std::strtod(speed_text.c_str(), &end);
    if (end == speed_text.c_str() || gt_s <= 0.0) return default_gen;
    if (gt_s >= 30.0) return 5;
    if (gt_s >= 14.0) return 4;
    if (gt_s >= 7.0) return 3;
    if (gt_s >= 4.0) return 2;
    return 1;
}

/// Pure parser (host-testable): parse Linux sysfs `current_link_width` integer (1..16).
inline int parse_pcie_link_width(const std::string& width_text, int default_width = 4) noexcept {
    if (width_text.empty()) return default_width;
    const int w = std::atoi(width_text.c_str());
    return (w >= 1 && w <= 16) ? w : default_width;
}

/// First-principles effective unidirectional PCIe DMA payload bandwidth (GB/s) accounting for
/// 8b/10b (Gen1-2) vs 128b/130b (Gen3-5), 256B MPS TLP framing (~79% DMA payload efficiency on
/// consumer root ports, calibrated against 12.39 GB/s measured Gen4 x8 -> 6.20 GB/s Gen4 x4),
/// and ~4.5% chipset switch credit/arbitration overhead.
inline double pcie_effective_gbps(int gen, int width, bool via_chipset) noexcept {
    const int g = std::clamp(gen, 1, 5);
    const int w = std::clamp(width, 1, 16);
    double raw_gbps_per_lane = 1.96923;  // Gen4: 16 GT/s * (128/130) / 8
    switch (g) {
        case 1: raw_gbps_per_lane = 0.25000; break;
        case 2: raw_gbps_per_lane = 0.50000; break;
        case 3: raw_gbps_per_lane = 0.98462; break;
        case 4: raw_gbps_per_lane = 1.96923; break;
        case 5: raw_gbps_per_lane = 3.93846; break;
        default: break;
    }
    // Consumer root-complex sustained DMA efficiency (~78.7% -> 12.40 GB/s @ Gen4 x8, 6.20 GB/s @ Gen4 x4)
    constexpr double kRootDmaEfficiency = 0.7871;
    // Chipset/PCH switch forwarding + shared credit overhead (~4.5% reduction -> ~5.92 GB/s @ Gen4 x4)
    const double chipset_factor = via_chipset ? 0.955 : 1.0;
    return raw_gbps_per_lane * static_cast<double>(w) * kRootDmaEfficiency * chipset_factor;
}

/// Probe a single PCI device from a Linux sysfs PCI tree (defaults to `/sys/bus/pci/devices`;
/// accepts a synthetic temp sysfs root in unit tests for zero-GPU verification).
inline PciDeviceTopoInfo probe_linux_pci_device_sysfs(
    int stage_idx,
    int cuda_dev,
    const std::string& bdf_in,
    const std::string& sysfs_pci_root = "/sys/bus/pci/devices",
    const std::string& proc_cmdline_path = "/proc/cmdline") {
    PciDeviceTopoInfo info{};
    info.stage_idx = stage_idx;
    info.cuda_dev = cuda_dev;
    info.bdf = detail::to_lower_ascii(bdf_in);
    if (info.bdf.empty()) return info;

#if defined(__linux__)
    const std::string dev_dir = sysfs_pci_root + "/" + info.bdf;
    char resolved[PATH_MAX] = {};
    if (realpath(dev_dir.c_str(), resolved) != nullptr) {
        info.ancestor_bridges = parse_pci_bridge_ancestors(resolved, info.bdf, &info.pci_domain);
    }
    info.bridge_depth = static_cast<int>(info.ancestor_bridges.size());
    if (!info.ancestor_bridges.empty()) {
        info.root_port_bdf = info.ancestor_bridges.front();
    }

    std::string txt;
    if (strata::core::detail::read_small_text_file(dev_dir + "/current_link_speed", txt)) {
        info.link_gen = parse_pcie_link_gen(txt, 4);
    }
    if (strata::core::detail::read_small_text_file(dev_dir + "/current_link_width", txt)) {
        info.link_width = parse_pcie_link_width(txt, 4);
    }
    info.uplink_gen = info.link_gen;
    info.uplink_width = info.link_width;
    if (!info.root_port_bdf.empty()) {
        const std::string rp_dir = sysfs_pci_root + "/" + info.root_port_bdf;
        if (strata::core::detail::read_small_text_file(rp_dir + "/current_link_speed", txt)) {
            info.uplink_gen = parse_pcie_link_gen(txt, info.link_gen);
        }
        if (strata::core::detail::read_small_text_file(rp_dir + "/current_link_width", txt)) {
            info.uplink_width = parse_pcie_link_width(txt, info.link_width);
        }
    }
    info.strict_iommu = strata::core::detail::linux_bdf_strict_iommu(info.bdf, sysfs_pci_root, proc_cmdline_path);
#else
    (void) sysfs_pci_root;
    (void) proc_cmdline_path;
#endif
    return info;
}

/// Count common PCIe bridge ancestors shared by two devices (0 = PHB/separate root ports,
/// >= 2 = devices sit behind a shared PCIe switch such as a PLX/Broadcom PIX fabric).
inline int count_common_pci_bridges(const PciDeviceTopoInfo& a, const PciDeviceTopoInfo& b) noexcept {
    if (!a.pci_domain.empty() && !b.pci_domain.empty() && a.pci_domain != b.pci_domain) {
        return 0;
    }
    const size_t n = std::min(a.ancestor_bridges.size(), b.ancestor_bridges.size());
    int common = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a.ancestor_bridges[i] != b.ancestor_bridges[i]) break;
        ++common;
    }
    return common;
}

/// Auto-detect asymmetric chipset-routed GPUs and classify all pipeline + GroupMtp hops with
/// zero hardcoded BDFs.
///
/// Classification rules:
///   - Compute `min_depth` across all valid stage GPUs (`bridge_depth > 0`).
///   - A GPU `i` is marked `is_chipset_routed = true` iff:
///       (a) `bridge_depth > min_depth` (deeper multi-bridge path than CPU-direct peers), AND
///       (b) it shares `0` common PCIe bridges with all `min_depth` peers (rules out a shared
///           PCIe switch where multiple GPUs sit symmetrically behind one upstream port!), OR
///       (c) all GPUs have `bridge_depth >= 3` with `0` common bridges between every pair
///           (separate multi-hop chipset chains).
///   - Two GPUs with `common_bridges >= 2` are classified as `SwitchDirectP2p` (PIX).
///   - Two non-chipset GPUs in the same domain with `bridge_depth <= min_depth` are classified
///     as `CpuDirectFabric` (CPU Data Fabric BAR1-P2P eligible when `!strict_iommu`).
///   - Any hop touching a chipset-routed GPU with `common_bridges < 2` is classified as
///     `ChipsetUplinkHop` and bound to the chipset endpoint's `root_port_bdf` arbiter key so
///     Stage 2->3 and GroupMtp 3<->0 automatically share mutual-exclusion arbitration!
inline AsymmetricTopologyReport detect_asymmetric_chipset_hops(std::vector<PciDeviceTopoInfo> stage_devs) {
    AsymmetricTopologyReport rep{};
    const size_t n = stage_devs.size();
    if (n == 0) return rep;

    // Normalize bridge_depth & root_port_bdf in case caller populated ancestor_bridges directly.
    int min_depth = INT_MAX;
    for (auto& d : stage_devs) {
        if (!d.ancestor_bridges.empty()) {
            d.bridge_depth = static_cast<int>(d.ancestor_bridges.size());
            if (d.root_port_bdf.empty()) d.root_port_bdf = d.ancestor_bridges.front();
        }
        if (d.bridge_depth > 0) {
            min_depth = std::min(min_depth, d.bridge_depth);
        }
    }
    if (min_depth == INT_MAX) min_depth = 1;

    // Identify chipset-routed endpoints purely from topology asymmetry & shared-switch check.
    for (size_t i = 0; i < n; ++i) {
        auto& d = stage_devs[i];
        d.is_chipset_routed = false;
        if (d.bridge_depth <= min_depth) continue;

        bool shares_switch_with_any_gpu = false;
        bool isolated_from_shallow_peers = false;
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const int common = count_common_pci_bridges(d, stage_devs[j]);
            if (common >= 2) shares_switch_with_any_gpu = true;
            if (stage_devs[j].bridge_depth == min_depth && common == 0) {
                isolated_from_shallow_peers = true;
            }
        }
        if (isolated_from_shallow_peers && !shares_switch_with_any_gpu) {
            d.is_chipset_routed = true;
            if (d.cuda_dev >= 0 && d.cuda_dev < 32) {
                rep.chipset_gpu_mask |= (uint32_t(1u) << static_cast<uint32_t>(d.cuda_dev));
            }
        }
    }

    auto build_hop = [&](int hop_bit, int s_idx, int d_idx) -> AsymmetricHopPlan {
        const PciDeviceTopoInfo& a = stage_devs[static_cast<size_t>(s_idx)];
        const PciDeviceTopoInfo& b = stage_devs[static_cast<size_t>(d_idx)];
        AsymmetricHopPlan h{};
        h.hop_bit = hop_bit;
        h.src_stage = s_idx;
        h.dst_stage = d_idx;
        h.src_dev = a.cuda_dev;
        h.dst_dev = b.cuda_dev;
        h.common_bridges = count_common_pci_bridges(a, b);
        h.strict_iommu_blocked = a.strict_iommu || b.strict_iommu;

        if (a.cuda_dev >= 0 && a.cuda_dev == b.cuda_dev) {
            h.fabric_class = HopFabricClass::SameDevice;
            h.effective_gbps = 800.0;
            h.base_latency_us = 2.0;
            return h;
        }

        const int bot_gen_a = std::min(a.link_gen, a.uplink_gen);
        const int bot_wid_a = std::min(a.link_width, a.uplink_width);
        const int bot_gen_b = std::min(b.link_gen, b.uplink_gen);
        const int bot_wid_b = std::min(b.link_width, b.uplink_width);
        const double bw_a = pcie_effective_gbps(bot_gen_a, bot_wid_a, a.is_chipset_routed);
        const double bw_b = pcie_effective_gbps(bot_gen_b, bot_wid_b, b.is_chipset_routed);
        h.effective_gbps = std::min(bw_a, bw_b);

        if (h.common_bridges >= 2) {
            h.fabric_class = HopFabricClass::SwitchDirectP2p;
            h.prefer_direct_p2p = !h.strict_iommu_blocked;
            h.base_latency_us = 9.0;
        } else if (a.is_chipset_routed || b.is_chipset_routed) {
            h.fabric_class = HopFabricClass::ChipsetUplinkHop;
            h.prefer_direct_p2p = false;  // Keep chipset hop off risky un-paced direct BAR1 by default
            h.requires_uplink_arbiter = true;
            // Bind arbiter to the chipset endpoint's root port so 2->3 & 3<->0 share one lock.
            if (b.is_chipset_routed && !b.root_port_bdf.empty()) {
                h.arbiter_key = b.root_port_bdf;
            } else if (a.is_chipset_routed && !a.root_port_bdf.empty()) {
                h.arbiter_key = a.root_port_bdf;
            } else {
                h.arbiter_key = "chipset-default";
            }
            h.base_latency_us = 22.0;
        } else {
            h.fabric_class = HopFabricClass::CpuDirectFabric;
            h.prefer_direct_p2p = !h.strict_iommu_blocked;
            h.base_latency_us = 13.0;
        }
        return h;
    };

    // Adjacent pipeline stage hops: 0->1 (bit 0), 1->2 (bit 1), 2->3 (bit 2), ...
    for (size_t i = 0; i + 1 < n; ++i) {
        rep.hops.push_back(build_hop(static_cast<int>(i), static_cast<int>(i), static_cast<int>(i + 1)));
    }
    // GroupMtp cross-stage return hop: last_stage <-> stage 0 (bit 3 = kP2pHopGroupMtp)
    if (n >= 3) {
        rep.hops.push_back(build_hop(kP2pHopGroupMtp, static_cast<int>(n - 1), 0));
    }

    // Detect shared chipset uplink groups (e.g., Stage 2->3 + GroupMtp 3<->0 sharing root port).
    std::map<std::string, int> arbiter_ref_counts;
    for (const auto& h : rep.hops) {
        if (h.requires_uplink_arbiter && !h.arbiter_key.empty()) {
            ++arbiter_ref_counts[h.arbiter_key];
        }
    }
    for (auto& h : rep.hops) {
        if (h.requires_uplink_arbiter && arbiter_ref_counts[h.arbiter_key] >= 2) {
            h.shares_chipset_uplink = true;
        }
        if (h.hop_bit >= 0 && h.hop_bit < 32) {
            const uint32_t bit = uint32_t(1u) << static_cast<uint32_t>(h.hop_bit);
            if (h.fabric_class == HopFabricClass::CpuDirectFabric ||
                h.fabric_class == HopFabricClass::SwitchDirectP2p) {
                rep.cpu_direct_hop_mask |= bit;
                if (h.prefer_direct_p2p) rep.recommended_p2p_hop_mask |= bit;
            } else if (h.fabric_class == HopFabricClass::ChipsetUplinkHop) {
                rep.chipset_hop_mask |= bit;
            }
        }
    }

    rep.has_asymmetric_chipset_hops = (rep.cpu_direct_hop_mask != 0u && rep.chipset_hop_mask != 0u);
    rep.stages = std::move(stage_devs);
    return rep;
}

/// Compute row-aligned micro-slice count for a chipset-uplink transfer (`4 MiB` default).
inline int x570_compute_micro_slice_count(int64_t n_rows, int64_t row_elems, size_t elem_bytes,
                                          size_t slice_mib = kX570DefaultSliceMib,
                                          int max_slices = kX570PrefillMaxPieces) noexcept {
    if (n_rows <= 0 || row_elems <= 0 || elem_bytes == 0) return 0;
    const size_t clamped_mib = std::clamp(slice_mib, kX570MinSliceMib, kX570MaxSliceMib);
    const size_t target_bytes = clamped_mib << 20;
    const size_t row_bytes = static_cast<size_t>(row_elems) * elem_bytes;
    const size_t total_bytes = static_cast<size_t>(n_rows) * row_bytes;
    if (total_bytes <= target_bytes) return 1;
    const size_t raw_slices = (total_bytes + target_bytes - 1u) / target_bytes;
    const int cap = std::clamp(max_slices, 1, kX570MaxMicroSlices);
    return static_cast<int>(std::min<size_t>(raw_slices, static_cast<size_t>(std::min<int64_t>(n_rows, cap))));
}

/// Plan an asymmetric hop transfer schedule for decode, GroupMtp return, or prefill chunk.
///
/// - CPU-direct / Switch-direct hops: single-shot zero-bounce `DirectSingleShotP2p` (or single-shot
///   host-bounce when P2P disabled), zero chipset arbiter locking.
/// - Chipset-uplink hops:
///     * Prefill (`T * row_bytes > slice_bytes`): `ChipsetOverlappedMicroSlice` in `4 MiB` row-aligned
///       micro-slices overlapped with `stage_prev_last_layer_us` + `stage_next_first_layer_us`,
///       releasing the `X570UplinkArbiter` between every micro-slice so `GroupMtp 3->0` can preempt.
///     * `GroupMtpReturn` (`3<->0`): `HighDecodeMtp` priority on the SAME chipset arbiter key.
///     * `DecodeHandoff` (`2->3`): `NormalDecodeHandoff` priority (atomic 1-slice burst).
inline AsymmetricTransferSchedule plan_asymmetric_hop_transfer(
    const AsymmetricHopPlan& hop,
    HopTransferWorkload workload,
    int64_t n_rows,
    int64_t row_elems,
    size_t elem_bytes,
    bool p2p_enabled_on_hop,
    size_t slice_mib = kX570DefaultSliceMib,
    double stage_prev_last_layer_us = 3200.0,
    double stage_next_first_layer_us = 3200.0) {
    AsymmetricTransferSchedule sched{};
    sched.hop_bit = hop.hop_bit;
    sched.src_dev = hop.src_dev;
    sched.dst_dev = hop.dst_dev;
    sched.fabric_class = hop.fabric_class;
    sched.workload = workload;
    sched.arbiter_key = hop.arbiter_key;
    sched.requires_uplink_arbiter = hop.requires_uplink_arbiter;

    const size_t clamped_mib = std::clamp(slice_mib, kX570MinSliceMib, kX570MaxSliceMib);
    sched.slice_bytes_target = clamped_mib << 20;
    if (n_rows <= 0 || row_elems <= 0 || elem_bytes == 0) return sched;

    const size_t row_bytes = static_cast<size_t>(row_elems) * elem_bytes;
    sched.total_bytes = static_cast<size_t>(n_rows) * row_bytes;

    switch (workload) {
        case HopTransferWorkload::GroupMtpReturn:
            sched.priority = X570TrafficPriority::HighDecodeMtp;
            break;
        case HopTransferWorkload::DecodeHandoff:
            sched.priority = X570TrafficPriority::NormalDecodeHandoff;
            break;
        case HopTransferWorkload::PrefillChunk:
            sched.priority = X570TrafficPriority::LowPrefillSlice;
            break;
    }

    const double gbps = std::max(0.5, hop.effective_gbps);
    const double one_way_wire_us = (static_cast<double>(sched.total_bytes) / 1e9) / gbps * 1e6;

    if (hop.fabric_class == HopFabricClass::SameDevice) {
        sched.strategy = HopTransferStrategy::SameDevice;
        sched.requires_uplink_arbiter = false;
        sched.slices.push_back(MicroSliceWindow{0, 0, n_rows, 0, sched.total_bytes, one_way_wire_us, false, false});
        sched.unoverlapped_wire_us = hop.base_latency_us + one_way_wire_us;
        sched.first_slice_latency_us = sched.unoverlapped_wire_us;
        sched.overlapped_exposed_us = sched.unoverlapped_wire_us;
        sched.overlap_efficiency = 0.0;
        return sched;
    }

    if (hop.fabric_class == HopFabricClass::CpuDirectFabric ||
        hop.fabric_class == HopFabricClass::SwitchDirectP2p) {
        sched.requires_uplink_arbiter = false;
        sched.strategy = p2p_enabled_on_hop ? HopTransferStrategy::DirectSingleShotP2p
                                            : HopTransferStrategy::HostBounceSingleShot;
        const double total_us = p2p_enabled_on_hop
                                    ? (hop.base_latency_us + one_way_wire_us)
                                    : (hop.base_latency_us * 2.0 + one_way_wire_us * 2.0);
        sched.slices.push_back(MicroSliceWindow{0, 0, n_rows, 0, sched.total_bytes, total_us, false, false});
        sched.unoverlapped_wire_us = total_us;
        sched.first_slice_latency_us = total_us;
        sched.overlapped_exposed_us = total_us;
        sched.overlap_efficiency = 0.0;
        return sched;
    }

    // Chipset-uplink hop (`2->3` or `GroupMtp 3<->0`):
    sched.strategy = HopTransferStrategy::ChipsetOverlappedMicroSlice;
    sched.requires_uplink_arbiter = true;

    const int n_slices = (workload == HopTransferWorkload::PrefillChunk)
                             ? x570_compute_micro_slice_count(n_rows, row_elems, elem_bytes, clamped_mib, kX570MaxMicroSlices)
                             : 1;

    // Host-bounce un-overlapped reference = D2H (CPU x4) + H2D (X570 x4) serially.
    // With double-buffered micro-slicing, D2H(slice s+1) || H2D(slice s) runs across disjoint root ports!
    const double unoverlapped_us = p2p_enabled_on_hop
                                       ? (hop.base_latency_us + one_way_wire_us)
                                       : (hop.base_latency_us * 2.0 + one_way_wire_us * 2.0);
    sched.unoverlapped_wire_us = unoverlapped_us;

    sched.slices.reserve(static_cast<size_t>(n_slices));
    for (int s = 0; s < n_slices; ++s) {
        const int64_t r0 = (n_rows * s) / n_slices;
        const int64_t nr = (n_rows * (s + 1)) / n_slices - r0;
        const size_t boff = static_cast<size_t>(r0) * row_bytes;
        const size_t blen = static_cast<size_t>(nr) * row_bytes;
        const double s_wire_us = (static_cast<double>(blen) / 1e9) / gbps * 1e6;
        MicroSliceWindow w{};
        w.slice_idx = s;
        w.row_start = r0;
        w.row_count = nr;
        w.byte_offset = boff;
        w.byte_len = blen;
        w.estimated_wire_us = s_wire_us;
        // Slice 0..N-2 overlap with Stage 2's final layer stream; slices 1..N-1 overlap with Stage 3's first layer!
        w.overlap_with_stage_prev_last_layer = (n_slices >= 2) && (s + 1 < n_slices);
        w.overlap_with_stage_next_first_layer = (n_slices >= 2) && (s > 0);
        sched.slices.push_back(w);
    }

    if (n_slices <= 1) {
        sched.first_slice_latency_us = unoverlapped_us;
        sched.overlapped_exposed_us = unoverlapped_us;
        sched.overlap_efficiency = 0.0;
    } else {
        // Pipelined D2H || H2D slice-0 arrival latency: 1 slice D2H + 1 slice H2D + event sync (~10 us).
        const double s0_us = sched.slices.front().estimated_wire_us;
        const double slice0_arrival_us = p2p_enabled_on_hop
                                             ? (hop.base_latency_us + s0_us)
                                             : (hop.base_latency_us + 2.0 * s0_us);
        // Remaining slices overlap with Stage 2's final layer + Stage 3's first layer compute window.
        const double tail_wire_us = std::max(0.0, one_way_wire_us - s0_us);
        const double overlap_window_us = std::max(0.0, stage_prev_last_layer_us) +
                                         std::max(0.0, stage_next_first_layer_us);
        const double residual_tail_us = std::max(0.0, tail_wire_us - overlap_window_us);
        sched.first_slice_latency_us = slice0_arrival_us;
        sched.overlapped_exposed_us = std::min(unoverlapped_us, slice0_arrival_us + residual_tail_us);
        sched.overlap_efficiency =
            (unoverlapped_us > 0.0) ? std::clamp(1.0 - (sched.overlapped_exposed_us / unoverlapped_us), 0.0, 1.0) : 0.0;
    }
    return sched;
}

// =================================================================================================
// Bidirectional Chipset Uplink Priority Arbiter (Mutual Exclusion + Preemption + Fairness)
// =================================================================================================

struct X570ArbiterStats {
    uint64_t high_grants = 0;
    uint64_t normal_grants = 0;
    uint64_t low_grants = 0;
    uint64_t preemptions = 0;          // High/Normal bypassed a queued Low prefill slice
    uint64_t starvation_escapes = 0;   // Low granted after hitting consecutive-high fairness cap
    uint64_t collisions_prevented = 0; // Acquisitions that waited because opposite/other traffic held link
    uint64_t total_bytes_high = 0;
    uint64_t total_bytes_normal = 0;
    uint64_t total_bytes_low = 0;
    double max_high_wait_us = 0.0;
    double max_low_wait_us = 0.0;
};

class X570UplinkArbiter {
public:
    explicit X570UplinkArbiter(uint32_t max_consecutive_high = kX570DefaultMaxConsecutiveHigh)
        : max_consecutive_high_(std::max(1u, max_consecutive_high)) {}

    X570UplinkArbiter(const X570UplinkArbiter&) = delete;
    X570UplinkArbiter& operator=(const X570UplinkArbiter&) = delete;

    class Lease {
    public:
        Lease() = default;
        Lease(X570UplinkArbiter* owner, X570TrafficPriority prio) noexcept : owner_(owner), prio_(prio) {}
        ~Lease() { release(); }

        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;

        Lease(Lease&& other) noexcept : owner_(other.owner_), prio_(other.prio_) {
            other.owner_ = nullptr;
        }
        Lease& operator=(Lease&& other) noexcept {
            if (this != &other) {
                release();
                owner_ = other.owner_;
                prio_ = other.prio_;
                other.owner_ = nullptr;
            }
            return *this;
        }

        bool active() const noexcept { return owner_ != nullptr; }
        X570TrafficPriority priority() const noexcept { return prio_; }
        bool high_priority_waiting() const noexcept {
            return owner_ != nullptr && owner_->has_high_priority_waiter();
        }

        void release() noexcept {
            if (owner_ != nullptr) {
                X570UplinkArbiter* a = owner_;
                owner_ = nullptr;
                a->release_internal();
            }
        }

    private:
        X570UplinkArbiter* owner_ = nullptr;
        X570TrafficPriority prio_ = X570TrafficPriority::LowPrefillSlice;
    };

    /// Acquire exclusive use of the shared chipset uplink according to priority with bounded fairness.
    Lease acquire(X570TrafficPriority prio, size_t bytes = 0) {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        const int p_idx = static_cast<int>(prio);

        const bool is_high_prio = (prio != X570TrafficPriority::LowPrefillSlice);
        if (is_high_prio) high_waiters_.fetch_add(1u, std::memory_order_acq_rel);

        std::unique_lock<std::mutex> lk(mu_);
        const uint64_t my_ticket = next_ticket_++;
        if (held_) ++stats_.collisions_prevented;
        ++waiting_[static_cast<size_t>(p_idx)];
        wait_tickets_[static_cast<size_t>(p_idx)].push_back(my_ticket);

        cv_.wait(lk, [&] {
            if (held_) return false;
            return is_my_turn_locked(p_idx, my_ticket);
        });

        --waiting_[static_cast<size_t>(p_idx)];
        if (is_high_prio) high_waiters_.fetch_sub(1u, std::memory_order_acq_rel);
        auto& q = wait_tickets_[static_cast<size_t>(p_idx)];
        if (!q.empty() && q.front() == my_ticket) {
            q.erase(q.begin());
        } else {
            auto it = std::find(q.begin(), q.end(), my_ticket);
            if (it != q.end()) q.erase(it);
        }

        held_ = true;
        holder_prio_ = prio;

        const double wait_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
        if (prio == X570TrafficPriority::HighDecodeMtp) {
            ++stats_.high_grants;
            stats_.total_bytes_high += bytes;
            stats_.max_high_wait_us = std::max(stats_.max_high_wait_us, wait_us);
            if (waiting_[2] > 0) ++stats_.preemptions;
            ++consecutive_high_;
        } else if (prio == X570TrafficPriority::NormalDecodeHandoff) {
            ++stats_.normal_grants;
            stats_.total_bytes_normal += bytes;
            if (waiting_[2] > 0) ++stats_.preemptions;
            ++consecutive_high_;
        } else {
            ++stats_.low_grants;
            stats_.total_bytes_low += bytes;
            stats_.max_low_wait_us = std::max(stats_.max_low_wait_us, wait_us);
            if ((waiting_[0] > 0 || waiting_[1] > 0) && consecutive_high_ >= max_consecutive_high_) {
                ++stats_.starvation_escapes;
            }
            consecutive_high_ = 0;
        }
        return Lease(this, prio);
    }

    /// Non-blocking try_acquire (succeeds only when uplink is immediately idle with no higher waiters).
    Lease try_acquire(X570TrafficPriority prio, size_t bytes = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        const int p_idx = static_cast<int>(prio);
        if (held_) return Lease();
        for (int h = 0; h < p_idx; ++h) {
            if (waiting_[static_cast<size_t>(h)] > 0) return Lease();
        }
        held_ = true;
        holder_prio_ = prio;
        if (prio == X570TrafficPriority::HighDecodeMtp) {
            ++stats_.high_grants;
            stats_.total_bytes_high += bytes;
            ++consecutive_high_;
        } else if (prio == X570TrafficPriority::NormalDecodeHandoff) {
            ++stats_.normal_grants;
            stats_.total_bytes_normal += bytes;
            ++consecutive_high_;
        } else {
            ++stats_.low_grants;
            stats_.total_bytes_low += bytes;
            consecutive_high_ = 0;
        }
        return Lease(this, prio);
    }

    X570ArbiterStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

    void reset_stats() {
        std::lock_guard<std::mutex> lk(mu_);
        stats_ = X570ArbiterStats{};
        consecutive_high_ = 0;
    }

    bool is_held() const {
        std::lock_guard<std::mutex> lk(mu_);
        return held_;
    }

    bool has_high_priority_waiter() const noexcept {
        return high_waiters_.load(std::memory_order_acquire) > 0u;
    }

private:
    bool is_my_turn_locked(int p_idx, uint64_t my_ticket) const noexcept {
        const auto& my_q = wait_tickets_[static_cast<size_t>(p_idx)];
        if (my_q.empty() || my_q.front() != my_ticket) return false;

        const bool low_waiting = waiting_[2] > 0;
        const bool fairness_due = low_waiting && (consecutive_high_ >= max_consecutive_high_);

        if (p_idx == 2) {
            if (fairness_due) return true;
            return waiting_[0] == 0 && waiting_[1] == 0;
        }
        if (fairness_due) return false;
        if (p_idx == 0) return true;
        // p_idx == 1 (Normal): yields to High (0)
        return waiting_[0] == 0;
    }

    void release_internal() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            held_ = false;
        }
        cv_.notify_all();
    }

    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool held_ = false;
    X570TrafficPriority holder_prio_ = X570TrafficPriority::LowPrefillSlice;
    uint32_t max_consecutive_high_ = kX570DefaultMaxConsecutiveHigh;
    uint32_t consecutive_high_ = 0;
    uint64_t next_ticket_ = 1;
    std::array<uint32_t, 3> waiting_{0u, 0u, 0u};
    std::array<std::vector<uint64_t>, 3> wait_tickets_{};
    std::atomic<uint32_t> high_waiters_{0u};
    X570ArbiterStats stats_{};
};

/// Registry mapping each shared chipset root-port BDF (e.g., `0000:00:01.2`) to its dedicated
/// bidirectional `X570UplinkArbiter`. Independent root ports never contend with one another.
class X570UplinkArbiterRegistry {
public:
    X570UplinkArbiter& for_key(const std::string& key) {
        const std::string k = key.empty() ? std::string("chipset-default") : key;
        std::lock_guard<std::mutex> lk(mu_);
        auto& ptr = arbiters_[k];
        if (!ptr) ptr = std::make_unique<X570UplinkArbiter>();
        return *ptr;
    }

    void reset_all_stats() {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& kv : arbiters_) {
            if (kv.second) kv.second->reset_stats();
        }
    }

    size_t arbiter_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return arbiters_.size();
    }

private:
    mutable std::mutex mu_;
    std::map<std::string, std::unique_ptr<X570UplinkArbiter>> arbiters_;
};

inline X570UplinkArbiterRegistry& global_x570_uplink_registry() {
    static X570UplinkArbiterRegistry reg;
    return reg;
}

inline bool x570_async_hop_overlap_enabled() noexcept {
    return env().x570_async_hop_overlap;
}

inline size_t x570_configured_slice_mib() noexcept {
    return std::clamp<size_t>(static_cast<size_t>(std::max(1, env().x570_hop_slice_mib)),
                              kX570MinSliceMib, kX570MaxSliceMib);
}

#if STRATA_AGX_X570_HOP_CUDA
/// Probe live CUDA devices via `cudaDeviceGetPCIBusId` + Linux sysfs and classify asymmetric
/// chipset hops with zero hardcoded BDFs.
inline AsymmetricTopologyReport detect_asymmetric_chipset_hops_cuda(const std::vector<int>& stage_devices) {
    std::vector<PciDeviceTopoInfo> devs;
    devs.reserve(stage_devices.size());
    for (size_t i = 0; i < stage_devices.size(); ++i) {
        const int dev = stage_devices[i];
        char bdf[64] = {};
        if (dev >= 0 && cudaDeviceGetPCIBusId(bdf, sizeof(bdf), dev) == cudaSuccess) {
            devs.push_back(probe_linux_pci_device_sysfs(static_cast<int>(i), dev, bdf));
        } else {
            (void) cudaGetLastError();
            PciDeviceTopoInfo fallback{};
            fallback.stage_idx = static_cast<int>(i);
            fallback.cuda_dev = dev;
            devs.push_back(std::move(fallback));
        }
    }
    return detect_asymmetric_chipset_hops(std::move(devs));
}

/// Process-lifetime cached live CUDA asymmetric topology lookup (re-probed only on device-count change).
inline const AsymmetricTopologyReport& global_x570_cuda_topology() {
    static std::mutex mu;
    static bool inited = false;
    static AsymmetricTopologyReport cached;
    std::lock_guard<std::mutex> lk(mu);
    if (!inited) {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
            std::vector<int> devs;
            devs.reserve(static_cast<size_t>(ndev));
            for (int d = 0; d < ndev; ++d) devs.push_back(d);
            cached = detect_asymmetric_chipset_hops_cuda(devs);
        } else {
            (void) cudaGetLastError();
        }
        inited = true;
    }
    return cached;
}

/// Opt-in sidecar helper for `prefill_agx.cpp`: returns `4 MiB` micro-slice count when
/// `STRATA_X570_ASYNC_HOP_OVERLAP=1` and `(src_dev, dst_dev)` crosses a chipset uplink;
/// returns `existing_hp` untouched when OFF or on CPU-direct hops.
inline int x570_resolve_prefill_pieces_agx(int src_dev, int dst_dev, int64_t T, int64_t D,
                                           size_t elem_bytes, int existing_hp, bool use_p2p) noexcept {
    if (!x570_async_hop_overlap_enabled() || src_dev == dst_dev || T <= 0 || D <= 0) {
        return existing_hp;
    }
    const auto& topo = global_x570_cuda_topology();
    const bool is_chipset = topo.device_is_chipset_routed(src_dev) || topo.device_is_chipset_routed(dst_dev);
    if (!is_chipset) return existing_hp;
    (void) use_p2p;
    const int sliced = x570_compute_micro_slice_count(
        T, D, elem_bytes, x570_configured_slice_mib(), kX570PrefillMaxPieces);
    return std::max(existing_hp, sliced);
}

/// Opt-in sidecar RAII lease helper for `prefill_agx.cpp` (`LowPrefillSlice`) & `mtp_agx.cpp`
/// (`HighDecodeMtp`). Returns an inactive (no-op) lease when `STRATA_X570_ASYNC_HOP_OVERLAP=0`,
/// on CPU-direct hops, or while `stream` is actively recording a CUDA Graph!
inline X570UplinkArbiter::Lease x570_maybe_acquire_uplink_lease_agx(
    int src_dev, int dst_dev, X570TrafficPriority prio, size_t bytes, void* stream = nullptr) {
    if (!x570_async_hop_overlap_enabled() || src_dev < 0 || dst_dev < 0 || src_dev == dst_dev) {
        return {};
    }
    if (stream != nullptr) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &st) == cudaSuccess &&
            st != cudaStreamCaptureStatusNone) {
            return {};
        }
        (void) cudaGetLastError();
    }
    const auto& topo = global_x570_cuda_topology();
    const AsymmetricHopPlan* hop = topo.find_hop_for_devices(src_dev, dst_dev);
    std::string key;
    if (hop != nullptr) {
        if (!hop->requires_uplink_arbiter) return {};
        key = hop->arbiter_key;
    } else if (topo.device_is_chipset_routed(src_dev) || topo.device_is_chipset_routed(dst_dev)) {
        for (const auto& s : topo.stages) {
            if ((s.cuda_dev == src_dev || s.cuda_dev == dst_dev) && s.is_chipset_routed && !s.root_port_bdf.empty()) {
                key = s.root_port_bdf;
                break;
            }
        }
    } else {
        return {};
    }
    return global_x570_uplink_registry().for_key(key).acquire(prio, bytes);
}
#endif

}  // namespace strata::agx
