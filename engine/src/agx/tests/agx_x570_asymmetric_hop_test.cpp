// src/agx/tests/agx_x570_asymmetric_hop_test.cpp - Offline CPU unit test for asymmetric
// CPU-direct + chipset-uplink hop topology detection, micro-slice overlap scheduling,
// bidirectional uplink priority arbitration, strict-IOMMU fail-closed safety, and opt-in env flags.

#include "strata/agx/env.hpp"
#include "strata/agx/partial_p2p.hpp"
#include "strata/agx/x570_asymmetric_hop.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
            ++g_failures;                                                             \
        }                                                                             \
    } while (0)

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
#endif
}

void write_text_file(const std::filesystem::path& p, const std::string& body) {
    std::filesystem::create_directories(p.parent_path());
    std::ofstream f(p);
    f << body;
}

// =================================================================================================
// Suite 1: Pure PCIe Sysfs Path, Link Speed/Width, and Bandwidth Physics Parsers
// =================================================================================================
void test_sysfs_parsers_and_bw_physics() {
    std::string dom;
    const auto cpu_anc = strata::agx::parse_pci_bridge_ancestors(
        "/sys/devices/pci0000:00/0000:00:03.2/0000:40:00.0", "0000:40:00.0", &dom);
    CHECK(dom == "pci0000:00", "CPU-direct domain parsed");
    CHECK(cpu_anc.size() == 1u && cpu_anc[0] == "0000:00:03.2", "CPU-direct depth == 1");

    const auto pch_anc = strata::agx::parse_pci_bridge_ancestors(
        "/sys/devices/pci0000:00/0000:00:01.2/0000:02:00.0/0000:03:01.0/0000:04:00.0",
        "0000:04:00.0", &dom);
    CHECK(dom == "pci0000:00", "chipset domain parsed");
    CHECK(pch_anc.size() == 3u && pch_anc[0] == "0000:00:01.2" && pch_anc[2] == "0000:03:01.0",
          "chipset depth == 3 with exact root port 0000:00:01.2");

    CHECK(strata::agx::parse_pcie_link_gen("16.0 GT/s PCIe") == 4, "16 GT/s -> Gen4");
    CHECK(strata::agx::parse_pcie_link_gen("8.0 GT/s PCIe") == 3, "8 GT/s -> Gen3");
    CHECK(strata::agx::parse_pcie_link_gen("32.0 GT/s PCIe") == 5, "32 GT/s -> Gen5");
    CHECK(strata::agx::parse_pcie_link_gen("Unknown", 4) == 4, "unknown speed falls back");
    CHECK(strata::agx::parse_pcie_link_width("8\n") == 8, "x8 parsed");
    CHECK(strata::agx::parse_pcie_link_width("4") == 4, "x4 parsed");

    const double g4x8 = strata::agx::pcie_effective_gbps(4, 8, false);
    const double g4x4_cpu = strata::agx::pcie_effective_gbps(4, 4, false);
    const double g4x4_pch = strata::agx::pcie_effective_gbps(4, 4, true);
    const double g3x4_cpu = strata::agx::pcie_effective_gbps(3, 4, false);
    CHECK(g4x8 > 12.0 && g4x8 < 13.0, "Gen4 x8 calibrated near 12.4 GB/s");
    CHECK(g4x4_cpu > 6.0 && g4x4_cpu < 6.5, "Gen4 x4 CPU calibrated near 6.2 GB/s");
    CHECK(g4x4_pch > 5.7 && g4x4_pch < g4x4_cpu, "Gen4 x4 PCH slightly below CPU-direct");
    CHECK(g3x4_cpu > 2.9 && g3x4_cpu < 3.3 && g3x4_cpu < g4x4_pch * 0.6,
          "Gen3 x4 riser downgrade is sharply slower than Gen4 x4 PCH");
    std::printf("[PASS] Suite 1: sysfs path/link parsers & PCIe Gen3/Gen4/Gen5 BW physics\n");
}

// =================================================================================================
// Suite 2: Synthetic Real-Filesystem Sysfs Tree Auto-Topology Detection (Zero Hardcoded BDFs)
// =================================================================================================
void test_synthetic_sysfs_auto_topology() {
#if !defined(_WIN32)
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / ("agx_x570_sysfs_test_" + std::to_string(getpid()));
    std::error_code ec;
    fs::remove_all(root, ec);

    const fs::path devs = root / "devices" / "pci0000:00";
    const fs::path bus = root / "bus" / "pci" / "devices";
    fs::create_directories(bus);

    auto make_node = [&](const fs::path& rel, const std::string& bdf, const std::string& speed,
                         const std::string& width, const std::string& iommu_type) {
        const fs::path full = devs / rel;
        fs::create_directories(full);
        write_text_file(full / "current_link_speed", speed + "\n");
        write_text_file(full / "current_link_width", width + "\n");
        if (!iommu_type.empty()) {
            write_text_file(full / "iommu_group" / "type", iommu_type + "\n");
        }
        fs::create_symlink(full, bus / bdf);
    };

    // 3x CPU-direct GPUs (depth=1) + 1x chipset-routed GPU (depth=3 behind 0000:00:01.2)
    make_node("0000:00:03.2", "0000:00:03.2", "16.0 GT/s PCIe", "4", "");
    make_node("0000:00:03.2/0000:40:00.0", "0000:40:00.0", "16.0 GT/s PCIe", "4", "identity");

    make_node("0000:00:03.1", "0000:00:03.1", "16.0 GT/s PCIe", "8", "");
    make_node("0000:00:03.1/0000:3f:00.0", "0000:3f:00.0", "16.0 GT/s PCIe", "8", "identity");

    make_node("0000:00:03.3", "0000:00:03.3", "16.0 GT/s PCIe", "4", "");
    make_node("0000:00:03.3/0000:41:00.0", "0000:41:00.0", "16.0 GT/s PCIe", "4", "identity");

    make_node("0000:00:01.2", "0000:00:01.2", "16.0 GT/s PCIe", "4", "");
    make_node("0000:00:01.2/0000:02:00.0", "0000:02:00.0", "16.0 GT/s PCIe", "4", "");
    make_node("0000:00:01.2/0000:02:00.0/0000:03:01.0", "0000:03:01.0", "16.0 GT/s PCIe", "4", "");
    make_node("0000:00:01.2/0000:02:00.0/0000:03:01.0/0000:04:00.0", "0000:04:00.0", "16.0 GT/s PCIe", "4", "identity");

    // Also add an all-CPU-direct 4th GPU on dedicated CPU M.2_1 (0000:00:01.1 -> 0000:01:00.0)
    make_node("0000:00:01.1", "0000:00:01.1", "16.0 GT/s PCIe", "4", "");
    make_node("0000:00:01.1/0000:01:00.0", "0000:01:00.0", "16.0 GT/s PCIe", "4", "identity");

    const fs::path cmdline = root / "cmdline";
    write_text_file(cmdline, "BOOT_IMAGE=/vmlinuz root=/dev/sda2 iommu=pt quiet\n");

    // Case A: Standard asymmetric 3+1 ordering (CUDA0=40:00, CUDA1=3f:00, CUDA2=41:00, CUDA3=04:00)
    std::vector<strata::agx::PciDeviceTopoInfo> stock_devs;
    const std::vector<std::string> stock_bdfs = {"0000:40:00.0", "0000:3f:00.0", "0000:41:00.0", "0000:04:00.0"};
    for (int i = 0; i < 4; ++i) {
        stock_devs.push_back(strata::agx::probe_linux_pci_device_sysfs(
            i, i, stock_bdfs[static_cast<size_t>(i)], bus.string(), cmdline.string()));
    }
    const auto rep = strata::agx::detect_asymmetric_chipset_hops(stock_devs);
    CHECK(rep.has_asymmetric_chipset_hops, "3+1 X570 layout must detect asymmetric chipset hops");
    CHECK(rep.cpu_direct_hop_mask == 0x3u, "Hops 0->1 and 1->2 are CPU-direct (0x3)");
    CHECK(rep.chipset_hop_mask == 0xCu, "Hop 2->3 (0x4) and GroupMtp 3<->0 (0x8) are chipset hops (0xC)");
    CHECK(rep.chipset_gpu_mask == 0x8u, "Only CUDA3 (bit 3 = 0x8) is chipset-routed");
    CHECK(rep.recommended_p2p_hop_mask == 0x3u, "Recommended direct BAR1-P2P mask is 0x3 under iommu=pt");
    CHECK(rep.hops.size() == 4u, "4 hops emitted (0->1, 1->2, 2->3, GroupMtp 3<->0)");

    const auto* h01 = rep.find_hop_by_bit(strata::agx::kP2pHopStage01);
    const auto* h12 = rep.find_hop_by_bit(strata::agx::kP2pHopStage12);
    const auto* h23 = rep.find_hop_by_bit(strata::agx::kP2pHopStage23);
    const auto* hmtp = rep.find_hop_by_bit(strata::agx::kP2pHopGroupMtp);
    CHECK(h01 && h01->fabric_class == strata::agx::HopFabricClass::CpuDirectFabric && !h01->requires_uplink_arbiter,
          "Hop 0->1 CPU-direct, no arbiter");
    CHECK(h12 && h12->fabric_class == strata::agx::HopFabricClass::CpuDirectFabric && !h12->requires_uplink_arbiter,
          "Hop 1->2 CPU-direct, no arbiter");
    CHECK(h23 && h23->fabric_class == strata::agx::HopFabricClass::ChipsetUplinkHop && h23->requires_uplink_arbiter &&
              h23->shares_chipset_uplink && h23->arbiter_key == "0000:00:01.2",
          "Hop 2->3 classified chipset-uplink bound to 0000:00:01.2");
    CHECK(hmtp && hmtp->fabric_class == strata::agx::HopFabricClass::ChipsetUplinkHop &&
              hmtp->requires_uplink_arbiter && hmtp->shares_chipset_uplink &&
              hmtp->arbiter_key == h23->arbiter_key,
          "GroupMtp 3<->0 shares EXACT same chipset arbiter key as Stage 2->3");

    // Case B: Permuted device order (chipset GPU placed at Stage 0 -> zero hardcoded BDF assumption!)
    std::vector<strata::agx::PciDeviceTopoInfo> perm_devs;
    const std::vector<std::string> perm_bdfs = {"0000:04:00.0", "0000:40:00.0", "0000:3f:00.0", "0000:41:00.0"};
    for (int i = 0; i < 4; ++i) {
        perm_devs.push_back(strata::agx::probe_linux_pci_device_sysfs(
            i, i, perm_bdfs[static_cast<size_t>(i)], bus.string(), cmdline.string()));
    }
    const auto perm_rep = strata::agx::detect_asymmetric_chipset_hops(perm_devs);
    CHECK(perm_rep.has_asymmetric_chipset_hops, "Permuted layout still detects asymmetric chipset GPU");
    CHECK(perm_rep.chipset_gpu_mask == 0x1u, "Chipset GPU now detected at CUDA0 (0x1)");
    CHECK(perm_rep.cpu_direct_hop_mask == 0x6u, "Hops 1->2 (0x2) and 2->3 (0x4) are now CPU-direct (0x6)");
    CHECK(perm_rep.chipset_hop_mask == 0x9u, "Hop 0->1 (0x1) and GroupMtp 3<->0 (0x8) are now chipset hops (0x9)");

    // Case C: All-4 CPU-direct (hypothetical M.2_1 relocation) -> zero chipset hops!
    std::vector<strata::agx::PciDeviceTopoInfo> all_cpu_devs;
    const std::vector<std::string> cpu_bdfs = {"0000:40:00.0", "0000:3f:00.0", "0000:41:00.0", "0000:01:00.0"};
    for (int i = 0; i < 4; ++i) {
        all_cpu_devs.push_back(strata::agx::probe_linux_pci_device_sysfs(
            i, i, cpu_bdfs[static_cast<size_t>(i)], bus.string(), cmdline.string()));
    }
    const auto cpu_rep = strata::agx::detect_asymmetric_chipset_hops(all_cpu_devs);
    CHECK(!cpu_rep.has_asymmetric_chipset_hops, "4x CPU-direct layout has zero asymmetric chipset hops");
    CHECK(cpu_rep.cpu_direct_hop_mask == 0xFu && cpu_rep.chipset_hop_mask == 0x0u &&
              cpu_rep.recommended_p2p_hop_mask == 0xFu,
          "4x CPU-direct recommends full 0xF direct BAR1-P2P");

    fs::remove_all(root, ec);
    std::printf("[PASS] Suite 2: real-fs synthetic sysfs auto-topology detector (0 hardcoded BDFs)\n");
#else
    std::printf("[SKIP] Suite 2: POSIX sysfs symlink test skipped on Win32\n");
#endif
}

// =================================================================================================
// Suite 3: Shared PCIe Switch (PIX) Disambiguation (Must NOT Misclassify Switch Peers as Chipset)
// =================================================================================================
void test_shared_pcie_switch_disambiguation() {
    auto make_info = [](int idx, const std::string& bdf, const std::string& sys_path) {
        strata::agx::PciDeviceTopoInfo d{};
        d.stage_idx = idx;
        d.cuda_dev = idx;
        d.bdf = bdf;
        d.ancestor_bridges = strata::agx::parse_pci_bridge_ancestors(sys_path, bdf, &d.pci_domain);
        d.bridge_depth = static_cast<int>(d.ancestor_bridges.size());
        if (!d.ancestor_bridges.empty()) d.root_port_bdf = d.ancestor_bridges.front();
        d.link_gen = 4;
        d.link_width = 16;
        d.uplink_gen = 4;
        d.uplink_width = 16;
        return d;
    };

    // GPU0 & GPU1 on CPU root ports (depth=1); GPU2 & GPU3 behind a shared Broadcom/PLX switch (depth=3, common=2)
    std::vector<strata::agx::PciDeviceTopoInfo> devs = {
        make_info(0, "0000:10:00.0", "/sys/devices/pci0000:00/0000:00:03.1/0000:10:00.0"),
        make_info(1, "0000:20:00.0", "/sys/devices/pci0000:00/0000:00:03.2/0000:20:00.0"),
        make_info(2, "0000:32:00.0", "/sys/devices/pci0000:00/0000:00:05.1/0000:30:00.0/0000:31:01.0/0000:32:00.0"),
        make_info(3, "0000:33:00.0", "/sys/devices/pci0000:00/0000:00:05.1/0000:30:00.0/0000:31:02.0/0000:33:00.0"),
    };
    const auto rep = strata::agx::detect_asymmetric_chipset_hops(devs);
    const auto* h23 = rep.find_hop_by_bit(strata::agx::kP2pHopStage23);
    CHECK(h23 != nullptr && h23->common_bridges == 2, "PLX peers share 2 common bridges");
    CHECK(h23->fabric_class == strata::agx::HopFabricClass::SwitchDirectP2p,
          "PLX switch peers classified SwitchDirectP2p, not chipset");
    CHECK(!h23->requires_uplink_arbiter && h23->prefer_direct_p2p,
          "PLX switch hop prefers direct P2P with no chipset arbiter");
    CHECK(rep.chipset_gpu_mask == 0u, "Zero GPUs misclassified as chipset-routed");
    std::printf("[PASS] Suite 3: shared PCIe switch (PIX) disambiguation\n");
}

// =================================================================================================
// Suite 4: Asymmetric Hop Transfer Planner (CPU-Direct Single-Shot vs 4 MiB Chipset Micro-Slices)
// =================================================================================================
void test_asymmetric_transfer_planner() {
    auto make_info = [](int idx, const std::string& bdf, const std::string& sys_path, int width) {
        strata::agx::PciDeviceTopoInfo d{};
        d.stage_idx = idx;
        d.cuda_dev = idx;
        d.bdf = bdf;
        d.ancestor_bridges = strata::agx::parse_pci_bridge_ancestors(sys_path, bdf, &d.pci_domain);
        d.bridge_depth = static_cast<int>(d.ancestor_bridges.size());
        if (!d.ancestor_bridges.empty()) d.root_port_bdf = d.ancestor_bridges.front();
        d.link_gen = 4;
        d.link_width = width;
        d.uplink_gen = 4;
        d.uplink_width = width;
        return d;
    };

    const auto rep = strata::agx::detect_asymmetric_chipset_hops({
        make_info(0, "0000:40:00.0", "/sys/devices/pci0000:00/0000:00:03.2/0000:40:00.0", 4),
        make_info(1, "0000:3f:00.0", "/sys/devices/pci0000:00/0000:00:03.1/0000:3f:00.0", 8),
        make_info(2, "0000:41:00.0", "/sys/devices/pci0000:00/0000:00:03.3/0000:41:00.0", 4),
        make_info(3, "0000:04:00.0", "/sys/devices/pci0000:00/0000:00:01.2/0000:02:00.0/0000:03:01.0/0000:04:00.0", 4),
    });

    const auto* h01 = rep.find_hop_by_bit(0);
    const auto* h23 = rep.find_hop_by_bit(2);
    const auto* hmtp = rep.find_hop_by_bit(3);
    CHECK(h01 && h23 && hmtp, "All target hops present");

    // 1) CPU-direct decode (100 KiB Pow2-FP16 -> 5 rows x 10264 uint16)
    const auto dec01 = strata::agx::plan_asymmetric_hop_transfer(
        *h01, strata::agx::HopTransferWorkload::DecodeHandoff, 5, 10264, 2, /*p2p=*/true);
    CHECK(dec01.strategy == strata::agx::HopTransferStrategy::DirectSingleShotP2p,
          "CPU-direct 0->1 decode uses DirectSingleShotP2p");
    CHECK(!dec01.requires_uplink_arbiter && dec01.slices.size() == 1u,
          "CPU-direct decode uses 1 shot, zero arbiter");
    CHECK(dec01.overlapped_exposed_us > 10.0 && dec01.overlapped_exposed_us < 40.0,
          "CPU-direct decode latency in expected ~15-30 us range");

    // 2) Chipset 2->3 prefill 64 MiB BF16 (T=4096, D=8192, sizeof(bf16)=2) -> 16 x 4 MiB micro-slices!
    const auto pf23_64 = strata::agx::plan_asymmetric_hop_transfer(
        *h23, strata::agx::HopTransferWorkload::PrefillChunk, 4096, 8192, 2, /*p2p=*/false,
        /*slice_mib=*/4, /*prev_last_layer_us=*/9500.0, /*next_first_layer_us=*/10100.0);
    CHECK(pf23_64.strategy == strata::agx::HopTransferStrategy::ChipsetOverlappedMicroSlice,
          "Chipset 2->3 prefill uses ChipsetOverlappedMicroSlice");
    CHECK(pf23_64.requires_uplink_arbiter && pf23_64.arbiter_key == "0000:00:01.2",
          "Chipset 2->3 prefill bound to 0000:00:01.2 arbiter");
    CHECK(pf23_64.priority == strata::agx::X570TrafficPriority::LowPrefillSlice,
          "Prefill gets LowPrefillSlice priority");
    CHECK(pf23_64.slices.size() == 16u, "64 MiB / 4 MiB == exactly 16 micro-slices");
    CHECK(pf23_64.first_slice_latency_us < 1600.0, "Slice 0 arrives in < 1.6 ms (vs ~22.7 ms unoverlapped)");
    CHECK(pf23_64.overlap_efficiency > 0.85, "Stage 2 last-layer + Stage 3 first-layer hides >85% of hop");

    // Verify exact contiguous row & byte coverage across all 16 slices + odd-tail T=1337!
    auto verify_contiguous = [&](const strata::agx::AsymmetricTransferSchedule& s, int64_t T, size_t row_bytes) {
        int64_t expected_r = 0;
        size_t expected_b = 0;
        for (size_t i = 0; i < s.slices.size(); ++i) {
            const auto& sl = s.slices[i];
            CHECK(sl.row_start == expected_r, "contiguous row_start");
            CHECK(sl.row_count > 0, "non-empty slice");
            CHECK(sl.byte_offset == expected_b, "contiguous byte_offset");
            CHECK(sl.byte_len == static_cast<size_t>(sl.row_count) * row_bytes, "exact byte_len");
            expected_r += sl.row_count;
            expected_b += sl.byte_len;
        }
        CHECK(expected_r == T && expected_b == s.total_bytes, "exact full tensor coverage");
    };
    verify_contiguous(pf23_64, 4096, 8192u * 2u);

    const auto pf23_odd = strata::agx::plan_asymmetric_hop_transfer(
        *h23, strata::agx::HopTransferWorkload::PrefillChunk, 1337, 8192, 2, /*p2p=*/false, 4);
    CHECK(pf23_odd.slices.size() == 6u, "Odd-tail 1337 tokens (20.89 MiB) -> 6 micro-slices");
    verify_contiguous(pf23_odd, 1337, 8192u * 2u);

    // 3) GroupMtp 3->0 return (6 slots x 32 KiB = 192 KiB) -> HighDecodeMtp on SAME arbiter key!
    const auto mtp30 = strata::agx::plan_asymmetric_hop_transfer(
        *hmtp, strata::agx::HopTransferWorkload::GroupMtpReturn, 6, 8192, 4, /*p2p=*/false, 4);
    CHECK(mtp30.priority == strata::agx::X570TrafficPriority::HighDecodeMtp,
          "GroupMtp 3->0 gets HighDecodeMtp priority");
    CHECK(mtp30.requires_uplink_arbiter && mtp30.arbiter_key == pf23_64.arbiter_key,
          "GroupMtp 3->0 shares exact arbiter key with Stage 2->3 prefill");
    CHECK(mtp30.slices.size() == 1u && mtp30.total_bytes == 6u * 8192u * 4u,
          "GroupMtp 192 KiB stays atomic 1-slice");

    std::printf("[PASS] Suite 4: asymmetric transfer planner (CPU-direct single-shot + 4 MiB overlapped slices + odd-tail)\n");
}

// =================================================================================================
// Suite 5: Multi-Threaded X570UplinkArbiter Mutual-Exclusion, Preemption & Anti-Starvation Stress
// =================================================================================================
void test_uplink_arbiter_mutex_preemption_and_fairness() {
    // 5a) Concurrent prefill micro-slices (2->3) vs bursty GroupMtp (3->0): prove ZERO overlap & preemption!
    strata::agx::X570UplinkArbiter arb(/*max_consecutive_high=*/4);
    std::atomic<int> active_holders{0};
    std::atomic<int> overlap_violations{0};
    std::atomic<bool> prefill_done{false};

    std::thread prefill_th([&] {
        for (int s = 0; s < 32; ++s) {
            auto lease = arb.acquire(strata::agx::X570TrafficPriority::LowPrefillSlice, 4u << 20);
            const int cur = active_holders.fetch_add(1, std::memory_order_acq_rel) + 1;
            if (cur != 1) overlap_violations.fetch_add(1, std::memory_order_relaxed);
            std::this_thread::sleep_for(std::chrono::microseconds(600));
            active_holders.fetch_sub(1, std::memory_order_acq_rel);
        }
        prefill_done.store(true, std::memory_order_release);
    });

    std::thread mtp_th([&] {
        int n_high = 0;
        while (!prefill_done.load(std::memory_order_acquire) || n_high < 12) {
            auto lease = arb.acquire(strata::agx::X570TrafficPriority::HighDecodeMtp, 192u << 10);
            const int cur = active_holders.fetch_add(1, std::memory_order_acq_rel) + 1;
            if (cur != 1) overlap_violations.fetch_add(1, std::memory_order_relaxed);
            std::this_thread::sleep_for(std::chrono::microseconds(120));
            active_holders.fetch_sub(1, std::memory_order_acq_rel);
            ++n_high;
            std::this_thread::sleep_for(std::chrono::microseconds(300));
        }
    });

    prefill_th.join();
    mtp_th.join();

    const auto st = arb.stats();
    CHECK(overlap_violations.load() == 0, "ZERO concurrent collisions on X570 uplink");
    CHECK(!arb.is_held() && !arb.has_high_priority_waiter(), "Arbiter cleanly idle after stress");
    CHECK(st.low_grants == 32u && st.high_grants >= 12u, "All prefill & GroupMtp transfers completed");
    CHECK(st.collisions_prevented > 0u, "Arbiter prevented live collisions");
    CHECK(st.total_bytes_low == 32ull * (4ull << 20), "Exact low bytes accounted");

    // 5b) Deterministic priority preemption + anti-starvation escape verification
    strata::agx::X570UplinkArbiter det_arb(/*max_consecutive_high=*/2);
    std::vector<std::string> grant_order;
    std::mutex order_mu;

    // Hold lock initially so Low and High queue up simultaneously behind holder
    auto init_lease = det_arb.acquire(strata::agx::X570TrafficPriority::LowPrefillSlice, 4u << 20);
    std::thread t_low([&] {
        auto l = det_arb.acquire(strata::agx::X570TrafficPriority::LowPrefillSlice, 4u << 20);
        std::lock_guard<std::mutex> lk(order_mu);
        grant_order.push_back("LOW");
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    // Enqueue 3 High waiters while Low is already waiting
    std::vector<std::thread> t_highs;
    for (int i = 0; i < 3; ++i) {
        t_highs.emplace_back([&, i] {
            auto l = det_arb.acquire(strata::agx::X570TrafficPriority::HighDecodeMtp, 192u << 10);
            std::lock_guard<std::mutex> lk(order_mu);
            grant_order.push_back("HIGH-" + std::to_string(i));
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
    }
    CHECK(det_arb.has_high_priority_waiter(), "High waiter visible lock-free while held");
    init_lease.release();

    t_low.join();
    for (auto& th : t_highs) th.join();

    const auto dst = det_arb.stats();
    CHECK(grant_order.size() == 4u, "All 4 queued waiters granted");
    // First 2 grants must preempt LOW (max_consecutive_high=2), 3rd grant MUST escape starvation for LOW!
    CHECK(grant_order[0].rfind("HIGH-", 0) == 0 && grant_order[1].rfind("HIGH-", 0) == 0,
          "HighDecodeMtp strictly preempts queued LowPrefillSlice");
    CHECK(grant_order[2] == "LOW", "Anti-starvation cap grants LOW after 2 consecutive HIGH grants");
    CHECK(grant_order[3].rfind("HIGH-", 0) == 0, "Remaining HIGH completes cleanly");
    CHECK(dst.preemptions >= 2u && dst.starvation_escapes >= 1u,
          "Preemption and anti-starvation telemetry recorded");

    std::printf("[PASS] Suite 5: X570UplinkArbiter mutual-exclusion (0 overlaps), preemption (%llu), fairness (%llu)\n",
                static_cast<unsigned long long>(dst.preemptions),
                static_cast<unsigned long long>(dst.starvation_escapes));
}

// =================================================================================================
// Suite 6: Opt-In Environment Flags (`default=0`, Clamping, Registry Isolation)
// =================================================================================================
void test_opt_in_env_flags_and_registry() {
    set_env_var("STRATA_X570_ASYNC_HOP_OVERLAP", nullptr);
    set_env_var("STRATA_X570_HOP_SLICE_MIB", nullptr);
    strata::agx::reset_env_for_tests();
    CHECK(!strata::agx::x570_async_hop_overlap_enabled(), "Default STRATA_X570_ASYNC_HOP_OVERLAP is OFF (0)");
    CHECK(strata::agx::x570_configured_slice_mib() == 4u, "Default STRATA_X570_HOP_SLICE_MIB is 4 MiB");

    set_env_var("STRATA_X570_ASYNC_HOP_OVERLAP", "1");
    set_env_var("STRATA_X570_HOP_SLICE_MIB", "99");
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::x570_async_hop_overlap_enabled(), "Opt-in STRATA_X570_ASYNC_HOP_OVERLAP=1 active");
    CHECK(strata::agx::x570_configured_slice_mib() == 16u, "Upper clamp to 16 MiB enforced");

    set_env_var("STRATA_X570_HOP_SLICE_MIB", "0");
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::x570_configured_slice_mib() == 1u, "Lower clamp to 1 MiB enforced");

    // Clean reset
    set_env_var("STRATA_X570_ASYNC_HOP_OVERLAP", nullptr);
    set_env_var("STRATA_X570_HOP_SLICE_MIB", nullptr);
    strata::agx::reset_env_for_tests();

    // Registry maps same root port to same arbiter and distinct root ports to independent arbiters
    auto& a1 = strata::agx::global_x570_uplink_registry().for_key("0000:00:01.2");
    auto& a2 = strata::agx::global_x570_uplink_registry().for_key("0000:00:01.2");
    auto& b1 = strata::agx::global_x570_uplink_registry().for_key("0000:00:01.3");
    CHECK(&a1 == &a2 && &a1 != &b1, "Per-root-port arbiter registry isolation exact");

    std::printf("[PASS] Suite 6: opt-in env flags (default=0, clamped 1..16 MiB) & arbiter registry\n");
}

// =================================================================================================
// Suite 7: Strict-IOMMU Fail-Closed Safety Gate
// =================================================================================================
void test_strict_iommu_fail_closed() {
    auto make_info = [](int idx, const std::string& bdf, const std::string& sys_path, bool strict) {
        strata::agx::PciDeviceTopoInfo d{};
        d.stage_idx = idx;
        d.cuda_dev = idx;
        d.bdf = bdf;
        d.ancestor_bridges = strata::agx::parse_pci_bridge_ancestors(sys_path, bdf, &d.pci_domain);
        d.bridge_depth = static_cast<int>(d.ancestor_bridges.size());
        if (!d.ancestor_bridges.empty()) d.root_port_bdf = d.ancestor_bridges.front();
        d.strict_iommu = strict;
        return d;
    };

    const auto strict_rep = strata::agx::detect_asymmetric_chipset_hops({
        make_info(0, "0000:40:00.0", "/sys/devices/pci0000:00/0000:00:03.2/0000:40:00.0", true),
        make_info(1, "0000:3f:00.0", "/sys/devices/pci0000:00/0000:00:03.1/0000:3f:00.0", true),
        make_info(2, "0000:41:00.0", "/sys/devices/pci0000:00/0000:00:03.3/0000:41:00.0", true),
        make_info(3, "0000:04:00.0", "/sys/devices/pci0000:00/0000:00:01.2/0000:02:00.0/0000:03:01.0/0000:04:00.0", true),
    });
    CHECK(strict_rep.recommended_p2p_hop_mask == 0x0u,
          "Strict Linux IOMMU forces recommended_p2p_hop_mask == 0x0 (fail-closed)");
    CHECK(strict_rep.chipset_hop_mask == 0xCu,
          "Asymmetric chipset overlap scheduling still detected safely even under strict IOMMU");

    std::printf("[PASS] Suite 7: strict-IOMMU fail-closed P2P mask safety\n");
}

// =================================================================================================
// Suite 8: PartialP2pMatrix & StageHopRegistry Integration with Recommended 0x3 Mask
// =================================================================================================
void test_partial_p2p_integration() {
    auto& reg = strata::agx::global_stage_hop_registry();
    reg.reset();
    reg.register_stage(0, 0);
    reg.register_stage(10, 1);
    reg.register_stage(20, 2);
    reg.register_stage(32, 3);

    // CPU-only mask 0x3 permits {0,1,2} interior pairs and excludes chipset GPU3!
    CHECK(reg.pair_allowed_by_mask(0, 1, 0x3u), "0<->1 allowed under 0x3");
    CHECK(reg.pair_allowed_by_mask(1, 2, 0x3u), "1<->2 allowed under 0x3");
    CHECK(reg.pair_allowed_by_mask(0, 2, 0x3u), "0<->2 CPU-direct pair allowed under 0x3");
    CHECK(!reg.pair_allowed_by_mask(2, 3, 0x3u), "2<->3 chipset hop blocked under 0x3");
    CHECK(!reg.pair_allowed_by_mask(3, 0, 0x3u), "3<->0 GroupMtp chipset hop blocked under 0x3");

    set_env_var("STRATA_P2P_HOP_MASK", "0x3");
    strata::agx::reset_env_for_tests();
    bool explicit_mask = false;
    CHECK(strata::agx::p2p_hop_policy_allows(0, false, &explicit_mask) && explicit_mask, "bit 0 enabled");
    CHECK(strata::agx::p2p_hop_policy_allows(1, false, &explicit_mask) && explicit_mask, "bit 1 enabled");
    CHECK(!strata::agx::p2p_hop_policy_allows(2, true, &explicit_mask) && explicit_mask, "bit 2 host-bounce");
    CHECK(!strata::agx::p2p_hop_policy_allows(3, true, &explicit_mask) && explicit_mask, "bit 3 host-bounce");
    set_env_var("STRATA_P2P_HOP_MASK", nullptr);
    strata::agx::reset_env_for_tests();

    std::printf("[PASS] Suite 8: PartialP2pMatrix & StageHopRegistry 0x3 + asymmetric overlap harmony\n");
}

}  // namespace

int main() {
    test_sysfs_parsers_and_bw_physics();
    test_synthetic_sysfs_auto_topology();
    test_shared_pcie_switch_disambiguation();
    test_asymmetric_transfer_planner();
    test_uplink_arbiter_mutex_preemption_and_fairness();
    test_opt_in_env_flags_and_registry();
    test_strict_iommu_fail_closed();
    test_partial_p2p_integration();

    if (g_failures != 0) {
        std::fprintf(stderr, "\n[FAIL] agx_x570_asymmetric_hop_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("\n[ALL 8 SUITES PASSED] agx_x570_asymmetric_hop_test (0 failures)\n");
    return 0;
}
