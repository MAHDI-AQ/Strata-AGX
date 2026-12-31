#pragma once
// include/strata/agx/ccd_affinity_agx.hpp - Opt-in Host Pump CCD0 CPU Affinity Pinning
// (`STRATA_HOST_CCD0_PIN=1` / `STRATA_HOST_CPU_PIN=<list>`, default OFF).
//
// Zero `env.hpp` edits: uses inline static env helpers, default OFF (0).
// On dual-CCD CPUs (e.g. 16C/32T with two 8-core L3 domains), pins the `--serve` host pump thread
// to CCD0 (or an explicit CPU list), strictly intersected with the process's cgroup/taskset mask,
// eliminating cross-CCD Infinity Fabric L3/futex bounce jitter under 24-slot batched decode.

#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/home_cpus.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

namespace strata::agx {

inline bool host_ccd0_pin_enabled_agx() noexcept {
    const char* v = std::getenv("STRATA_HOST_CCD0_PIN");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline std::string host_cpu_pin_spec_agx() {
    const char* v = std::getenv("STRATA_HOST_CPU_PIN");
    return (v != nullptr && v[0] != '\0') ? std::string(v) : std::string{};
}

/// Pure testable filter: intersect a desired CPU list (e.g. CCD0 L3 shared_cpu_list or explicit spec)
/// with the process's currently allowed CPUs, preserving ascending order and removing duplicates.
inline std::vector<int> resolve_host_pin_cpus_agx(const std::vector<int>& desired,
                                                  const std::vector<int>& allowed) {
    std::vector<int> out;
    if (desired.empty() || allowed.empty()) return out;
    for (int c : desired) {
        if (c < 0) continue;
        if (std::find(allowed.begin(), allowed.end(), c) != allowed.end()) {
            out.push_back(c);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

/// Pure testable parser for Linux sysfs `shared_cpu_list` text (e.g. "0-7,16-23\n") trimmed and
/// intersected with `allowed` CPUs. Returns empty vector on parse error or empty intersection.
inline std::vector<int> parse_ccd0_sysfs_list_agx(const std::string& sysfs_text,
                                                  const std::vector<int>& allowed) {
    std::string trimmed = sysfs_text;
    while (!trimmed.empty() &&
           (trimmed.back() == '\n' || trimmed.back() == '\r' ||
            trimmed.back() == ' ' || trimmed.back() == '\t')) {
        trimmed.pop_back();
    }
    size_t start = 0;
    while (start < trimmed.size() && (trimmed[start] == ' ' || trimmed[start] == '\t')) ++start;
    trimmed = trimmed.substr(start);
    std::vector<int> parsed;
    if (!strata::aux_cpus::parse_cpu_list(trimmed, parsed)) return {};
    return resolve_host_pin_cpus_agx(parsed, allowed);
}

/// Apply opt-in host pump thread CCD0 / explicit CPU pinning on Linux.
/// Strictly no-op when both `STRATA_HOST_CCD0_PIN` and `STRATA_HOST_CPU_PIN` are unset/0.
/// Returns true iff affinity was successfully applied.
inline bool apply_serve_host_ccd0_pin_agx() noexcept {
    const std::string explicit_spec = host_cpu_pin_spec_agx();
    const bool ccd0_want = host_ccd0_pin_enabled_agx();
    if (!ccd0_want && explicit_spec.empty()) return false;

#if defined(__linux__)
    cpu_set_t cur_mask;
    CPU_ZERO(&cur_mask);
    if (sched_getaffinity(0, sizeof cur_mask, &cur_mask) != 0) return false;
    std::vector<int> allowed;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &cur_mask)) allowed.push_back(c);
    }
    if (allowed.empty()) return false;

    std::vector<int> target;
    if (!explicit_spec.empty()) {
        std::vector<int> parsed;
        if (strata::aux_cpus::parse_cpu_list(explicit_spec, parsed)) {
            target = resolve_host_pin_cpus_agx(parsed, allowed);
        }
    } else {
        // Probe sysfs L3 shared_cpu_list of the lowest allowed CPU (CCD0 on dual-CCD CPUs).
        const int base_cpu = allowed.front();
        const std::string path =
            "/sys/devices/system/cpu/cpu" + std::to_string(base_cpu) + "/cache/index3/shared_cpu_list";
        std::ifstream f(path);
        if (f) {
            std::string line;
            std::getline(f, line);
            target = parse_ccd0_sysfs_list_agx(line, allowed);
        }
        // Fallback if sysfs L3 cache topology is hidden (containers/virtualized): first half of allowed CPUs.
        if (target.empty() && allowed.size() >= 4u) {
            target.assign(allowed.begin(), allowed.begin() + static_cast<std::ptrdiff_t>(allowed.size() / 2u));
        }
        // Guard auto CCD0 path against degenerate masks (e.g. {0} from narrow taskset/host-core).
        if (target.size() < 4u) return false;
    }
    if (target.empty()) return false;

    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : target) {
        if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
    }
    if (sched_setaffinity(0, sizeof set, &set) != 0) return false;
    strata::platform::set_home_cpus(target);
    std::fprintf(stderr, "strata-agx: host pump pinned to %zu CCD0/host CPU(s) (first=%d, last=%d)\n",
                 target.size(), target.front(), target.back());
    return true;
#else
    return false;
#endif
}

}  // namespace strata::agx
