#pragma once
// include/strata/agx/sm86_green_ctx.hpp - Opt-in Separate-Graph CUDA Green Context SM Partitioner.
//
// Opt-in via STRATA_SM86_GREEN_CTX (default "" / "0" = OFF; e.g. "70,12" on 82-SM sm_86 GA102,
// "96,32" or "112,16" on 128-SM sm_89 AD102, or "auto").
//
// #385732 Safety Contract:
//   - Strictly creates TWO independent Green Contexts (primary + auxiliary) with separate
//     CU_STREAM_NON_BLOCKING streams so separate CUDA Graphs can be captured and replayed
//     per Green Context with ZERO cross-Green-Context graph edges.
//   - Synchronization between primary and auxiliary streams happens strictly OUTSIDE graph capture.
//   - Uses dynamic driver API lookup (libcuda.so.1 / nvcuda.dll) so builds and older/WDDM drivers
//     without Green Context support degrade cleanly to primary context with zero CUDA error leaks.

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::agx {

struct Sm86GreenCtxInput {
    const char* spec = nullptr;     // e.g. "70,12", "96,32", "112,16", "auto", or ""/"0"
    int total_sms = 0;              // Device SM count (e.g. 82 on RTX 3090, 128 on RTX 4090)
    int cc_major = 0;               // Compute capability major (>= 8 required)
    int cc_minor = 0;               // Compute capability minor
    int min_sm_partition = 0;       // Optional driver-reported minSmPartitionSize (0 = derive from arch)
    int cosched_align = 0;          // Optional driver-reported smCoscheduledAlignment (0 = derive from arch)
};

struct Sm86GreenCtxPlan {
    bool enabled = false;
    bool rounded = false;
    int primary_sms = 0;
    int secondary_sms = 0;
    int remainder_sms = 0;
    int min_sm_partition = 0;
    int cosched_align = 0;
    const char* reason = "off";
};

/// Pure CPU-testable planner for Ampere sm_86 (min=4, align=2) and Ada/Hopper sm_89+ (min=8, align=8).
inline Sm86GreenCtxPlan plan_sm86_green_ctx_split(const Sm86GreenCtxInput& in) noexcept {
    Sm86GreenCtxPlan out{};
    if (in.spec == nullptr || in.spec[0] == '\0') {
        out.reason = "off";
        return out;
    }

    // Trim leading whitespace
    const char* s = in.spec;
    while (*s == ' ' || *s == '\t') ++s;
    if (*s == '\0' ||
        (s[0] == '0' && (s[1] == '\0' || s[1] == ' ')) ||
        std::strcmp(s, "off") == 0 || std::strcmp(s, "OFF") == 0 ||
        std::strcmp(s, "false") == 0 || std::strcmp(s, "FALSE") == 0) {
        out.reason = "off";
        return out;
    }

    if (in.cc_major < 8) {
        out.reason = "arch_lt_sm80";
        return out;
    }
    if (in.total_sms <= 0) {
        out.reason = "invalid_total_sms";
        return out;
    }

    // Derive architecture defaults when caller did not supply driver-queried granularity.
    const bool is_ada_or_newer = (in.cc_major > 8) || (in.cc_major == 8 && in.cc_minor >= 9);
    const int min_part = (in.min_sm_partition > 0) ? in.min_sm_partition : (is_ada_or_newer ? 8 : 4);
    const int align = (in.cosched_align > 0) ? in.cosched_align : (is_ada_or_newer ? 8 : 2);
    out.min_sm_partition = min_part;
    out.cosched_align = align;

    auto align_down = [align](int v) noexcept -> int {
        return (v > 0 && align > 1) ? ((v / align) * align) : v;
    };

    int req_p = 0;
    int req_s = 0;
    if (std::strcmp(s, "auto") == 0 || std::strcmp(s, "AUTO") == 0) {
        if (in.cc_major == 8 && in.cc_minor == 6 && in.total_sms == 82) {
            req_p = 70;
            req_s = 12;
        } else if (in.cc_major == 8 && in.cc_minor == 9 && in.total_sms == 128) {
            req_p = 112;
            req_s = 16;
        } else {
            req_s = align_down(in.total_sms / 8);
            if (req_s < min_part) req_s = min_part;
            req_p = align_down(in.total_sms - req_s);
        }
    } else {
        char* end1 = nullptr;
        const long v1 = std::strtol(s, &end1, 10);
        if (end1 == s || v1 <= 0) {
            out.reason = "parse_error";
            return out;
        }
        while (*end1 == ' ' || *end1 == '\t') ++end1;
        if (*end1 != ',' && *end1 != ':' && *end1 != '+') {
            out.reason = "parse_error";
            return out;
        }
        const char* s2 = end1 + 1;
        char* end2 = nullptr;
        const long v2 = std::strtol(s2, &end2, 10);
        if (end2 == s2 || v2 <= 0) {
            out.reason = "parse_error";
            return out;
        }
        while (*end2 == ' ' || *end2 == '\t') ++end2;
        if (*end2 != '\0') {
            out.reason = "parse_error";
            return out;
        }
        if (v1 > 100000 || v2 > 100000) {
            out.reason = "overflow";
            return out;
        }
        req_p = static_cast<int>(v1);
        req_s = static_cast<int>(v2);
    }

    if (req_p + req_s > in.total_sms) {
        out.reason = "exceeds_total_sms";
        return out;
    }

    const int ap = align_down(req_p);
    const int as = align_down(req_s);
    out.rounded = (ap != req_p) || (as != req_s);

    if (ap < min_part || as < min_part) {
        out.reason = "below_min_sm_partition";
        return out;
    }
    if (ap + as > in.total_sms) {
        out.reason = "exceeds_total_sms";
        return out;
    }

    out.enabled = true;
    out.primary_sms = ap;
    out.secondary_sms = as;
    out.remainder_sms = in.total_sms - ap - as;
    out.reason = "ok";
    return out;
}

/// Runtime RAII holder for two disjoint CUDA Green Contexts + separate non-blocking streams.
/// Strictly adheres to #385732: capture separate CUDA Graphs on `primary_stream()` and `aux_stream()`
/// with zero cross-Green-Context graph edges, and synchronize only outside graph capture.
class Sm86GreenCtxPair {
public:
    Sm86GreenCtxPair() noexcept = default;
    ~Sm86GreenCtxPair() noexcept;

    Sm86GreenCtxPair(const Sm86GreenCtxPair&) = delete;
    Sm86GreenCtxPair& operator=(const Sm86GreenCtxPair&) = delete;
    Sm86GreenCtxPair(Sm86GreenCtxPair&& other) noexcept;
    Sm86GreenCtxPair& operator=(Sm86GreenCtxPair&& other) noexcept;

    /// Probe & partition `device` according to `spec_override` (or `STRATA_SM86_GREEN_CTX` if null).
    /// Returns false with zero leaked CUDA errors when OFF, invalid, or unsupported by driver/WDDM.
    bool init(int device, const char* spec_override = nullptr) noexcept;

    /// Cleanly destroy streams and Green Contexts (quiescent; never invokes device reset).
    void reset() noexcept;

    /// Synchronize both Green Context streams strictly OUTSIDE active CUDA Graph capture.
    bool sync_outside_capture() const noexcept;

    bool active() const noexcept { return active_; }
    int device() const noexcept { return device_; }
    int primary_sms() const noexcept { return primary_sms_; }
    int aux_sms() const noexcept { return aux_sms_; }
    void* primary_stream() const noexcept { return primary_stream_; }
    void* aux_stream() const noexcept { return aux_stream_; }
    const char* status_reason() const noexcept { return status_reason_; }

private:
    bool active_ = false;
    int device_ = -1;
    int primary_sms_ = 0;
    int aux_sms_ = 0;
    void* primary_gctx_ = nullptr;
    void* aux_gctx_ = nullptr;
    void* primary_stream_ = nullptr;
    void* aux_stream_ = nullptr;
    const char* status_reason_ = "uninitialized";
};

}  // namespace strata::agx
