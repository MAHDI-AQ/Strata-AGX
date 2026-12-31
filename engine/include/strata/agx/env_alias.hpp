#pragma once
// include/strata/agx/env_alias.hpp - Centralized 1-release dual-read env alias helper.
//
// Enforces the Strata-AGX zero-breakage flag naming contract:
//   1. Canonical `STRATA_*` env name ALWAYS takes precedence when set and non-empty
//      (including explicit "0" / "false" / "off" to disable a feature).
//   2. Legacy `STRATA_*` alias(es) are consulted strictly as fallbacks when canonical is
//      unset or empty, emitting a single process-wide deprecation notice per alias pair.
//   3. Wrapping literals with `env_var("STRATA_...")` lets static settings scanners
//      discover both canonical and legacy names automatically with zero upstream edits.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_set>

namespace strata::agx {

struct EnvVar {
    const char* name = nullptr;
    const char* value = nullptr;
};

/// Read a raw process environment variable together with its literal name.
inline EnvVar env_var(const char* name) noexcept {
    return EnvVar{name, (name != nullptr) ? std::getenv(name) : nullptr};
}

namespace detail {

inline std::mutex& env_alias_warn_mu() noexcept {
    static std::mutex mu;
    return mu;
}

inline std::unordered_set<std::string>& env_alias_warned_set() noexcept {
    static std::unordered_set<std::string> warned;
    return warned;
}

inline std::atomic<uint64_t>& env_alias_warn_counter() noexcept {
    static std::atomic<uint64_t> counter{0};
    return counter;
}

inline bool env_nonempty(const char* v) noexcept {
    return v != nullptr && v[0] != '\0';
}

inline void note_deprecated_env_alias(const char* legacy_name, const char* canonical_name) noexcept {
    if (!env_nonempty(legacy_name) || !env_nonempty(canonical_name)) return;
    bool emit = false;
    {
        std::lock_guard<std::mutex> lk(env_alias_warn_mu());
        std::string key;
        key.reserve(std::strlen(legacy_name) + std::strlen(canonical_name) + 2u);
        key.append(legacy_name);
        key.push_back('>');
        key.append(canonical_name);
        emit = env_alias_warned_set().insert(std::move(key)).second;
    }
    if (emit) {
        env_alias_warn_counter().fetch_add(1u, std::memory_order_relaxed);
        std::fprintf(stderr,
                     "[strata-agx] deprecated env: %s -> use %s (1-release compatibility alias)\n",
                     legacy_name, canonical_name);
    }
}

inline bool parse_bool_str(const char* v, bool def) noexcept {
    if (!env_nonempty(v)) return def;
    if (v[1] == '\0') {
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        if (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') return true;
        return def;
    }
    if (std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0 ||
        std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0 ||
        std::strcmp(v, "no") == 0 || std::strcmp(v, "NO") == 0) {
        return false;
    }
    if (std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 ||
        std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0 ||
        std::strcmp(v, "yes") == 0 || std::strcmp(v, "YES") == 0) {
        return true;
    }
    return def;
}

inline int64_t parse_i64_str(const char* v, int64_t def, int base = 10) noexcept {
    if (!env_nonempty(v)) return def;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, base);
    if (end == v) return def;
    return static_cast<int64_t>(parsed);
}

inline int parse_mode_str(const char* v, int lo, int hi) noexcept {
    if (!env_nonempty(v)) return 0;
    if (v[1] == '\0') {
        if (v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') return std::clamp(1, lo, hi);
        if (v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return 0;
    }
    if (std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 ||
        std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0 ||
        std::strcmp(v, "yes") == 0 || std::strcmp(v, "YES") == 0) {
        return std::clamp(1, lo, hi);
    }
    if (std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0 ||
        std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0 ||
        std::strcmp(v, "no") == 0 || std::strcmp(v, "NO") == 0) {
        return 0;
    }
    const int64_t parsed = parse_i64_str(v, 0, 10);
    return static_cast<int>(std::clamp<int64_t>(parsed, lo, hi));
}

}  // namespace detail

/// Test hook: number of distinct deprecation notices emitted since last reset.
inline uint64_t env_alias_warning_count_for_tests() noexcept {
    return detail::env_alias_warn_counter().load(std::memory_order_relaxed);
}

/// Test hook: clear one-shot deprecation notice dedup state and counter.
inline void reset_env_alias_warnings_for_tests() noexcept {
    std::lock_guard<std::mutex> lk(detail::env_alias_warn_mu());
    detail::env_alias_warned_set().clear();
    detail::env_alias_warn_counter().store(0u, std::memory_order_relaxed);
}

/// Resolve raw value with strict canonical-first precedence; emits 1-shot notice on legacy fallback.
inline const char* resolve_env_alias(EnvVar canonical, EnvVar legacy) noexcept {
    if (detail::env_nonempty(canonical.value)) {
        return canonical.value;
    }
    if (detail::env_nonempty(legacy.value)) {
        detail::note_deprecated_env_alias(legacy.name, canonical.name);
        return legacy.value;
    }
    return nullptr;
}

/// Resolve raw value across canonical + 2 legacy fallbacks (ordered canonical -> legacy1 -> legacy2).
inline const char* resolve_env_alias3(EnvVar canonical, EnvVar legacy1, EnvVar legacy2) noexcept {
    if (detail::env_nonempty(canonical.value)) {
        return canonical.value;
    }
    if (detail::env_nonempty(legacy1.value)) {
        detail::note_deprecated_env_alias(legacy1.name, canonical.name);
        return legacy1.value;
    }
    if (detail::env_nonempty(legacy2.value)) {
        detail::note_deprecated_env_alias(legacy2.name, canonical.name);
        return legacy2.value;
    }
    return nullptr;
}

inline const char* env_alias_str(EnvVar canonical, EnvVar legacy, const char* def = nullptr) noexcept {
    const char* v = resolve_env_alias(canonical, legacy);
    return detail::env_nonempty(v) ? v : def;
}

inline bool env_alias_bool(EnvVar canonical, EnvVar legacy, bool def = false) noexcept {
    const char* v = resolve_env_alias(canonical, legacy);
    return detail::parse_bool_str(v, def);
}

inline bool env_alias_bool3(EnvVar canonical, EnvVar legacy1, EnvVar legacy2, bool def = false) noexcept {
    const char* v = resolve_env_alias3(canonical, legacy1, legacy2);
    return detail::parse_bool_str(v, def);
}

inline int env_alias_int(EnvVar canonical, EnvVar legacy, int def = 0) noexcept {
    const char* v = resolve_env_alias(canonical, legacy);
    if (!detail::env_nonempty(v)) return def;
    return std::atoi(v);
}

inline int64_t env_alias_i64(EnvVar canonical, EnvVar legacy, int64_t def = 0, int base = 10) noexcept {
    const char* v = resolve_env_alias(canonical, legacy);
    return detail::parse_i64_str(v, def, base);
}

inline int64_t env_alias_i64_3(EnvVar canonical, EnvVar legacy1, EnvVar legacy2,
                               int64_t def = 0, int base = 10) noexcept {
    const char* v = resolve_env_alias3(canonical, legacy1, legacy2);
    return detail::parse_i64_str(v, def, base);
}

inline uint64_t env_alias_u64(EnvVar canonical, EnvVar legacy, uint64_t def = 0) noexcept {
    const char* v = resolve_env_alias(canonical, legacy);
    if (!detail::env_nonempty(v)) return def;
    const long long x = std::atoll(v);
    return (x > 0) ? static_cast<uint64_t>(x) : 0ull;
}

inline int env_alias_mode(EnvVar canonical, EnvVar legacy, int lo, int hi) noexcept {
    const char* v = resolve_env_alias(canonical, legacy);
    return detail::parse_mode_str(v, lo, hi);
}

inline double env_alias_double(EnvVar canonical, EnvVar legacy, double def = 0.0) noexcept {
    const char* v = resolve_env_alias(canonical, legacy);
    if (!detail::env_nonempty(v)) return def;
    char* end = nullptr;
    const double d = std::strtod(v, &end);
    return (end != v && std::isfinite(d)) ? d : def;
}

}  // namespace strata::agx
