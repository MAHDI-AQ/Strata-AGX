#pragma once
// include/strata/agx/burst_edit_agx.hpp - Opt-in Gem #2 BurstEdit OpenAI `prediction` Shadow View
// (`STRATA_BURST_EDIT=1`, default=0).
//
// Seeds `SuffixDrafter` with the caller's OpenAI `prediction` token IDs separated from prompt/reply
// tokens by an out-of-vocab sentinel (`kBurstEditShadowSentinel`), strictly BEFORE the prompt tokens:
//   history = [SENTINEL, pred_0..pred_{M-1}, SENTINEL, prompt_0..prompt_{N-1}]
//   prompt_len = M + 2 + N
// Properties:
//   - Zero KV cache / prefill cost (pure host CPU suffix index, 0 B VRAM).
//   - Zero false matches across the prompt/prediction boundary (sentinel never appears in real vocab).
//   - Zero touches to `mtp_group_dist.hpp` / `mtp_agx.cpp` or `server.py`.
//   - 100% lossless verification: target model verifies every proposed token identically.

#include "strata/agx/env.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::agx {

inline constexpr size_t  kBurstEditMaxTokens      = 16384u;
inline constexpr size_t  kToolShadowMaxTokens     = 1024u;
inline constexpr int32_t kBurstEditShadowSentinel = 0x7FFFFFF0;  // 2,147,483,632 (well outside any vocab)

/// Opt-in Per-Request Tool-Schema Shadow Seeder (`STRATA_TOOL_SHADOW=1`, default=0; 0 env.hpp edits).
inline bool tool_shadow_enabled_agx() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* s = std::getenv("STRATA_TOOL_SHADOW");
        return s != nullptr && s[0] != '\0' && s[0] != '0';
    }();
    return on;
}

/// Parse comma-separated token IDs from `tool_ids=...` wire key (accepts `-1` segment breaks).
/// Caps strictly at `kToolShadowMaxTokens` (1,024). Returns false on malformed input.
inline bool parse_tool_shadow_ids_agx(const std::string& val,
                                      std::vector<int32_t>& out,
                                      size_t max_tokens = kToolShadowMaxTokens) noexcept {
    out.clear();
    if (val.empty()) return true;
    const size_t cap = std::min(max_tokens, kToolShadowMaxTokens);
    const char* p = val.c_str();
    while (*p != '\0' && out.size() < cap) {
        if (*p == '-' && p[1] == '1' && (p[2] == ',' || p[2] == '\0')) {
            out.push_back(-1);
            p += (p[2] == ',') ? 3 : 2;
            continue;
        }
        if (*p < '0' || *p > '9') {
            out.clear();
            return false;
        }
        char* ep = nullptr;
        const long long v = std::strtoll(p, &ep, 10);
        if (ep == p || v < 0 || v >= static_cast<long long>(kBurstEditShadowSentinel)) {
            out.clear();
            return false;
        }
        out.push_back(static_cast<int32_t>(v));
        if (*ep == ',') {
            p = ep + 1;
            if (*p == '\0') break;
        } else if (*ep == '\0') {
            break;
        } else {
            out.clear();
            return false;
        }
    }
    return true;
}

/// Parse comma-separated non-negative int32 token IDs from `pred_ids=...` wire key.
/// Caps strictly at `kBurstEditMaxTokens` (16,384). Returns false on malformed non-numeric input.
inline bool parse_burst_edit_pred_ids_agx(const std::string& val,
                                          std::vector<int32_t>& out,
                                          size_t max_tokens = kBurstEditMaxTokens) noexcept {
    out.clear();
    if (val.empty()) return true;
    const size_t cap = std::min(max_tokens, kBurstEditMaxTokens);
    const char* p = val.c_str();
    while (*p != '\0' && out.size() < cap) {
        if (*p < '0' || *p > '9') {
            out.clear();
            return false;
        }
        char* ep = nullptr;
        const long long v = std::strtoll(p, &ep, 10);
        if (ep == p || v < 0 || v >= static_cast<long long>(kBurstEditShadowSentinel)) {
            out.clear();
            return false;
        }
        out.push_back(static_cast<int32_t>(v));
        if (*ep == ',') {
            p = ep + 1;
            if (*p == '\0') break;
        } else if (*ep == '\0') {
            break;
        } else {
            out.clear();
            return false;
        }
    }
    return true;
}

/// Seed a `SuffixDrafter`-compatible object with `[SENTINEL, pred_ids..., SENTINEL, prompt_ids...]`
/// and set `prompt_len` to the full seeded length so trailing reply suffix queries start cleanly
/// after `prompt_ids` while hitting `pred_ids` on O(1) edit match!
/// Returns true iff `BurstEdit` shadow seeding was applied.
template <typename SuffixT, typename PromptIntT>
inline bool seed_suffix_drafter_burst_edit_agx(SuffixT& sx,
                                               const std::vector<PromptIntT>& prompt_ids,
                                               const std::vector<int32_t>& pred_ids) {
    if (!env().burst_edit || pred_ids.empty()) return false;
    const size_t n_pred = std::min(pred_ids.size(), kBurstEditMaxTokens);
    sx.reset();
    sx.append(kBurstEditShadowSentinel);
    sx.append(pred_ids.data(), n_pred);
    sx.append(kBurstEditShadowSentinel);
    if (!prompt_ids.empty()) {
        std::vector<int32_t> tmp(prompt_ids.size());
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            tmp[i] = static_cast<int32_t>(prompt_ids[i]);
        }
        sx.append(tmp.data(), tmp.size());
    }
    sx.set_prompt_len(n_pred + 2u + prompt_ids.size());
    sx.set_prediction_tokens(pred_ids.data(), n_pred);
    return true;
}

/// Thread-local stash for serial `GEN`/`BGEN`/`BGENB` `pred_ids=` parsed inside `serve_try_parse_req_key_agx`.
inline std::vector<int32_t>& burst_edit_pending_pred_ids_agx() noexcept {
    thread_local std::vector<int32_t> g_pred;
    return g_pred;
}

inline void burst_edit_clear_pending_agx() noexcept {
    burst_edit_pending_pred_ids_agx().clear();
}

/// Thread-local stash for per-request `tool_ids=` parsed inside `serve_try_parse_req_key_agx`.
inline std::vector<int32_t>& tool_shadow_pending_ids_agx() noexcept {
    thread_local std::vector<int32_t> g_tool;
    return g_tool;
}

inline void tool_shadow_clear_pending_agx() noexcept {
    tool_shadow_pending_ids_agx().clear();
}

}  // namespace strata::agx
