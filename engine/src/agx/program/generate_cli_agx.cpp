// src/agx/program/generate_cli_agx.cpp - CLI `--lora FILE[:SCALE]` & per-request `lora_scale=<float>`.

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/burst_edit_agx.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/lora_runtime.hpp"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::agx {

AgxCliState& cli_state() noexcept {
    static AgxCliState s;
    return s;
}

bool cli_try_parse_arg_agx(const std::string& arg, int& i, int argc, char** argv, std::string& err) {
    if (arg == "--lora") {
        if (i + 1 >= argc) {
            err = "strata generate: --lora requires FILE[:SCALE]";
            return true;
        }
        cli_state().lora_spec = argv[++i];
        return true;
    }
    return false;
}

bool cli_boot_load_lora_agx(const strata::core::ModelGeometry& g, std::string& err) {
    auto& st = cli_state();
    if (st.lora_spec.empty()) return true;
    std::string summary;
    if (!LoraRuntime::instance().load(st.lora_spec, g, summary, err)) return false;
    st.lora_loaded = true;
    st.default_lora_scale = LoraRuntime::instance().default_scale();
    std::fprintf(stderr, "strata-agx lora: loaded %s (%s)\n", st.lora_spec.c_str(), summary.c_str());
    return true;
}

bool cli_verify_lora_coverage_agx(std::string& err) {
    if (!LoraRuntime::instance().loaded()) return true;
    int covered = 0, total = 0;
    std::string report;
    const bool ok = LoraRuntime::instance().verify_full_coverage(covered, total, report);
    std::fprintf(stderr, "strata-agx %s\n", report.c_str());
    if (!ok) {
        err = report;
        return false;
    }
    return true;
}

bool serve_try_parse_req_key_agx(const std::string& key, const std::string& val_str,
                                 bool& has_lora_scale, float& req_lora_scale) noexcept {
    if (key == "pred_ids") {
        if (env().burst_edit) {
            (void) parse_burst_edit_pred_ids_agx(val_str, burst_edit_pending_pred_ids_agx());
        } else {
            burst_edit_clear_pending_agx();
        }
        return true;
    }
    if (key == "tool_ids") {
        if (tool_shadow_enabled_agx()) {
            (void) parse_tool_shadow_ids_agx(val_str, tool_shadow_pending_ids_agx());
        } else {
            tool_shadow_clear_pending_agx();
        }
        return true;
    }
    if (key != "lora_scale") return false;
    char* endp = nullptr;
    const float v = std::strtof(val_str.c_str(), &endp);
    if (endp != val_str.c_str() && *endp == '\0' && std::isfinite(v)) {
        has_lora_scale = true;
        req_lora_scale = v;
    }
    return true;
}

namespace {

float resolve_default_vision_lora_scale_env(float default_scale) noexcept {
    const char* raw_scale = std::getenv("STRATA_VISION_LORA_SCALE");
    if (raw_scale != nullptr && raw_scale[0] != '\0') {
        char* endp = nullptr;
        const float v = std::strtof(raw_scale, &endp);
        if (endp != raw_scale && *endp == '\0' && std::isfinite(v) && v >= 0.0f) {
            return v;
        }
    }
    const char* mode = std::getenv("STRATA_VISION_ZERO_DRAIN_LORA");
    if (mode != nullptr && mode[0] != '\0') {
        std::string m(mode);
        for (char& c : m) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (m == "keep_lora") {
            return default_scale;
        }
    }
    return 0.0f;
}

}  // namespace

void serve_apply_req_lora_scale_agx(bool has_override, float req_lora_scale, bool is_vision_req) noexcept {
    auto& rt = LoraRuntime::instance();
    if (!rt.loaded()) return;
    if (has_override) {
        rt.set_request_scale(req_lora_scale);
    } else if (is_vision_req) {
        // Automatic engine-side safety net: defaults to 0.0 unless opt-in
        // STRATA_VISION_LORA_SCALE / STRATA_VISION_ZERO_DRAIN_LORA=keep_lora is configured.
        rt.set_request_scale(resolve_default_vision_lora_scale_env(rt.default_scale()));
    } else {
        rt.reset_request_scale();
    }
}

ScopedLoraScaleGuard::ScopedLoraScaleGuard(bool has_override, float req_lora_scale, bool is_vision_req) noexcept {
    auto& rt = LoraRuntime::instance();
    if (!rt.loaded()) return;
    saved_scale = rt.request_scale();
    serve_apply_req_lora_scale_agx(has_override, req_lora_scale, is_vision_req);
    needs_restore = std::fabs(rt.request_scale() - saved_scale) > 1e-6f;
}

ScopedLoraScaleGuard::~ScopedLoraScaleGuard() noexcept {
    if (needs_restore && LoraRuntime::instance().loaded()) {
        LoraRuntime::instance().set_request_scale(saved_scale);
    }
}

ScopedLoraDefaultPause::ScopedLoraDefaultPause() noexcept {
    auto& rt = LoraRuntime::instance();
    if (!rt.loaded()) return;
    const float cur = rt.request_scale();
    if (std::fabs(cur - rt.default_scale()) <= 1e-6f) return;
    saved_scale = cur;
    paused = true;
    rt.reset_request_scale();
}

ScopedLoraDefaultPause::~ScopedLoraDefaultPause() noexcept {
    if (paused && LoraRuntime::instance().loaded()) {
        LoraRuntime::instance().set_request_scale(saved_scale);
    }
}

uint64_t serve_lora_kv_key_mix_agx() noexcept {
    return LoraRuntime::instance().kv_cache_key_mix();
}

bool serve_try_load_vision_shm_agx(VisionShmRequestLease& lease,
                                   const std::string& emb_path,
                                   int64_t n_embd,
                                   const std::vector<int64_t>& ids,
                                   int64_t image_pad_id,
                                   int64_t mrope_cells,
                                   const std::vector<uint64_t>& req_img_keys,
                                   std::vector<int32_t>& mrope_host,
                                   std::vector<const float*>& row_ptr,
                                   std::vector<strata::core::ConversationImageKey>& req_imgs,
                                   std::string& ve) noexcept {
    return vision_shm_load_request_agx(
        lease, emb_path, n_embd, ids, image_pad_id, mrope_cells,
        req_img_keys, mrope_host, row_ptr, req_imgs, ve);
}

}  // namespace strata::agx
