// CPU-only overload guard for single-session vs per-stage conversation snapshot operations.
#pragma once

#include "strata/core/conversation_cache.hpp"

#include <string>

namespace strata::core {

/// Single-session reference overloads (`const QsaState& draft`, `single_session_form = true`) reject
/// multi-stage `--layer-split` root images (`!image.stage_images.empty()`), whereas per-stage pointer
/// overloads (`const QsaState* draft`, `single_session_form = false`) allow Stage 0's root image.
inline bool conversation_stage_split_allowed(const SavedConversation& image, bool single_session_form,
                                             std::string& error) {
    if (single_session_form && !image.stage_images.empty()) {
        error = "conversation snapshot: a layer split's image restored as a single session";
        return false;
    }
    return true;
}

}  // namespace strata::core
