// src/agx/core/layer_agx.cpp - Lane B QsaState sidecar registry & teardown (A-15/B-16).
#ifdef STRATA_AGX_EXT

#include "strata/agx/dispatch_decode.hpp"
#include "strata/agx/ext_decode.hpp"
#include "strata/core/layer.hpp"

namespace strata::agx::decode {
namespace {

SidecarRegistry<strata::core::QsaState, LayerQsaDecodeExt>& qsa_registry() {
    static SidecarRegistry<strata::core::QsaState, LayerQsaDecodeExt> reg;
    return reg;
}

}  // namespace

LayerQsaDecodeExt& layer_qsa_ext(const strata::core::QsaState* self) {
    return qsa_registry().get_or_create(self);
}

LayerQsaDecodeExt* layer_qsa_ext_if_present(const strata::core::QsaState* self) {
    return qsa_registry().find(self);
}

void on_layer_qsa_destroy(const strata::core::QsaState* self) {
    qsa_registry().erase(self);
}

void layer_qsa_release_agx(strata::core::QsaState* s) {
    if (s == nullptr) return;
    on_layer_qsa_destroy(s);
}

}  // namespace strata::agx::decode

#endif  // STRATA_AGX_EXT
