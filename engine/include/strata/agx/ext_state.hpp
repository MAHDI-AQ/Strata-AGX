// include/strata/agx/ext_state.hpp - Opaque extension state structs for the 7 core engine classes.
//
// Each core upstream class holds a single `#ifdef STRATA_AGX_EXT` opaque pointer (`agx_`) instead
// of scattering AGX member fields across upstream headers. Lanes A/B/C populate these structs in
// subsequent phases without adding any new fields to upstream headers.
#pragma once

#include <cstdint>

namespace strata::agx {

struct VerifierExt {
    uint64_t reserved = 0;
};

struct MtpExt {
    uint64_t reserved = 0;
};

struct PrefillExt {
    uint64_t reserved = 0;
};

struct ConvCacheExt {
    uint64_t reserved = 0;
};

struct SharedKvExt {
    uint64_t reserved = 0;
};

struct SessionExt {
    uint64_t reserved = 0;
};

struct LayerQsaExt {
    uint64_t reserved = 0;
};

}  // namespace strata::agx
