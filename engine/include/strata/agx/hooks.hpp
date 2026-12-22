// include/strata/agx/hooks.hpp - Zero-overhead sidecar hook macros for Strata-AGX.
//
// Upstream files call AGX extensions only via 1-line tagged macros (`// AGX-HOOK:<id>`).
// When STRATA_AGX_EXT is undefined (e.g., default `flash_next` geometry), both macros expand
// to nothing, guaranteeing 0-byte / 0-symbol diff on non-q4_lite builds.
#pragma once

#ifdef STRATA_AGX_EXT

#define STRATA_AGX_HOOK(stmt) \
    do {                      \
        stmt;                 \
    } while (0)

#define STRATA_AGX_TRY_RETURN(call, ...) \
    do {                                 \
        if (call) return __VA_ARGS__;    \
    } while (0)

#else

#define STRATA_AGX_HOOK(stmt) ((void) 0)
#define STRATA_AGX_TRY_RETURN(call, ...) ((void) 0)

#endif
