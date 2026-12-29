#pragma once
// include/strata/agx/hooks.hpp - Zero-overhead minimal seam macros for Strata-AGX sidecars.
//
// Every upstream edit uses <= 1-5 line hooks guarded by STRATA_AGX_EXT (defined strictly on
// q4_lite native CUDA builds). On flash_next, glimmer, dsv41, nemochonk, HIP, Metal, SYCL,
// and CPU-only builds, all macros expand to empty/no-op with zero symbol diff.

#ifdef STRATA_AGX_EXT

#define STRATA_AGX_HOOK(stmt)             do { stmt; } while (0)
#define STRATA_AGX_TRY_RETURN(cond)       do { if (cond) return; } while (0)
#define STRATA_AGX_TRY_RETURN_VAL(c, val) do { if (c) return (val); } while (0)
#define STRATA_AGX_IF(cond)               (cond)
#define STRATA_AGX_OR(expr, fallback)     (expr)
#define STRATA_AGX_FIELD(decl)            decl

#else

#define STRATA_AGX_HOOK(stmt)             ((void) 0)
#define STRATA_AGX_TRY_RETURN(cond)       ((void) 0)
#define STRATA_AGX_TRY_RETURN_VAL(c, val) ((void) 0)
#define STRATA_AGX_IF(cond)               (false)
#define STRATA_AGX_OR(expr, fallback)     (fallback)
#define STRATA_AGX_FIELD(decl)

#endif
