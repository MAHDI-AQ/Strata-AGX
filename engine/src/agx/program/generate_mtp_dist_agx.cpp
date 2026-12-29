// src/agx/program/generate_mtp_dist_agx.cpp - Distributed PLE + MTP boot coordination hooks.

#include "strata/agx/core_hooks.hpp"

namespace strata::agx {
// Boot-time distributed MTP planner & distributed PLE boot hooks live in
// src/agx/core/mtp_agx.cpp and src/agx/core/native_head_ple_agx.cpp so they are
// also linkable from unit/parity tests without pulling generate.cpp.
}  // namespace strata::agx
