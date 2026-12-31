# libstrix (asf0), MIT

The workgroup barrier with the explicit LDS wait in `engine/src/prefill/moe_fused_iq.cu` (the gfx1151 fused prompt experts)
and `engine/src/prefill/moe_pp890.cuh` takes the idea and the wording of `barrier()` from libstrix by asf0
(https://github.com/asf0/libstrix).

Copyright (c) asf0 and the libstrix contributors. Upstream Strata commit `5322f1c2b` recorded this reference under the MIT
License; the full MIT license text is in `LICENSE` beside this file.

> **Upstream License Verification Note:** Upstream `asf0/libstrix` currently carries `GPL-3.0-only` for its main repository
> (with `Apache-2.0` exceptions for specific upstream-derived components). Only the workgroup LDS barrier idea/wording is
> referenced here (no `libstrix` source files are vendored). Verify current upstream license terms before copying or adapting
> additional code from `asf0/libstrix`.
