# gufo (gufo contributors), MIT

Strata adapts routed-expert GEMM kernels for gfx11 from gufo (https://github.com/gufo-org/gufo), MIT License:

- `engine/src/prefill/moe_f16_kq.cu` and `engine/src/prefill/moe_f16_common.cuh`: gufo `97b8645f`,
  `src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp` (`RoutedF16GEMMKernel` and its helpers).
- `engine/src/prefill/moe_p1a.cu` (the prompt experts behind `STRATA_PF_P1A`, gfx1151): gufo
  `07e1191f36885c144b34566aac8eaa9777d8fa78`, the same file (`RoutedPairF16Kernel`, `RoutedDownF16Kernel` and their helpers).
- See also `engine/src/glimmer/hip/LICENSE.gufo` for the upstream copyright notice bundled with Glimmer HIP sources.

Copyright (c) 2026 Francesco Moca and the gufo contributors. The full MIT license text is in `LICENSE` beside this file
and in each adapted source file; this notice stays with the code that uses it.
