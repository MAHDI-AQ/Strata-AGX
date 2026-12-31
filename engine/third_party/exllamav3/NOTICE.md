# exllamav3 (turboderp), MIT

The EXL3 quantized-weight kernels and declarations ported into Strata via Project Maya follow the format, codebooks,
trellis window arithmetic, and CPU expert kernel design of `exllamav3`
(https://github.com/turboderp-org/exllamav3, MIT License):

- `engine/include/strata/dsv41/exl3.hpp`
- `engine/include/strata/dsv41/exl3_cpu.hpp`
- `engine/src/dsv41/vendor/exl3.cu` (`exllamav3_ext/quant/codebook.cuh`, `exl3_dq.cuh`, `hadamard_inner.cuh`, small-m GEMV/GEMM)
- `engine/src/dsv41/vendor/exl3_cpu.cpp` (`exllamav3_ext/cpu/moe_mul1.cpp`, AVX-512 BW and AVX2 tiers)
- `engine/src/dsv41/vendor/exl3_legacy.cu` (pre-`sm_80` decode fallback)

Copyright (c) 2025 Turboderp.
MIT License; the full license text is in `LICENSE` beside this file. This notice stays with the code that references it.
