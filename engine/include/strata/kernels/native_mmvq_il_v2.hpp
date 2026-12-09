#pragma once

namespace strata::kernels {

void native_mmvq_il_v2_mode(int mode);
void native_mmvq_il_v2_tune(int rows);
void native_mmvq_il_v2_pf(int pf);
bool native_mmvq_il_v2_enabled();
void native_mmvq_il_v2_dispatch(int type, const void* weights, const void* x_q8_1, const void* x_il,
                                float* y, int n_in, int n_out, int ncols, void* stream);

}  // namespace strata::kernels
