#include "strata/prefill/prefill.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

int main() {
    using strata::prefill::Prefill;
    Prefill p0, p1;
    p0.set_stage(0, 1, &p1);
    bool stage0_called = false;
    bool stage1_called = false;
    bool chunk_called = false;
    p0.on_stage_chunk = [&](int64_t, std::string&) { stage0_called = true; return true; };
    p1.on_stage_chunk = [&](int64_t, std::string&) { stage1_called = true; return true; };
    p1.on_chunk = [&](const float*, int64_t, int64_t, std::string&) { chunk_called = true; return true; };

    const int64_t toks[4] = {1, 2, 3, 4};
    Prefill::Seg seg;
    seg.tokens = toks;
    seg.n = 4;
    seg.pos0 = 0;
    std::vector<Prefill::Seg> segs{seg};
    std::vector<bool> ok_out;
    std::string err;
    const bool ok = p0.run_batch_slots(segs, ok_out, err);
    assert(!ok);
    assert(!stage0_called && !stage1_called && !chunk_called);
    assert(p0.on_stage_chunk != nullptr);
    assert(p1.on_stage_chunk != nullptr);
    assert(p1.on_chunk != nullptr);
    std::puts("p0_batch_guard_test: PASS");
    return 0;
}
