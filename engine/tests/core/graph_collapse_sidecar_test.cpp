// engine/tests/core/graph_collapse_sidecar_test.cpp - CPU unit test for graph_collapse.hpp & env_decode flags.
#include "strata/agx/core/graph_collapse.hpp"
#include "strata/agx/env_decode.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

}  // namespace

int main() {
    using namespace strata::agx::decode;
    using namespace strata::agx::decode_env;

    // BGG=1 tiering (matches batch_group_graphs_ckpt_test.cpp)
    check(batch_s_tier(1, 4, true) == 1, "bgg tier(1,4)==1");
    check(batch_s_tier(2, 4, true) == 2, "bgg tier(2,4)==2");
    check(batch_s_tier(3, 4, true) == 3, "bgg tier(3,4)==3");
    check(batch_s_tier(4, 4, true) == 4, "bgg tier(4,4)==4");
    check(batch_s_tier(5, 4, true) == 5, "bgg tier(5,4)==5");
    check(batch_s_tier(6, 4, true) == 8, "bgg tier(6,4)==8");
    check(batch_s_tier(9, 4, true) == 12, "bgg tier(9,4)==12");
    check(batch_s_tier(13, 4, true) == 16, "bgg tier(13,4)==16");
    check(batch_s_tier(17, 4, true) == 24, "bgg tier(17,4)==24");
    check(batch_s_tier(25, 4, true) == 32, "bgg tier(25,4)==32");
    check(batch_s_tier(33, 4, true) == 33, "bgg tier(33,4)==33");
    check(batch_s_tier(33, 8, true) == 48, "bgg tier(33,8)==48");
    check(batch_s_tier(49, 8, true) == 64, "bgg tier(49,8)==64");

    // Legacy tiering (BGG=0)
    check(batch_s_tier(1, 4, false) == 1, "legacy tier(1)==1");
    check(batch_s_tier(3, 4, false) == 4, "legacy tier(3)==4");
    check(batch_s_tier(6, 4, false) == 8, "legacy tier(6)==8");
    check(batch_s_tier(12, 4, false) == 16, "legacy tier(12)==16");
    check(batch_s_tier(20, 4, false) == 20, "legacy tier(20)==20");

    // effective_s_key clamp to max_t
    check(effective_s_key(6, 16, true, 4, true) == 8, "effective_s_key(6,16)==8");
    check(effective_s_key(6, 7, true, 4, true) == 6, "effective_s_key clamps > max_t");
    check(effective_s_key(6, 16, false, 4, true) == 6, "effective_s_key off");

    // Key tags
    check(collapsed_key_tag(CollapsedGraphKind::Run) == -1, "Run tag == -1");
    check(collapsed_key_tag(CollapsedGraphKind::Persist) == -2, "Persist tag == -2");
    check(collapsed_key_tag(CollapsedGraphKind::DeferredCommit) == -3, "DeferredCommit tag == -3");

    // Meta builders
    const int rows[5] = {2, 2, 0, 5, 5};
    strata::kernels::BatchStepMeta sm{};
    check(fill_batch_step_meta(sm, rows, 5, 8, 3, 8), "fill_batch_step_meta ok");
    check(sm.hbase == 3 && sm.active_S == 5 && sm.cap_S == 8 && sm.n_runs == 3, "step meta header");
    check(sm.run_slot[0] == 2 && sm.run_first[0] == 0 && sm.run_ntok[0] == 2, "step run 0");
    check(sm.run_slot[1] == 0 && sm.run_first[1] == 2 && sm.run_ntok[1] == 1, "step run 1");
    check(sm.run_slot[2] == 5 && sm.run_first[2] == 3 && sm.run_ntok[2] == 2, "step run 2");
    check(sm.row_is_run_head[0] == 1 && sm.row_is_run_head[1] == 0 && sm.row_is_run_head[2] == 1 &&
              sm.row_is_run_head[3] == 1 && sm.row_is_run_head[4] == 0,
          "step row heads");

    strata::kernels::BatchCommitMeta cm{};
    check(fill_batch_commit_meta(cm, rows, 5, 3, 8), "fill_batch_commit_meta ok");
    check(cm.hbase == 3 && cm.active_S == 5 && cm.n_runs == 3, "commit meta header");
    check(cm.run_slot[2] == 5 && cm.run_first[2] == 3 && cm.run_ntok[2] == 2, "commit run 2");

    // Bounds rejection
    const int bad_slot[1] = {9};
    check(!fill_batch_step_meta(sm, bad_slot, 1, 1, 0, 8), "reject out-of-range slot");
    check(!fill_batch_step_meta(sm, rows, 5, 4, 0, 8), "reject cap_S < S");

    // Env defaults
#ifndef STRATA_AGX_EXT
    check(!graph_key_collapse_env() && !graph_key_collapse() && !graph_s_tiers(),
          "!STRATA_AGX_EXT flags must be constexpr false");
#else
    (void) graph_key_collapse_env();
    (void) graph_key_collapse();
    (void) graph_s_tiers();
#endif

    if (g_fail != 0) return 1;
    std::printf("PASS: graph_collapse_sidecar_test\n");
    return 0;
}
