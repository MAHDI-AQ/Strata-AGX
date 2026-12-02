// home_cpus_test: the widest CPU set a thread of the engine takes (include/strata/platform/home_cpus.hpp).  Without a home
// set a thread that widens gets every CPU the process may use (as before); with one it stays inside it, also when it
// started on a single CPU (the host's, inherited).  No GPU.
#if defined(__has_include) && __has_include(<cuda_runtime.h>) && !defined(STRATA_NO_CUDA_HEADERS)
#define STRATA_HOME_CPUS_TEST_HAS_CUDA_HDR 1
#else
#define STRATA_HOME_CPUS_TEST_HAS_CUDA_HDR 0
#endif
#include "strata/platform/home_cpus.hpp"
#include "strata/platform/aux_cpus.hpp"

#include <cstdio>
#include <string>
#include <thread>
#include <vector>

static int g_fail = 0;

static void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

#if defined(__linux__)
static std::vector<int> mine() {
    std::vector<int> out;
    cpu_set_t m;
    CPU_ZERO(&m);
    if (sched_getaffinity(0, sizeof m, &m) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &m)) out.push_back(c);
    return out;
}

static void pin_one(int cpu) {
    cpu_set_t m;
    CPU_ZERO(&m);
    CPU_SET(cpu, &m);
    (void) sched_setaffinity(0, sizeof m, &m);
}
#endif

int main() {
#if defined(__linux__)
    const std::vector<int> start = mine();
    if (start.size() < 2) {
        std::printf("home_cpus_test: skipped (this process may run on %zu CPU)\n", start.size());
        return 0;
    }
    {   // no home: the old behaviour, every CPU the process may use
        const cpu_set_t h = strata::platform::home_mask();
        expect(CPU_COUNT(&h) == CPU_SETSIZE, "no home: the mask is every CPU number");
        std::vector<int> got;
        std::thread t([&] {
            pin_one(start.front());
            strata::platform::widen_to_home();
            got = mine();
        });
        t.join();
        expect(got == start, "no home: a pinned thread widens back to all the process's CPUs");
    }
    const std::vector<int> half(start.begin(), start.begin() + (long) (start.size() / 2));
    strata::platform::set_home_cpus({});   // empty: nothing changes
    {
        const cpu_set_t h = strata::platform::home_mask();
        expect(CPU_COUNT(&h) == CPU_SETSIZE, "empty home list: still every CPU number");
    }
    strata::platform::set_home_cpus(half);
    {
        std::vector<int> got;
        std::thread t([&] {
            pin_one(start.front());
            strata::platform::widen_to_home();
            got = mine();
        });
        t.join();
        expect(got == half, "home set: a pinned thread widens to the home CPUs only");
        std::vector<int> got2;
        std::thread u([&] {   // a thread that runs on every CPU of the process widens DOWN to the home set too
            strata::platform::widen_to_home();
            got2 = mine();
        });
        u.join();
        expect(got2 == half, "home set: a wide thread ends on the home CPUs");
    }
    expect(mine() == start, "the calling thread is not moved by set_home_cpus");
#else
    strata::platform::set_home_cpus({0});
    strata::platform::widen_to_home();
    std::printf("home_cpus_test: not Linux, nothing to check\n");
#endif
    {
        std::vector<int> ryzen32(32);
        for (int i = 0; i < 32; ++i) ryzen32[(size_t) i] = i;
        std::vector<int> aux_ccd1, want_ccd0;
        expect(strata::aux_cpus::parse_cpu_list("8-15,24-31", aux_ccd1), "parse CCD1 aux list");
        expect(strata::aux_cpus::parse_cpu_list("0-7,16-23", want_ccd0), "parse CCD0 host list");
        expect(strata::aux_cpus::derive_host_ccd0_cpus(ryzen32, aux_ccd1, {}) == want_ccd0,
               "STRATA_HOST_CCD0_AFFINITY derives CCD0 0-7,16-23 disjoint from CCD1 aux");
        expect(strata::aux_cpus::derive_host_ccd0_cpus({8, 9, 10, 11}, {10, 11}, {}) == std::vector<int>({8, 9}),
               "STRATA_HOST_CCD0_AFFINITY falls back cleanly to non-aux CPUs when outside CCD0");
#if defined(__linux__)
        const std::vector<int> cur_allowed = mine();
        if (cur_allowed.size() >= 2) {
            const std::string aux_spec = std::to_string(cur_allowed.back());
            setenv("STRATA_HOST_CCD0_AFFINITY", "1", 1);
            std::string cerr;
            expect(strata::aux_cpus::configure(aux_spec, cerr), "configure aux_cpus for CCD0 live check");
            strata::aux_cpus::set_res_only_idle_pool(true);
            (void) strata::aux_cpus::set_topology(cur_allowed[0], {});
            const std::vector<int> host_after = mine();
            expect(!host_after.empty() &&
                   std::find(host_after.begin(), host_after.end(), cur_allowed.back()) == host_after.end(),
                   "host thread stays off aux CPU on CCD0/non-aux mask");
            std::vector<int> idle_pool_mask;
            std::thread idle_pool0([&] {
                if (strata::aux_cpus::res_only_idle_pool_active()) strata::aux_cpus::pin_current_thread();
                idle_pool_mask = mine();
            });
            idle_pool0.join();
            expect(idle_pool_mask == std::vector<int>({cur_allowed.back()}),
                   "strata-pool-0 pins to --aux-cpus under res_only_idle_pool");
            strata::aux_cpus::set_enabled(false);
            strata::aux_cpus::restore_host_ccd0_affinity();
            strata::aux_cpus::set_res_only_idle_pool(false);
            unsetenv("STRATA_HOST_CCD0_AFFINITY");
        }
#endif
    }
    if (g_fail != 0) {
        std::fprintf(stderr, "home_cpus_test: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("home_cpus_test: all checks passed\n");
    return 0;
}
