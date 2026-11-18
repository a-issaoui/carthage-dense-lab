// X5 B1: measured cost of one verify pass of R rows (1..16) relative to one plain decode step, at a given context.
// For each R (or only argv[4]): 10 warm-up then N timed passes, each verify_greedy(R) followed by rollback to the context; median.
//
//   make -f research/x5/Makefile && python3 tools/measuring_lock.py run -- build/x5_verify_cost MODEL.cbin [ctx] [N]
#include "engine.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using clk = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s model.cbin [ctx=512] [N=60]\n", argv[0]);
        return 2;
    }
    const int ctx = argc > 2 ? std::atoi(argv[2]) : 512, N = argc > 3 ? std::atoi(argv[3]) : 60;
    const int only = argc > 4 ? std::atoi(argv[4]) : 0;  // profile one row count only
    carthage::eager_modules();
    carthage::Engine e(argv[1], 1, ctx + 64);
    std::vector<int32_t> prompt(ctx);
    for (int i = 0; i < ctx; ++i) prompt[i] = 1000 + (i * 7919) % 20000;
    e.prefill(0, prompt);
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    std::vector<double> t1;
    for (int it = 0; it < 10 + N; ++it) {  // plain decode step (the one-row graph path)
        const auto a = clk::now();
        e.decode_greedy(0, 1234);
        const double ms = std::chrono::duration<double, std::milli>(clk::now() - a).count();
        e.rollback(0, ctx);
        if (it >= 10) t1.push_back(ms);
    }
    const double base = median(t1);
    std::printf("{\"ctx\": %d, \"decode_ms\": %.4f, \"verify\": [", ctx, base);
    for (int R = only ? only : 1; R <= (only ? only : 16); ++R) {
        std::vector<int32_t> rows(R);
        for (int i = 0; i < R; ++i) rows[i] = 2000 + 37 * i;
        std::vector<double> t;
        for (int it = 0; it < 10 + N; ++it) {
            const auto a = clk::now();
            e.verify_greedy(0, rows);
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - a).count();
            e.rollback(0, ctx);
            if (it >= 10) t.push_back(ms);
        }
        const double m = median(t);
        std::printf("%s{\"R\": %d, \"ms\": %.4f, \"rel\": %.3f}", R > (only ? only : 1) ? ", " : "", R, m, m / base);
    }
    std::printf("]}\n");
    return 0;
}
