// N5 G196: the DT1F schedule rule's CLI for tests/test_dt1_rule.py (host only, no GPU):
//   test_dt1_rule SMS MEM_KHZ BUS_BITS BPS_GB1,BPS_GB2,BPS_GB4,BPS_GB6,BPS_GB7,BPS_GB8 H KVH   -> one JSON line
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "dt1_rule.h"

int main(int argc, char** argv) {
    if (argc != 7) {
        fprintf(stderr, "usage: test_dt1_rule SMS MEM_KHZ BUS_BITS BPS1,...,BPS8 H KVH\n");
        return 2;
    }
    int bps[dt1_rule::kNGbs] = {};
    const char* p = argv[4];
    for (int i = 0; i < dt1_rule::kNGbs; ++i) {
        char* end = nullptr;
        bps[i] = (int)strtol(p, &end, 10);
        if (end == p || (i + 1 < dt1_rule::kNGbs ? *end != ',' : *end != '\0')) {
            fprintf(stderr, "BPS must be %d comma-separated integers\n", dt1_rule::kNGbs);
            return 2;
        }
        p = end + 1;
    }
    const Dt1fSchedule s = dt1f_schedule(atoi(argv[1]), atoi(argv[2]), atoi(argv[3]), bps, atoi(argv[5]), atoi(argv[6]));
    if (!s.ok) {
        printf("null\n");
        return 0;
    }
    printf("{\"gb_short\": %d, \"parts_short\": %d, \"tpp_short\": %d, \"switch\": %d, \"parts_long\": %d, \"objective\": %.17g}\n",
           s.gb_short, s.parts_short, s.tpp_short, s.sw, s.parts_long, s.objective);
    return 0;
}
