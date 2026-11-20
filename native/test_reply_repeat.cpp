// N5 G640: the host-only driver of carthage::text::RepeatTail (native/textstream.h) for tests/test_reply_repeat.py.
//   test_reply_repeat K C P            stdin: one reply; prints "FIRE_AT PERIOD COPIES" (FIRE_AT: the count of bytes
//                                      taken when the rule fired, -1 never), fed in pieces of 1, 3 and 7 bytes in turn
//   test_reply_repeat K C P all N      every string over {a, b} of length 1..N, one line each: "STRING FIRE_AT"
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <string>

#include "textstream.h"

int main(int argc, char** argv) {
    if (argc != 4 && !(argc == 6 && std::string(argv[4]) == "all")) {
        std::fprintf(stderr, "usage: test_reply_repeat K C P [all N]\n");
        return 2;
    }
    const size_t K = std::strtoul(argv[1], nullptr, 10), C = std::strtoul(argv[2], nullptr, 10),
                 P = std::strtoul(argv[3], nullptr, 10);
    if (argc == 6) {
        const int N = std::atoi(argv[5]);
        for (int len = 1; len <= N; ++len)
            for (unsigned long bits = 0; bits < (1ul << len); ++bits) {
                std::string s;
                for (int i = 0; i < len; ++i) s.push_back((bits >> i) & 1 ? 'b' : 'a');
                carthage::text::RepeatTail r(K, C, P);
                std::printf("%s %ld\n", s.c_str(), r.feed(s) ? (long)r.size() : -1L);
            }
        return 0;
    }
    const std::string in((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    carthage::text::RepeatTail r(K, C, P);
    const size_t steps[] = {1, 3, 7};
    bool fired = false;
    for (size_t at = 0, k = 0; at < in.size() && !fired; ++k) {
        const size_t n = steps[k % 3];
        fired = r.feed(in.substr(at, n));
        at += n;
    }
    std::printf("%ld %zu %zu\n", fired ? (long)r.size() : -1L, r.period(), r.count());
    return 0;
}
