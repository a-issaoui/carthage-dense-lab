// CPU tests of native/json.h, the .cbin header reader (an untrusted input). Exit 0 iff every check passes.
#include "json.h"

#include <cstdio>
#include <string>

static int fails = 0;
#define CHECK(c, msg) do { if (!(c)) { printf("FAIL %s\n", msg); ++fails; } else printf("ok   %s\n", msg); } while (0)

static bool rejects(const std::string& t) {
    try { cj::parse(t); } catch (const std::exception&) { return true; }
    return false;
}

int main() {
    {
        const cj::Value v = cj::parse(R"({"a": [1, 2.5, -3e2], "b": {"c": "x\"\\\/\né€"}, "t": true, "n": null})");
        CHECK(v["a"][0].i() == 1 && v["a"][1].d() == 2.5 && v["a"][2].d() == -300, "numbers");
        CHECK(v["b"]["c"].s() == "x\"\\/\n\xc3\xa9\xe2\x82\xac", "string escapes");
        CHECK(v["t"].tf() && v["n"].kind == cj::Value::Null, "literals");
    }
    CHECK(!rejects(std::string(64, '[') + std::string(64, ']')), "64 nested arrays parse");
    CHECK(rejects(std::string(65, '[') + std::string(65, ']')), "65 nested arrays rejected");
    CHECK(rejects(std::string(100000, '[')), "100000 nested arrays rejected (no stack exhaustion)");
    std::string objs;
    for (int i = 0; i < 100000; ++i) objs += "{\"a\":";
    CHECK(rejects(objs), "100000 nested objects rejected");
    CHECK(!rejects("[[1],[2],{\"a\":[3]}]") && !rejects(std::string(63, '[') + "{}" + std::string(63, ']')),
          "depth is released on close");
    CHECK(rejects(R"({"vocab": 1, "vocab": 2})"), "duplicate key rejected");
    CHECK(rejects(R"({"a": {"k": 1, "k": 1}})"), "nested duplicate key rejected");
    CHECK(rejects(R"("\u12G4")") && rejects(R"("\u-123")") && rejects(R"("\u 123")") && rejects(R"("\u12")"),
          "malformed \\u escapes rejected");
    CHECK(cj::parse(R"("Aÿ")").s() == "A\xc3\xbf", "\\u hex digits of either case");
    printf(fails ? "FAILED: %d\n" : "all json checks passed\n", fails);
    return fails ? 1 : 0;
}
