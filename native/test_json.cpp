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
    {  // cj::prefix: whole / ended / invalid, and cj::parse still rejects each with its message
        using P = cj::Prefix;
        const auto kind = [](const std::string& t) { return cj::prefix(t).kind; };
        const auto what = [](const std::string& t) -> std::string {
            try { cj::parse(t); } catch (const std::exception& e) { return e.what(); }
            return "";
        };
        CHECK(kind("tru") == P::ended && kind("fals") == P::ended && kind("n") == P::ended && kind("-Infin") == P::ended &&
              kind("[1, Na") == P::ended, "prefix: a cut literal ended");
        CHECK(kind("-") == P::ended && kind("1.") == P::ended && kind("1e") == P::ended && kind("[2E+") == P::ended,
              "prefix: a cut number ended");
        CHECK(kind("\"\\u12") == P::ended && kind("\"\\u") == P::ended, "prefix: \\u12 ended");
        CHECK(kind("\"\\ud83d") == P::ended && kind("\"\\ud83d\\") == P::ended && kind("\"\\ud83d\\ud") == P::ended,
              "prefix: half a surrogate pair ended");
        CHECK(kind("\"a\\") == P::ended && kind("\"a") == P::ended && kind("{\"a\": ") == P::ended && kind("") == P::ended &&
              kind("{\"a\": {\"b\": [1, \"x") == P::ended, "prefix: a trailing backslash, an open string, an open object ended");
        const P w = cj::prefix("{\"a\": 1}\n</tool_c");
        CHECK(w.kind == P::whole && w.end == 8, "prefix: a whole object, then a cut close tag: whole, its end");
        CHECK(cj::prefix("xx {\"a\"", 3).kind == P::ended && cj::prefix("xx 12 ", 3).end == 5, "prefix: from an offset");
        CHECK(kind("\"a\nb") == P::invalid, "prefix: a raw newline in a string invalid");
        CHECK(kind("trux") == P::invalid && kind("-x") == P::invalid && kind("1.x") == P::invalid && kind("1ex") == P::invalid &&
              kind("\"\\u12G") == P::invalid && kind("\"\\ud83dx") == P::invalid && kind("\"\\ud83d\\n") == P::invalid &&
              kind("\"\\q") == P::invalid && kind("{'a'") == P::invalid && kind("{\"a\" 1") == P::invalid && kind("x") == P::invalid,
              "prefix: a wrong byte invalid");
        CHECK(what("tru") == "json: bad value at 0" && what("\"\\u12") == "json: bad \\u at 3" && what("1.") == "json: bad number at 0" &&
              what("\"a\\") == "json: bad escape at 3" && what("{\"a\": 1}\n</tool_c") == "json: trailing data at 9" &&
              what("\"\\ud83d") == "json: lone high surrogate at 7" && what("{\"a\"") == "json: unexpected end at 4",
              "parse: the same refusals and messages");
    }
    {  // cj::prefix, Codex code round 4, #3: bytes no suffix can make valid UTF-8 are invalid, a cut character ended
        using P = cj::Prefix;
        const auto kind = [](const std::string& t) { return cj::prefix(t).kind; };
        const auto what = [](const std::string& t) -> std::string {
            try { cj::parse(t); } catch (const std::exception& e) { return e.what(); }
            return "";
        };
        CHECK(kind("\"\x80") == P::invalid && kind("\"\xff") == P::invalid && kind("\"\xc0") == P::invalid &&
              kind("\"\xf5") == P::invalid && kind("\"a\x80" "b") == P::invalid && kind("{\"k\x80") == P::invalid,
              "prefix: a lone continuation byte or a byte that starts nothing invalid");
        CHECK(kind("\"\xe0\x80") == P::invalid && kind("\"\xed\xa0") == P::invalid && kind("\"\xf4\x90") == P::invalid &&
              kind("\"\xc3x") == P::invalid, "prefix: an overlong, a surrogate, past U+10FFFF, a lead then a wrong byte invalid");
        CHECK(kind("\"\xc3") == P::ended && kind("\"\xe2\x82") == P::ended && kind("\"\xe0") == P::ended &&
              kind("\"\xf0\x9f\x98") == P::ended && kind("\"\xf4\x8f") == P::ended && kind("\"a\xc3\xa9") == P::ended,
              "prefix: a character the end cut ended");
        CHECK(kind("\"\xc3\\") == P::invalid && kind("\"\x80\\u12") == P::invalid && kind("\"\xc3\xa9\\") == P::ended &&
              kind("\"\xc3\xa9\\u12") == P::ended, "prefix: an escape the end cut, after valid bytes only");
        CHECK(what("\"\x80") == "json: unexpected end at 2" && what("\"\xc3") == "json: unexpected end at 2" &&
              what("\"\xc3\\") == "json: bad escape at 3" && what("\"\x80\"") == "json: string is not valid UTF-8 at 3",
              "parse: the same refusals and messages");
    }
    printf(fails ? "FAILED: %d\n" : "all json checks passed\n", fails);
    return fails ? 1 : 0;
}
