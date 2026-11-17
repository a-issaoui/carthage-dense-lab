// CPU tests of native/tokenizer.h primitives (run under ASan / UBSan by `make asan`). The token-for-token comparison
// with HF tokenizers is tests/test_tokenizer_native.py; this covers the pieces in isolation. Exit 0 iff all pass.
#include "tokenizer.h"

#include <cstdio>

using namespace carthage::tok;
static int fails = 0;
#define CHECK(c, msg) do { if (!(c)) { printf("FAIL %s\n", msg); ++fails; } else printf("ok   %s\n", msg); } while (0)

static bool refused(const std::string& s) {
    try { utf8_decode(s); } catch (const std::invalid_argument&) { return true; }
    return false;
}

static std::vector<std::u32string> pieces(const std::u32string& s, int nd, bool marks = false) {
    std::vector<std::u32string> out;
    for (auto [b, e] : pretokenize(s, nd, marks)) out.push_back(s.substr(b, e - b));
    return out;
}

int main() {
    CHECK(utf8_decode("a\xC3\xA9\xE4\xB8\xAD\xF0\x9F\x98\x80") == U"a\u00e9\u4e2d\U0001F600", "UTF-8 decode, 1-4 bytes");
    CHECK(refused("\xC0\xAF") && refused("\xE0\x80\xAF") && refused("\xED\xA0\x80") && refused("\xF4\x90\x80\x80") &&
          refused("\x80") && refused("\xE4\xB8") && refused("\xFF"), "overlong, surrogate, > U+10FFFF, stray and truncated refused");
    CHECK(utf8_encode(U"a\u00e9\U0001F600") == "a\xC3\xA9\xF0\x9F\x98\x80", "UTF-8 encode");
    CHECK(utf8_lossy("a\xE4\xB8") == "a\xEF\xBF\xBD", "lossy: a truncated sequence is one U+FFFD");
    CHECK(utf8_lossy("\xE0\x80\xAF") == "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD", "lossy: maximal subparts (E0 80 is not a prefix)");
    CHECK(utf8_lossy("\xF0\x9F\x98") == "\xEF\xBF\xBD" && utf8_lossy("\xF0\x9F\x98\x80") == "\xF0\x9F\x98\x80", "lossy: 4-byte prefix / whole");
    CHECK(nfc(U"e\u0301") == U"\u00e9" && nfc(U"\u00e9") == U"\u00e9", "NFC composes e + acute");
    CHECK(nfc(U"\u1100\u1161\u11a8") == U"\uac01" && nfc(U"\uac01") == U"\uac01", "NFC Hangul LVT");
    CHECK(nfc(U"a\u0323\u0302") == U"\u1ead" && nfc(U"a\u0302\u0323") == U"\u1ead", "NFC canonical ordering then composition");
    CHECK(nfc(U"\u212b") == U"\u00c5" && nfc(U"\u0344") == U"\u0308\u0301", "NFC singletons and exclusions");
    CHECK(nfc(U"\u0915\u093c") == U"\u0915\u093c", "NFC keeps a composition-excluded pair decomposed");
    CHECK((pieces(U"Hello world's  x\n\n y", 1) ==
           std::vector<std::u32string>{U"Hello", U" world", U"'s", U" ", U" x", U"\n\n", U" y"}), "split: words, contraction, spaces, newlines");
    CHECK((pieces(U"12345", 3) == std::vector<std::u32string>{U"123", U"45"}) &&
          (pieces(U"12345", 1).size() == 5), "split: digit groups of 3 or 1");
    CHECK((pieces(U"'S'LL", 1) == std::vector<std::u32string>{U"'S", U"'LL"}) &&
          (pieces(U"'\u017f", 1) == std::vector<std::u32string>{U"'\u017f"}), "split: (?i) contractions incl. long s");
    CHECK((pieces(U"a...!\r\n\r\nb", 1) == std::vector<std::u32string>{U"a", U"...!\r\n\r\n", U"b"}), "split: punctuation run takes its newlines");
    CHECK((pieces(U"   ", 1) == std::vector<std::u32string>{U"   "}) &&
          (pieces(U" \u3000x", 1) == std::vector<std::u32string>{U" ", U"\u3000x"}), "split: trailing / ideographic space");
    CHECK((pieces(U"e\u0301x .\u0301", 1) == std::vector<std::u32string>{U"e", U"\u0301x", U" .\u0301"}) &&
          (pieces(U"e\u0301x .\u0301", 1, true) == std::vector<std::u32string>{U"e\u0301x", U" .", U"\u0301"}) &&
          (pieces(U"\u0301\u0302\n1\u20e3", 1, true) == std::vector<std::u32string>{U"\u0301\u0302", U"\n", U"1", U"\u20e3"}),
          "split: combining marks are punctuation, or part of words under the qwen3_5 pattern");
    CHECK(is_mark(0x0301) && is_mark(0x093E) && is_mark(0x20E3) && is_mark(0xE0100) && !is_mark('a') && !is_mark(0x200D),
          "classes: marks Mn, Mc, Me, a variation selector; not a letter, not ZWJ");
    CHECK(is_letter(0x1C89) && is_number(0x0663) && !is_letter(0x0301) && is_space(0x85) && !is_space(0x200B),
          "classes: Unicode 16 letter, Arabic digit, mark, NEL, ZWSP");
    bool bijective = true;
    for (int b = 0; b < 256; ++b)
        for (int c = b + 1; c < 256; ++c) bijective &= byte_to_cp()[b] != byte_to_cp()[c];
    CHECK(bijective && byte_to_cp()['A'] == 'A' && byte_to_cp()[' '] == 0x120, "byte-level alphabet: bijective, GPT-2 mapping");
    printf("%s\n", fails ? "TOKENIZER TEST FAIL" : "TOKENIZER TEST PASS (0 failed)");
    return fails ? 1 : 0;
}
