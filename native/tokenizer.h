// ROADMAP R1: native byte-level BPE tokenizer, token for token with HF `tokenizers` on the supported configuration
// (tests/test_tokenizer_native.py): Qwen2 / Qwen2.5 / Qwen3, Qwen3.5 (KAT-Coder-V2.5), Llama-3 and OLMo-2
// `tokenizer.json` files.
//
// Supported, and checked at load (anything else is refused, never approximated):
//   normalizer      null or NFC
//   pre_tokenizer   Sequence[Split(<the Qwen2 / Llama-3 pattern>, Isolated | Removed + invert), ByteLevel(no prefix
//                   space, use_regex false)]; the pattern's digit group is \p{N} or \p{N}{1,3}; or the Qwen3.5
//                   pattern, the first with [\p{L}\p{M}]+ words and \p{M} outside the punctuation class
//   model           BPE, byte-level vocabulary, no dropout / unk / byte fallback / prefixes, ignore_merges either way
//   post_processor  ByteLevel or TemplateProcessing of a single sequence (special tokens before / after $A)
//   decoder         ByteLevel
//   added tokens    matched leftmost-longest in the raw text (normalized: false) or after normalisation (normalized:
//                   true); lstrip / rstrip honoured; single_word refused; tokenizer_config.json's
//                   added_tokens_decoder merged as transformers merges it (new ids only, restated ones must agree)
// The split pattern is not a general regex: a hand-written matcher reproduces its alternatives in priority order
// ((?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,D} | ' '?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ |
// \s+(?!\S) | \s+), with \s the Unicode White_Space set and \p{L} / \p{N} / \p{M} from native/unicode_tables.h.
#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "json.h"
#include "unicode_tables.h"

namespace carthage::tok {

// ---- Unicode helpers

inline bool in_ranges(const uni::Range* r, int n, uint32_t cp) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        const int m = (lo + hi) / 2;
        if (cp < r[m].lo) hi = m - 1;
        else if (cp > r[m].hi) lo = m + 1;
        else return true;
    }
    return false;
}
inline bool is_letter(uint32_t cp) { return in_ranges(uni::kLetters, uni::kLettersN, cp); }
inline bool is_number(uint32_t cp) { return in_ranges(uni::kNumbers, uni::kNumbersN, cp); }
inline bool is_mark(uint32_t cp) { return in_ranges(uni::kMarks, uni::kMarksN, cp); }
inline bool is_space(uint32_t cp) {  // Unicode White_Space
    return (cp >= 0x9 && cp <= 0xD) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

// Strict UTF-8 -> code points (a text that is not valid UTF-8 is refused: the reference takes Python str)
inline std::u32string utf8_decode(const std::string& s) {
    std::u32string out;
    out.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    auto cont = [&](size_t k) { return k < n && ((unsigned char)s[k] & 0xC0) == 0x80; };
    while (i < n) {
        const unsigned char c = (unsigned char)s[i];
        uint32_t cp;
        size_t len;
        if (c < 0x80) { cp = c; len = 1; }
        else if (c >= 0xC2 && c <= 0xDF && cont(i + 1)) { cp = ((c & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F); len = 2; }
        else if (c >= 0xE0 && c <= 0xEF && cont(i + 1) && cont(i + 2)) {
            cp = ((c & 0x0F) << 12) | (((unsigned char)s[i + 1] & 0x3F) << 6) | ((unsigned char)s[i + 2] & 0x3F);
            len = 3;
            if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) throw std::invalid_argument("tokenizer: invalid UTF-8");
        } else if (c >= 0xF0 && c <= 0xF4 && cont(i + 1) && cont(i + 2) && cont(i + 3)) {
            cp = ((c & 0x07) << 18) | (((unsigned char)s[i + 1] & 0x3F) << 12) | (((unsigned char)s[i + 2] & 0x3F) << 6) |
                 ((unsigned char)s[i + 3] & 0x3F);
            len = 4;
            if (cp < 0x10000 || cp > 0x10FFFF) throw std::invalid_argument("tokenizer: invalid UTF-8");
        } else {
            throw std::invalid_argument("tokenizer: invalid UTF-8");
        }
        out.push_back(cp);
        i += len;
    }
    return out;
}

inline void utf8_append(std::string& out, uint32_t cp) {
    if (cp < 0x80) out += (char)cp;
    else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) {
        out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
    } else {
        out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F));
        out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
    }
}

inline std::string utf8_encode(const std::u32string& s, size_t b = 0, size_t e = std::u32string::npos) {
    std::string out;
    e = std::min(e, s.size());
    for (size_t i = b; i < e; ++i) utf8_append(out, s[i]);
    return out;
}

// Bytes -> UTF-8 with each maximal invalid subsequence replaced by U+FFFD (Rust String::from_utf8_lossy, which the
// reference decoder uses)
inline std::string utf8_lossy(const std::string& s) {
    std::string out;
    size_t i = 0;
    const size_t n = s.size();
    auto b = [&](size_t k) { return (unsigned char)s[k]; };
    while (i < n) {
        const unsigned char c = b(i);
        size_t len = 0;
        unsigned char lo = 0x80, hi = 0xBF;
        if (c < 0x80) { out += (char)c; ++i; continue; }
        if (c >= 0xC2 && c <= 0xDF) len = 2;
        else if (c >= 0xE0 && c <= 0xEF) { len = 3; if (c == 0xE0) lo = 0xA0; if (c == 0xED) hi = 0x9F; }
        else if (c >= 0xF0 && c <= 0xF4) { len = 4; if (c == 0xF0) lo = 0x90; if (c == 0xF4) hi = 0x8F; }
        size_t k = 1;
        if (len) {
            for (; k < len && i + k < n; ++k) {
                const unsigned char x = b(i + k);
                if (k == 1 ? (x < lo || x > hi) : (x < 0x80 || x > 0xBF)) break;
            }
        }
        if (len && k == len) { out.append(s, i, len); i += len; }
        else { out += "\xEF\xBF\xBD"; i += len ? k : 1; }
    }
    return out;
}

// ---- NFC (canonical decomposition, canonical ordering, canonical composition; Hangul algorithmic)

constexpr uint32_t kSBase = 0xAC00, kLBase = 0x1100, kVBase = 0x1161, kTBase = 0x11A7;
constexpr int kLCount = 19, kVCount = 21, kTCount = 28, kNCount = kVCount * kTCount, kSCount = kLCount * kNCount;

inline uint8_t ccc(uint32_t cp) {
    int lo = 0, hi = uni::kCccN - 1;
    while (lo <= hi) {
        const int m = (lo + hi) / 2;
        if (uni::kCcc[m].cp == cp) return uni::kCcc[m].cls;
        if (uni::kCcc[m].cp < cp) lo = m + 1; else hi = m - 1;
    }
    return 0;
}

inline void decompose(uint32_t cp, std::u32string& out) {
    if (cp >= kSBase && cp < kSBase + kSCount) {
        const uint32_t s = cp - kSBase;
        out.push_back(kLBase + s / kNCount);
        out.push_back(kVBase + (s % kNCount) / kTCount);
        if (s % kTCount) out.push_back(kTBase + s % kTCount);
        return;
    }
    int lo = 0, hi = uni::kDecompN - 1;
    while (lo <= hi) {
        const int m = (lo + hi) / 2;
        if (uni::kDecomp[m].cp == cp) {
            for (int j = 0; j < uni::kDecomp[m].n; ++j) out.push_back(uni::kDecomp[m].d[j]);
            return;
        }
        if (uni::kDecomp[m].cp < cp) lo = m + 1; else hi = m - 1;
    }
    out.push_back(cp);
}

inline uint32_t compose_pair(uint32_t a, uint32_t b) {  // 0 = none
    if (a >= kLBase && a < kLBase + kLCount && b >= kVBase && b < kVBase + kVCount)
        return kSBase + ((a - kLBase) * kVCount + (b - kVBase)) * kTCount;
    if (a >= kSBase && a < kSBase + kSCount && (a - kSBase) % kTCount == 0 && b > kTBase && b < kTBase + kTCount)
        return a + (b - kTBase);
    int lo = 0, hi = uni::kCompN - 1;
    while (lo <= hi) {
        const int m = (lo + hi) / 2;
        const auto& c = uni::kComp[m];
        if (c.a == a && c.b == b) return c.c;
        if (c.a < a || (c.a == a && c.b < b)) lo = m + 1; else hi = m - 1;
    }
    return 0;
}

inline std::u32string nfc(const std::u32string& s) {
    bool simple = true;  // below U+0300 there is nothing to decompose, reorder or compose
    for (uint32_t c : s) if (c >= 0x300) { simple = false; break; }
    if (simple) return s;
    std::u32string d;
    d.reserve(s.size() + 8);
    for (uint32_t c : s) decompose(c, d);
    for (size_t i = 0; i < d.size();) {  // canonical ordering: stable sort of each run of non-starters by class
        if (!ccc(d[i])) { ++i; continue; }
        size_t j = i;
        while (j < d.size() && ccc(d[j])) ++j;
        std::stable_sort(d.begin() + i, d.begin() + j, [](uint32_t x, uint32_t y) { return ccc(x) < ccc(y); });
        i = j;
    }
    std::u32string out;
    out.reserve(d.size());
    size_t starter = std::u32string::npos;
    int last_cc = -1;
    for (uint32_t c : d) {
        const int cc = ccc(c);
        if (starter != std::u32string::npos && (last_cc < cc || (last_cc == -1 && cc == 0) ||
                                                (last_cc == 0 && out.size() - 1 == starter))) {
            // c is not blocked from the last starter: no character between them has a class >= c's (or c follows it)
            const uint32_t p = compose_pair(out[starter], c);
            if (p) { out[starter] = p; continue; }
        }
        if (cc == 0) { starter = out.size(); last_cc = -1; }
        else last_cc = cc;
        out.push_back(c);
        if (cc == 0) last_cc = 0;
    }
    return out;
}

// ---- pre-tokenizer (the split pattern; [b, e) pieces of s)
// marks: the qwen3_5 pattern, whose words are [\p{L}\p{M}]+ and whose punctuation class excludes \p{M} (N5 G438)

inline std::vector<std::pair<size_t, size_t>> pretokenize(const std::u32string& s, int ndig, bool marks = false) {
    std::vector<std::pair<size_t, size_t>> out;
    const size_t n = s.size();
    auto word = [marks](uint32_t c) { return is_letter(c) || (marks && is_mark(c)); };
    auto other = [&word](uint32_t c) { return !(is_space(c) || word(c) || is_number(c)); };
    auto nl = [](uint32_t c) { return c == '\r' || c == '\n'; };
    auto fold = [](uint32_t c, char x) {  // (?i) on the contraction letters (Unicode simple case folding)
        if (c < 0x80) return (char)(c | 0x20) == x && ((c | 0x20) >= 'a' && (c | 0x20) <= 'z');
        return (x == 's' && c == 0x17F) || (x == 'k' && c == 0x212A);
    };
    static const char* kContr[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    size_t i = 0;
    while (i < n) {
        const uint32_t c = s[i];
        size_t m = 0;
        if (c == '\'') {
            for (const char* w : kContr) {
                const size_t L = std::char_traits<char>::length(w);
                bool ok = i + 1 + L <= n;
                for (size_t k = 0; ok && k < L; ++k) ok = fold(s[i + 1 + k], w[k]);
                if (ok) { m = 1 + L; break; }
            }
        }
        if (!m) {
            size_t j = i;
            if (!(nl(c) || is_letter(c) || is_number(c)) && i + 1 < n && word(s[i + 1])) j = i + 1;
            if (word(s[j])) {
                size_t k = j;
                while (k < n && word(s[k])) ++k;
                m = k - i;
            }
        }
        if (!m && is_number(c)) {
            size_t k = i;
            while (k < n && (int)(k - i) < ndig && is_number(s[k])) ++k;
            m = k - i;
        }
        if (!m) {
            const size_t j = c == ' ' ? i + 1 : i;
            if (j < n && other(s[j])) {
                size_t k = j;
                while (k < n && other(s[k])) ++k;
                while (k < n && nl(s[k])) ++k;
                m = k - i;
            }
        }
        if (!m && is_space(c)) {
            size_t j = i, last = std::u32string::npos;
            while (j < n && is_space(s[j])) { if (nl(s[j])) last = j; ++j; }
            if (last != std::u32string::npos) m = last + 1 - i;  // \s*[\r\n]+
            else if (j == n) m = j - i;                            // \s+(?!\S) at the end
            else if (j - i >= 2) m = j - i - 1;                    // \s+(?!\S): leave the last space to the next piece
            else m = 1;                                            // \s+
        }
        if (!m) throw std::logic_error("tokenizer: no split alternative matched");  // the alternatives cover every cp
        out.emplace_back(i, i + m);
        i += m;
    }
    return out;
}

// ---- byte-level alphabet (GPT-2 bytes_to_unicode)

inline const std::vector<uint32_t>& byte_to_cp() {
    static const std::vector<uint32_t> t = [] {
        std::vector<uint32_t> m(256, 0);
        std::vector<bool> direct(256, false);
        for (int b = '!'; b <= '~'; ++b) direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
        int k = 0;
        for (int b = 0; b < 256; ++b) m[b] = direct[b] ? (uint32_t)b : 256u + k++;
        return m;
    }();
    return t;
}

// ---- the tokenizer

class Tokenizer {
  public:
    // config: tokenizer_config.json, whose added_tokens_decoder transformers merges into the tokenizer (N5 G438)
    static Tokenizer from_file(const std::string& path, const std::string& config = "") {
        auto slurp = [](const std::string& p) {
            std::ifstream f(p, std::ios::binary);
            if (!f) throw std::runtime_error("tokenizer: cannot open " + p);
            std::stringstream ss;
            ss << f.rdbuf();
            return cj::parse(ss.str());
        };
        if (config.empty()) return Tokenizer(slurp(path));
        const cj::Value c = slurp(config);
        return Tokenizer(slurp(path), &c);
    }

    explicit Tokenizer(const cj::Value& j, const cj::Value* config = nullptr) {
        const cj::Value& nz = j["normalizer"];
        if (nz.kind == cj::Value::Obj) {
            if (nz["type"].s() != "NFC") throw std::runtime_error("tokenizer: unsupported normalizer " + nz["type"].s());
            nfc_ = true;
        } else if (nz.kind != cj::Value::Null) throw std::runtime_error("tokenizer: unsupported normalizer");
        read_pre(j["pre_tokenizer"]);
        read_model(j["model"]);
        read_added(j["added_tokens"]);
        if (config && config->has("added_tokens_decoder")) merge_added((*config)["added_tokens_decoder"]);
        read_post(j["post_processor"]);
        const cj::Value& dc = j["decoder"];
        if (dc.kind != cj::Value::Obj || dc["type"].s() != "ByteLevel") throw std::runtime_error("tokenizer: unsupported decoder");
        const auto& b2c = byte_to_cp();
        for (int b = 0; b < 256; ++b) cp_to_byte_[b2c[b]] = (char)b;
    }

    int vocab_size() const { return (int)id_to_bytes_.size(); }

    // ids of text; add_special = the post-processor's template (e.g. Llama-3's BOS), as HF encode(add_special_tokens)
    std::vector<int32_t> encode(const std::string& text, bool add_special = true) const {
        std::vector<int32_t> ids;
        for (int32_t t : prefix_) if (add_special) ids.push_back(t);
        const std::u32string s = utf8_decode(text);
        split_added(s, false, ids);
        for (int32_t t : suffix_) if (add_special) ids.push_back(t);
        return ids;
    }

    // N5 G405: does text hold an added token's string anywhere (a control string a message's content must not turn into)
    bool contains_added(const std::string& text) const {
        const std::u32string s = utf8_decode(text);
        for (const Added& a : added_)
            if (!a.content.empty() && s.find(a.content) != std::u32string::npos) return true;
        return false;
    }

    // N5 G405: ids of text with no added-token matching: every character is text (a control string's characters
    // included), through the normalizer, the pre-tokenizer and the merges as any other text
    std::vector<int32_t> encode_text_only(const std::string& text) const {
        std::vector<int32_t> ids;
        const std::u32string s0 = utf8_decode(text);
        const std::u32string s = nfc_ ? nfc(s0) : s0;
        for (const auto& [b, e] : pretokenize(s, ndig_, marks_)) bpe(utf8_encode(s, b, e), ids);
        return ids;
    }

    // the bytes token id stands for (an added token: its UTF-8 content); streaming detokenizers join these
    const std::string& token_bytes(int32_t id) const {
        if (id < 0 || id >= (int32_t)id_to_bytes_.size() || !have_[id]) throw std::out_of_range("tokenizer: bad token id");
        return id_to_bytes_[id];
    }
    bool is_special(int32_t id) const { return id >= 0 && id < (int32_t)special_.size() && special_[id]; }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const {
        std::string b;
        for (int32_t id : ids) {
            if (skip_special && is_special(id)) continue;
            b += token_bytes(id);
        }
        return utf8_lossy(b);
    }

  private:
    bool nfc_ = false;
    bool ignore_merges_ = false;
    int ndig_ = 1;
    bool marks_ = false;
    std::unordered_map<std::string, int32_t> vocab_;            // byte-level string (UTF-8) -> id
    std::unordered_map<uint64_t, std::pair<int32_t, int32_t>> merges_;  // (a << 32 | b) -> (rank, merged id)
    std::vector<std::string> id_to_bytes_;
    std::vector<bool> have_, special_;
    struct Added { std::u32string content; int32_t id; bool lstrip, rstrip, normalized; };
    std::vector<Added> added_;
    std::vector<int32_t> prefix_, suffix_;
    std::unordered_map<uint32_t, char> cp_to_byte_;
    int32_t byte_id_[256] = {};

    static constexpr const char* kPatternHead = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}";
    static constexpr const char* kPatternTail = "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    // qwen3_5: combining marks belong to words
    static constexpr const char* kPatternMarks =
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}"
        "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

    void read_pre(const cj::Value& p) {
        if (p.kind != cj::Value::Obj || p["type"].s() != "Sequence" || p["pretokenizers"].arr.size() != 2)
            throw std::runtime_error("tokenizer: unsupported pre_tokenizer");
        const cj::Value& sp = p["pretokenizers"][0];
        const cj::Value& bl = p["pretokenizers"][1];
        if (sp["type"].s() != "Split" || !sp["pattern"].has("Regex")) throw std::runtime_error("tokenizer: unsupported split");
        const std::string re = sp["pattern"]["Regex"].s(), head = kPatternHead, tail = kPatternTail;
        if (re == head + tail) ndig_ = 1;
        else if (re == head + "{1,3}" + tail) ndig_ = 3;
        else if (re == kPatternMarks) { ndig_ = 1; marks_ = true; }
        else throw std::runtime_error("tokenizer: unsupported split pattern");
        const std::string beh = sp["behavior"].s();
        const bool inv = sp["invert"].tf();
        // the alternatives cover every code point, so the matches tile the text: keeping the matches (Isolated) and
        // removing the gaps between them (Removed + invert) give the same pieces
        if (!((beh == "Isolated" && !inv) || (beh == "Removed" && inv))) throw std::runtime_error("tokenizer: unsupported split behavior");
        if (bl["type"].s() != "ByteLevel" || bl["add_prefix_space"].tf() || bl["use_regex"].tf())
            throw std::runtime_error("tokenizer: unsupported ByteLevel pre-tokenizer");
    }

    void read_model(const cj::Value& m) {
        if (m["type"].s() != "BPE") throw std::runtime_error("tokenizer: model is not BPE");
        if (m.has("dropout") && m["dropout"].kind != cj::Value::Null) throw std::runtime_error("tokenizer: BPE dropout");
        if (m.has("unk_token") && m["unk_token"].kind != cj::Value::Null) throw std::runtime_error("tokenizer: unk_token");
        if (m.has("byte_fallback") && m["byte_fallback"].kind == cj::Value::Bool && m["byte_fallback"].tf())
            throw std::runtime_error("tokenizer: byte_fallback");
        for (const char* k : {"continuing_subword_prefix", "end_of_word_suffix"})
            if (m.has(k) && m[k].kind == cj::Value::Str && !m[k].s().empty()) throw std::runtime_error(std::string("tokenizer: ") + k);
        ignore_merges_ = m.has("ignore_merges") && m["ignore_merges"].kind == cj::Value::Bool && m["ignore_merges"].tf();
        const cj::Value& v = m["vocab"];
        int32_t mx = -1;
        for (const auto& [k, id] : v.obj) {
            const int32_t i = id.i32();
            if (i < 0 || i >= kMaxId) throw std::runtime_error("tokenizer: vocabulary id out of range");
            mx = std::max(mx, i);
        }
        id_to_bytes_.assign(mx + 1, std::string());
        have_.assign(mx + 1, false);
        for (const auto& [k, id] : v.obj) {
            const int32_t i = id.i32();
            if (i < 0 || have_[i]) throw std::runtime_error("tokenizer: duplicate or negative vocabulary id");
            vocab_.emplace(k, i);
            have_[i] = true;
            id_to_bytes_[i] = from_byte_level(k);
        }
        if (mx + 1 != (int32_t)v.obj.size())  // HF numbers added tokens from the vocabulary's size: holes would shift them
            throw std::runtime_error("tokenizer: vocabulary ids are not 0 .. size - 1");
        const auto& b2c = byte_to_cp();
        for (int b = 0; b < 256; ++b) {
            std::string u;
            utf8_append(u, b2c[b]);
            auto it = vocab_.find(u);
            if (it == vocab_.end()) throw std::runtime_error("tokenizer: vocabulary lacks a byte symbol");
            byte_id_[b] = it->second;
        }
        const cj::Value& mg = m["merges"];
        int32_t rank = 0;
        for (const cj::Value& e : mg.arr) {
            std::string a, b;
            if (e.kind == cj::Value::Str) {
                const size_t sp = e.s().find(' ');
                if (sp == std::string::npos || e.s().find(' ', sp + 1) != std::string::npos) throw std::runtime_error("tokenizer: bad merge");
                a = e.s().substr(0, sp);
                b = e.s().substr(sp + 1);
            } else {
                if (e.arr.size() != 2) throw std::runtime_error("tokenizer: bad merge");
                a = e[0].s();
                b = e[1].s();
            }
            auto ia = vocab_.find(a), ib = vocab_.find(b), ic = vocab_.find(a + b);
            if (ia == vocab_.end() || ib == vocab_.end() || ic == vocab_.end()) throw std::runtime_error("tokenizer: merge outside the vocabulary");
            merges_.emplace(key(ia->second, ib->second), std::make_pair(rank++, ic->second));  // the first rank wins
        }
    }

    void read_added(const cj::Value& a) {
        special_.assign(id_to_bytes_.size(), false);
        for (const cj::Value& t : a.arr) add_token(t, t["id"].i32());
    }

    // tokenizer_config.json's added_tokens_decoder {"id": token}: transformers adds the entries tokenizer.json lacks, in
    // id order. An entry that restates an added token must restate it exactly: transformers would change the token.
    void merge_added(const cj::Value& d) {
        if (d.kind != cj::Value::Obj) throw std::runtime_error("tokenizer: added_tokens_decoder is not an object");
        std::vector<std::pair<int32_t, const cj::Value*>> rows;
        for (const auto& [k, t] : d.obj) {
            if (k.empty() || k.size() > 8 || k.find_first_not_of("0123456789") != std::string::npos)
                throw std::runtime_error("tokenizer: added_tokens_decoder key '" + k + "' is not an id");
            rows.emplace_back(std::stoi(k), &t);
        }
        std::sort(rows.begin(), rows.end());
        for (const auto& [id, t] : rows) {
            const Added* old = nullptr;
            for (const Added& o : added_) if (o.id == id) old = &o;
            if (!old) { add_token(*t, id); continue; }
            if (id_to_bytes_[id] != (*t)["content"].s() || old->lstrip != (*t)["lstrip"].tf() || old->rstrip != (*t)["rstrip"].tf() ||
                old->normalized != (*t)["normalized"].tf() || special_[id] != (*t)["special"].tf() || (*t)["single_word"].tf())
                throw std::runtime_error("tokenizer: added_tokens_decoder entry " + std::to_string(id) + " differs from tokenizer.json");
        }
    }

    void add_token(const cj::Value& t, int32_t id) {
        if (t["single_word"].tf()) throw std::runtime_error("tokenizer: single_word added tokens are not supported");
        Added x{utf8_decode(t["content"].s()), id, t["lstrip"].tf(), t["rstrip"].tf(), t["normalized"].tf()};
        if (x.content.empty() || x.content.size() > kMaxAdded) throw std::runtime_error("tokenizer: added token length");
        if (id < 0 || id >= kMaxId) throw std::runtime_error("tokenizer: added token id out of range");
        if (x.normalized && nfc_) x.content = nfc(x.content);  // HF matches a normalized token on normalized text
        if (id >= (int32_t)id_to_bytes_.size()) {
            id_to_bytes_.resize(id + 1);
            have_.resize(id + 1, false);
            special_.resize(id + 1, false);
        }
        // one content per id: a second added token on the id, or an added token over a vocabulary entry with other
        // bytes, would make encode and decode disagree
        for (const Added& o : added_) {
            if (o.id == id) throw std::runtime_error("tokenizer: two added tokens share an id");
            if (o.content == x.content) throw std::runtime_error("tokenizer: two added tokens share a content");
        }
        // HF gives an added token whose content is a vocabulary entry that entry's id, whatever the file says
        auto in_vocab = vocab_.find(to_byte_level(t["content"].s()));
        if (in_vocab != vocab_.end() && in_vocab->second != id)
            throw std::runtime_error("tokenizer: added token content is vocabulary entry " +
                                     std::to_string(in_vocab->second) + ", not id " + std::to_string(id));
        // HF gives an added token outside the vocabulary the next free id, whatever the file says: only files
        // whose ids already are that (contiguous after the vocabulary, in file order) are accepted
        if (!have_[id] && id != next_free_id())
            throw std::runtime_error("tokenizer: added token id " + std::to_string(id) + " is not the next free id");
        if (have_[id] && id_to_bytes_[id] != t["content"].s())
            throw std::runtime_error("tokenizer: added token content differs from its vocabulary entry");
        id_to_bytes_[id] = t["content"].s();
        have_[id] = true;
        special_[id] = t["special"].tf();
        added_.push_back(std::move(x));
    }

    void read_post(const cj::Value& p) {
        if (p.kind == cj::Value::Null) return;
        const std::string ty = p["type"].s();
        if (ty == "ByteLevel") return;
        if (ty == "Sequence") {  // e.g. Llama-3: ByteLevel (offsets only) then the template; at most one template
            int templates = 0;
            for (const cj::Value& e : p["processors"].arr) {
                const std::string et = e["type"].s();
                if (et == "Sequence") throw std::runtime_error("tokenizer: nested post_processor Sequence");
                if (et == "TemplateProcessing" && ++templates > 1) throw std::runtime_error("tokenizer: two templates");
                read_post(e);
            }
            return;
        }
        if (ty != "TemplateProcessing") throw std::runtime_error("tokenizer: unsupported post_processor " + ty);
        bool seen_a = false;
        for (const cj::Value& e : p["single"].arr) {
            if (e.has("Sequence")) {
                if (e["Sequence"]["id"].s() != "A" || seen_a) throw std::runtime_error("tokenizer: unsupported template");
                seen_a = true;
            } else {
                const std::string name = e["SpecialToken"]["id"].s();
                const cj::Value& ids = p["special_tokens"][name]["ids"];
                for (const cj::Value& i : ids.arr) {
                    const int32_t t = i.i32();
                    if (t < 0 || t >= (int32_t)have_.size() || !have_[t]) throw std::runtime_error("tokenizer: template id outside the vocabulary");
                    (seen_a ? suffix_ : prefix_).push_back(t);
                }
            }
        }
        if (!seen_a) throw std::runtime_error("tokenizer: template without $A");
    }

    int32_t next_free_id() const {
        int32_t n = 0;
        for (int32_t i = (int32_t)have_.size() - 1; i >= 0; --i) if (have_[i]) { n = i + 1; break; }
        return n;
    }

    static constexpr int32_t kMaxId = 1 << 24;
    static constexpr size_t kMaxAdded = 256;  // code points: matching costs at most this per text position  // ids size the tables: a stray huge id must not size them

    static uint64_t key(int32_t a, int32_t b) { return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b; }

    std::string from_byte_level(const std::string& k) const {
        static const std::unordered_map<uint32_t, char> inv = [] {
            std::unordered_map<uint32_t, char> m;
            const auto& b2c = byte_to_cp();
            for (int b = 0; b < 256; ++b) m[b2c[b]] = (char)b;
            return m;
        }();
        std::string out;
        for (uint32_t cp : utf8_decode(k)) {
            auto it = inv.find(cp);
            if (it == inv.end()) throw std::runtime_error("tokenizer: vocabulary entry outside the byte-level alphabet");
            out += it->second;
        }
        return out;
    }

    // added tokens: leftmost-longest over the pass's tokens; the text between them goes to the next stage
    void split_added(const std::u32string& s, bool normalized_pass, std::vector<int32_t>& ids) const {
        size_t i = 0, start = 0;
        const size_t n = s.size();
        while (i < n) {
            const Added* best = nullptr;
            for (const Added& a : added_) {
                if (a.normalized != normalized_pass || a.content.size() > n - i) continue;
                if (s.compare(i, a.content.size(), a.content) == 0 && (!best || a.content.size() > best->content.size()))
                    best = &a;
            }
            if (!best) { ++i; continue; }
            size_t b = i, e = i + best->content.size();
            if (best->lstrip) while (b > start && is_space(s[b - 1])) --b;
            if (best->rstrip) while (e < n && is_space(s[e])) ++e;
            segment(s.substr(start, b - start), normalized_pass, ids);
            ids.push_back(best->id);
            i = start = e;
        }
        segment(s.substr(start), normalized_pass, ids);
    }

    void segment(const std::u32string& s, bool normalized_pass, std::vector<int32_t>& ids) const {
        if (s.empty()) return;
        if (!normalized_pass) {  // normalise, then split on the normalized added tokens
            split_added(nfc_ ? nfc(s) : s, true, ids);
            return;
        }
        for (const auto& [b, e] : pretokenize(s, ndig_, marks_)) bpe(utf8_encode(s, b, e), ids);
    }

    void bpe(const std::string& piece, std::vector<int32_t>& ids) const {
        if (ignore_merges_) {
            auto it = vocab_.find(to_byte_level(piece));
            if (it != vocab_.end()) { ids.push_back(it->second); return; }
        }
        // HF's merge loop: a heap of candidate pairs ordered by (rank, position), so the lowest-rank pair merges first
        // and, among equal ranks, the leftmost; entries made stale by an earlier merge are skipped. O(n log n) in the
        // piece length (a long piece of one letter class is one piece).
        const size_t n = piece.size();
        std::vector<int32_t> sym(n);
        std::vector<int> prev(n), next(n);
        for (size_t k = 0; k < n; ++k) {
            sym[k] = byte_id_[(unsigned char)piece[k]];
            prev[k] = (int)k - 1;
            next[k] = k + 1 < n ? (int)k + 1 : -1;
        }
        struct Cand { int32_t rank; int pos; int32_t merged; };
        auto worse = [](const Cand& x, const Cand& y) { return x.rank != y.rank ? x.rank > y.rank : x.pos > y.pos; };
        std::vector<Cand> heap;
        auto push = [&](int p) {
            if (p < 0 || next[p] < 0) return;
            auto it = merges_.find(key(sym[p], sym[next[p]]));
            if (it == merges_.end()) return;
            heap.push_back({it->second.first, p, it->second.second});
            std::push_heap(heap.begin(), heap.end(), worse);
        };
        for (size_t k = 0; k + 1 < n; ++k) push((int)k);
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), worse);
            const Cand c = heap.back();
            heap.pop_back();
            const int q = next[c.pos];
            if (sym[c.pos] < 0 || q < 0) continue;  // merged away, or no right neighbour any more
            // HF's validity rule: the pair now at pos must merge to the same id (it may be another pair with the same
            // result, e.g. ab + c after a + bc was queued; HF then merges it with the queued rank, and so does this)
            auto now = merges_.find(key(sym[c.pos], sym[q]));
            if (now == merges_.end() || now->second.second != c.merged) continue;
            sym[c.pos] = c.merged;
            sym[q] = -1;
            next[c.pos] = next[q];
            if (next[q] >= 0) prev[next[q]] = c.pos;
            push(prev[c.pos]);
            push(c.pos);
        }
        for (int k = 0; k >= 0 && n; k = next[k]) ids.push_back(sym[k]);
    }

    static std::string to_byte_level(const std::string& bytes) {
        std::string out;
        const auto& b2c = byte_to_cp();
        for (unsigned char c : bytes) utf8_append(out, b2c[c]);
        return out;
    }
};

}  // namespace carthage::tok
