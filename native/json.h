// Minimal JSON reader for the .cbin header (objects, arrays, strings, numbers, true/false/null). No dependencies.
#pragma once
#include <cctype>
#include <cerrno>
#include <climits>
#include <limits>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace cj {

struct Value {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Value> arr;
    std::map<std::string, Value> obj;
    std::vector<std::string> keys;  // obj's keys in document order (chat templates render dicts in that order)
    bool is_int = false;            // a number written without '.', 'e' or 'E' (Python json: int, else float)
    bool int_exact = false;         // is_int and the lexeme fits a long long exactly (ival)
    long long ival = 0;

    const Value& operator[](const std::string& k) const {
        auto it = obj.find(k);
        if (kind != Obj || it == obj.end()) throw std::runtime_error("json: missing key '" + k + "'");
        return it->second;
    }
    const Value& operator[](size_t i) const {
        if (kind != Arr || i >= arr.size()) throw std::runtime_error("json: bad index");
        return arr[i];
    }
    bool has(const std::string& k) const { return kind == Obj && obj.count(k); }
    double d() const { if (kind != Num) throw std::runtime_error("json: not a number"); return num; }
    // integers must be finite, integral and exactly representable (|v| <= 2^53): a cast of nan / inf / 1e300 is UB
    long long i() const {
        const double v = d();
        if (!(v >= -9007199254740992.0 && v <= 9007199254740992.0) || v != (double)(long long)v)
            throw std::runtime_error("json: not an exact integer");
        return (long long)v;
    }
    int i32() const {  // checked narrowing for int-typed fields (a silent wrap could pass later consistency checks)
        const long long v = i();
        if (v < INT_MIN || v > INT_MAX) throw std::runtime_error("json: integer out of int range");
        return (int)v;
    }
    const std::string& s() const { if (kind != Str) throw std::runtime_error("json: not a string"); return str; }
    bool tf() const { if (kind != Bool) throw std::runtime_error("json: not a bool"); return b; }
};

class Parser {
  public:
    explicit Parser(const std::string& t) : t_(t) {}
    Value parse() { Value v = value(); ws(); if (p_ != t_.size()) fail("trailing data"); return v; }

  private:
    const std::string& t_;
    size_t p_ = 0;
    int depth_ = 0;  // open objects / arrays: a deeply nested header must fail, not exhaust the stack
    [[noreturn]] void fail(const char* m) { throw std::runtime_error(std::string("json: ") + m + " at " + std::to_string(p_)); }
    void ws() { while (p_ < t_.size() && (t_[p_] == ' ' || t_[p_] == '\n' || t_[p_] == '\t' || t_[p_] == '\r')) ++p_; }
    char peek() { ws(); if (p_ >= t_.size()) fail("unexpected end"); return t_[p_]; }
    void expect(char c) { if (peek() != c) fail("unexpected character"); ++p_; }
    Value value() {
        char c = peek();
        Value v;
        if ((c == '{' || c == '[') && ++depth_ > 64) fail("nesting too deep");
        if (c == '{') {
            v.kind = Value::Obj; ++p_;
            if (peek() == '}') { ++p_; --depth_; return v; }
            for (;;) {
                std::string k = string();
                expect(':');
                // a repeated key is ambiguous (Python's json keeps the last value, this reader kept the first)
                std::string kk = k;
                if (!v.obj.emplace(std::move(k), value()).second) fail("duplicate key");
                v.keys.push_back(std::move(kk));
                if (peek() == ',') { ++p_; continue; }
                expect('}'); --depth_; return v;
            }
        }
        if (c == '[') {
            v.kind = Value::Arr; ++p_;
            if (peek() == ']') { ++p_; --depth_; return v; }
            for (;;) {
                v.arr.push_back(value());
                if (peek() == ',') { ++p_; continue; }
                expect(']'); --depth_; return v;
            }
        }
        if (c == '"') { v.kind = Value::Str; v.str = string(); return v; }
        if (t_.compare(p_, 4, "true") == 0) { p_ += 4; v.kind = Value::Bool; v.b = true; return v; }
        if (t_.compare(p_, 5, "false") == 0) { p_ += 5; v.kind = Value::Bool; return v; }
        if (t_.compare(p_, 4, "null") == 0) { p_ += 4; return v; }
        // RFC 8259 numbers, plus Python json's NaN / Infinity / -Infinity (json.dumps writes them: .cbin headers carry
        // Infinity); strtod alone also took "nan", "inf", "0x1p3", "+1", ".5"
        for (const char* special : {"NaN", "Infinity", "-Infinity"}) {
            const size_t len = std::char_traits<char>::length(special);
            if (t_.compare(p_, len, special) == 0) {
                p_ += len;
                v.kind = Value::Num;
                v.num = special[0] == 'N' ? std::numeric_limits<double>::quiet_NaN()
                                          : (special[0] == '-' ? -1 : 1) * std::numeric_limits<double>::infinity();
                return v;
            }
        }
        {
            size_t k = p_;
            if (k < t_.size() && t_[k] == '-') ++k;
            if (k >= t_.size() || !std::isdigit((unsigned char)t_[k])) fail("bad value");
            if (t_[k] == '0' && k + 1 < t_.size() && std::isdigit((unsigned char)t_[k + 1])) fail("bad number");
            while (k < t_.size() && std::isdigit((unsigned char)t_[k])) ++k;
            if (k < t_.size() && t_[k] == '.') {
                ++k;
                if (k >= t_.size() || !std::isdigit((unsigned char)t_[k])) fail("bad number");
                while (k < t_.size() && std::isdigit((unsigned char)t_[k])) ++k;
            }
            if (k < t_.size() && (t_[k] == 'e' || t_[k] == 'E')) {
                ++k;
                if (k < t_.size() && (t_[k] == '+' || t_[k] == '-')) ++k;
                if (k >= t_.size() || !std::isdigit((unsigned char)t_[k])) fail("bad number");
                while (k < t_.size() && std::isdigit((unsigned char)t_[k])) ++k;
            }
        }
        char* end = nullptr;
        v.num = std::strtod(t_.c_str() + p_, &end);
        if (end == t_.c_str() + p_) fail("bad value");
        v.kind = Value::Num;
        const size_t q = end - t_.c_str();
        v.is_int = true;  // within the number's own characters (a search to the end of the text was quadratic)
        for (size_t k = p_; k < q; ++k) if (t_[k] == '.' || t_[k] == 'e' || t_[k] == 'E') v.is_int = false;
        if (v.is_int) {  // the exact integer, not its double (2^53 + 1 must stay itself)
            errno = 0;
            char* ie = nullptr;
            const long long x = std::strtoll(t_.c_str() + p_, &ie, 10);
            v.int_exact = errno == 0 && ie == end;
            v.ival = x;
        }
        p_ = q;
        return v;
    }
    unsigned hex4() {  // exactly four hex digits (stoul took a prefix, a sign or blanks)
        if (p_ + 4 > t_.size()) fail("bad \\u");
        unsigned cp = 0;
        for (int j = 0; j < 4; ++j, ++p_) {
            const char x = t_[p_];
            if (!std::isxdigit((unsigned char)x)) fail("bad \\u");
            cp = cp * 16 + (x <= '9' ? x - '0' : (x | 0x20) - 'a' + 10);
        }
        return cp;
    }
    std::string string() {
        expect('"');
        std::string out;
        while (p_ < t_.size() && t_[p_] != '"') {
            char c = t_[p_++];
            if (c == '\\') {
                if (p_ >= t_.size()) fail("bad escape");
                char e = t_[p_++];
                switch (e) {
                    case 'n': out += '\n'; break; case 't': out += '\t'; break; case 'r': out += '\r'; break;
                    case 'b': out += '\b'; break; case 'f': out += '\f'; break;
                    case 'u': {  // \uXXXX; a UTF-16 surrogate pair is one code point (json.dumps writes non-BMP so)
                        unsigned cp = hex4();
                        if (cp >= 0xDC00 && cp <= 0xDFFF) fail("lone low surrogate");
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (p_ + 2 > t_.size() || t_[p_] != '\\' || t_[p_ + 1] != 'u') fail("lone high surrogate");
                            p_ += 2;
                            const unsigned lo = hex4();
                            if (lo < 0xDC00 || lo > 0xDFFF) fail("lone high surrogate");
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        }
                        if (cp < 0x80) out += (char)cp;
                        else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
                        else if (cp < 0x10000) { out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
                        else {
                            out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F));
                            out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
                        }
                        break;
                    }
                    case '"': case '\\': case '/': out += e; break;
                    default: fail("bad escape");  // RFC 8259: only these escapes
                }
            } else {
                if ((unsigned char)c < 0x20) fail("raw control character in a string");  // RFC 8259
                out += c;
            }
        }
        expect('"');
        if (!valid_utf8(out)) fail("string is not valid UTF-8");
        return out;
    }
    static bool valid_utf8(const std::string& s) {  // strict: no overlongs, surrogates or code points past U+10FFFF
        for (size_t i = 0; i < s.size();) {
            const unsigned char c = (unsigned char)s[i];
            size_t n;
            unsigned char lo = 0x80, hi = 0xBF;
            if (c < 0x80) { ++i; continue; }
            if (c >= 0xC2 && c <= 0xDF) n = 2;
            else if (c >= 0xE0 && c <= 0xEF) { n = 3; if (c == 0xE0) lo = 0xA0; if (c == 0xED) hi = 0x9F; }
            else if (c >= 0xF0 && c <= 0xF4) { n = 4; if (c == 0xF0) lo = 0x90; if (c == 0xF4) hi = 0x8F; }
            else return false;
            if (i + n > s.size()) return false;
            for (size_t k = 1; k < n; ++k) {
                const unsigned char x = (unsigned char)s[i + k];
                if (k == 1 ? (x < lo || x > hi) : (x < 0x80 || x > 0xBF)) return false;
            }
            i += n;
        }
        return true;
    }
};

inline Value parse(const std::string& text) { return Parser(text).parse(); }

}  // namespace cj
