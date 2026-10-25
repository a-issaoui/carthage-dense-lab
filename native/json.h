// Minimal JSON reader for the .cbin header (objects, arrays, strings, numbers, true/false/null). No dependencies.
#pragma once
#include <climits>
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
    [[noreturn]] void fail(const char* m) { throw std::runtime_error(std::string("json: ") + m + " at " + std::to_string(p_)); }
    void ws() { while (p_ < t_.size() && (t_[p_] == ' ' || t_[p_] == '\n' || t_[p_] == '\t' || t_[p_] == '\r')) ++p_; }
    char peek() { ws(); if (p_ >= t_.size()) fail("unexpected end"); return t_[p_]; }
    void expect(char c) { if (peek() != c) fail("unexpected character"); ++p_; }
    Value value() {
        char c = peek();
        Value v;
        if (c == '{') {
            v.kind = Value::Obj; ++p_;
            if (peek() == '}') { ++p_; return v; }
            for (;;) {
                std::string k = string();
                expect(':');
                v.obj.emplace(std::move(k), value());
                if (peek() == ',') { ++p_; continue; }
                expect('}'); return v;
            }
        }
        if (c == '[') {
            v.kind = Value::Arr; ++p_;
            if (peek() == ']') { ++p_; return v; }
            for (;;) {
                v.arr.push_back(value());
                if (peek() == ',') { ++p_; continue; }
                expect(']'); return v;
            }
        }
        if (c == '"') { v.kind = Value::Str; v.str = string(); return v; }
        if (t_.compare(p_, 4, "true") == 0) { p_ += 4; v.kind = Value::Bool; v.b = true; return v; }
        if (t_.compare(p_, 5, "false") == 0) { p_ += 5; v.kind = Value::Bool; return v; }
        if (t_.compare(p_, 4, "null") == 0) { p_ += 4; return v; }
        char* end = nullptr;
        v.num = std::strtod(t_.c_str() + p_, &end);
        if (end == t_.c_str() + p_) fail("bad value");
        v.kind = Value::Num;
        p_ = end - t_.c_str();
        return v;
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
                    case 'u': {  // \uXXXX (BMP only; the header is ASCII)
                        if (p_ + 4 > t_.size()) fail("bad \\u");
                        unsigned cp = std::stoul(t_.substr(p_, 4), nullptr, 16); p_ += 4;
                        if (cp < 0x80) out += (char)cp;
                        else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
                        else { out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
                        break;
                    }
                    default: out += e;
                }
            } else out += c;
        }
        expect('"');
        return out;
    }
};

inline Value parse(const std::string& text) { return Parser(text).parse(); }

}  // namespace cj
