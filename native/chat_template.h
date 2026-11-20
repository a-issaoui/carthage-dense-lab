// ROADMAP R1: native renderer for the Jinja subset HF chat templates use, character for character with transformers'
// apply_chat_template (jinja2 3.1 ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True), its tojson =
// json.dumps(ensure_ascii=False), raise_exception, strftime_now); tests/test_chat_template_native.py compares them.
//
// Supported, everything else refused at parse or render time (never approximated):
//   tags        {{ }}, {% %}, {# #} with '-' / '+' whitespace control; if / elif / else, for (one target, optional
//               `if` filter is refused), set (name or namespace attribute)
//   expressions literals (strings, ints, floats, true / false / none in either case, lists), names, attribute / item /
//               slice access, calls of the methods and globals below, the conditional `a if c else b`, or / and / not,
//               == != < <= > >= in, not in, + - * / // % ~, unary - and +, filters and `is` tests
//   filters     length, count, tojson(indent=, ensure_ascii=, sort_keys=), trim, string, lower, upper, first, last,
//               join, default(value), list (of a list, a string or a dict's keys)
//   tests       defined, undefined, none, string, number, integer, float, mapping, iterable, sequence, boolean, true,
//               false, odd, even
//   methods     str: startswith, endswith, split, strip, lstrip, rstrip, lower and upper (ASCII text), replace;
//               dict: get, keys, values
//   globals     namespace(...), raise_exception(msg), strftime_now(fmt) (local time, as Python; only the directives
//               C and Python format identically)
// Python semantics are kept where the templates depend on them: str() of values, truthiness, len in code points,
// slicing, `in`, json.dumps formatting (key order, separators, escapes, float repr). Undefined renders as "", is
// falsy, and raises on attribute access, as jinja2's default Undefined.
#pragma once

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "tokenizer.h"  // UTF-8 helpers (utf8_decode / utf8_encode)

namespace carthage::tmpl {

struct TemplateError : std::invalid_argument {  // a refusal of this template / context, never a process failure
    using std::invalid_argument::invalid_argument;
};

// ---- values

struct Value;
using List = std::vector<Value>;
using Dict = std::vector<std::pair<std::string, Value>>;  // insertion order, as Python dicts

struct Value {
    enum Kind { Undef, None, Bool, Int, Float, Str, Lst, Map, Ns } kind = Undef;
    bool b = false;
    long long i = 0;
    double f = 0;
    std::string s;
    std::shared_ptr<List> l;  // Lst
    std::shared_ptr<Dict> m;  // Map and Ns (a namespace is a mutable dict)

    static Value none() { Value v; v.kind = None; return v; }
    static Value boolean(bool x) { Value v; v.kind = Bool; v.b = x; return v; }
    static Value integer(long long x) { Value v; v.kind = Int; v.i = x; return v; }
    static Value real(double x) { Value v; v.kind = Float; v.f = x; return v; }
    static Value str(std::string x) { Value v; v.kind = Str; v.s = std::move(x); return v; }
    static Value list(List x = {}) { Value v; v.kind = Lst; v.l = std::make_shared<List>(std::move(x)); return v; }
    static Value dict(Dict x = {}) { Value v; v.kind = Map; v.m = std::make_shared<Dict>(std::move(x)); return v; }

    const Value* find(const std::string& k) const {
        if (kind != Map && kind != Ns) return nullptr;
        for (const auto& kv : *m) if (kv.first == k) return &kv.second;
        return nullptr;
    }
};

inline Value from_json(const cj::Value& j) {
    switch (j.kind) {
        case cj::Value::Null: return Value::none();
        case cj::Value::Bool: return Value::boolean(j.b);
        case cj::Value::Num:
            if (j.is_int) {
                if (!j.int_exact) throw TemplateError("chat template: integer outside the 64-bit range");
                return Value::integer(j.ival);
            }
            return Value::real(j.num);
        case cj::Value::Str: return Value::str(j.str);
        case cj::Value::Arr: {
            List l;
            for (const auto& x : j.arr) l.push_back(from_json(x));
            return Value::list(std::move(l));
        }
        case cj::Value::Obj: {
            Dict d;
            for (const auto& k : j.keys) d.emplace_back(k, from_json(j.obj.at(k)));
            return Value::dict(std::move(d));
        }
    }
    return Value();
}

inline size_t cp_len(const std::string& s) {
    size_t n = 0;
    for (unsigned char c : s) n += (c & 0xC0) != 0x80;
    return n;
}

inline bool truthy(const Value& v) {
    switch (v.kind) {
        case Value::Undef: case Value::None: return false;
        case Value::Bool: return v.b;
        case Value::Int: return v.i != 0;
        case Value::Float: return v.f != 0.0;
        case Value::Str: return !v.s.empty();
        case Value::Lst: return !v.l->empty();
        case Value::Map: return !v.m->empty();
        case Value::Ns: return true;
    }
    return false;
}

// Python float repr: the shortest decimal that round-trips, in repr's exponent rules
inline std::string py_float(double x) {
    if (std::isnan(x)) return "nan";
    if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
    char buf[40];
    for (int p = 1; p <= 17; ++p) {
        std::snprintf(buf, sizeof buf, "%.*e", p - 1, x);
        if (std::strtod(buf, nullptr) == x) break;
    }
    // buf = d.ddde[+-]XX ; rebuild as Python: fixed when -4 <= exp < 16, else d.ddde[+-]XX (2-digit exponent)
    std::string m(buf);
    const size_t e = m.find('e');
    int ex = std::atoi(m.c_str() + e + 1);
    std::string digits;
    bool neg = m[0] == '-';
    for (size_t k = neg ? 1 : 0; k < e; ++k) if (m[k] != '.') digits += m[k];
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    std::string out = neg ? "-" : "";
    if (ex >= -4 && ex < 16) {
        if (ex >= 0) {
            if ((int)digits.size() <= ex + 1) out += digits + std::string(ex + 1 - digits.size(), '0') + ".0";
            else out += digits.substr(0, ex + 1) + "." + digits.substr(ex + 1);
        } else {
            out += "0." + std::string(-ex - 1, '0') + digits;
        }
    } else {
        out += digits.substr(0, 1);
        if (digits.size() > 1) out += "." + digits.substr(1);
        char eb[16];
        std::snprintf(eb, sizeof eb, "e%c%02d", ex < 0 ? '-' : '+', std::abs(ex));
        out += eb;
    }
    return out;
}

std::string py_repr(const Value& v);

inline std::string py_str(const Value& v) {  // str(v) as Python prints it (jinja2 renders values with str)
    switch (v.kind) {
        case Value::Undef: return "";
        case Value::None: return "None";
        case Value::Bool: return v.b ? "True" : "False";
        case Value::Int: return std::to_string(v.i);
        case Value::Float: return py_float(v.f);
        case Value::Str: return v.s;
        default: return py_repr(v);
    }
}

inline std::string py_quote(const std::string& s) {
    for (uint32_t c : tok::utf8_decode(s))  // Python repr escapes non-printable code points (no category table here)
        if (c >= 0x80 && !tok::is_letter(c) && !tok::is_number(c))
            throw TemplateError("chat template: repr of a string with non-ASCII symbols is not supported");
    const bool dq = s.find('\'') != std::string::npos && s.find('"') == std::string::npos;
    const char q = dq ? '"' : '\'';
    std::string o(1, q);
    for (unsigned char c : s) {
        if (c == '\\') o += "\\\\";
        else if (c == (unsigned char)q) { o += '\\'; o += (char)c; }
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c < 0x20 || c == 0x7F) { char b[8]; std::snprintf(b, sizeof b, "\\x%02x", c); o += b; }
        else o += (char)c;
    }
    return o + q;
}

inline std::string py_repr(const Value& v) {
    switch (v.kind) {
        case Value::Str: return py_quote(v.s);
        case Value::Lst: {
            std::string o = "[";
            for (size_t k = 0; k < v.l->size(); ++k) { if (k) o += ", "; o += py_repr((*v.l)[k]); }
            return o + "]";
        }
        case Value::Map: {
            std::string o = "{";
            for (size_t k = 0; k < v.m->size(); ++k) {
                if (k) o += ", ";
                o += py_quote((*v.m)[k].first) + ": " + py_repr((*v.m)[k].second);
            }
            return o + "}";
        }
        case Value::Ns: throw TemplateError("chat template: rendering a namespace is not supported");
        default: return py_str(v);
    }
}

// json.dumps(x, ensure_ascii=..., indent=..., sort_keys=...) with Python's default separators
inline void json_str(std::string& o, const std::string& s, bool ascii) {
    o += '"';
    const std::u32string u = tok::utf8_decode(s);
    for (uint32_t c : u) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            default:
                if (c < 0x20 || (ascii && c > 0x7E)) {
                    char b[16];
                    if (c > 0xFFFF) {
                        const uint32_t x = c - 0x10000;
                        std::snprintf(b, sizeof b, "\\u%04x\\u%04x", 0xD800 + (x >> 10), 0xDC00 + (x & 0x3FF));
                    } else {
                        std::snprintf(b, sizeof b, "\\u%04x", c);
                    }
                    o += b;
                } else {
                    tok::utf8_append(o, c);
                }
        }
    }
    o += '"';
}

// indent < 0 = None (compact); Python indents negative or zero widths with newlines and no spaces, so the caller
// passes max(indent, 0) for any given indent. tight: separators=(",", ":") (with indent < 0; the /v1/messages
// input_json_delta, native/anthropic_map.h)
inline void json_dump(std::string& o, const Value& v, bool ascii, int indent, bool sort, int depth, bool tight = false) {
    auto nl = [&](int d) { if (indent >= 0) { o += '\n'; o += std::string((size_t)indent * d, ' '); } };
    const char* item_sep = indent >= 0 || tight ? "," : ", ";
    switch (v.kind) {
        case Value::Undef: throw TemplateError("chat template: tojson of an undefined value");
        case Value::None: o += "null"; return;
        case Value::Bool: o += v.b ? "true" : "false"; return;
        case Value::Int: o += std::to_string(v.i); return;
        case Value::Float:
            if (std::isnan(v.f)) o += "NaN";
            else if (std::isinf(v.f)) o += v.f > 0 ? "Infinity" : "-Infinity";
            else o += py_float(v.f);
            return;
        case Value::Str: json_str(o, v.s, ascii); return;
        case Value::Lst:
            if (v.l->empty()) { o += "[]"; return; }
            o += '[';
            for (size_t k = 0; k < v.l->size(); ++k) {
                if (k) o += item_sep;
                nl(depth + 1);
                json_dump(o, (*v.l)[k], ascii, indent, sort, depth + 1, tight);
            }
            nl(depth);
            o += ']';
            return;
        case Value::Map: case Value::Ns: {
            if (v.m->empty()) { o += "{}"; return; }
            std::vector<const std::pair<std::string, Value>*> items;
            for (const auto& kv : *v.m) items.push_back(&kv);
            if (sort) std::stable_sort(items.begin(), items.end(), [](auto* a, auto* b) { return a->first < b->first; });
            o += '{';
            for (size_t k = 0; k < items.size(); ++k) {
                if (k) o += item_sep;
                nl(depth + 1);
                json_str(o, items[k]->first, ascii);
                o += tight ? ":" : ": ";
                json_dump(o, items[k]->second, ascii, indent, sort, depth + 1, tight);
            }
            nl(depth);
            o += '}';
            return;
        }
    }
}

// ---- lexer: text / {{ expr }} / {% stmt %} with jinja2's whitespace rules (trim_blocks, lstrip_blocks, - and +)

struct Piece {
    enum Kind { Text, Expr, Stmt } kind;
    std::string body;
};

inline std::vector<Piece> lex(const std::string& t) {
    // jinja2 works on the source: lstrip_blocks removes the spaces / tabs between a line start (or the template start)
    // and a block or comment tag; trim_blocks removes one '\n' right after one; '-' strips all whitespace on that side
    // (overriding both), '+' disables lstrip_blocks for that tag
    std::vector<Piece> out;
    std::string text;
    size_t i = 0;
    const size_t n = t.size();
    bool strip_ws = false, trim_nl = false;
    auto flush = [&] { if (!text.empty()) { out.push_back({Piece::Text, text}); text.clear(); } };
    while (i <= n) {
        size_t p = i;
        while (p + 1 < n && !(t[p] == '{' && (t[p + 1] == '{' || t[p + 1] == '%' || t[p + 1] == '#'))) ++p;
        if (p + 1 >= n) p = n;
        std::string chunk = t.substr(i, p - i);
        if (strip_ws) {
            size_t k = 0;
            while (k < chunk.size() && std::isspace((unsigned char)chunk[k])) ++k;
            chunk.erase(0, k);
        } else if (trim_nl && !chunk.empty() && chunk[0] == '\n') {
            chunk.erase(0, 1);
        }
        if (p == n) { text += chunk; break; }
        const char kind = t[p + 1];
        const char mod = p + 2 < n ? t[p + 2] : 0;
        const bool blockish = kind == '%' || kind == '#';
        if (mod == '-') {
            size_t k = chunk.size();
            while (k > 0 && std::isspace((unsigned char)chunk[k - 1])) --k;
            chunk.resize(k);
        } else if (blockish && mod != '+') {
            size_t k = p;  // source-level: only spaces / tabs back to a line start
            while (k > i && (t[k - 1] == ' ' || t[k - 1] == '\t')) --k;
            const bool line_start = k == 0 || t[k - 1] == '\n';
            if (line_start) chunk.resize(chunk.size() - std::min(chunk.size(), p - k));  // (a '-' before may have taken them)
        }
        text += chunk;
        const std::string close = kind == '{' ? "}}" : kind == '%' ? "%}" : "#}";
        const size_t body = p + 2 + ((mod == '-' || mod == '+') ? 1 : 0);
        size_t c = std::string::npos;
        if (kind == '#') {
            c = t.find(close, body);
        } else {  // a closing delimiter inside a string literal does not end the tag
            char q = 0;
            for (size_t k = body; k + 1 < n; ++k) {
                if (q) { if (t[k] == '\\') ++k; else if (t[k] == q) q = 0; continue; }
                if (t[k] == '\'' || t[k] == '"') { q = t[k]; continue; }
                if (t.compare(k, 2, close) == 0) { c = k; break; }
            }
        }
        if (c == std::string::npos) throw TemplateError("chat template: unclosed tag");
        const bool minus_r = c > body && t[c - 1] == '-';
        const bool plus_r = blockish && c > body && t[c - 1] == '+';  // `+%}`: no trim_blocks for this tag
        const std::string inner = t.substr(body, c - body - ((minus_r || plus_r) ? 1 : 0));
        if (kind == '{') { flush(); out.push_back({Piece::Expr, inner}); }
        else if (kind == '%') { flush(); out.push_back({Piece::Stmt, inner}); }
        strip_ws = minus_r;
        trim_nl = !minus_r && !plus_r && blockish;
        i = c + 2;
    }
    flush();
    return out;
}

// ---- expression tokens and AST

struct Tok {
    enum K { Name, Str, Int, Float, Op, End } k;
    std::string s;
    long long i = 0;
    double f = 0;
};

inline std::vector<Tok> tokenize(const std::string& s) {
    std::vector<Tok> out;
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const char c = s[i];
        if (std::isspace((unsigned char)c)) { ++i; continue; }
        if (std::isalpha((unsigned char)c) || c == '_') {
            size_t j = i;
            while (j < n && (std::isalnum((unsigned char)s[j]) || s[j] == '_')) ++j;
            out.push_back({Tok::Name, s.substr(i, j - i)});
            i = j;
            continue;
        }
        if (std::isdigit((unsigned char)c)) {
            size_t j = i;
            while (j < n && (std::isdigit((unsigned char)s[j]) || s[j] == '_')) ++j;
            bool fl = false;
            if (j + 1 < n && s[j] == '.' && std::isdigit((unsigned char)s[j + 1])) {
                fl = true;
                ++j;
                while (j < n && std::isdigit((unsigned char)s[j])) ++j;
            }
            if (j < n && (s[j] == 'e' || s[j] == 'E')) throw TemplateError("chat template: exponent literals are not supported");
            std::string num;
            for (size_t k = i; k < j; ++k) if (s[k] != '_') num += s[k];
            Tok t{fl ? Tok::Float : Tok::Int, num};
            if (fl) {
                t.f = std::strtod(num.c_str(), nullptr);
            } else {
                errno = 0;
                char* e = nullptr;
                t.i = std::strtoll(num.c_str(), &e, 10);
                if (errno || *e) throw TemplateError("chat template: integer literal outside the 64-bit range");
            }
            out.push_back(t);
            i = j;
            continue;
        }
        if (c == '\'' || c == '"') {
            std::string v;
            size_t j = i + 1;
            for (; j < n && s[j] != c; ++j) {
                if (s[j] != '\\') { v += s[j]; continue; }
                if (++j >= n) break;
                switch (s[j]) {
                    case 'n': v += '\n'; break; case 't': v += '\t'; break; case 'r': v += '\r'; break;
                    case '\\': v += '\\'; break; case '\'': v += '\''; break; case '"': v += '"'; break;
                    case '0': v += '\0'; break; case 'a': v += '\a'; break; case 'b': v += '\b'; break;
                    case 'f': v += '\f'; break; case 'v': v += '\v'; break;
                    case 'x': case 'u': case 'U': {
                        const int len = s[j] == 'x' ? 2 : s[j] == 'u' ? 4 : 8;
                        if (j + len >= n) throw TemplateError("chat template: bad escape");
                        uint32_t cp = 0;
                        for (int k = 1; k <= len; ++k) {
                            const char x = s[j + k];
                            if (!std::isxdigit((unsigned char)x)) throw TemplateError("chat template: bad escape");
                            cp = cp * 16 + (x <= '9' ? x - '0' : (x | 0x20) - 'a' + 10);
                        }
                        if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) throw TemplateError("chat template: bad escape");
                        tok::utf8_append(v, cp);
                        j += len;
                        break;
                    }
                    case '\n': break;  // line continuation
                    default: v += '\\'; v += s[j];  // Python keeps unknown escapes
                }
            }
            if (j >= n) throw TemplateError("chat template: unterminated string");
            out.push_back({Tok::Str, v});
            i = j + 1;
            continue;
        }
        static const char* ops3[] = {"**", "//", "==", "!=", "<=", ">="};
        bool two = false;
        for (const char* o : ops3) if (s.compare(i, 2, o) == 0) { out.push_back({Tok::Op, o}); i += 2; two = true; break; }
        if (two) continue;
        if (std::string("+-*/%~<>=()[]{}.,:|").find(c) == std::string::npos) throw TemplateError(std::string("chat template: unexpected character ") + c);
        out.push_back({Tok::Op, std::string(1, c)});
        ++i;
    }
    out.push_back({Tok::End, ""});
    return out;
}

struct Node;
using NodeP = std::shared_ptr<Node>;
struct Node {
    enum K { Lit, Name, ListLit, DictLit, Attr, Item, Slice, Call, Filter, Test, Unary, Binary, Compare, Cond, And, Or, Not } k;
    Value lit;
    std::string name;  // Name / Attr / Call method / Filter / Test / operator
    std::vector<NodeP> args;  // operands / call arguments / list items
    std::vector<std::pair<std::string, NodeP>> kwargs;
    bool negate = false;  // `is not` / `not in`
    bool method = false;  // Call: args[0] is the receiver
    std::vector<std::string> ops;  // Compare: between args[i] and args[i + 1] ("not in" spelled out)
};

class ExprParser {
  public:
    explicit ExprParser(std::vector<Tok> t, bool condexpr = true) : t_(std::move(t)), condexpr_(condexpr) {}
    NodeP parse_all() { NodeP e = condexpr_ ? expr() : or_(); if (t_[p_].k != Tok::End) err("trailing tokens"); return e; }
    NodeP expr() { return cond(); }
    const Tok& peek() const { return t_[p_]; }
    bool at_name(const char* s) const { return t_[p_].k == Tok::Name && t_[p_].s == s; }
    bool at_op(const char* s) const { return t_[p_].k == Tok::Op && t_[p_].s == s; }
    void expect_op(const char* s) { if (!at_op(s)) err(std::string("expected ") + s); ++p_; }
    std::string name() { if (t_[p_].k != Tok::Name) err("expected a name"); return t_[p_++].s; }
    bool done() const { return t_[p_].k == Tok::End; }
    [[noreturn]] void err(const std::string& m) const { throw TemplateError("chat template: " + m + " near '" + t_[p_].s + "'"); }

  private:
    std::vector<Tok> t_;
    size_t p_ = 0;
    bool condexpr_ = true;  // jinja2: an if / elif condition and a for iterable take no `a if c else b`

    static NodeP mk(Node::K k, std::vector<NodeP> a = {}, std::string nm = "") {
        auto n = std::make_shared<Node>();
        n->k = k;
        n->args = std::move(a);
        n->name = std::move(nm);
        return n;
    }
    NodeP cond() {
        NodeP a = or_();
        if (at_name("if")) {
            ++p_;
            NodeP c = or_();
            NodeP b;
            if (at_name("else")) { ++p_; b = cond(); }
            else b = mk(Node::Lit);  // jinja2: an undefined value when the condition fails and there is no else
            return mk(Node::Cond, {c, a, b});
        }
        return a;
    }
    NodeP or_() { NodeP a = and_(); while (at_name("or")) { ++p_; a = mk(Node::Or, {a, and_()}); } return a; }
    NodeP and_() { NodeP a = not_(); while (at_name("and")) { ++p_; a = mk(Node::And, {a, not_()}); } return a; }
    NodeP not_() { if (at_name("not")) { ++p_; return mk(Node::Not, {not_()}); } return compare(); }
    NodeP compare() {  // a < b < c is (a < b) and (b < c), b evaluated once (jinja2 / Python chaining)
        NodeP first = math1();
        NodeP c = mk(Node::Compare, {first});
        for (;;) {
            static const char* ops[] = {"==", "!=", "<=", ">=", "<", ">"};
            std::string op;
            for (const char* o : ops) if (at_op(o)) { op = o; break; }
            if (!op.empty()) ++p_;
            else if (at_name("in")) { op = "in"; ++p_; }
            else if (at_name("not") && t_[p_ + 1].k == Tok::Name && t_[p_ + 1].s == "in") { op = "not in"; p_ += 2; }
            else break;
            c->ops.push_back(op);
            c->args.push_back(math1());
        }
        return c->ops.empty() ? first : c;
    }
    NodeP math1() {
        NodeP a = concat();
        while (at_op("+") || at_op("-")) { const std::string o = t_[p_++].s; a = mk(Node::Binary, {a, concat()}, o); }
        return a;
    }
    NodeP concat() { NodeP a = math2(); while (at_op("~")) { ++p_; a = mk(Node::Binary, {a, math2()}, "~"); } return a; }
    NodeP math2() {
        NodeP a = pow_();
        while (at_op("*") || at_op("/") || at_op("//") || at_op("%")) { const std::string o = t_[p_++].s; a = mk(Node::Binary, {a, pow_()}, o); }
        return a;
    }
    NodeP pow_() { NodeP a = unary(); while (at_op("**")) { ++p_; a = mk(Node::Binary, {a, unary()}, "**"); } return a; }
    NodeP unary() {
        if (at_op("-") || at_op("+")) { const std::string o = t_[p_++].s; return mk(Node::Unary, {unary()}, o); }
        return filters(postfix(primary()));
    }
    void call_args(NodeP& n) {
        expect_op("(");
        while (!at_op(")")) {
            if (t_[p_].k == Tok::Name && t_[p_ + 1].k == Tok::Op && t_[p_ + 1].s == "=") {
                const std::string k = t_[p_].s;
                p_ += 2;
                for (const auto& kv : n->kwargs) if (kv.first == k) err("duplicate keyword argument " + k);
                n->kwargs.emplace_back(k, expr());
            } else {
                if (!n->kwargs.empty()) err("positional argument after a keyword argument");
                n->args.push_back(expr());
            }
            if (!at_op(",")) break;
            ++p_;
        }
        expect_op(")");
    }
    NodeP filters(NodeP a) {
        for (;;) {
            if (at_op("|")) {
                ++p_;
                NodeP f = mk(Node::Filter, {a}, name());
                if (at_op("(")) call_args(f);
                a = f;
                continue;
            }
            if (at_name("is")) {
                ++p_;
                bool neg = false;
                if (at_name("not")) { ++p_; neg = true; }
                NodeP tst = mk(Node::Test, {a}, name());
                tst->negate = neg;
                a = tst;
                continue;
            }
            return a;
        }
    }
    NodeP postfix(NodeP a) {
        for (;;) {
            if (at_op(".")) {
                ++p_;
                const std::string attr = name();
                if (at_op("(")) { NodeP c = mk(Node::Call, {a}, attr); c->method = true; call_args(c); a = c; }
                else a = mk(Node::Attr, {a}, attr);
                continue;
            }
            if (at_op("[")) {
                ++p_;
                NodeP lo, hi, st;
                if (!at_op(":")) lo = expr();
                if (at_op(":")) {
                    ++p_;
                    if (!at_op("]") && !at_op(":")) hi = expr();
                    if (at_op(":")) { ++p_; if (!at_op("]")) st = expr(); }
                    expect_op("]");
                    a = mk(Node::Slice, {a, lo, hi, st});
                    continue;
                }
                expect_op("]");
                a = mk(Node::Item, {a, lo});
                continue;
            }
            if (at_op("(")) {
                if (a->k != Node::Name) err("only global functions and methods can be called");
                NodeP c = mk(Node::Call, {}, a->name);
                call_args(c);
                a = c;
                continue;
            }
            return a;
        }
    }
    NodeP primary() {
        const Tok& t = t_[p_];
        if (t.k == Tok::Str) {
            std::string s = t.s;
            ++p_;
            while (t_[p_].k == Tok::Str) s += t_[p_++].s;  // adjacent literals concatenate
            NodeP n = mk(Node::Lit);
            n->lit = Value::str(s);
            return n;
        }
        if (t.k == Tok::Int) { ++p_; NodeP n = mk(Node::Lit); n->lit = Value::integer(t.i); return n; }
        if (t.k == Tok::Float) { ++p_; NodeP n = mk(Node::Lit); n->lit = Value::real(t.f); return n; }
        if (t.k == Tok::Name) {
            ++p_;
            NodeP n = mk(Node::Lit);
            if (t.s == "true" || t.s == "True") n->lit = Value::boolean(true);
            else if (t.s == "false" || t.s == "False") n->lit = Value::boolean(false);
            else if (t.s == "none" || t.s == "None") n->lit = Value::none();
            else return mk(Node::Name, {}, t.s);
            return n;
        }
        if (t.k == Tok::Op && t.s == "(") {
            ++p_;
            NodeP e = expr();
            if (at_op(",")) err("tuples are not supported");
            expect_op(")");
            return e;
        }
        if (t.k == Tok::Op && t.s == "[") {
            ++p_;
            NodeP l = mk(Node::ListLit);
            while (!at_op("]")) { l->args.push_back(expr()); if (!at_op(",")) break; ++p_; }
            expect_op("]");
            return l;
        }
        if (t.k == Tok::Op && t.s == "{") {
            ++p_;
            NodeP d = mk(Node::DictLit);
            while (!at_op("}")) {
                d->args.push_back(expr());
                expect_op(":");
                d->args.push_back(expr());
                if (!at_op(",")) break;
                ++p_;
            }
            expect_op("}");
            return d;
        }
        err("unexpected token");
    }
};

// ---- statements

struct Stmt;
using StmtP = std::shared_ptr<Stmt>;
struct Stmt {
    enum K { Text, Output, If, For, Set, Macro } k;
    std::string text;                                   // Text
    NodeP expr;                                         // Output / For iterable / Set value
    std::vector<std::pair<NodeP, std::vector<StmtP>>> branches;  // If: (condition or null for else, body)
    std::string var, attr;                              // For target / Set name (attr: namespace attribute) / Macro name
    std::vector<std::string> vars;                      // For targets (1 or 2: a pair unpacks) / Macro parameters
    NodeP cond;                                         // For: the loop filter (for x in y if cond), or null
    std::vector<StmtP> body;                            // For / Macro body
    std::vector<NodeP> defaults;                        // Macro: each parameter's default (a literal) or null
    // For: the names the body assigns, and whether each starts from the enclosing value (the body reads it before
    // assigning it) or undefined (jinja2's frame symbols; see Template::frame_locals)
    std::vector<std::pair<std::string, bool>> locals;
};

class Template {
  public:
    explicit Template(const std::string& src) {
        // jinja2 normalises \r\n and \r to \n, then (keep_trailing_newline=False) drops one trailing newline
        std::string norm;
        norm.reserve(src.size());
        for (size_t k = 0; k < src.size(); ++k) {
            if (src[k] == '\r') { norm += '\n'; if (k + 1 < src.size() && src[k + 1] == '\n') ++k; }
            else norm += src[k];
        }
        if (!norm.empty() && norm.back() == '\n') norm.pop_back();
        pieces_ = lex(norm);
        size_t i = 0;
        body_ = block(i, {});
        if (i != pieces_.size()) throw TemplateError("chat template: unexpected tag " + pieces_[i].body);
        root_locals_ = frame_locals(body_, {});
    }

    std::string render(const Dict& ctx) const {
        std::vector<std::shared_ptr<Dict>> scopes{std::make_shared<Dict>(ctx), std::make_shared<Dict>()};
        for (const auto& [n, from_outer] : root_locals_) if (!from_outer) scopes.back()->emplace_back(n, Value());
        std::string out;
        exec(body_, scopes, out);
        return out;
    }

  private:
    std::vector<Piece> pieces_;
    std::vector<StmtP> body_;
    std::vector<std::pair<std::string, bool>> root_locals_;
    std::vector<std::pair<std::string, StmtP>> macros_;  // defined at parse time, top level

    // jinja2 (compiler / idtracking) gives each frame (the template, each for body) one symbol per name it assigns.
    // Its start value: the enclosing value when the frame's first reference to the name is a read, or an assignment
    // inside an if / elif / else branch (branch_update resolves it), or an unconditional assignment while an
    // enclosing frame references the name (an alias); undefined for an unconditional first assignment that no
    // enclosing frame references (so a nested loop reading it before the assignment sees undefined, whatever the
    // context holds). A nested for body is its own frame: its references do not count for this one.
    enum Ref { Load, Store, CondStore };
    static void names_in(const Node& n, std::vector<std::string>& out) {
        if (n.k == Node::Name) out.push_back(n.name);
        for (const auto& a : n.args) if (a) names_in(*a, out);
        for (const auto& kv : n.kwargs) names_in(*kv.second, out);
    }
    static void scan(const std::vector<StmtP>& body, bool cond, std::vector<std::pair<std::string, Ref>>& first) {
        auto note = [&](const std::string& nm, Ref r) {
            for (const auto& f : first) if (f.first == nm) return;
            first.emplace_back(nm, r);
        };
        auto loads = [&](const NodeP& e) { std::vector<std::string> v; if (e) names_in(*e, v); for (auto& x : v) note(x, Load); };
        for (const StmtP& st : body) {
            switch (st->k) {
                case Stmt::Text: break;
                case Stmt::Output: loads(st->expr); break;
                case Stmt::If: for (const auto& [c, b] : st->branches) { loads(c); scan(b, true, first); } break;
                case Stmt::Set:
                    loads(st->expr);
                    note(st->var, st->attr.empty() ? (cond ? CondStore : Store) : Load);
                    break;
                case Stmt::For: loads(st->expr); break;  // its body (and its filter) is another frame
                case Stmt::Macro: break;                 // a definition: its body is its own frame
            }
        }
    }
    static void stores(const std::vector<StmtP>& body, std::vector<std::string>& out) {
        for (const StmtP& st : body) {
            if (st->k == Stmt::Set && st->attr.empty()) out.push_back(st->var);
            if (st->k == Stmt::If) for (const auto& [c, b] : st->branches) stores(b, out);
        }
    }
    using Refs = std::vector<std::vector<std::string>>;  // the enclosing frames' referenced names
    static std::vector<std::pair<std::string, bool>> frame_locals(const std::vector<StmtP>& body, Refs anc) {
        std::vector<std::string> st;
        stores(body, st);
        std::vector<std::pair<std::string, Ref>> first;
        scan(body, false, first);
        std::vector<std::pair<std::string, bool>> out;
        auto enclosing = [&](const std::string& n) {
            for (const auto& r : anc) if (std::find(r.begin(), r.end(), n) != r.end()) return true;
            return false;
        };
        for (const auto& [n, r] : first)
            if (std::find(st.begin(), st.end(), n) != st.end()) out.emplace_back(n, r != Store || enclosing(n));
        std::vector<std::string> mine;
        for (const auto& f : first) mine.push_back(f.first);
        anc.push_back(mine);
        for (const StmtP& x : body) annotate(x, anc);
        return out;
    }
    static void annotate(const StmtP& x, const Refs& anc) {  // every for body below gets its own frame analysis
        if (x->k == Stmt::For) x->locals = frame_locals(x->body, anc);
        if (x->k == Stmt::If) for (const auto& [c, b] : x->branches) for (const StmtP& y : b) annotate(y, anc);
    }

    static std::string word(const std::string& b) {
        size_t i = 0;
        while (i < b.size() && std::isspace((unsigned char)b[i])) ++i;
        size_t j = i;
        while (j < b.size() && (std::isalnum((unsigned char)b[j]) || b[j] == '_')) ++j;
        return b.substr(i, j - i);
    }

    std::vector<StmtP> block(size_t& i, const std::vector<std::string>& ends) {
        std::vector<StmtP> out;
        while (i < pieces_.size()) {
            const Piece& p = pieces_[i];
            if (p.kind == Piece::Text) { auto s = std::make_shared<Stmt>(); s->k = Stmt::Text; s->text = p.body; out.push_back(s); ++i; continue; }
            if (p.kind == Piece::Expr) {
                auto s = std::make_shared<Stmt>();
                s->k = Stmt::Output;
                s->expr = ExprParser(tokenize(p.body)).parse_all();
                out.push_back(s);
                ++i;
                continue;
            }
            const std::string w = word(p.body);
            for (const auto& e : ends)
                if (w == e) {
                    if ((w == "endif" || w == "endfor" || w == "else") && after_word(p.body).find_first_not_of(" \t\n\r") != std::string::npos)
                        throw TemplateError("chat template: unexpected tokens after {% " + w + " %}");
                    return out;
                }
            ++i;
            if (w == "if") out.push_back(if_stmt(p.body, i));
            else if (w == "for") out.push_back(for_stmt(p.body, i));
            else if (w == "set") out.push_back(set_stmt(p.body));
            else if (w == "macro" && ends.empty()) out.push_back(macro_stmt(p.body, i));
            else if (w == "macro") throw TemplateError("chat template: a macro inside a block is not supported");
            else throw TemplateError("chat template: unsupported tag '" + w + "'");
        }
        if (!ends.empty()) throw TemplateError("chat template: missing {% " + ends[0] + " %}");
        return out;
    }

    static std::string after_word(const std::string& b) {
        const size_t k = b.find(word(b));
        return b.substr(k + word(b).size());
    }

    StmtP if_stmt(const std::string& head, size_t& i) {
        auto s = std::make_shared<Stmt>();
        s->k = Stmt::If;
        NodeP c = ExprParser(tokenize(after_word(head)), false).parse_all();
        for (;;) {
            std::vector<StmtP> body = block(i, {"elif", "else", "endif"});
            s->branches.emplace_back(c, body);
            if (i >= pieces_.size()) throw TemplateError("chat template: missing {% endif %}");
            const std::string w = word(pieces_[i].body);
            const std::string rest = after_word(pieces_[i].body);
            ++i;
            if (w == "endif") return s;
            if (w == "elif") { c = ExprParser(tokenize(rest), false).parse_all(); continue; }
            s->branches.emplace_back(nullptr, block(i, {"endif"}));
            ++i;
            return s;
        }
    }

    StmtP for_stmt(const std::string& head, size_t& i) {
        auto s = std::make_shared<Stmt>();
        s->k = Stmt::For;
        ExprParser e(tokenize(after_word(head)));
        s->vars.push_back(e.name());
        while (e.at_op(",")) { e.expect_op(","); s->vars.push_back(e.name()); }
        if (s->vars.size() > 2) throw TemplateError("chat template: for with more than two targets is not supported");
        s->var = s->vars[0];
        if (!e.at_name("in")) e.err("expected 'in'");
        std::vector<Tok> rest = tokenize(after_word(head));
        size_t k = 0;
        while (!(rest[k].k == Tok::Name && rest[k].s == "in")) ++k;
        std::vector<Tok> it(rest.begin() + k + 1, rest.end());
        // the loop filter: a top-level `if` (outside brackets) splits the iterable from the condition (jinja2 filters
        // before iterating, so loop.index / length count only the kept items)
        size_t f = 0;
        for (int depth = 0; f < it.size(); ++f) {
            const Tok& x = it[f];
            if (x.k == Tok::Op && (x.s == "(" || x.s == "[" || x.s == "{")) ++depth;
            if (x.k == Tok::Op && (x.s == ")" || x.s == "]" || x.s == "}")) --depth;
            if (x.k == Tok::Name && x.s == "recursive") throw TemplateError("chat template: for ... recursive is not supported");
            if (depth == 0 && x.k == Tok::Name && x.s == "if") break;
        }
        if (f < it.size()) {
            std::vector<Tok> c(it.begin() + f + 1, it.end());  // keeps the End token
            it.erase(it.begin() + f, it.end() - 1);
            s->cond = ExprParser(c, false).parse_all();
        }
        s->expr = ExprParser(it, false).parse_all();
        s->body = block(i, {"endfor", "else"});
        if (i >= pieces_.size() || word(pieces_[i].body) != "endfor") throw TemplateError("chat template: for ... else is not supported");
        ++i;
        return s;
    }

    static StmtP set_stmt(const std::string& head) {
        auto s = std::make_shared<Stmt>();
        s->k = Stmt::Set;
        const std::string b = after_word(head);
        const size_t eq = [&] {  // the first '=' that is not part of == / != / <= / >=
            for (size_t k = 0; k < b.size(); ++k)
                if (b[k] == '=' && (k + 1 >= b.size() || b[k + 1] != '=') && (k == 0 || std::string("=!<>").find(b[k - 1]) == std::string::npos)) return k;
            return std::string::npos;
        }();
        if (eq == std::string::npos) throw TemplateError("chat template: block set is not supported");
        ExprParser tgt(tokenize(b.substr(0, eq)));
        s->var = tgt.name();
        if (tgt.at_op(".")) { tgt.expect_op("."); s->attr = tgt.name(); }
        if (!tgt.done()) throw TemplateError("chat template: unsupported set target");
        s->expr = ExprParser(tokenize(b.substr(eq + 1))).parse_all();
        return s;
    }

    // {% macro name(a, b=false) %} ... {% endmacro %}: positional parameters, a default only as a literal (the same
    // value whenever jinja2 evaluates it; KAT-Coder-V2.5's render_content, N5 G435), no caller (jinja2's other macro
    // features are refused); top level only. A call renders the body in its own frame: the parameters, the
    // body's own sets, and every other name from the render context and the template's top-level frame.
    StmtP macro_stmt(const std::string& head, size_t& i) {
        auto s = std::make_shared<Stmt>();
        s->k = Stmt::Macro;
        ExprParser e(tokenize(after_word(head)));
        s->var = e.name();
        e.expect_op("(");
        while (!e.at_op(")")) {
            s->vars.push_back(e.name());
            NodeP dflt;
            if (e.at_op("=")) {
                e.expect_op("=");
                dflt = e.expr();
                if (dflt->k != Node::Lit) throw TemplateError("chat template: a macro parameter default that is not a literal is not supported");
            } else if (!s->defaults.empty() && s->defaults.back())
                throw TemplateError("chat template: non-default argument follows default argument");
            s->defaults.push_back(dflt);
            if (!e.at_op(")")) e.expect_op(",");
        }
        e.expect_op(")");
        if (!e.done()) throw TemplateError("chat template: unexpected tokens after the macro's parameters");
        for (const auto& m : macros_) if (m.first == s->var) throw TemplateError("chat template: macro " + s->var + " defined twice");
        s->body = block(i, {"endmacro"});
        if (i >= pieces_.size()) throw TemplateError("chat template: missing {% endmacro %}");
        if (after_word(pieces_[i].body).find_first_not_of(" \t\n\r") != std::string::npos)
            throw TemplateError("chat template: unexpected tokens after {% endmacro %}");
        ++i;
        std::vector<std::string> calls;
        caller_free(s->body, calls);
        s->locals = frame_locals(s->body, {s->vars});
        macros_.emplace_back(s->var, s);
        return s;
    }
    static void caller_free(const std::vector<StmtP>& body, std::vector<std::string>& seen) {  // caller() is refused
        auto chk = [&](const NodeP& n) {
            std::vector<const Node*> st{n.get()};
            while (!st.empty()) {
                const Node* x = st.back(); st.pop_back();
                if (!x) continue;
                if (x->k == Node::Call && !x->method && x->name == "caller") throw TemplateError("chat template: macro caller() is not supported");
                for (const auto& a : x->args) st.push_back(a.get());
                for (const auto& kv : x->kwargs) st.push_back(kv.second.get());
            }
        };
        for (const StmtP& s : body) {
            chk(s->expr); chk(s->cond);
            for (const auto& [c, b] : s->branches) { chk(c); caller_free(b, seen); }
            caller_free(s->body, seen);
        }
    }

    // ---- evaluation

    using Scopes = std::vector<std::shared_ptr<Dict>>;

    static Value lookup(const Scopes& sc, const std::string& n) {
        for (auto it = sc.rbegin(); it != sc.rend(); ++it)
            for (const auto& kv : **it) if (kv.first == n) return kv.second;
        return Value();
    }
    static void assign(Scopes& sc, const std::string& n, Value v) {
        for (auto& kv : *sc.back()) if (kv.first == n) { kv.second = std::move(v); return; }
        sc.back()->emplace_back(n, std::move(v));
    }

    void exec(const std::vector<StmtP>& body, Scopes& sc, std::string& out) const {
        for (const StmtP& s : body) {
            switch (s->k) {
                case Stmt::Text: out += s->text; break;
                case Stmt::Output: out += py_str(eval(*s->expr, sc)); break;
                case Stmt::If:
                    for (const auto& [c, b] : s->branches)
                        if (!c || truthy(eval(*c, sc))) { exec(b, sc, out); break; }
                    break;
                case Stmt::Set: {
                    Value v = eval(*s->expr, sc);
                    if (s->attr.empty()) { assign(sc, s->var, std::move(v)); break; }
                    Value ns = lookup(sc, s->var);
                    if (ns.kind != Value::Ns) throw TemplateError("chat template: set of an attribute of a non-namespace");
                    bool found = false;
                    for (auto& kv : *ns.m) if (kv.first == s->attr) { kv.second = v; found = true; }
                    if (!found) ns.m->emplace_back(s->attr, v);
                    break;
                }
                case Stmt::Macro: assign(sc, "macro " + s->var, Value::boolean(true)); break;  // callable from here on
                case Stmt::For: {
                    const Value it = eval(*s->expr, sc);
                    List items;
                    if (it.kind == Value::Lst) items = *it.l;
                    else if (it.kind == Value::Map) for (const auto& kv : *it.m) items.push_back(Value::str(kv.first));
                    else if (it.kind == Value::Str) for (uint32_t c : tok::utf8_decode(it.s)) { std::string u; tok::utf8_append(u, c); items.push_back(Value::str(u)); }
                    else if (it.kind == Value::Undef || it.kind == Value::None) {
                        if (it.kind == Value::None) throw TemplateError("chat template: 'NoneType' object is not iterable");
                    } else throw TemplateError("chat template: value is not iterable");
                    auto bind = [&](Dict& d, const Value& x) {  // the targets: one name, or a pair unpacked
                        if (s->vars.size() == 1) { d.emplace_back(s->var, x); return; }
                        if (x.kind != Value::Lst || x.l->size() != s->vars.size())
                            throw TemplateError("chat template: cannot unpack a value into " + std::to_string(s->vars.size()) + " targets");
                        for (size_t q = 0; q < s->vars.size(); ++q) d.emplace_back(s->vars[q], (*x.l)[q]);
                    };
                    if (s->cond) {
                        List kept;
                        for (const Value& x : items) {
                            sc.push_back(std::make_shared<Dict>());
                            bind(*sc.back(), x);
                            const bool keep = truthy(eval(*s->cond, sc));
                            sc.pop_back();
                            if (keep) kept.push_back(x);
                        }
                        items = std::move(kept);
                    }
                    const long long n = (long long)items.size();
                    for (long long k = 0; k < n; ++k) {
                        auto frame = std::make_shared<Dict>();  // a loop body's sets stay in its iteration
                        for (const auto& [nm, from_outer] : s->locals)  // the target and `loop` are parameters
                            if (std::find(s->vars.begin(), s->vars.end(), nm) == s->vars.end() && nm != "loop")
                                frame->emplace_back(nm, from_outer ? lookup(sc, nm) : Value());
                        sc.push_back(frame);
                        Dict loop{{"index0", Value::integer(k)}, {"index", Value::integer(k + 1)},
                                  {"revindex0", Value::integer(n - k - 1)}, {"revindex", Value::integer(n - k)},
                                  {"first", Value::boolean(k == 0)}, {"last", Value::boolean(k == n - 1)},
                                  {"length", Value::integer(n)}};
                        if (k > 0) loop.emplace_back("previtem", items[k - 1]);
                        if (k + 1 < n) loop.emplace_back("nextitem", items[k + 1]);
                        sc.back()->emplace_back("loop", Value::dict(std::move(loop)));
                        bind(*sc.back(), items[k]);
                        exec(s->body, sc, out);
                        sc.pop_back();
                    }
                    break;
                }
            }
        }
    }

    // a missing key that names a dict method: jinja2 falls back from item to attribute and finds the method
    static bool dict_method(const std::string& k) {
        static const char* m[] = {"items", "keys", "values", "get", "pop", "popitem", "update", "copy", "clear",
                                  "setdefault", "fromkeys"};
        for (const char* x : m) if (k == x) return true;
        return false;
    }
    static Value index_of(const Value& v, const Value& k) {
        if (v.kind == Value::Undef) throw TemplateError("chat template: undefined value has no item");
        if (v.kind == Value::Map || v.kind == Value::Ns) {
            if (k.kind != Value::Str) return Value();
            const Value* f = v.find(k.s);
            if (!f && v.kind == Value::Map && dict_method(k.s)) throw TemplateError("chat template: '" + k.s + "' would find a dict method");
            return f ? *f : Value();
        }
        if ((v.kind == Value::Lst || v.kind == Value::Str) && (k.kind == Value::Int || k.kind == Value::Bool)) {
            long long i = k.kind == Value::Bool ? k.b : k.i;
            if (v.kind == Value::Lst) {
                const long long n = (long long)v.l->size();
                if (i < 0) i += n;
                return i >= 0 && i < n ? (*v.l)[i] : Value();
            }
            const std::u32string u = tok::utf8_decode(v.s);
            const long long n = (long long)u.size();
            if (i < 0) i += n;
            if (i < 0 || i >= n) return Value();
            std::string o;
            tok::utf8_append(o, u[i]);
            return Value::str(o);
        }
        return Value();
    }

    static Value attr_of(const Value& v, const std::string& a) {
        if (v.kind == Value::Undef) throw TemplateError("chat template: '" + a + "' of an undefined value");
        if (v.kind == Value::Map || v.kind == Value::Ns) {
            const Value* f = v.find(a);
            if (!f && v.kind == Value::Map && dict_method(a)) throw TemplateError("chat template: '" + a + "' would find a dict method");
            return f ? *f : Value();
        }
        if (v.kind == Value::None) return Value();  // getattr(None, a) fails: undefined
        // strings, lists and numbers have Python attributes (methods, real / imag) jinja2 would find
        throw TemplateError("chat template: attribute '" + a + "' of a non-mapping is not supported");
    }

    static long long as_int(const Value& v, const char* what) {
        if (v.kind == Value::Int) return v.i;
        if (v.kind == Value::Bool) return v.b;
        throw TemplateError(std::string("chat template: ") + what + " must be an integer");
    }

    static Value slice(const Value& v, const Value& lo, const Value& hi, const Value& st) {
        if (v.kind != Value::Lst && v.kind != Value::Str) throw TemplateError("chat template: slice of a non-sequence");
        std::vector<long long> idx;
        const long long n = v.kind == Value::Lst ? (long long)v.l->size() : (long long)tok::utf8_decode(v.s).size();
        const long long step = st.kind == Value::Undef || st.kind == Value::None ? 1 : as_int(st, "slice step");
        if (step == 0) throw TemplateError("chat template: slice step cannot be zero");
        auto clamp = [&](const Value& x, long long dflt) {
            if (x.kind == Value::Undef || x.kind == Value::None) return dflt;
            long long i = as_int(x, "slice index");
            if (i < 0) i += n;
            if (step > 0) return std::min(std::max(i, 0LL), n);
            return std::min(std::max(i, -1LL), n - 1);
        };
        const long long b = clamp(lo, step > 0 ? 0 : n - 1), e = clamp(hi, step > 0 ? n : -1);
        for (long long i = b; step > 0 ? i < e : i > e; i += step) idx.push_back(i);
        if (v.kind == Value::Lst) {
            List l;
            for (long long i : idx) l.push_back((*v.l)[i]);
            return Value::list(std::move(l));
        }
        const std::u32string u = tok::utf8_decode(v.s);
        std::string o;
        for (long long i : idx) tok::utf8_append(o, u[i]);
        return Value::str(o);
    }

    // exact comparison of Python numbers (an int is not rounded to a double): -1, 0, 1, or 2 for unordered (nan)
    static int num_cmp(const Value& a, const Value& b) {
        auto iv = [](const Value& v) { return v.kind == Value::Bool ? (long long)v.b : v.i; };
        if (a.kind != Value::Float && b.kind != Value::Float) { const long long x = iv(a), y = iv(b); return x < y ? -1 : x > y; }
        if (a.kind == Value::Float && b.kind == Value::Float) {
            if (std::isnan(a.f) || std::isnan(b.f)) return 2;
            return a.f < b.f ? -1 : a.f > b.f;
        }
        const bool flip = a.kind == Value::Float;
        const double f = flip ? a.f : b.f;
        const long long i = flip ? iv(b) : iv(a);
        if (std::isnan(f)) return 2;
        int c;  // compare i with f exactly: long double holds every int64 and every double
        const long double li = (long double)i, lf = (long double)f;
        c = li < lf ? -1 : li > lf;
        return flip ? -c : c;
    }

    static bool equal(const Value& a, const Value& b) {
        auto num = [](const Value& v) { return v.kind == Value::Int || v.kind == Value::Bool || v.kind == Value::Float; };
        if (num(a) && num(b)) return num_cmp(a, b) == 0;
        if (a.kind != b.kind) return false;
        switch (a.kind) {
            case Value::Undef: case Value::None: return true;
            case Value::Str: return a.s == b.s;
            case Value::Lst:
                if (a.l->size() != b.l->size()) return false;
                for (size_t k = 0; k < a.l->size(); ++k) if (!equal((*a.l)[k], (*b.l)[k])) return false;
                return true;
            case Value::Map:
                if (a.m->size() != b.m->size()) return false;
                for (const auto& kv : *a.m) { const Value* o = b.find(kv.first); if (!o || !equal(kv.second, *o)) return false; }
                return true;
            default: return a.m == b.m;
        }
    }

    static std::string py_strip(const std::string& s, const Value* chars, int mode) {  // mode 0 both, 1 left, 2 right
        const std::u32string u = tok::utf8_decode(s);
        std::u32string set;
        const bool ws = !chars || chars->kind == Value::None || chars->kind == Value::Undef;
        if (!ws) {
            if (chars->kind != Value::Str) throw TemplateError("chat template: strip argument must be a string");
            set = tok::utf8_decode(chars->s);
        }
        auto drop = [&](uint32_t c) {
            if (ws) return tok::is_space(c) || (c >= 0x1C && c <= 0x1F);  // Python str.isspace
            return set.find(c) != std::u32string::npos;
        };
        size_t b = 0, e = u.size();
        if (mode != 2) while (b < e && drop(u[b])) ++b;
        if (mode != 1) while (e > b && drop(u[e - 1])) --e;
        return tok::utf8_encode(u, b, e);
    }

    static Value call_method(const Value& self, const std::string& m, const List& a, const Dict& kw) {
        if (!kw.empty()) throw TemplateError("chat template: keyword arguments to ." + m + "() are not supported");
        auto arg_s = [&](size_t k) {
            if (k >= a.size() || a[k].kind != Value::Str) throw TemplateError("chat template: ." + m + "() needs a string argument");
            return a[k].s;
        };
        if (self.kind == Value::Str) {
            const std::string& s = self.s;
            if (m == "startswith" || m == "endswith") {
                if (a.size() != 1) throw TemplateError("chat template: ." + m + "() takes one argument");
                const std::string x = arg_s(0);
                const bool r = m == "startswith" ? s.compare(0, x.size(), x) == 0 && s.size() >= x.size()
                                                  : s.size() >= x.size() && s.compare(s.size() - x.size(), x.size(), x) == 0;
                return Value::boolean(r);
            }
            if (m == "strip" || m == "lstrip" || m == "rstrip") {
                if (a.size() > 1) throw TemplateError("chat template: ." + m + "() takes at most one argument");
                return Value::str(py_strip(s, a.empty() ? nullptr : &a[0], m == "strip" ? 0 : m == "lstrip" ? 1 : 2));
            }
            if (m == "split") {
                List out;
                if (a.empty() || a[0].kind == Value::None) {  // whitespace split, empty pieces dropped
                    const std::u32string u = tok::utf8_decode(s);
                    size_t i = 0;
                    while (i < u.size()) {
                        while (i < u.size() && (tok::is_space(u[i]) || (u[i] >= 0x1C && u[i] <= 0x1F))) ++i;
                        size_t j = i;
                        while (j < u.size() && !(tok::is_space(u[j]) || (u[j] >= 0x1C && u[j] <= 0x1F))) ++j;
                        if (j > i) out.push_back(Value::str(tok::utf8_encode(u, i, j)));
                        i = j;
                    }
                    return Value::list(std::move(out));
                }
                if (a.size() > 1) throw TemplateError("chat template: split with maxsplit is not supported");
                const std::string sep = arg_s(0);
                if (sep.empty()) throw TemplateError("chat template: empty separator");
                size_t i = 0;
                for (;;) {
                    const size_t j = s.find(sep, i);
                    if (j == std::string::npos) { out.push_back(Value::str(s.substr(i))); break; }
                    out.push_back(Value::str(s.substr(i, j - i)));
                    i = j + sep.size();
                }
                return Value::list(std::move(out));
            }
            if (m == "lower" || m == "upper") {
                std::string o = s;
                for (char& c : o) if ((unsigned char)c < 0x80) c = m == "lower" ? (char)std::tolower((unsigned char)c) : (char)std::toupper((unsigned char)c);
                for (unsigned char c : s) if (c >= 0x80) throw TemplateError("chat template: ." + m + "() of non-ASCII text is not supported");
                return Value::str(o);
            }
            if (m == "replace") {
                if (a.size() != 2) throw TemplateError("chat template: .replace() takes two arguments");
                const std::string x = arg_s(0), y = arg_s(1);
                if (x.empty()) throw TemplateError("chat template: .replace() of an empty string is not supported");
                std::string o;
                size_t i = 0;
                for (;;) {
                    const size_t j = s.find(x, i);
                    if (j == std::string::npos) { o += s.substr(i); break; }
                    o += s.substr(i, j - i) + y;
                    i = j + x.size();
                }
                return Value::str(o);
            }
            throw TemplateError("chat template: unsupported string method ." + m + "()");
        }
        if (self.kind == Value::Map) {
            if (m == "get") {
                if (a.empty() || a.size() > 2) throw TemplateError("chat template: .get() takes one or two arguments");
                const Value* f = a[0].kind == Value::Str ? self.find(a[0].s) : nullptr;
                return f ? *f : (a.size() == 2 ? a[1] : Value::none());
            }
            if (m == "keys" || m == "values") {
                List l;
                for (const auto& kv : *self.m) l.push_back(m == "keys" ? Value::str(kv.first) : kv.second);
                return Value::list(std::move(l));
            }
            if (m == "items") return items_of(self);
        }
        if (self.kind == Value::Undef) throw TemplateError("chat template: ." + m + "() of an undefined value");
        throw TemplateError("chat template: unsupported method ." + m + "()");
    }

    static Value items_of(const Value& m) {  // a mapping's (key, value) pairs, in order, as 2-item lists
        List l;
        for (const auto& kv : *m.m) l.push_back(Value::list({Value::str(kv.first), kv.second}));
        return Value::list(std::move(l));
    }

    static Value filter(const std::string& f, const Value& v, const List& a, const Dict& kw) {
        auto kwarg = [&](const char* k) -> const Value* { for (const auto& x : kw) if (x.first == k) return &x.second; return nullptr; };
        for (const auto& x : kw)
            if (!(f == "tojson" && (x.first == "indent" || x.first == "ensure_ascii" || x.first == "sort_keys")))
                throw TemplateError("chat template: unsupported argument " + x.first + " of |" + f);
        if (f == "length" || f == "count") {
            if (v.kind == Value::Str) return Value::integer((long long)cp_len(v.s));
            if (v.kind == Value::Lst) return Value::integer((long long)v.l->size());
            if (v.kind == Value::Map) return Value::integer((long long)v.m->size());
            if (v.kind == Value::Undef) return Value::integer(0);
            throw TemplateError("chat template: |length of a value without a length");
        }
        if (f == "tojson") {
            if (a.size() > 1) throw TemplateError("chat template: |tojson takes at most indent");
            const Value* ind = !a.empty() ? &a[0] : kwarg("indent");
            if (ind && ind->kind != Value::None && ind->kind != Value::Int) throw TemplateError("chat template: tojson indent must be an integer");
            const long long iv = ind && ind->kind == Value::Int ? ind->i : -1;
            if (iv > 1024) throw TemplateError("chat template: tojson indent above 1024 is not supported");
            const int indent = !ind || ind->kind == Value::None ? -1 : (int)std::max(0LL, iv);
            const Value* asc = kwarg("ensure_ascii");
            const Value* srt = kwarg("sort_keys");
            std::string o;
            json_dump(o, v, asc && truthy(*asc), indent, srt && truthy(*srt), 0);
            return Value::str(o);
        }
        if (!kw.empty()) throw TemplateError("chat template: keyword arguments to |" + f);
        if (f == "trim") {
            if (!a.empty()) throw TemplateError("chat template: |trim(chars) is not supported");
            return Value::str(py_strip(py_str(v), nullptr, 0));
        }
        if (f == "string") return Value::str(py_str(v));
        if (f == "safe") return Value::str(py_str(v));  // Markup(str(v)); no autoescaping in transformers' environment
        if (f == "items") {
            if (v.kind != Value::Map) throw TemplateError("chat template: |items of a non-mapping");
            return items_of(v);
        }
        if (f == "lower" || f == "upper") return call_method(Value::str(py_str(v)), f, {}, {});
        if (f == "list") {
            if (v.kind == Value::Lst) return Value::list(*v.l);
            List l;
            if (v.kind == Value::Str) for (uint32_t c : tok::utf8_decode(v.s)) { std::string u; tok::utf8_append(u, c); l.push_back(Value::str(u)); }
            else if (v.kind == Value::Map) for (const auto& kv : *v.m) l.push_back(Value::str(kv.first));
            else throw TemplateError("chat template: |list of this value is not supported");
            return Value::list(std::move(l));
        }
        if (f == "first" || f == "last") {
            if (v.kind != Value::Lst) throw TemplateError("chat template: |" + f + " of a non-list is not supported");
            if (v.l->empty()) return Value();
            return f == "first" ? v.l->front() : v.l->back();
        }
        if (f == "join") {
            if (v.kind != Value::Lst) throw TemplateError("chat template: |join of a non-list");
            if (a.size() > 1) throw TemplateError("chat template: |join(sep, attribute) is not supported");
            const std::string sep = a.empty() ? "" : py_str(a[0]);
            std::string o;
            for (size_t k = 0; k < v.l->size(); ++k) { if (k) o += sep; o += py_str((*v.l)[k]); }
            return Value::str(o);
        }
        if (f == "default" || f == "d") {
            if (a.size() > 1) throw TemplateError("chat template: |default(value, boolean) is not supported");
            return v.kind == Value::Undef ? (a.empty() ? Value::str("") : a[0]) : v;
        }
        throw TemplateError("chat template: unsupported filter |" + f);
    }

    static bool test(const std::string& t, const Value& v) {
        if (t == "defined") return v.kind != Value::Undef;
        if (t == "undefined") return v.kind == Value::Undef;
        if (t == "none") return v.kind == Value::None;
        if (t == "string") return v.kind == Value::Str;
        if (t == "number") return v.kind == Value::Int || v.kind == Value::Float || v.kind == Value::Bool;
        if (t == "integer") return v.kind == Value::Int;
        if (t == "float") return v.kind == Value::Float;
        if (t == "boolean") return v.kind == Value::Bool;
        if (t == "true") return v.kind == Value::Bool && v.b;
        if (t == "false") return v.kind == Value::Bool && !v.b;
        if (t == "mapping") return v.kind == Value::Map;
        if (t == "iterable") return v.kind == Value::Str || v.kind == Value::Lst || v.kind == Value::Map;
        if (t == "sequence") return v.kind == Value::Str || v.kind == Value::Lst || v.kind == Value::Map;
        if (t == "odd" || t == "even") return (as_int(v, "odd / even") % 2 != 0) == (t == "odd");
        throw TemplateError("chat template: unsupported test 'is " + t + "'");
    }

    static Value arith(const std::string& op, const Value& a, const Value& b) {
        if (op == "~") return Value::str(py_str(a) + py_str(b));
        if (a.kind == Value::Undef || b.kind == Value::Undef) throw TemplateError("chat template: arithmetic on an undefined value");
        if (op == "+") {
            if (a.kind == Value::Str && b.kind == Value::Str) return Value::str(a.s + b.s);
            if (a.kind == Value::Lst && b.kind == Value::Lst) { List l = *a.l; l.insert(l.end(), b.l->begin(), b.l->end()); return Value::list(std::move(l)); }
        }
        auto isnum = [](const Value& v) { return v.kind == Value::Int || v.kind == Value::Bool || v.kind == Value::Float; };
        if (op == "*" && ((a.kind == Value::Str && isnum(b) && b.kind != Value::Float) || (b.kind == Value::Str && isnum(a) && a.kind != Value::Float))) {
            const Value& s = a.kind == Value::Str ? a : b;
            const long long n = as_int(a.kind == Value::Str ? b : a, "repeat count");
            if (n <= 0 || s.s.empty()) return Value::str("");
            if ((unsigned long long)n > (1ull << 26) / s.s.size()) throw TemplateError("chat template: string repeat too long");
            std::string o;
            for (long long k = 0; k < n; ++k) o += s.s;
            return Value::str(o);
        }
        if (!isnum(a) || !isnum(b)) throw TemplateError("chat template: unsupported operand types for " + op);
        const bool fl = a.kind == Value::Float || b.kind == Value::Float || op == "/";
        if (fl) {
            const double x = a.kind == Value::Float ? a.f : (double)as_int(a, "operand"), y = b.kind == Value::Float ? b.f : (double)as_int(b, "operand");
            if (op == "+") return Value::real(x + y);
            if (op == "-") return Value::real(x - y);
            if (op == "*") return Value::real(x * y);
            if (op == "/") { if (y == 0) throw TemplateError("chat template: division by zero"); return Value::real(x / y); }
            throw TemplateError("chat template: float " + op + " is not supported");
        }
        const long long x = as_int(a, "operand"), y = as_int(b, "operand");
        long long r = 0;  // Python integers do not overflow: a result outside 64 bits is refused, never wrapped
        if (op == "+" || op == "-" || op == "*") {
            const bool over = op == "+" ? __builtin_add_overflow(x, y, &r) : op == "-" ? __builtin_sub_overflow(x, y, &r)
                                                                            : __builtin_mul_overflow(x, y, &r);
            if (over) throw TemplateError("chat template: integer result outside the 64-bit range");
            return Value::integer(r);
        }
        if (op == "//" || op == "%") {
            if (y == 0) throw TemplateError("chat template: division by zero");
            if (x == LLONG_MIN && y == -1) throw TemplateError("chat template: integer result outside the 64-bit range");
            long long q = x / y, m = x % y;
            if (m != 0 && ((m < 0) != (y < 0))) { --q; m += y; }  // Python floors
            return Value::integer(op == "//" ? q : m);
        }
        throw TemplateError("chat template: unsupported operator " + op);
    }

    static bool less(const Value& a, const Value& b) {
        auto isnum = [](const Value& v) { return v.kind == Value::Int || v.kind == Value::Bool || v.kind == Value::Float; };
        if (isnum(a) && isnum(b)) {
            const int c = num_cmp(a, b);
            if (c == 2) throw TemplateError("chat template: comparison with nan");
            return c < 0;
        }
        if (a.kind == Value::Str && b.kind == Value::Str) return tok::utf8_decode(a.s) < tok::utf8_decode(b.s);
        throw TemplateError("chat template: unsupported comparison");
    }

    Value eval(const Node& n, const Scopes& sc) const {
        switch (n.k) {
            case Node::Lit: return n.lit;
            case Node::Name: return lookup(sc, n.name);
            case Node::ListLit: { List l; for (const auto& x : n.args) l.push_back(eval(*x, sc)); return Value::list(std::move(l)); }
            case Node::DictLit: {
                Dict d;
                for (size_t k = 0; k + 1 < n.args.size(); k += 2) {
                    const Value key = eval(*n.args[k], sc);
                    if (key.kind != Value::Str) throw TemplateError("chat template: dict keys must be strings");
                    bool found = false;
                    for (auto& kv : d) if (kv.first == key.s) { kv.second = eval(*n.args[k + 1], sc); found = true; }
                    if (!found) d.emplace_back(key.s, eval(*n.args[k + 1], sc));
                }
                return Value::dict(std::move(d));
            }
            case Node::Attr: return attr_of(eval(*n.args[0], sc), n.name);
            case Node::Item: return index_of(eval(*n.args[0], sc), eval(*n.args[1], sc));
            case Node::Slice: {
                auto opt = [&](const NodeP& p) { return p ? eval(*p, sc) : Value(); };
                return slice(eval(*n.args[0], sc), opt(n.args[1]), opt(n.args[2]), opt(n.args[3]));
            }
            case Node::Call: {
                List a;
                Dict kw;
                for (size_t k = n.method ? 1 : 0; k < n.args.size(); ++k) a.push_back(eval(*n.args[k], sc));
                for (const auto& [k, v] : n.kwargs) kw.emplace_back(k, eval(*v, sc));
                if (n.method) return call_method(eval(*n.args[0], sc), n.name, a, kw);
                for (const auto& [nm, m] : macros_)  // a macro is callable once its definition has run (jinja2)
                    if (nm == n.name && lookup(sc, "macro " + nm).kind != Value::Undef) return call_macro(*m, a, kw, sc);
                return call_global(n.name, a, kw, sc);
            }
            case Node::Filter: {
                List a;
                Dict kw;
                for (size_t k = 1; k < n.args.size(); ++k) a.push_back(eval(*n.args[k], sc));
                for (const auto& [k, v] : n.kwargs) kw.emplace_back(k, eval(*v, sc));
                return filter(n.name, eval(*n.args[0], sc), a, kw);
            }
            case Node::Test: return Value::boolean(test(n.name, eval(*n.args[0], sc)) != n.negate);
            case Node::Unary: {
                const Value v = eval(*n.args[0], sc);
                if (v.kind == Value::Int || v.kind == Value::Bool) {
                    const long long x = as_int(v, "");
                    if (n.name == "-" && x == LLONG_MIN) throw TemplateError("chat template: integer result outside the 64-bit range");
                    return Value::integer(n.name == "-" ? -x : x);
                }
                if (v.kind == Value::Float) return Value::real(n.name == "-" ? -v.f : v.f);
                throw TemplateError("chat template: bad operand for unary " + n.name);
            }
            case Node::Compare: {
                Value a = eval(*n.args[0], sc);
                for (size_t k = 0; k < n.ops.size(); ++k) {
                    Value b = eval(*n.args[k + 1], sc);
                    if (!compare_op(n.ops[k], a, b)) return Value::boolean(false);
                    a = std::move(b);
                }
                return Value::boolean(true);
            }
            case Node::Binary: {
                const Value a = eval(*n.args[0], sc), b = eval(*n.args[1], sc);
                const std::string& op = n.name;
                return arith(op, a, b);
            }
            case Node::Cond: return truthy(eval(*n.args[0], sc)) ? eval(*n.args[1], sc) : eval(*n.args[2], sc);
            case Node::And: { Value a = eval(*n.args[0], sc); return truthy(a) ? eval(*n.args[1], sc) : a; }
            case Node::Or: { Value a = eval(*n.args[0], sc); return truthy(a) ? a : eval(*n.args[1], sc); }
            case Node::Not: return Value::boolean(!truthy(eval(*n.args[0], sc)));
        }
        return Value();
    }

    Value call_macro(const Stmt& m, const List& a, const Dict& kw, const Scopes& sc) const {
        if (!kw.empty()) throw TemplateError("chat template: keyword arguments to macro " + m.var + "()");
        if (a.size() > m.vars.size()) throw TemplateError("chat template: macro " + m.var + "() takes " + std::to_string(m.vars.size()) + " arguments");
        Scopes ms{sc[0], sc[1]};  // the render context and the template's top-level frame
        auto frame = std::make_shared<Dict>();
        for (size_t k = 0; k < m.vars.size(); ++k)
            frame->emplace_back(m.vars[k], k < a.size() ? a[k] : m.defaults[k] ? m.defaults[k]->lit : Value());
        for (const auto& [nm, from_outer] : m.locals)
            if (std::find(m.vars.begin(), m.vars.end(), nm) == m.vars.end()) frame->emplace_back(nm, from_outer ? lookup(ms, nm) : Value());
        ms.push_back(frame);
        std::string out;
        exec(m.body, ms, out);
        return Value::str(out);
    }

    static bool compare_op(const std::string& op, const Value& a, const Value& b) {
        if (op == "==") return equal(a, b);
        if (op == "!=") return !equal(a, b);
        if (op == "<") return less(a, b);
        if (op == ">") return less(b, a);
        if (op == "<=") return !less(b, a);
        if (op == ">=") return !less(a, b);
        bool r;
        if (b.kind == Value::Str) {
            if (a.kind != Value::Str) throw TemplateError("chat template: 'in <string>' requires a string");
            r = b.s.find(a.s) != std::string::npos;
        } else if (b.kind == Value::Lst) {
            r = false;
            for (const auto& x : *b.l) if (equal(a, x)) { r = true; break; }
        } else if (b.kind == Value::Map || b.kind == Value::Ns) {
            r = a.kind == Value::Str && b.find(a.s) != nullptr;
        } else if (b.kind == Value::Undef) {
            r = false;
        } else throw TemplateError("chat template: 'in' of a non-container");
        return op == "in" ? r : !r;
    }

    static Value call_global(const std::string& f, const List& a, const Dict& kw, const Scopes& sc) {
        if (f == "namespace") {
            if (!a.empty()) throw TemplateError("chat template: namespace() takes keyword arguments");
            Value v;
            v.kind = Value::Ns;
            v.m = std::make_shared<Dict>(kw);
            return v;
        }
        if (!kw.empty()) throw TemplateError("chat template: keyword arguments to " + f + "()");
        const Value fn = lookup(sc, f);
        if (fn.kind != Value::Undef) throw TemplateError("chat template: " + f + " is not callable");
        if (f == "raise_exception") throw TemplateError(a.empty() ? "" : py_str(a[0]));
        if (f == "strftime_now") {
            if (a.size() != 1 || a[0].kind != Value::Str) throw TemplateError("chat template: strftime_now(format)");
            const std::string& fmt = a[0].s;
            for (size_t k = 0; k < fmt.size(); ++k) {  // directives C and Python format identically (C locale)
                if (fmt[k] != '%') continue;
                ++k;
                if (k >= fmt.size() || std::string("aAbBdHIjmMpSUwWyY%").find(fmt[k]) == std::string::npos)
                    throw TemplateError("chat template: strftime_now directive %" + fmt.substr(k, 1) + " is not supported");
            }
            std::tm tm{};
            if (const char* pin = std::getenv("CARTHAGE_TEMPLATE_DATE")) {  // N5 G419: a fixed date (YYYY-MM-DD, 00:00)
                int y = 0, mo = 0, d = 0, used = 0;
                if (std::sscanf(pin, "%4d-%2d-%2d%n", &y, &mo, &d, &used) != 3 ||
                    static_cast<size_t>(used) != std::strlen(pin) || mo < 1 || mo > 12 || d < 1 || d > 31)
                    throw TemplateError("CARTHAGE_TEMPLATE_DATE must be YYYY-MM-DD");
                tm.tm_year = y - 1900; tm.tm_mon = mo - 1; tm.tm_mday = d; tm.tm_isdst = -1;
                std::time_t t = timegm(&tm);  // normalises and fills the weekday and day of the year
                gmtime_r(&t, &tm);
                if (tm.tm_year != y - 1900 || tm.tm_mon != mo - 1 || tm.tm_mday != d)  // 2026-02-31 is no date (Codex)
                    throw TemplateError("CARTHAGE_TEMPLATE_DATE must be YYYY-MM-DD");
            } else {
                const std::time_t t = std::time(nullptr);
                localtime_r(&t, &tm);
            }
            std::string out;
            for (const char* q = fmt.c_str(); *q;) {  // one directive or literal run at a time: no buffer limit
                std::string part;
                if (*q == '%') { part.assign(q, 2); q += 2; } else { while (*q && *q != '%') part += *q++; out += part; continue; }
                char buf[64];
                const size_t len = std::strftime(buf, sizeof buf, part.c_str(), &tm);
                out.append(buf, len);
            }
            return Value::str(out);
        }
        throw TemplateError("chat template: '" + f + "' is undefined");
    }
};

}  // namespace carthage::tmpl
