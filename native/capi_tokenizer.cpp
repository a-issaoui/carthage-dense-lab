// ROADMAP R1: C ABI of the native tokenizer and chat templates (native/tokenizer.h, native/chat_template.h), built into
// build/libcarthage_dense.so beside the engine's C ABI: serving needs no transformers / tokenizers / jinja2.
//
// A handle owns one model's tokenizer.json and, from tokenizer_config.json (optional), its chat template and special
// tokens. Every call is reentrant on distinct handles; one handle is read-only after ctok_open, so concurrent calls on
// it are safe. Buffers: a call writing into (out, cap) returns the length of its result (text: without the NUL it
// writes after it, so text fits when cap > length; ids / bytes: when cap >= length); otherwise nothing usable was
// written and the caller retries with a larger buffer. Errors return -1 with the message in err (ctok_token_bytes,
// whose only failure is an unknown id, returns -1 without a message).
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>

#include "chat_template.h"
#include "tokenizer.h"

namespace {

struct Tok {
    carthage::tok::Tokenizer tk;
    std::unique_ptr<carthage::tmpl::Template> chat;  // set when the config has a template (an empty one included)
    std::string chat_src;  // its source text (/v1/messages reads the tool-call family from it)
    carthage::tmpl::Dict special;  // bos_token, eos_token, ... as transformers passes special_tokens_map
};

void set_err(char* err, int errlen, const char* m) {
    if (err && errlen > 0) {
        std::strncpy(err, m, (size_t)errlen - 1);
        err[errlen - 1] = 0;
    }
}

int put(const std::string& s, char* out, int cap) {
    if (s.size() > (size_t)INT32_MAX - 1) return -1;
    if (out && cap > 0 && (int)s.size() < cap) {
        std::memcpy(out, s.data(), s.size());
        out[s.size()] = 0;
    }
    return (int)s.size();
}

std::string read_file(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("cannot open ") + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// tokenizer_config.json: the chat template (a string, or a list of {name, template}: "default") and the special
// tokens transformers exposes to templates (a string or an AddedToken dict with "content"). A chat_template.jinja
// beside the config is the template, as in transformers: the config's copy can differ (KAT-Coder-V2.5: N5 G435). Only
// an absent file falls back to the config's copy: one that is not a readable regular file is an error.
void read_config(Tok& t, const char* path) {
    const cj::Value c = cj::parse(read_file(path));
    if (c.kind != cj::Value::Obj) throw std::runtime_error("tokenizer_config.json is not an object");
    const std::filesystem::path jinja = std::filesystem::path(path).parent_path() / "chat_template.jinja";
    std::error_code ec;
    const std::filesystem::file_status st = std::filesystem::status(jinja, ec);
    if (st.type() != std::filesystem::file_type::not_found) {
        if (!std::filesystem::is_regular_file(st)) throw std::runtime_error(jinja.string() + " is not a regular file");
        t.chat_src = read_file(jinja.c_str());
        t.chat = std::make_unique<carthage::tmpl::Template>(t.chat_src);
    } else if (c.has("chat_template")) {
        const cj::Value& ct = c["chat_template"];
        std::string src;
        bool found = false;
        if (ct.kind == cj::Value::Str) { src = ct.s(); found = true; }
        else if (ct.kind == cj::Value::Arr) {
            for (const cj::Value& e : ct.arr) if (e["name"].s() == "default") { src = e["template"].s(); found = true; }
            if (!found) throw std::runtime_error("chat_template list has no 'default' entry");
        } else if (ct.kind != cj::Value::Null) throw std::runtime_error("chat_template is neither a string nor a list");
        if (found) { t.chat = std::make_unique<carthage::tmpl::Template>(src); t.chat_src = src; }
    }
    for (const char* k : {"bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token"}) {
        if (!c.has(k)) continue;
        const cj::Value& v = c[k];
        if (v.kind == cj::Value::Str) t.special.emplace_back(k, carthage::tmpl::Value::str(v.s()));
        else if (v.kind == cj::Value::Obj && v.has("content")) t.special.emplace_back(k, carthage::tmpl::Value::str(v["content"].s()));
    }
    if (c.has("additional_special_tokens") && c["additional_special_tokens"].kind == cj::Value::Arr) {
        carthage::tmpl::List l;
        for (const cj::Value& v : c["additional_special_tokens"].arr)
            l.push_back(carthage::tmpl::Value::str(v.kind == cj::Value::Obj ? v["content"].s() : v.s()));
        t.special.emplace_back("additional_special_tokens", carthage::tmpl::Value::list(std::move(l)));
    }
}

}  // namespace

extern "C" {

// tokenizer_config may be null (no chat template; encode / decode only)
void* ctok_open(const char* tokenizer_json, const char* tokenizer_config, char* err, int errlen) {
    try {
        if (!tokenizer_json) throw std::invalid_argument("tokenizer.json path is null");
        auto t = std::make_unique<Tok>(
            Tok{carthage::tok::Tokenizer::from_file(tokenizer_json, tokenizer_config ? tokenizer_config : ""), nullptr, {}, {}});
        if (tokenizer_config) read_config(*t, tokenizer_config);
        return t.release();
    } catch (const std::exception& e) {
        set_err(err, errlen, e.what());
        return nullptr;
    }
}

void ctok_close(void* t) { delete (Tok*)t; }

int ctok_vocab(void* t) { return t ? ((Tok*)t)->tk.vocab_size() : -1; }
int ctok_has_chat_template(void* t) { return t && ((Tok*)t)->chat ? 1 : 0; }
// the chat template's source text ("" without one); the length, as every (out, cap) call
int ctok_chat_source(void* t, char* out, int cap) { return t ? put(((Tok*)t)->chat_src, out, cap) : -1; }
int ctok_is_special(void* t, int32_t id) { return t && ((Tok*)t)->tk.is_special(id) ? 1 : 0; }

// ids of text (len bytes of UTF-8; U+0000 included); add_special: the post-processor's template (e.g. Llama-3's BOS).
// Returns the id count.
int ctok_encode(void* h, const char* text, int len, int add_special, int32_t* out, int cap, char* err, int errlen) {
    try {
        if (!h || len < 0 || (len > 0 && !text) || cap < 0 || (cap > 0 && !out)) throw std::invalid_argument("bad arguments");
        const std::vector<int32_t> ids = ((Tok*)h)->tk.encode(std::string(text ? text : "", (size_t)len), add_special != 0);
        if (ids.size() > (size_t)INT32_MAX) throw std::length_error("too many tokens");
        if ((int)ids.size() <= cap) std::memcpy(out, ids.data(), ids.size() * sizeof(int32_t));
        return (int)ids.size();
    } catch (const std::exception& e) {
        set_err(err, errlen, e.what());
        return -1;
    }
}

// N5 G405: 1 when text (len bytes) holds an added token's string, 0 if not, -1 on bad arguments
int ctok_contains_added(void* h, const char* text, int len) {
    if (!h || len < 0 || (len > 0 && !text)) return -1;
    try {
        return ((Tok*)h)->tk.contains_added(std::string(text ? text : "", (size_t)len)) ? 1 : 0;
    } catch (const std::exception&) {
        return -1;
    }
}

// N5 G405: ids of text (len bytes) where the n byte ranges spans[2i, 2i+1) (sorted, disjoint) are encoded as text only
// (no added-token matching) and the rest as ctok_encode with add_special 0. Returns the id count, or -1 (err).
int ctok_encode_spans(void* h, const char* text, int len, const int* spans, int n, int32_t* out, int cap, char* err,
                      int errlen) {
    try {
        if (!h || len < 0 || (len > 0 && !text) || n < 0 || (n > 0 && !spans) || cap < 0 || (cap > 0 && !out))
            throw std::invalid_argument("bad arguments");
        const std::string t(text ? text : "", (size_t)len);
        const auto& tk = ((Tok*)h)->tk;
        std::vector<int32_t> ids;
        int at = 0;
        for (int i = 0; i < n; ++i) {
            const int b = spans[2 * i], e = spans[2 * i + 1];
            if (b < at || e < b || e > len) throw std::invalid_argument("spans must be sorted, disjoint and inside the text");
            const auto pre = tk.encode(t.substr((size_t)at, (size_t)(b - at)), false);
            const auto mid = tk.encode_text_only(t.substr((size_t)b, (size_t)(e - b)));
            ids.insert(ids.end(), pre.begin(), pre.end());
            ids.insert(ids.end(), mid.begin(), mid.end());
            at = e;
        }
        const auto rest = tk.encode(t.substr((size_t)at), false);
        ids.insert(ids.end(), rest.begin(), rest.end());
        if (ids.size() > (size_t)INT32_MAX) throw std::length_error("too many tokens");
        if ((int)ids.size() <= cap) std::memcpy(out, ids.data(), ids.size() * sizeof(int32_t));
        return (int)ids.size();
    } catch (const std::exception& e) {
        set_err(err, errlen, e.what());
        return -1;
    }
}

// the raw bytes one id stands for (no terminator needed: may be partial UTF-8); -1 for an unknown id
int ctok_token_bytes(void* h, int32_t id, char* out, int cap) {
    try {
        if (!h) return -1;
        const std::string& b = ((Tok*)h)->tk.token_bytes(id);
        if (b.size() > (size_t)INT32_MAX) return -1;
        if ((int)b.size() <= cap && out) std::copy(b.begin(), b.end(), out);  // raw bytes, no terminator by contract
        return (int)b.size();
    } catch (const std::exception&) {
        return -1;
    }
}

// UTF-8 text of ids (invalid sequences replaced by U+FFFD, as the reference); written NUL-terminated
int ctok_decode(void* h, const int32_t* ids, int n, int skip_special, char* out, int cap, char* err, int errlen) {
    try {
        if (!h || n < 0 || (n > 0 && !ids)) throw std::invalid_argument("bad arguments");
        const std::vector<int32_t> v = n > 0 ? std::vector<int32_t>(ids, ids + n) : std::vector<int32_t>();
        const std::string s = ((Tok*)h)->tk.decode(v, skip_special != 0);
        return put(s, out, cap);
    } catch (const std::exception& e) {
        set_err(err, errlen, e.what());
        return -1;
    }
}

// the chat template rendered with context (a JSON object: messages, tools, add_generation_prompt, any template
// keyword); the special tokens of tokenizer_config.json are added unless the context sets them. Written
// NUL-terminated; a template refusal or raise_exception is an error.
int ctok_chat(void* h, const char* context_json, char* out, int cap, char* err, int errlen) {
    try {
        if (!h || !context_json) throw std::invalid_argument("bad arguments");
        const Tok& t = *(Tok*)h;
        if (!t.chat) throw std::runtime_error("this tokenizer has no chat template");
        carthage::tmpl::Value ctx = carthage::tmpl::from_json(cj::parse(context_json));
        if (ctx.kind != carthage::tmpl::Value::Map) throw std::invalid_argument("chat context must be a JSON object");
        for (const auto& kv : t.special) if (!ctx.find(kv.first)) ctx.m->push_back(kv);
        return put(t.chat->render(*ctx.m), out, cap);
    } catch (const std::exception& e) {
        set_err(err, errlen, e.what());
        return -1;
    }
}

}  // extern "C"
