// ROADMAP R2a: token bytes -> text deltas for streaming, the C++ twin of serving/textstream.py (the same rules: UTF-8
// safe output, the earliest stop string wins, text that may start a stop string is held back and flushed at the end).
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace carthage::text {

// Length of the longest prefix of b that does not end inside a UTF-8 sequence that could still be completed.
inline size_t complete_prefix(const std::string& b) {
    const size_t n = b.size();
    if (n == 0) return 0;
    size_t k = n - 1;
    while (k > 0 && n - k <= 4 && ((unsigned char)b[k] & 0xC0) == 0x80) --k;
    if (((unsigned char)b[k] & 0xC0) == 0x80 || n - k > 4) return n;
    const unsigned char lead = (unsigned char)b[k];
    const size_t need = lead >= 0xC2 && lead <= 0xDF ? 2 : lead >= 0xE0 && lead <= 0xEF ? 3 : lead >= 0xF0 && lead <= 0xF4 ? 4 : 1;
    return n - k < need ? k : n;
}

// bytes -> UTF-8 text with each maximal invalid subsequence replaced by U+FFFD (Python's errors="replace")
inline std::string lossy(const std::string& s) {
    std::string out;
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char c = (unsigned char)s[i];
        if (c < 0x80) { out += (char)c; ++i; continue; }
        size_t len = 0;
        unsigned char lo = 0x80, hi = 0xBF;
        if (c >= 0xC2 && c <= 0xDF) len = 2;
        else if (c >= 0xE0 && c <= 0xEF) { len = 3; if (c == 0xE0) lo = 0xA0; if (c == 0xED) hi = 0x9F; }
        else if (c >= 0xF0 && c <= 0xF4) { len = 4; if (c == 0xF0) lo = 0x90; if (c == 0xF4) hi = 0x8F; }
        size_t k = 1;
        if (len)
            for (; k < len && i + k < n; ++k) {
                const unsigned char x = (unsigned char)s[i + k];
                if (k == 1 ? (x < lo || x > hi) : (x < 0x80 || x > 0xBF)) break;
            }
        if (len && k == len) { out.append(s, i, len); i += len; }
        else { out += "\xEF\xBF\xBD"; i += len ? k : 1; }
    }
    return out;
}

class Detokenizer {
  public:
    // bytes: the token's raw bytes; special tokens contribute nothing (the caller passes "" for them)
    std::string add(const std::string& bytes) {
        pending_ += bytes;
        const size_t cut = complete_prefix(pending_);
        std::string out = pending_.substr(0, cut);
        pending_.erase(0, cut);
        return lossy(out);
    }
    std::string flush() {
        std::string out = lossy(pending_);
        pending_.clear();
        return out;
    }

  private:
    std::string pending_;
};

// Stop strings across chunks. Positions are bytes of UTF-8 text; a held-back tail is a suffix that equals a stop
// string's prefix, so a cut never splits a character of the text unless the stop string itself does.
class StopMatcher {
  public:
    explicit StopMatcher(std::vector<std::string> stops) {
        for (auto& s : stops) if (!s.empty()) stops_.push_back(std::move(s));
    }
    std::pair<std::string, bool> feed(const std::string& text) {
        pending_ += text;
        size_t best = std::string::npos;
        for (const auto& s : stops_) {
            const size_t at = pending_.find(s);
            if (at != std::string::npos && (best == std::string::npos || at < best)) { best = at; matched_ = s; }
        }
        if (best != std::string::npos) {
            std::string out = pending_.substr(0, best);
            pending_.clear();
            return {out, true};
        }
        size_t hold = 0;
        for (const auto& s : stops_)
            for (size_t n = std::min(s.size() - 1, pending_.size()); n > 0; --n)
                if (pending_.compare(pending_.size() - n, n, s, 0, n) == 0) { hold = std::max(hold, n); break; }
        std::string out = pending_.substr(0, pending_.size() - hold);
        pending_.erase(0, pending_.size() - hold);
        return {out, false};
    }
    std::string flush() {
        std::string out;
        out.swap(pending_);
        return out;
    }
    const std::string& matched() const { return matched_; }  // the stop string that hit ("" none yet)

  private:
    std::vector<std::string> stops_;
    std::string pending_, matched_;
};

// N5 G640: a reply that repeats itself. Fed the reply's bytes as they are produced; fires when the text ends with at
// least `copies` whole consecutive copies of its last p bytes, for some period p in 1..period, and those copies cover
// at least `bytes` bytes. One running match length per period: run_[p] counts the trailing positions i with
// text[i] == text[i - p], so the text ends with run_[p] / p + 1 copies of its last p bytes. `period` compares per byte.
// It fires on a byte; bytes fed after it are not looked at (a caller that feeds whole tokens serves the whole token).
class RepeatTail {
  public:
    RepeatTail(size_t copies, size_t bytes, size_t period) : copies_(copies), bytes_(bytes), run_(period + 1, 0) {}
    // true once the rule has fired (it stays fired); period() and count() then describe the repeat that fired it
    bool feed(const std::string& text) {
        for (const char ch : text) {
            if (fired_) break;
            text_.push_back(ch);
            const size_t n = text_.size() - 1;
            for (size_t p = 1; p < run_.size() && p <= n; ++p) {
                run_[p] = text_[n] == text_[n - p] ? run_[p] + 1 : 0;
                const size_t m = run_[p] / p + 1;
                if (!fired_ && m >= copies_ && m * p >= bytes_) { fired_ = true; period_ = p; count_ = m; }
            }
        }
        return fired_;
    }
    size_t period() const { return period_; }
    size_t count() const { return count_; }
    size_t size() const { return text_.size(); }  // the bytes taken (up to and including the one that fired)

  private:
    size_t copies_, bytes_, period_ = 0, count_ = 0;
    bool fired_ = false;
    std::vector<size_t> run_;
    std::string text_;
};

}  // namespace carthage::text
