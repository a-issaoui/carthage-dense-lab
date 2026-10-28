"""Token ids -> text deltas for streaming: UTF-8 safe detokenization and stop strings across chunk boundaries.

Ported from the historical tree's serve/generation.py (IncrementalDetokenizer, StopMatcher; their round-2 fixes kept:
the earliest stop match wins, the held-back tail is flushed at the end) and rebuilt on token bytes: a token may end in
the middle of a UTF-8 character, so text is emitted only up to the last complete character; what is left at the end is
decoded with U+FFFD replacement, as the tokenizer's own decode does.
"""
from typing import Callable, List, Tuple


def _complete_prefix(b: bytes) -> int:
    """Length of the longest prefix of b that does not end inside a UTF-8 sequence that could still be completed."""
    n = len(b)
    k = n - 1
    while k >= 0 and n - k <= 4 and (b[k] & 0xC0) == 0x80:  # back over continuation bytes
        k -= 1
    if k < 0 or n - k > 4:
        return n
    lead = b[k]
    need = 2 if 0xC2 <= lead <= 0xDF else 3 if 0xE0 <= lead <= 0xEF else 4 if 0xF0 <= lead <= 0xF4 else 1
    return k if n - k < need else n


class IncrementalDetokenizer:
    """add(token) -> the new text; special tokens (e.g. a stop id the engine passed on) contribute nothing."""

    def __init__(self, token_bytes: Callable[[int], bytes], is_special: Callable[[int], bool]):
        self.token_bytes, self.is_special = token_bytes, is_special
        self.pending = b""

    def add(self, token: int) -> str:
        if self.is_special(token):
            return ""
        self.pending += self.token_bytes(token)
        cut = _complete_prefix(self.pending)
        out, self.pending = self.pending[:cut], self.pending[cut:]
        return out.decode("utf-8", errors="replace")

    def flush(self) -> str:
        out, self.pending = self.pending, b""
        return out.decode("utf-8", errors="replace")


class StopMatcher:
    """Finds stop strings across chunks; holds back text that may be the start of one."""

    def __init__(self, stops: List[str]):
        self.stops = [s for s in stops if s]
        self.pending = ""

    def feed(self, text: str) -> Tuple[str, bool]:
        self.pending += text
        hits = [i for i in (self.pending.find(s) for s in self.stops) if i >= 0]
        if hits:  # the earliest match, not the first stop in the list
            out, self.pending = self.pending[:min(hits)], ""
            return out, True
        hold = 0
        for s in self.stops:
            for n in range(min(len(s) - 1, len(self.pending)), 0, -1):
                if self.pending.endswith(s[:n]):
                    hold = max(hold, n)
                    break
        out = self.pending[:len(self.pending) - hold]
        self.pending = self.pending[len(self.pending) - hold:]
        return out, False

    def flush(self) -> str:
        out, self.pending = self.pending, ""
        return out
