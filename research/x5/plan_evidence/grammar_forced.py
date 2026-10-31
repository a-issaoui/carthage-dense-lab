"""Track C screen (CPU only): how many tokens of the recorded JSON-class greedy traces are grammar-forced under the
JSON schema the prompt asks for ({people, places, dates, numbers}: lists of strings, that key order), and what a
grammar-driven exact draft adds over the P1 suffix proposer in replay.

Approximation (stated in the result): the traces are UNCONSTRAINED greedy outputs; a masked decode would equal them up
to the first byte the grammar forbids, so each trace is analysed up to that byte only.

Grammars:
  FLEX  - any JSON whitespace between tokens (what json-schema-to-grammar converters emit by default)
  FIXED - exactly json.dumps(indent=2) layout (whitespace pinned by the server)
Per token: strict  = exactly one vocabulary token is legal in that grammar state (masked argmax is certain);
           textf   = every byte of the token is the only legal byte at its position (grammar-determined text).
"""
import json
import sys
from collections import defaultdict

from transformers import AutoTokenizer

R = "/home/anarchy/Dev/nvidia/"
sys.path.insert(0, R + "research/x5")
import b1_replay as br  # noqa: E402  (CPU-only module: Index, cost, load_cost)

KEYS = ["people", "places", "dates", "numbers"]
WS = b" \t\n\r"


def build_template(fixed):
    t = []
    if fixed:
        t.append(("lit", b"{\n"))
        for i, k in enumerate(KEYS):
            t.append(("lit", b'  "' + k.encode() + b'": '))
            t.append(("arr", None))
            t.append(("lit", b",\n" if i < len(KEYS) - 1 else b"\n"))
        t.append(("lit", b"}"))
    else:
        t += [("ws", None), ("lit", b"{")]
        for i, k in enumerate(KEYS):
            t += [("ws", None), ("lit", b'"' + k.encode() + b'"'), ("ws", None), ("lit", b":"), ("ws", None),
                  ("arr", None), ("ws", None)]
            if i < len(KEYS) - 1:
                t.append(("lit", b","))
        t += [("lit", b"}"), ("ws", None)]
    t.append(("end", None))
    return t


class G:
    """Byte automaton. state = (ti, sub). Array sub-states: 'open', 'str', 'esc', ('u', n), 'after', 'comma';
    FIXED arrays: ('fx', literal, pos, next_sub) for the pinned whitespace pieces."""

    def __init__(self, fixed):
        self.fixed, self.t = fixed, build_template(fixed)

    def init(self, ti):
        kind = self.t[ti][0]
        return (ti, 0) if kind == "lit" else (ti, "start") if kind == "arr" else (ti, None)

    def start(self):
        return self.init(0)

    def step(self, s, b):
        ti, sub = s
        kind, lit = self.t[ti]
        if kind == "end":
            return None
        if kind == "ws":
            return s if b in WS else self.step(self.init(ti + 1), b)
        if kind == "lit":
            if b != lit[sub]:
                return None
            return self.init(ti + 1) if sub + 1 == len(lit) else (ti, sub + 1)
        # array
        if isinstance(sub, tuple) and sub[0] == "fx":
            _, piece, p, nxt = sub
            if b != piece[p]:
                return None
            return (ti, ("fx", piece, p + 1, nxt)) if p + 1 < len(piece) else (ti, nxt)
        if sub == "start":
            return (ti, "open") if b == ord("[") else None
        if sub == "open":
            if b == ord("]"):
                return self.init(ti + 1)
            if self.fixed:
                return self.step((ti, ("fx", b'\n    "', 0, "str")), b)
            if b in WS:
                return s
            return (ti, "str") if b == ord('"') else None
        if sub == "str":
            if b == ord('"'):
                return (ti, "after")
            if b == ord("\\"):
                return (ti, "esc")
            return None if b < 0x20 else s
        if sub == "esc":
            if b == ord("u"):
                return (ti, ("u", 4))
            return (ti, "str") if b in b'"\\/bfnrt' else None
        if isinstance(sub, tuple) and sub[0] == "u":
            if chr(b) not in "0123456789abcdefABCDEF":
                return None
            return (ti, "str") if sub[1] == 1 else (ti, ("u", sub[1] - 1))
        if sub == "after":
            if self.fixed:
                if b == ord(","):
                    return (ti, ("fx", b',\n    "', 1, "str"))
                if b == ord("\n"):
                    return (ti, ("fx", b"\n  ]", 1, "close"))
                return None
            if b in WS:
                return s
            if b == ord(","):
                return (ti, "comma")
            return self.init(ti + 1) if b == ord("]") else None
        if sub == "close":  # FIXED: after the pinned "\n  ]"
            return self.step(self.init(ti + 1), b)
        if sub == "comma":
            if b in WS:
                return s
            return (ti, "str") if b == ord('"') else None
        raise AssertionError(s)

    def run(self, s, bs):
        for b in bs:
            s = self.step(s, b)
            if s is None:
                return None
        return s

    def at_end(self, s):
        # EOS legal when the only remaining items are whitespace / end (or a FIXED 'close' that completed the object)
        ti, sub = s
        while True:
            kind = self.t[ti][0]
            if kind == "end":
                return True
            if kind != "ws":
                return False
            ti += 1


def token_bytes(tok):
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    dec = {v: k for k, v in bytes_to_unicode().items()}
    out, special = {}, set(tok.all_special_ids) | set(tok.added_tokens_decoder)
    for i in range(len(tok)):
        if i in special:
            continue
        s = tok.convert_ids_to_tokens(i)
        if s is None:
            continue
        try:
            out[i] = bytes(dec[c] for c in s)
        except KeyError:
            pass
    return out


def build_trie(tb):
    root = {}
    for i, bs in tb.items():
        n = root
        for b in bs:
            n = n.setdefault(b, {})
        n.setdefault(-1, []).append(i)
    return root


def count_legal(g, s, trie, limit=2):
    """Number of vocabulary tokens legal from state s (stops at limit); EOS counted when the object is complete."""
    cnt = 1 if g.at_end(s) else 0
    stack = [(trie, s)]
    while stack and cnt < limit:
        node, st = stack.pop()
        for b, child in node.items():
            if b == -1:
                continue
            ns = g.step(st, b)
            if ns is None:
                continue
            if -1 in child:
                cnt += len(child[-1])
                if cnt >= limit:
                    return cnt
            stack.append((child, ns))
    return cnt


def unique_bytes(g, s):
    """The run of bytes forced from state s (each the only legal byte), up to 64."""
    out = bytearray()
    while len(out) < 64:
        legal = [b for b in range(256) if g.step(s, b) is not None]
        if len(legal) != 1 or g.at_end(s):
            break
        out.append(legal[0])
        s = g.step(s, legal[0])
    return bytes(out)


def analyse(rows, tok, tb, trie, fixed, eos):
    g = G(fixed)
    tot = defaultdict(int)
    per = []
    for r in rows:
        s, n, strict, textf, struct_toks = g.start(), 0, 0, 0, 0
        for t in r["out"]:
            if t in eos:
                if g.at_end(s):
                    n += 1
                    strict += count_legal(g, s, trie) == 1
                break
            bs = tb.get(t)
            if bs is None:
                break
            c = count_legal(g, s, trie)
            st, allf = s, True
            for b in bs:
                if len([x for x in range(256) if g.step(st, x) is not None]) != 1:
                    allf = False
                st = g.step(st, b)
                if st is None:
                    break
            if st is None:
                break
            n += 1
            strict += c == 1
            textf += allf
            s = st
        per.append({"name": r["name"], "out": len(r["out"]), "conforming": n, "strict": strict, "textf": textf})
        tot["out"] += len(r["out"]); tot["conforming"] += n; tot["strict"] += strict; tot["textf"] += textf
    return per, dict(tot)


def replay(r, tok, tb, n_conf, mode, fixed, kmax=16):
    """Exact replay over the conforming prefix: modes 'suffix' (P1 k16), 'grammar' (draft = canonical tokens of the
    forced byte run), 'hybrid' (grammar draft when the run is non-empty, else suffix), 'hybrid+' (grammar draft then
    the suffix continuation after it). Measured 1.5B 512 cost curve."""
    g = G(fixed)
    out = r["out"][:n_conf]
    ctx = br.Index()
    for t in r["prompt"]:
        ctx.push(t)
    s = g.start()
    i, tc, passes, kcur = 0, 0.0, 0, 4
    while i < len(out):
        ctx.push(out[i])
        s = g.run(s, tb.get(out[i], b"")) if s is not None else None
        room = len(out) - i - 1
        draft = []
        if room > 0:
            gd = []
            if mode != "suffix" and s is not None:
                fb = unique_bytes(g, s)
                if fb:
                    gd = tok.encode(fb.decode("utf-8", "replace"), add_special_tokens=False)[:kmax]
            sd = []
            if mode in ("suffix", "hybrid", "hybrid+"):
                c = ctx.continuations(ctx.toks[-16:], 1, min(kcur, room), exclude_end=len(ctx.toks))
                sd = list(c[0]) if c else []
            if mode == "grammar":
                draft = gd
            elif mode == "suffix":
                draft = sd
            elif mode == "hybrid":
                draft = gd if gd else sd
            else:  # hybrid+: grammar run, then what followed the same tokens earlier
                draft = gd
                if gd:
                    tmp = ctx.toks[-16:] + gd
                    c = ctx.continuations(tmp[-16:], 1, kmax - len(gd), exclude_end=None)
                    draft = gd + (list(c[0]) if c else [])
                else:
                    draft = sd
            draft = draft[:min(kmax - 1, room)]
        truth = out[i + 1:i + 1 + len(draft)]
        acc = 0
        while acc < len(draft) and draft[acc] == truth[acc]:
            acc += 1
        rows = 1 + len(draft)
        if draft:
            kcur = min(kmax - 1, 2 * kcur) if acc == len(draft) else max(1, acc + 1)
        for j in range(acc):
            ctx.push(out[i + 1 + j])
            s = g.run(s, tb.get(out[i + 1 + j], b"")) if s is not None else None
        i += 1 + acc
        tc += br.cost(rows)
        passes += 1
    return len(out), tc, passes


def main():
    tok = AutoTokenizer.from_pretrained(R + "models/hf/Qwen2.5-1.5B-Instruct")
    d = json.load(open(R + "research/x5/results/b1_traces_q15.json"))
    eos = set(d["eos"])
    rows = [r for r in d["rows"] if r["cls"] == "json"]
    tb = token_bytes(tok)
    trie = build_trie(tb)
    print(f"vocab byte tokens {len(tb)}")
    br.COST.clear()
    br.COST.update(br.load_cost("qwen2.5-1.5b-m0:512"))
    res = {}
    for fixed in (False, True):
        name = "FIXED" if fixed else "FLEX"
        per, tot = analyse(rows, tok, tb, trie, fixed, eos)
        print(f"== {name}")
        for p in per:
            print("  ", p)
        print("  total", tot, f"strict {tot['strict'] / max(1, tot['conforming']):.1%}",
              f"textf {tot['textf'] / max(1, tot['conforming']):.1%}")
        rep = {}
        for mode in ("suffix", "grammar", "hybrid", "hybrid+"):
            n = tc = ps = 0
            for r, p in zip(rows, per, strict=True):
                a, b, c = replay(r, tok, tb, p["conforming"], mode, fixed)
                n += a; tc += b; ps += c
            rep[mode] = {"tokens": n, "tok_per_pass": round(n / max(1, ps), 3), "speedup_calc": round(n / max(1e-9, tc), 3)}
            print(f"   replay {mode:8s} {rep[mode]}")
        res[name] = {"per": per, "total": tot, "replay": rep}
    json.dump(res, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
