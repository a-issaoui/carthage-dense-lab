"""X5 Track L 3 step 2 (CPU): would exact copy drafts (P1, the longest earlier repeat of the suffix) pay on the 7B?
On the 7B's own greedy outputs (research/x5/l1_copy_gen.py), per class:
- coverage: share of passes where a P1 draft exists (an earlier repeat of the suffix of >= MIN tokens);
- acceptance: of copy-drafted tokens, the share accepted (greedy: a draft is accepted while it equals the target's
  token; exact replay); consecutive match length per copy pass; acceptance by draft position;
- hybrid policy: a copy pass when P1 has a draft (up to KC tokens, verify rows KC + 1, no GPU draft phase), else a
  self-draft pass (the 3-plane draft, K3) whose tokens per pass is the class's MEASURED average (an approximation: the
  copy passes may take the easy positions);
- time [C], untraced scope: self-draft pass = 111.8 ms (54 draft + 57 verify at 4 rows); copy pass = 14 ms GPU verify
  part + the CPU residual for KC + 1 rows (measured M1 35 / M4 43 / M5 53 / M8 82 ms; linear +9.7 ms per row beyond 8,
  extrapolated) + P1's lookup (C++ O(context) per pass, ~0.05 ms, estimated). The baseline is the class's MEASURED
  self-only decode time (and its model estimate, as a calibration check).
  python3 research/x5/l1_copy_replay.py research/x5/results/l1_copy_gen.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

MIN = 2
CPU = {1: 35.0, 4: 43.0, 5: 53.0, 8: 82.0}


def cpu_ms(rows):
    if rows in CPU:
        return CPU[rows]
    if rows < 4:
        return 35.0 + (43.0 - 35.0) * (rows - 1) / 3
    if rows < 8:
        lo, hi = (5, 8) if rows > 5 else (4, 5)
        return CPU[lo] + (CPU[hi] - CPU[lo]) * (rows - lo) / (hi - lo)
    return 82.0 + 9.7 * (rows - 8)


def p1_draft(ctx, k, lmin=MIN):
    """The continuation after the most recent earlier occurrence of the longest suffix of ctx (>= lmin tokens)."""
    n = len(ctx)
    for L in range(min(32, n - 1), lmin - 1, -1):
        suf = ctx[n - L:]
        for s in range(n - L - 1, -1, -1):
            if ctx[s:s + L] == suf:
                return ctx[s + L: s + L + k]
    return []


def main(path):
    rows = json.loads(Path(path).read_text())["rows"]
    by = defaultdict(list)
    for r in rows:
        by[r["cls"]].append(r)
    res = {}
    for cls, rs in by.items():
        self_tpp = sum(len(r["out"]) for r in rs) / sum(r["passes"] for r in rs)
        meas_s = sum(r["decode_s"] for r in rs)
        out = {"requests": len(rs), "tokens": sum(len(r["out"]) for r in rs), "self_tokens_per_pass_measured": round(self_tpp, 2),
               "self_only_s_measured": round(meas_s, 2),
               "self_only_s_model": round(sum(len(r["out"]) for r in rs) / self_tpp * 0.1118, 2)}
        for kc, lmin in ((3, 2), (7, 2), (15, 2), (7, 8), (15, 8), (15, 16), (7, 16)):
            copy_passes = self_passes = drafted = accepted = 0
            pos_acc, pos_n = defaultdict(int), defaultdict(int)
            t = 0.0
            for r in rs:
                ctx, tgt, i = list(r["prompt"]), r["out"], 0
                while i < len(tgt):
                    d = p1_draft(ctx, kc, lmin)
                    if d:
                        a = 0
                        while a < len(d) and i + a < len(tgt) and d[a] == tgt[i + a]:
                            a += 1
                        for j in range(len(d)):
                            pos_n[j + 1] += 1 if j <= a else 0
                            pos_acc[j + 1] += 1 if j < a else 0
                        step = min(a + 1, len(tgt) - i)
                        copy_passes += 1
                        drafted += len(d)
                        accepted += a
                        t += 14.0 + cpu_ms(len(d) + 1) + 0.05
                    else:
                        step = min(len(tgt) - i, max(1, round(self_tpp)))
                        self_passes += 1
                        t += 111.8 * step / self_tpp  # the measured rate per token (no rounding artifact)
                    ctx += tgt[i:i + step]
                    i += step
            passes = copy_passes + self_passes
            out[f"KC{kc}_L{lmin}"] = {"coverage": round(copy_passes / passes, 3),
                                      "copy_acceptance": round(accepted / max(1, drafted), 3),
                              "mean_accepted_per_copy_pass": round(accepted / max(1, copy_passes), 2),
                              "acceptance_by_position": {p: round(pos_acc[p] / pos_n[p], 2)
                                                         for p in sorted(pos_n) if p <= 4 and pos_n[p]},
                              "tokens_per_pass": round(out["tokens"] / passes, 2), "hybrid_s_model": round(t / 1e3, 2),
                              "vs_self_model": round(out["self_only_s_model"] / (t / 1e3), 3)}
        res[cls] = out
        print(cls, json.dumps(out), flush=True)
    Path(path).with_name("l1_copy_replay.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
