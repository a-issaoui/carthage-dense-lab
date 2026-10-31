"""CALCULATED agent-session wall time (3 sessions x 3 turns from b1_traces_q15 agent rows; token counts exact from axes.json).
Inputs (MEASURED, repo): Carthage 1.5B TTFT 288 ms @512 (RESULTS.md M0 row) -> 0.56 ms/token avg; decode agent plain 149.3,
P1 344.5 tok/s (research/x5/README.md); llama.cpp 1.5B Q4_K_M TTFT 1169 ms @512, decode 98.6 tok/s @512 (RESULTS.md).
Assumptions (labelled): llama fixed per-request ~380 ms (0.6B: 402.7 ms @128 tokens, RESULTS.md), remaining 789 ms/512 tok
= 1.54 ms/token; llama decode at agent contexts 94 tok/s (KV 57 MB vs 980 MB weights, -5%); llama tuned = ngram-simple
replay 3.60 tok/pass with Carthage's measured 2048 curve (x2.14) or physics curve (x2.80) - its own curve is unmeasured;
Carthage ceiling = P1 under the physics 2048 overlap / sum curves (x3.25 / x2.83 of plain)."""
import json
a = json.load(open("axes.json"))["agent"]
P = sum(r["prompt"] if r["turn"] == 0 else 0 for r in a)
new_strict = sum(r["new_prompt_only"] for r in a)
new_sess = sum(r["new_with_gen_kv"] for r in a)
full = sum(r["prompt"] for r in a)
out = sum(r["out"] for r in a)
turns = len(a)
c_pf = 0.56e-3
l_fix, l_pf = 0.380, 1.54e-3
rows = {}
rows["carthage_plain_strict"] = new_strict * c_pf + turns * 0.005 + out / 149.3
rows["carthage_P1_strict"] = new_strict * c_pf + turns * 0.005 + out / 344.5
rows["carthage_P1_session"] = new_sess * c_pf + turns * 0.005 + out / 344.5
rows["carthage_ceiling_session_overlap"] = new_sess * c_pf + turns * 0.005 + out / (149.3 * 3.25)
rows["carthage_ceiling_session_sum"] = new_sess * c_pf + turns * 0.005 + out / (149.3 * 2.83)
rows["llama_nocache_nospec"] = full * l_pf + turns * l_fix + out / 94
rows["llama_default_cache_nospec"] = new_sess * l_pf + turns * l_fix + out / 94
rows["llama_tuned_ngram_meascurve"] = new_sess * l_pf + turns * l_fix + out / (94 * 2.14)
rows["llama_tuned_ngram_physcurve"] = new_sess * l_pf + turns * l_fix + out / (94 * 2.80)
print(dict(prompt_tokens_all_turns=full, new_strict=new_strict, new_session=new_sess, out=out, turns=turns))
for k, v in rows.items():
    print(f"{k:36s} {v:6.2f} s")
for c in ["carthage_P1_session", "carthage_ceiling_session_overlap"]:
    for l in ["llama_default_cache_nospec", "llama_tuned_ngram_meascurve", "llama_tuned_ngram_physcurve"]:
        print(f"ratio {l} / {c} = {rows[l]/rows[c]:.2f}")
