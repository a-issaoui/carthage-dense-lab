"""tools/launch_table.py (N5 D19 / E61): tokens, roles, weight bytes and the steady tail on a synthetic nsys sqlite
(CPU only)."""
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import launch_table as lt  # noqa: E402

LAYER = [("qgemv2_pair_kernel<4, 1, 1, false>", 32), ("qgemv2_kernel<4, 1, 1, false>", 4), ("decode_attention_kv1_kernel<2, 4>", 14),
         ("qgemv2_kernel<4, 1, 1, false>", 28), ("qgemv2_pair_kernel<4, 1, 2, false>", 152), ("qgemv2_kernel<4, 1, 1, false>", 28)]
TAIL = [("qgemv2_kernel<8, 1, 2, false>", 2374), ("argmax_final_kernel", 1)]


def capture(path, n_tokens, layers=2, slow=0, factor=1.1):
    """A capture of n_tokens identical tokens; the first `slow` ones take `factor` x longer per kernel."""
    db = sqlite3.connect(path)
    db.execute("create table StringIds (id integer, value text)")
    db.execute("create table CUPTI_ACTIVITY_KIND_KERNEL (start, end, demangledName, gridX, gridY, gridZ, blockX, blockY, "
               "blockZ, registersPerThread, staticSharedMemory, dynamicSharedMemory)")
    names = {}
    t = 0
    for k in range(n_tokens):
        f = factor if k < slow else 1.0
        for name, grid in LAYER * layers + TAIL:
            sid = names.setdefault(name, len(names))
            d = int(1000 * f)
            db.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?,?,?,?,1,1,32,8,1,64,1024,0)", (t, t + d, sid, grid))
            t += d + 100
    db.executemany("insert into StringIds values (?, ?)", [(i, "void " + n + "(int)") for n, i in names.items()])
    db.commit()
    db.close()


def test_roles_follow_the_layer_order():
    tok = [(n, lt.base("void " + n + "(x)"), g, 256, 64, 0, 0, 0) for n, g in LAYER * 2 + TAIL]
    r = lt.roles(tok, 2)
    assert [x for x in r if x in lt.MATS or x == "head"] == ["qk", "v", "o", "gateup", "down"] * 2 + ["head"]
    with pytest.raises(ValueError, match="GEMV"):
        lt.roles(tok, 3)  # 11 GEMVs cannot be 3 layers + the head



def test_g164_g165_layers_get_their_roles():
    """N5 E64: the 0.5B's default layer (TRI-NC1, PF o / down) and the PF-only one (pair q / k, PF v / o / down)."""
    pf = "qgemv2_pf_kernel<4, 1>"
    for layer, want in ([("qgemv2_tri_nc1_kernel<4>", 36), (pf, 28), ("qgemv2_pair_kernel<4, 1, 2, false>", 152), (pf, 28)],
                        ["qkv", "o", "gateup", "down"]), \
                       ([("qgemv2_pair_kernel<4, 1, 1, false>", 32), (pf, 4), (pf, 28),
                         ("qgemv2_pair_kernel<4, 1, 2, false>", 152), (pf, 28)], ["qk", "v", "o", "gateup", "down"]):
        tok = [(n, lt.base("void " + n + "(x)"), g, 256, 64, 0, 0, 0) for n, g in layer * 2 + TAIL]
        assert [x for x in lt.roles(tok, 2) if x in lt.MATS or x == "head"] == want * 2 + ["head"]


def test_every_decode_gemv_in_the_dispatch_table_has_a_family():
    """N5 E64: a GEMV symbol added to research/n5/dispatch.json without a cost-model family fails here, on the CPU,
    not in a queue's launch table."""
    import json
    import re
    import cost_model
    entries = json.loads((ROOT / "research/n5/dispatch.json").read_text())["entries"]
    names = {n for e in entries if "decode" in e.get("phases", ())
             for n in re.findall(r"\b(q?gemv\w*_kernel)\b", str(e.get("kernel", "")))}
    assert names and not names - set(cost_model.KERNEL_FAMILY), sorted(names - set(cost_model.KERNEL_FAMILY))

def test_steady_tail_drops_the_clock_ramp(tmp_path):
    """E61: queue 38's 0.5B began 39 tokens at a lower SM clock; only the settled tokens are measured."""
    capture(tmp_path / "c.sqlite", 40, slow=12, factor=1.08)
    toks = lt.tokens(str(tmp_path / "c.sqlite"))
    first, spans = lt.steady_tail(toks)
    assert first == 12 and len(spans) == 40
    capture(tmp_path / "d.sqlite", 20, slow=10, factor=1.08)
    with pytest.raises(ValueError, match="steady"):
        lt.steady_tail(lt.tokens(str(tmp_path / "d.sqlite")))  # 10 settled tokens < MIN_STEADY


def test_an_isolated_outlier_does_not_end_the_tail():
    """Queue 39's 3B: one +2.2% token 14 from the end; the whole capture is steady."""
    def tok(us):
        return [("k", "argmax_final_kernel", 1, 256, 64, 0, 0, int(us * 1e3))]
    toks = [tok(11250)] * 113 + [tok(11493)] + [tok(11250)] * 14
    assert lt.steady_tail(toks)[0] == 0


def test_a_partial_token_is_refused(tmp_path):
    capture(tmp_path / "e.sqlite", 3)
    db = sqlite3.connect(tmp_path / "e.sqlite")
    db.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values (1000000000, 1000000005, 0, 32, 1, 1, 32, 8, 1, 64, 0, 0)")
    db.commit()
    db.close()
    with pytest.raises(ValueError, match="whole tokens"):
        lt.tokens(str(tmp_path / "e.sqlite"))


@pytest.mark.skipif(not (ROOT / "profiles/q38/1.5b_def_128.sqlite").exists(), reason="queue 38's capture is local only")
def test_queue_38_weight_bytes_match_the_cost_model():
    """Every GEMV's bytes sum to the tensor table's matrices (the cost model's qkv family adds the K / V and RoPE rows
    written per token, so it is not the reference here)."""
    t = lt.table(str(ROOT / "profiles/q38/1.5b_def_128"), str(ROOT / "models/cbin/qwen2.5-1.5b-m0.cbin"))
    T = lt.header(str(ROOT / "models/cbin/qwen2.5-1.5b-m0.cbin"))["tensors"]
    mats = ("q", "k", "v", "o", "gate", "up", "down")
    want = sum(x["nbytes"] for n, x in T.items() if n.startswith("lm_head.")
               or (n.startswith("layers.") and n.split(".")[2] in mats))
    assert sum(c["weight_bytes_total"] for c in t["classes"]) == want


def test_a_noisy_settled_capture_widens_the_bound_and_a_clock_step_still_leaves():
    """N5 E76: the 0.5B's 16-row eager pass is settled but jitters (robust sigma ~0.6%, tokens to +1.85%): 3 robust
    sigmas of its own second half, not the 1.5% the quiet captures set; a 7% clock step stays out."""
    def tok(us):
        return [("k", "argmax_final_kernel", 1, 256, 64, 0, 0, int(us * 1e3))]
    noise = [0.0, 0.006, -0.006, 0.012, -0.004, 0.018, 0.003, -0.008]  # +1.8% outliers, sigma ~0.6%
    settled = [tok(6800 * (1 + noise[i % len(noise)])) for i in range(96)]
    toks = [tok(6800 * 1.07)] * 32 + settled
    spans = [t[0][7] / 1e3 for t in toks]
    assert lt.steady_bound(spans) > lt.STEADY
    assert lt.steady_tail(toks)[0] == 32
    quiet = [tok(6800)] * 64
    assert lt.steady_bound([t[0][7] / 1e3 for t in quiet]) == lt.STEADY


def test_a_late_clock_step_does_not_widen_the_bound():
    """Codex E76 r1 #1: 96 tokens at 100 us then 32 at 107 us; the step is one outlier difference, so the bound stays
    STEADY and the tail is the 32 slow tokens (the last state), never the whole capture."""
    def tok(us):
        return [("k", "argmax_final_kernel", 1, 256, 64, 0, 0, int(us * 1e3))]
    toks = [tok(100)] * 96 + [tok(107)] * 32
    assert lt.steady_bound([t[0][7] / 1e3 for t in toks]) == lt.STEADY
    assert lt.steady_tail(toks)[0] == 96
