"""tools/launch_model.py (N5 D19 v1): leave-one-model-out on queue 38's tracked launch tables (CPU only). The bounds
are v1's measured state (2026-11-06), a regression guard; D19's targets (<= 4% per launch class, <= 1-2% per token)
tighten them as families are added."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import launch_model as lm  # noqa: E402

SPECS = [f"{ROOT}/profiles/q38/{m}_def_128:{ROOT}/models/cbin/{f}.cbin"
         for m, f in (("0.5b", "qwen2.5-0.5b-rtn-w4g64"), ("1.5b", "qwen2.5-1.5b-m0"), ("3b", "qwen2.5-3b-m0"))]


def test_gemv_launches_and_tokens_predicted_from_the_other_models():
    ms = [lm.load(s) for s in SPECS]
    for held in ms:
        f = lm.fit([m for m in ms if m["cbin"] != held["cbin"]])
        for r, t in lm.predict(held, f):
            if r["role"] in lm.GEMV_ROLES:
                assert abs(t / r["us"] - 1) < 0.07, (held["name"], r["role"], t, r["us"])
        unk = sum(r["us"] * r["n"] for r, t in lm.predict(held, f) if t is None)
        tot = sum(t * r["n"] for r, t in lm.predict(held, f) if t is not None) + f["gap_per_launch"] * held["launches"]
        assert abs(tot / (held["span"] - unk) - 1) < 0.03, held["name"]


def test_an_unseen_instantiation_is_never_guessed():
    ms = [lm.load(s) for s in SPECS]
    f = lm.fit(ms[1:])  # the 1.5B and 3B never run the 0.5B's kv1 attention
    unk = {r["kernel"].split("<")[0] for r, t in lm.predict(ms[0], f) if t is None}
    assert "decode_attention_kv1_kernel" in unk
