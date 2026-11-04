"""DT1R: with an INT8 KV cache (KV8V / KV8), or the FP16 cache under CARTHAGE_DT1F=1 (N5 A2), a decode row's logits do
not depend on how many rows share its pass.

Before DT1R, one-row decode used DT1 and multi-row passes (speculative verify, batches) the per-row KV8 reader, so a
K-row step differed from K one-row steps (argmax 15 / 16 on Qwen3-0.6B). `carthage-native detcheck` compares the axes
in one process: every one except the prefill chunk path (a fixed configuration, class B) must be bit-identical.
"""
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build/carthage-native"
MODEL = ROOT / "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin"
MODEL15 = ROOT / "models/cbin/qwen2.5-1.5b-m0.cbin"  # G = 6, the FP16 DT1F case
EXACT = {"1_same_process_repeat", "3_batch_size_K_rows_vs_1_row", "4_batched_4_prompts",
         "4_batched_4_prompts_reversed_order", "6_slot_mirrored_other_slots_busy", "7_other_rows_longer_contexts",
         "5b_eager_vs_graph"}


@pytest.fixture(autouse=True)
def _inputs():  # ROADMAP rule 8: a `make test` file fails, not skips, when its inputs are missing
    missing = [str(p) for p in (EXE, MODEL, MODEL15) if not p.exists()]
    assert not missing, f"missing: {missing}"


@pytest.mark.parametrize("model, cache, max_len", [(MODEL, "CARTHAGE_KV8V", "2304"), (MODEL, "CARTHAGE_KV8V", "4096"),
                                                   (MODEL, "CARTHAGE_KV8", "2304"), (MODEL, "CARTHAGE_DT1F", "2304"),
                                                   (MODEL15, "CARTHAGE_DT1F", "2304")], ids=lambda v: getattr(v, "stem", v))
def test_rows_are_independent_of_the_pass(tmp_path, model, cache, max_len):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_")}
    env.update(CARTHAGE_PAIR_SILUFUSE="1", CARTHAGE_O_RESFUSE="1", CARTHAGE_D_RESFUSE="1", CARTHAGE_HEAD_ARGMAX="1",
               CARTHAGE_TRW1="1", CARTHAGE_MAX_LEN=max_len, **{cache: "1"})
    r = subprocess.run([str(EXE), "detcheck", str(model), str(tmp_path / "ref.bin"), "4"], capture_output=True,
                       text=True, env=env, cwd=ROOT, timeout=600)
    assert r.returncode == 0, r.stderr[-800:]
    assert "CARTHAGE_DT1F is enabled but" not in r.stderr  # refused would compare the default FP16 kernels instead
    axes = {a["axis"]: a for a in map(json.loads, (l for l in r.stdout.splitlines() if l.startswith('{"axis"')))}
    assert EXACT <= set(axes), sorted(axes)
    assert [a for a in EXACT if not axes[a]["identical"]] == []
