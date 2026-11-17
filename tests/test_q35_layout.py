"""N35 stage 4, package P6 (research/n5/plans/2026-11-17_kat_stage4_native_decode.md): the per-layer layout of a
qwen3_5_moe engine. K and V exist on the attention layers only, each Gated DeltaNet layer holds its recurrent state
(S and the conv's window, fp32, per slot) instead, and rollback, reset and kv_digest know about that state.

The family stays refused at load until every package has landed. `CARTHAGE_Q35_LAYOUT=1` (this file only) reads its
header against the family's feature list and loads far enough to allocate: forward() still refuses by name.
`build/carthage-native layout MODEL SLOTS MAX_LEN` prints the engine's own accounting and runs the rollback / digest
script below on it (carthage_native.cpp layout()).

The other half: a dense tiny Llama through the same command keeps one K and one V per layer, no state, and a rollback
to any shorter length. Fails, not skips, without the native build. GPU: run under the measuring lock."""
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

from q35_tiny import Cbin, Tiny

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import convert_q35 as cq  # noqa: E402
from carthage_cost import moe  # noqa: E402

EXE = ROOT / "build/carthage-native"
MAX_LEN, SLOTS = 64, 2
# DeltaNet, attention, DeltaNet; two KV heads under four heads; key and value head widths differ (32 / 64)
TINY = Tiny(hidden=256, heads=4, kv_heads=2, head_dim=64, vocab=96,
            types=("linear_attention", "full_attention", "linear_attention"), experts=4, topk=2, inter=128,
            key_heads=2, value_heads=4, key_dim=32, value_dim=64, conv=4)
ATTN = [t == "full_attention" for t in TINY.types]
# one slot's floats over its DeltaNet layers: S [value heads, key dim, value dim] and the window [qkv, conv - 1]
STATE_FLOATS = ATTN.count(False) * (TINY.value_heads * TINY.key_dim * TINY.value_dim + (
    2 * TINY.key_heads * TINY.key_dim + TINY.value_heads * TINY.value_dim) * (TINY.conv - 1))
FNV_SEED = 0xcbf29ce484222325


def layout(model: Path, slots: int, switch: bool) -> subprocess.CompletedProcess:
    assert EXE.is_file(), "native build missing (make native)"
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    if switch:
        env["CARTHAGE_Q35_LAYOUT"] = "1"
    return subprocess.run([str(EXE), "layout", str(model), str(slots), str(MAX_LEN)], capture_output=True, text=True,
                          timeout=600, env=env)


def report(model: Path, slots: int, switch: bool) -> Dict[str, Any]:
    p = layout(model, slots, switch)
    assert p.returncode == 0, p.stdout[-1000:] + p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def q35(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("q35layout")
    TINY.write_checkpoint(d / "ckpt")
    cq.convert(str(d / "ckpt"), str(d / "tiny.cbin"), max_len=MAX_LEN, threads=1)
    return d / "tiny.cbin"


@pytest.fixture(scope="module")
def two(q35) -> Dict[str, Any]:
    return report(q35, SLOTS, True)


@pytest.fixture(scope="module")
def one(q35) -> Dict[str, Any]:
    return report(q35, 1, True)


@pytest.fixture(scope="module")
def dense(tmp_path_factory) -> Tuple[Path, Dict[str, Any]]:
    d = tmp_path_factory.mktemp("denselayout")
    for tool in (["tools/make_tiny.py", "llama", "--out-dir", str(d)],
                 ["tools/convert.py", str(d / "llama"), str(d / "m.cbin"), "--bits", "4", "--max-len", str(MAX_LEN)]):
        r = subprocess.run([sys.executable, *tool], capture_output=True, text=True, cwd=ROOT, timeout=900)
        assert r.returncode == 0, r.stderr[-2000:]
    return d / "m.cbin", report(d / "m.cbin", SLOTS, False)


@pytest.fixture(scope="module")
def moe_tiny(tmp_path_factory) -> Tuple[Path, Dict[str, Any], Dict[str, Any]]:
    d = tmp_path_factory.mktemp("moelayout")
    for tool in (["tools/make_tiny.py", "olmoe", "--out-dir", str(d)],
                 ["tools/convert.py", str(d / "olmoe"), str(d / "m.cbin"), "--bits", "4", "--max-len", str(MAX_LEN)]):
        r = subprocess.run([sys.executable, *tool], capture_output=True, text=True, cwd=ROOT, timeout=900)
        assert r.returncode == 0, r.stderr[-2000:]
    return d / "m.cbin", report(d / "m.cbin", 1, False), report(d / "m.cbin", SLOTS, False)


def test_family_still_refused_without_the_switch(q35):
    p = layout(q35, 1, False)
    assert p.returncode != 0 and "unsupported required feature" in p.stderr, p.stderr[-1000:]


def test_switch_is_for_this_family_only(dense):
    p = layout(dense[0], 1, True)
    assert p.returncode != 0 and "CARTHAGE_Q35_LAYOUT" in p.stderr, p.stderr[-1000:]


def test_forward_refuses_by_name(two):
    assert two["forward"].startswith("qwen3_5_moe:") and "not implemented" in two["forward"], two["forward"]
    assert two["len_after_forward"] == 0  # the refused pass committed nothing


def test_kv_on_attention_layers_only(two):
    buf = SLOTS * MAX_LEN * TINY.kv_heads * TINY.head_dim * 2  # fp16
    assert two["k_bytes"] == [buf if a else 0 for a in ATTN]
    assert two["v_bytes"] == [buf if a else 0 for a in ATTN]
    assert two["kv_pos_bytes"] == sum(ATTN) * 2 * TINY.kv_heads * TINY.head_dim * 2


def test_state_on_deltanet_layers_only(two):
    s = SLOTS * TINY.value_heads * TINY.key_dim * TINY.value_dim * 4  # S [value heads, key dim, value dim] fp32
    qkv = 2 * TINY.key_heads * TINY.key_dim + TINY.value_heads * TINY.value_dim
    w = SLOTS * qkv * (TINY.conv - 1) * 4  # the conv's last dn_conv - 1 input columns
    assert two["state_bytes"] == [0 if a else s for a in ATTN]
    assert two["window_bytes"] == [0 if a else w for a in ATTN]


@pytest.mark.parametrize("slots", [1, SLOTS])
def test_cost_model_allocations_agree_byte_for_byte(q35, one, two, slots):
    """tools/carthage_cost/moe.py allocations() [calc] against the engine's accounting [measured]: the arena, K and V
    in layer order, then S and the window of each DeltaNet layer."""
    got = one if slots == 1 else two
    want = moe.allocations(Cbin(q35).header, MAX_LEN, slots=slots)
    kv = [b for k, v in zip(got["k_bytes"], got["v_bytes"], strict=True) if k for b in (k, v)]
    state = [b for s, w in zip(got["state_bytes"], got["window_bytes"], strict=True) if s for b in (s, w)]
    assert want["kv"] == kv
    assert want["state"] == state
    assert want["arena"] == [got["arena_bytes"]]
    dn = moe.allocations(Cbin(q35).header, MAX_LEN, slots=slots, rows=16)["dn_scratch"]  # layout() loads for 16-row passes
    assert dn == got["dn_scratch_bytes"] and 0 < sum(dn) < 2 << 20  # P8: the mixer's row scratch, slot-independent


def test_digest_sees_one_float_of_the_state_and_of_the_window(one, two):
    for r in (one, two):  # one slot: the committed-rows digest of a MoE engine; two: the whole buffers
        assert len({r["digest0"], r["digest_state"], r["digest_window"]}) == 3, r
        assert r["digest_restored"] == r["digest0"]


def test_rollback_inside_the_sequence_is_refused(two):
    assert "recurrent state" in two["rollback_mid"], two["rollback_mid"]
    assert two["len_after_mid"] == 5 and two["nonzero_after_mid"][0] > 0  # refused: nothing changed
    assert two["rollback_len"] == "ok" and two["nonzero_after_len"] == two["nonzero_after_mid"]


def test_rollback_to_zero_and_reset_zero_the_slot(two):
    assert two["rollback_zero"] == "ok" and two["len_after_zero"] == 0
    assert two["nonzero_after_zero"] == [0, STATE_FLOATS]
    assert two["ones_after_zero"] == [0, STATE_FLOATS]  # the other slot: every float as it was written
    assert two["nonzero_after_reset"] == [0, 0]
    assert two["digest_end"] == two["digest0"]


def test_rollback_to_zero_zeroes_a_dirty_state_at_length_zero(two):
    """The oracle zeroes S and the window whenever a pass starts at position 0 (runtime/engine.py layer()), whatever
    the slot held: so does rollback(slot, 0) on a slot already at length 0."""
    assert two["nonzero_dirty_at_zero"] == [STATE_FLOATS, 0]
    assert two["rollback_dirty"] == "ok" and two["nonzero_after_dirty_rollback"] == [0, 0]


def fnv_zeros(h: int, n: int) -> int:
    """FNV-1a 64 over n zero bytes: each step is h = (h ^ 0) * prime."""
    return h * pow(0x100000001b3, n, 1 << 64) % (1 << 64)


def test_dense_digest_covers_the_same_bytes_as_before(dense):
    """kv_digest of a family without recurrent state, as it was before P6: every byte of K then V, layer by layer,
    and nothing after them. On zeroed buffers that value is computed here from the byte counts alone."""
    r = dense[1]
    cfg = Cbin(dense[0]).config
    buf = SLOTS * MAX_LEN * cfg["kv_heads"] * cfg["head_dim"] * 2
    want = f"{fnv_zeros(FNV_SEED, cfg['layers'] * 2 * buf):016x}"
    assert r["digest0"] == want and r["digest_len5"] == want  # the whole buffers, whatever the length
    assert r["digest_after_forward"] != want  # and it reads them: the pass wrote K / V rows


def test_moe_digest_covers_the_same_rows_as_before(moe_tiny):
    """A one-slot MoE engine digests its committed rows by (buffer, kv head): nothing at length 0, five zero rows
    per item at length 5; with two slots every byte, as a dense family."""
    path, r1, r2 = moe_tiny
    cfg = Cbin(path).config
    items, row = cfg["layers"] * 2 * cfg["kv_heads"], cfg["head_dim"] * 2
    assert r1["digest0"] == f"{FNV_SEED:016x}"
    assert r1["digest_len5"] == f"{fnv_zeros(FNV_SEED, items * 5 * row):016x}"
    assert r2["digest0"] == f"{fnv_zeros(FNV_SEED, items * 2 * MAX_LEN * row):016x}"
    for r, slots in ((r1, 1), (r2, 2)):
        buf = slots * MAX_LEN * cfg["kv_heads"] * cfg["head_dim"] * 2
        assert r["k_bytes"] == [buf] * cfg["layers"] and r["v_bytes"] == [buf] * cfg["layers"]
        assert not any(r["state_bytes"]) and r["rollback_mid"] == "ok" and r["len_after_mid"] == 3
        assert r["forward"] == "ok" and r["digest_after_forward"] != r["digest0"]


def test_dense_family_keeps_its_layout_and_rollback(dense):
    r = dense[1]
    cfg = Cbin(dense[0]).config
    buf = SLOTS * MAX_LEN * cfg["kv_heads"] * cfg["head_dim"] * 2
    assert r["k_bytes"] == [buf] * cfg["layers"] and r["v_bytes"] == [buf] * cfg["layers"]
    assert not any(r["state_bytes"]) and not any(r["window_bytes"])
    assert r["kv_pos_bytes"] == cfg["layers"] * 2 * cfg["kv_heads"] * cfg["head_dim"] * 2
    assert r["rollback_mid"] == "ok" and r["len_after_mid"] == 3  # any shorter length, as before
    assert r["rollback_zero"] == "ok" and r["len_after_zero"] == 0
    assert "digest_state" not in r and r["forward"] == "ok"
