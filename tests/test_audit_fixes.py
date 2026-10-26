"""Regression tests for the issues found by the 2026-10-24 repository audit (reports/CLAUDE_FULL_REPO_AUDIT.md)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build/carthage-native"
LIB = ROOT / "build/libcarthage_dense.so"
ACCEPTED = ROOT / "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin"
SMALL = ROOT / "models/cbin/qwen3-0.6b-gptq-had-v8.cbin"  # W8 head: the fused head path refuses it
needs_engine = pytest.mark.skipif(not (EXE.is_file() and ACCEPTED.is_file()), reason="native engine/model unavailable")

ACCEPTED_FLAGS = {
    "CARTHAGE_PAIR_SILUFUSE": "1",
    "CARTHAGE_O_RESFUSE": "1",
    "CARTHAGE_D_RESFUSE": "1",
    "CARTHAGE_HEAD_ARGMAX": "1",
}


def prompt(n: int, seed: int = 20261024) -> list[int]:
    out = []
    for _ in range(n):
        seed = (seed * 1103515245 + 12345) & 0xFFFFFFFF
        out.append(1000 + ((seed >> 8) % 20000))
    return out


def clean_env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_")}
    env.update(extra)
    return env


def session_tokens(env: dict[str, str], ids: list[int], n: int = 24) -> list[int]:
    proc = subprocess.run([str(EXE), "session", str(ACCEPTED), "1", "1024"], input=f"G {n} {' '.join(map(str, ids))}\n",
                          capture_output=True, text=True, env=env, cwd=ROOT, timeout=600)
    assert proc.returncode == 0, proc.stderr[-1500:]
    return next(json.loads(line)["tok"] for line in proc.stdout.splitlines() if line.startswith("{") and '"tok"' in line)


@needs_engine
def test_head_argmax_without_fused_norm_returns_real_tokens():
    """HEAD_ARGMAX=1 with FUSE_NQ=0 took the plain head branch, but greedy decode skipped launch_argmax and returned
    a stale argmax_ buffer. The callers now ask whether the fused head actually ran (per captured graph)."""
    ids = prompt(40)
    reference = session_tokens(clean_env(CARTHAGE_FUSE_NQ="0"), ids)
    fixed = session_tokens(clean_env(CARTHAGE_FUSE_NQ="0", CARTHAGE_HEAD_ARGMAX="1"), ids)
    assert fixed == reference
    assert len(set(reference)) > 1  # a stale buffer would repeat one value


@needs_engine
def test_accepted_flags_match_unfused_tokens():
    ids = prompt(40, seed=7)
    assert session_tokens(clean_env(**ACCEPTED_FLAGS), ids) == session_tokens(clean_env(), ids)


@needs_engine
@pytest.mark.parametrize("var,value", [("CARTHAGE_O_RESFUSE", "10"), ("CARTHAGE_PA1", "yes"), ("CARTHAGE_PA2", "2"),
                                       ("CARTHAGE_HEAD_ARGMAX", "true")])
def test_flag_values_other_than_0_or_1_are_rejected_at_construction(var, value):
    """Flags used to be parsed by their first character ("10" switched a path on); now only 0 / 1 are accepted."""
    proc = subprocess.run([str(EXE), "decodebench", str(ACCEPTED), "8", "2", "1"], capture_output=True, text=True,
                          env=clean_env(**{**ACCEPTED_FLAGS, var: value}), cwd=ROOT, timeout=300)
    assert proc.returncode > 0
    assert var in proc.stderr and "expected 0 or 1" in proc.stderr


# ---- loader validation on a header-mutated copy of a real artifact ----------------------------------------------

def mutated(tmp_path: Path, mutate) -> str:
    data = bytearray(SMALL.read_bytes())
    hlen = int.from_bytes(data[8:16], "little")
    header = json.loads(data[16:16 + hlen])
    mutate(header)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    assert len(encoded) <= hlen  # trailing whitespace keeps the blob base (and every offset) unchanged
    data[16:16 + hlen] = encoded + b" " * (hlen - len(encoded))
    out = tmp_path / "mutated.cbin"
    out.write_bytes(data)
    return str(out)


def load_error(path: str) -> str:
    proc = subprocess.run([str(EXE), "decodebench", path, "8", "2", "1"], capture_output=True, text=True,
                          env=clean_env(CARTHAGE_MAX_LEN="512"), cwd=ROOT, timeout=300)
    assert proc.returncode > 0, proc.returncode  # an error exit, never a signal
    return proc.stderr


needs_small = pytest.mark.skipif(not (EXE.is_file() and SMALL.is_file()), reason="native engine/model unavailable")


@needs_small
def test_misaligned_tensor_offset_rejected(tmp_path):
    def shift(h):
        first = min(h["tensors"].values(), key=lambda t: t["offset"])
        first["offset"] += 4
    assert "256-byte aligned" in load_error(mutated(tmp_path, shift))


@needs_small
def test_missing_head_norm_rejected(tmp_path):
    def drop(h):
        del h["tensors"]["layers.3.q_norm"]
    assert "q_norm / k_norm missing" in load_error(mutated(tmp_path, drop))


@needs_small
def test_unsupported_head_dim_rejected_before_allocation(tmp_path):
    def hd(h):
        h["config"]["head_dim"] = 80
    assert "unsupported head_dim 80" in load_error(mutated(tmp_path, hd))


@needs_small
@pytest.mark.parametrize("value", [1.5, 1e300, 2**33])
def test_non_integer_or_out_of_range_config_rejected(tmp_path, value):
    def bad(h):
        h["config"]["layers"] = value
    err = load_error(mutated(tmp_path, bad))
    assert "not an exact integer" in err or "out of int range" in err


# red-team 2026-10-26 (findings 02.1 / 02.2 / 02.3 / 02.5 / 02.6 / 02.10): malformed headers and launch values

@needs_small
def test_router_without_moe_config_rejected(tmp_path):
    """A 0-byte router passed its size check (num_experts * hidden * 2 == 0) and marked a dense layer as MoE, whose
    buffers were never allocated."""
    def router(h):
        t = h["tensors"]["layers.0.in_norm"]
        h["tensors"]["layers.0.router"] = {"offset": t["offset"], "nbytes": 0, "dtype": "f16", "shape": [0, 1024]}
    err = load_error(mutated(tmp_path, router))
    # the V3 tensor rules (a zero dimension; this router overlaps in_norm) now refuse it before the router check
    assert "router without an MoE config" in err or "shape does not match its size" in err, err


@needs_small
@pytest.mark.parametrize("value", [1.5, 1e10])
def test_non_integer_mla_dimension_rejected(tmp_path, value):
    def bad(h):
        h["config"]["kv_lora_rank"] = value  # was truncated through float -> int (1e10: undefined)
    err = load_error(mutated(tmp_path, bad))
    assert "not an exact integer" in err or "out of int range" in err


@needs_small
@pytest.mark.parametrize("key", ["v_head_dim", "qk_rope"])
def test_negative_attention_width_rejected(tmp_path, key):
    def bad(h):
        h["config"][key] = -1  # (size_t)heads * -1 wrapped the activation sizes
    assert "invalid MLA / v_head_dim dimensions" in load_error(mutated(tmp_path, bad))


@needs_small
@pytest.mark.parametrize("key,value,msg", [("logits_div", 0, "logits_div must be > 0"),
                                           ("final_softcap", -1.0, "softcaps >= 0"),
                                           ("embed_scale", float("nan"), "not a finite float"),
                                           ("residual_scale", 1e300, "not a finite float")])
def test_out_of_domain_float_options_rejected(tmp_path, key, value, msg):
    def bad(h):
        h["config"][key] = value
    assert msg in load_error(mutated(tmp_path, bad))


@needs_small
def test_moe_slot_overflow_rejected(tmp_path):
    """num_experts * slot_bytes = 2^30 * 2^34 wrapped to 0 and the expert placement divided by it (SIGFPE)."""
    def moe(h):
        c = h["config"]
        c["num_experts"], c["experts_per_tok"] = 2**30, 1
        c["moe"] = {"slot_bytes": 2**34, "inter": 64, "group": 64, "bits": [4],
                    "offs": [0, 32768, 34816, 36864, 69632, 71680, 73728, 106496, 108544]}
    assert "num_experts * slot_bytes exceeds the file" in load_error(mutated(tmp_path, moe))


@needs_small
@pytest.mark.parametrize("env,msg", [({"CARTHAGE_EXPERT_GPU_MB": "inf"}, "expert_gpu_mb must be in"),
                                     ({"CARTHAGE_EMBED_HOST": "yes"}, "expected 0 or 1")])
def test_bad_launch_values_rejected(env, msg):
    proc = subprocess.run([str(EXE), "decodebench", str(SMALL), "8", "2", "1"], capture_output=True, text=True,
                          env=clean_env(CARTHAGE_MAX_LEN="512", **env), cwd=ROOT, timeout=300)
    assert proc.returncode > 0, proc.returncode
    assert msg in proc.stderr, proc.stderr[-1500:]


# ---- C ABI / Python wrapper -------------------------------------------------------------------------------------

needs_lib = pytest.mark.skipif(not (LIB.is_file() and ACCEPTED.is_file()), reason="library/model unavailable")


def wrapper_child(code: str) -> subprocess.CompletedProcess:
    """The wrapper reads CARTHAGE_* at engine construction: isolate each case in its own process."""
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                          env=clean_env(PYTHONPATH=str(ROOT)), timeout=600)


@needs_lib
def test_wrapper_greedy_first_token_matches_full_logits_argmax_and_applies_flags():
    """Greedy streams now take the first token from the device argmax (4-byte copy) instead of copying and scanning
    the full logits; it must equal argmax(prefill_logits) - including a multi-chunk prompt."""
    code = f"""
import json, numpy as np
from runtime.native_dense import NativeDense
e = NativeDense({str(ACCEPTED)!r}, max_len=1536)
out = {{"env": e.launch_env}}
for n in (17, 700):
    ids = {prompt(700)!r}[:n]
    toks = []
    e.stream(ids, max_new=1, on_token=lambda t: toks.append(t) or True)
    out[str(n)] = [toks[0], int(np.argmax(np.asarray(e.prefill_logits(ids), dtype=np.float32)))]
print(json.dumps(out))
"""
    proc = wrapper_child(code)
    assert proc.returncode == 0, proc.stderr[-2000:]
    result = json.loads(proc.stdout.splitlines()[-1])
    assert result["env"]["CARTHAGE_HEAD_ARGMAX"] == "1"
    for n in ("17", "700"):
        assert result[n][0] == result[n][1], result


@needs_lib
def test_wrapper_rejects_ids_ctypes_would_wrap():
    code = f"""
from runtime.native_dense import NativeDense
e = NativeDense({str(ACCEPTED)!r}, max_len=64)
for bad in ([2**32 + 5], [-2**31 - 1]):  # would wrap to an in-range id
    try:
        e.stream(bad, max_new=1)
    except ValueError:
        continue
    raise SystemExit("accepted " + repr(bad))
for bad in ([-1], [e.vocab]):  # representable but outside the vocabulary: the C ABI's RuntimeError
    try:
        e.stream(bad, max_new=1)
    except RuntimeError:
        continue
    raise SystemExit("accepted " + repr(bad))
try:
    e.stream([1, 2], max_new=1, stop_ids=[2**32 + 5])
except ValueError:
    pass
else:
    raise SystemExit("accepted a wrapping stop id")
e.close(); e.close()
print("ok")
"""
    proc = wrapper_child(code)
    assert proc.returncode == 0 and proc.stdout.strip().endswith("ok"), proc.stdout + proc.stderr[-2000:]


@needs_lib
def test_wrapper_callback_reentry_neither_deadlocks_nor_frees_mid_stream():
    code = f"""
from runtime.native_dense import NativeDense
e = NativeDense({str(ACCEPTED)!r}, max_len=64)
def busy(_t):
    e.set_reuse(0)  # another method from inside on_token: an error, not a deadlock
try:
    e.stream([1, 2, 3], max_new=2, on_token=busy)
except RuntimeError as exc:
    assert "engine busy" in str(exc), exc
else:
    raise SystemExit("re-entrant call accepted")
seen = []
n, _ = e.stream([1, 2, 3], max_new=4, on_token=lambda t: seen.append(t) or e.close() or True)
assert n == 4 and len(seen) == 4  # close() deferred: the stream finished on a live engine
try:
    e.stream([1], max_new=1)
except RuntimeError as exc:
    assert "closed" in str(exc)
else:
    raise SystemExit("deferred close did not happen")
print("ok")
"""
    proc = wrapper_child(code)
    assert proc.returncode == 0 and proc.stdout.strip().endswith("ok"), proc.stdout + proc.stderr[-2000:]
