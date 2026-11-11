"""N5 G208 stage 1, tests first: the kernel-level gates of the 7B's KV8V cache (design Q1, I.1-I.4), each a section of
a native test binary (Makefile targets build/test_dt1_g208, build/test_bpts_kv8v_ref, build/test_kv8_rows_ref).
- test_dt1_g208 rows / ref / attn_only need only today's launchers and pass today: DT1R == one-row DT1 at G 7 /
  KVH 4 on KV8V (B.3), both families vs fp64 at the boundary positions, attention-only DT1 == fused (G232), also
  under compute-sanitizer memcheck / initcheck. mixed_null (the C.3 contract) needs the stage-1 launcher.
- test_bpts_kv8v_ref (T-W, T-RING, T-DRAFT) and test_kv8_rows_ref (family B's kv8-rows) need the stage-1 kernels.
GPU: run under tools/measuring_lock.py run --."""
import shutil
import subprocess

import pytest

from g208_pending import ROOT, pending, require, require_feature, require_kv_knob

SANITIZER = shutil.which("compute-sanitizer") or "/usr/local/cuda/bin/compute-sanitizer"


def section(exe, name, sanitize=None, timeout=1200):
    path = ROOT / "build" / exe
    assert path.exists(), f"missing {path} (make build/{exe})"  # fail, not skip (ROADMAP V7)
    cmd = ([SANITIZER, "--tool", sanitize, "--error-exitcode", "9"] if sanitize else []) + [str(path)] + ([name] if name else [])
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    assert "PASS" in r.stdout, r.stdout[-2000:]
    if sanitize:
        assert "ERROR SUMMARY: 0 errors" in r.stdout + r.stderr


@pytest.mark.parametrize("name", ["rows", "ref", "attn_only"])
def test_dt1_family_on_the_7b_shape(name):
    section("test_dt1_g208", name)


@pytest.mark.parametrize("tool", ["memcheck", "initcheck"])
def test_dt1_attention_only_is_sanitizer_clean(tool):
    section("test_dt1_g208", "attn_only", sanitize=tool)


@pending
def test_dt1_launcher_refuses_mixed_null_quantiser_outputs():
    require_kv_knob()  # the stage-wide marker (round 3 #2): not a literal the contract's implementation may not use
    section("test_dt1_g208", "mixed_null")


def kv8v_kernels():
    require_feature(("native/kv_layout.h", ""), *(("native/bpts.cu", n) for n in
                    ("launch_draft_attention_gqa_kv8v", "launch_draft_attention_rows_kv8v", "bool perm")))


@pending
@pytest.mark.parametrize("name", ["write", "ring", "draft"])
def test_kv8v_writers_and_draft_readers(name):
    kv8v_kernels()
    section("test_bpts_kv8v_ref", name)


@pending
@pytest.mark.parametrize("name", ["write", "draft"])
def test_kv8v_kernels_are_memcheck_clean(name):
    kv8v_kernels()
    section("test_bpts_kv8v_ref", name, sanitize="memcheck", timeout=3600)


@pending
def test_family_b_rows_kernel_equals_the_per_position_kernel():
    require("kernels/carthage_attention.cu", "launch_decode_attention_rows_kv8")
    section("test_kv8_rows_ref", None)
