"""N35 P12's driver gaps (N5 G572, G589, G593 l): what the timed trace queue reads from `build/carthage-native`.

  strict numbers   an argument or variable that is not wholly a number ("garbage", "16junk") is refused by name, with
                   a non-zero exit, before the model is opened; a case file cut inside a call header is refused naming
                   the file (it read as the end of the file)
  split            `session` prints the decoded tokens' time split of every G command of a MoE model on stderr, in the
                   line `bench` prints under CARTHAGE_MOE_PROF, so the queue's parser reads both; the split comes from
                   host timestamps the engine already takes around its existing waits, so a token still issues 78
                   launches, 4 event waits and 1 stream sync (P11's count, research/n5/results/n35/p11)
  resident layers  `bench` honours CARTHAGE_TEST_EXPERT_FIT_MIB as `session` does: the engine's line "NE1: B expert
                   blocks (M MiB) resident over N layers" is printed and parsed
  load only        a `session` with no command launches only the load-time GEMV tuning (G191 2b) on a cold cache, and
                   nothing on a warm one: the traced counts equal nsys_counts.gemv_tune_calc [calc] on the fixture's
                   linears

Run under the measuring lock (the tiny model of tests/q35_dn.py on the GPU; nsys for the counts)."""
import importlib.util
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pytest

import q35_dn

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build/carthage-native"
P12 = ROOT / "research/n5/results/n35/p12"
MISSING = "/nonexistent/model.cbin"  # a lenient parse would reach the load and fail on the file instead


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


nc = _load("p12_nsys_counts", P12 / "nsys_counts.py")
queue = _load("q35_p12_queue_for_driver", P12 / "q35_p12_queue.py")
# P11's tiny-model token [measured, research/n5/results/n35/p11/q35_token_nsys_counts.json]
TOKEN = {"launches": 78, "event_syncs": 4, "stream_syncs": 1}


def environment(**env: str) -> Dict[str, str]:
    e = {k: v for k, v in os.environ.items()
         if (not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD") and k != "CUDA_MODULE_LOADING"}
    return {**e, "CARTHAGE_Q35_LAYOUT": "1", **env}


def run(args: Sequence[str], stdin: str = "", timeout: float = 120, **env: str) -> subprocess.CompletedProcess:
    assert EXE.is_file(), "native build missing (make native)"
    return subprocess.run([str(EXE), *args], input=stdin, capture_output=True, text=True, timeout=timeout,
                          env=environment(**env))


@pytest.fixture(scope="module")
def model(tmp_path_factory) -> Path:
    return q35_dn.build(tmp_path_factory.mktemp("q35p12"))


@pytest.mark.parametrize("args,env,named", [
    (["session", MISSING, "garbage", "64"], {}, "session"),
    (["session", MISSING, "1", "16junk"], {}, "16junk"),
    (["session", MISSING, "1", "64", "512x"], {}, "512x"),
    (["bench", MISSING, "16junk"], {}, "16junk"),
    (["bench", MISSING, "16", "64"], {"CARTHAGE_MAX_LEN": "16junk"}, "CARTHAGE_MAX_LEN"),
    (["bench", MISSING, "16", "64"], {"CARTHAGE_EXPERT_GPU_MB": "garbage"}, "CARTHAGE_EXPERT_GPU_MB"),
    (["session", MISSING, "1", "64"], {"CARTHAGE_EXPERT_GPU_MB": "auto", "CARTHAGE_TEST_EXPERT_FIT_MIB": "64MiB"},
     "CARTHAGE_TEST_EXPERT_FIT_MIB"),
    (["dump", MISSING, "/dev/null", "1,16junk"], {}, "dump"),
    (["dump", MISSING, "/dev/null", "1,2", "garbage"], {}, "dump"),
    (["qdump", MISSING, "/dev/null", "garbage"], {}, "qdump"),
    (["layout", MISSING, "1", "16junk"], {}, "layout"),
    (["attnlayer", MISSING, "garbage", "64", "/dev/null", "/dev/null"], {}, "attnlayer"),
    (["moeblock", MISSING, "/dev/null", "/dev/null", "64", "16", "1e999"], {}, "moeblock"),
    (["dnmix", MISSING, "1", "64", "16junk", "/dev/null", "/dev/null"], {}, "dnmix"),
    # a plain decimal only: no leading space, no '+', no hex, no nan / inf spelling (review of G593 l)
    (["session", MISSING, " 16", "64"], {}, "session"),
    (["session", MISSING, "+16", "64"], {}, "session"),
    (["session", MISSING, "0x10", "64"], {}, "session"),
    (["moeblock", MISSING, "/dev/null", "/dev/null", "64", "16", "0x10"], {}, "moeblock"),
    (["moeblock", MISSING, "/dev/null", "/dev/null", "64", "16", " 1"], {}, "moeblock"),
    (["moeblock", MISSING, "/dev/null", "/dev/null", "64", "16", "+1"], {}, "moeblock"),
    (["session", MISSING, "1", "64"], {"CARTHAGE_EXPERT_GPU_MB": "auto", "CARTHAGE_TEST_EXPERT_FIT_MIB": "nan"},
     "CARTHAGE_TEST_EXPERT_FIT_MIB"),
    (["bench", MISSING, "16", "64"], {"CARTHAGE_EXPERT_GPU_MB": "inf"}, "CARTHAGE_EXPERT_GPU_MB"),
    # an id list has no empty field and is not empty (strtok collapsed them)
    (["dump", MISSING, "/dev/null", "1,,2"], {}, "dump"),
    (["dump", MISSING, "/dev/null", "1,2,"], {}, "dump"),
    (["dump", MISSING, "/dev/null", ","], {}, "dump"),
    (["dump", MISSING, "/dev/null", ""], {}, "dump"),
    (["qdump", MISSING, "/dev/null", ""], {}, "qdump"),
    (["qdump", MISSING, "/dev/null", ",3"], {}, "qdump"),
])
def test_a_number_that_is_not_wholly_a_number_is_refused_by_name(args, env, named):
    p = run(args, **env)
    assert p.returncode != 0, p.stdout + p.stderr
    err = p.stderr.strip().splitlines()[-1] if p.stderr.strip() else ""
    assert named in err and "not " in err, p.stderr[-800:]
    assert "nonexistent" not in err, "refused at the load, not at the parse"


def test_a_case_file_cut_inside_a_call_header_is_refused_naming_the_file(model, tmp_path):
    case = tmp_path / "cut.case"
    case.write_bytes(b"\x01\x00\x00\x00" * 2)  # 8 of the header's 16 bytes
    p = run(["attnlayer", str(model), "1", str(q35_dn.MAX_LEN), str(case), str(tmp_path / "out.bin")])
    assert p.returncode != 0, p.stdout + p.stderr
    assert "truncated" in p.stderr and str(case) in p.stderr, p.stderr[-800:]


def splits(err: str) -> List[Dict[str, float]]:
    return queue.moe_profs(err)


def test_session_prints_the_split_of_every_g_command_in_benchs_format(model):
    p = run(["session", str(model), "1", str(q35_dn.MAX_LEN)], stdin="G 9 11\nG 1 11\nG 5 3 4 5\n")
    assert p.returncode == 0, p.stderr[-2000:]
    got = splits(p.stderr)
    assert len(got) == 2, p.stderr[-2000:]  # G 1 decodes no token: no split
    for s in got:
        assert s["token_ms"] > 0 and s["sub_blocks"] == len(q35_dn.TINY.types)
        assert s["gpu_before_sync_ms"] >= 0 and s["cpu_experts_ms"] >= 0
        assert abs(s["gpu_before_sync_ms"] + s["cpu_experts_ms"] + s["rest_ms"] - s["token_ms"]) < 2e-3
    assert queue.moe_prof(p.stderr) == got[0]


def test_bench_honours_the_fit_knob_and_prints_the_resident_layers(model):
    p = run(["bench", str(model), "10", "8"], CARTHAGE_EXPERT_GPU_MB="auto", CARTHAGE_TEST_EXPERT_FIT_MIB="64")
    assert p.returncode == 0, p.stderr[-2000:]
    load = queue.ne1_load(p.stderr)
    assert load is not None and load["blocks"] > 0 and 1 <= load["layers"] <= len(q35_dn.TINY.types), p.stderr[-2000:]


def nsys_run(model: Path, tmp: Path, name: str, lines: Sequence[str], **env: str) -> Dict[str, Any]:
    rep = str(tmp / name)
    cmd = nc.profile_argv(rep, [str(EXE), "session", str(model), "1", str(q35_dn.MAX_LEN)])
    p = subprocess.run(cmd, input="".join(ln + "\n" for ln in lines), capture_output=True, text=True, timeout=300,
                       env=environment(**env))
    assert p.returncode == 0, p.stderr[-2000:]
    return {**nc.count_report(rep + ".nsys-rep"), "stderr": p.stderr}


@pytest.fixture(scope="module")
def traced(model, tmp_path_factory) -> Dict[str, Dict[str, Any]]:
    if not shutil.which("nsys"):
        pytest.fail("nsys is not on PATH")
    tmp = tmp_path_factory.mktemp("nsys")
    cold = tmp / "cache"  # a GEMV cache of its own: the first load tunes, the later ones read it
    env = {"XDG_CACHE_HOME": str(cold)}
    return {"load_cold": nsys_run(model, tmp, "load_cold", [], **env), "load_warm": nsys_run(model, tmp, "load_warm", [], **env),
            "one_row_9": nsys_run(model, tmp, "r9", ["G 9 11"], **env), "one_row_33": nsys_run(model, tmp, "r33", ["G 33 11"], **env)}


def test_a_token_issues_p11s_launches_and_waits(traced):
    def num(r: Dict[str, Any]) -> Dict[str, int]:
        return {k: v for k, v in r.items() if k != "stderr"}
    tok = nc.per_token(num(traced["one_row_9"]), num(traced["one_row_33"]), 24)
    assert {k: tok[k] for k in TOKEN} == TOKEN, tok


def fixture_instances(err: str) -> Dict[str, int]:
    """The linears gemv_tune times on the tiny file [calc, from tests/q35_dn.py and the converter]: the attention
    layer's q (the gated q_proj split, its gate apart) and o share one shape, heads x head_dim by hidden; k (4 bits)
    and v (8 bits) are two; the head is one. The DeltaNet mixers and the experts are not one-row Linears."""
    t = q35_dn.TINY
    qo = t.heads * t.head_dim
    shapes = {m.groups() for m in re.finditer(r"carthage: GEMV W(\d+) (\d+) x (\d+) \(group (\d+)\)", err)}
    return {f"{b}:{n}:{k}:{g}": 2 if int(n) == int(k) == qo else 1 for b, n, k, g in shapes}


def test_a_load_launches_only_its_gemv_tuning(traced):
    cold, warm = traced["load_cold"], traced["load_warm"]
    calc = nc.gemv_tune_calc(cold["stderr"], fixture_instances(cold["stderr"]))
    assert calc["timed_shapes"] == 4 and sum(calc["instances"].values()) == 5, calc
    assert (cold["launches"], cold["event_syncs"]) == (calc["launches"], calc["event_syncs"]), (cold, calc)
    assert nc.gemv_tune_calc(warm["stderr"])["launches"] == 0 and warm["launches"] == 0, warm
    assert cold["stream_syncs"] - warm["stream_syncs"] == calc["stream_syncs"], (cold, warm, calc)
