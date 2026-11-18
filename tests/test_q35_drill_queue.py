"""N35 drill-down queue of P12's misses G604 / G605 (research/n5/results/n35/drill/q35_drill_queue.py): what is held
without the GPU. The parsers of nsys's CSV reports (real text from P12's traces), the kernel names, the difference
arithmetic (a token = (G 33 - G 9) / 24, the prompt pass = G 9 - 8 tokens), the trace's windows and idle time, the CPU
time of other processes (G606), the refusals, and the dry run: every command built and every parser fed, with no
process started. The queue itself takes the lock, the GPU and about 20 minutes, so it is not a test."""
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DRILL = ROOT / "research/n5/results/n35/drill"
P12_TRACE = Path("/var/tmp/kat_p12/run1/nsys_fit_one_row_33.sqlite")  # P12's scratch, if this host still has it
MODEL = Path("/models/carthage-archive/cbin-kat-dev/kat-dev.cbin")


def _load():
    spec = importlib.util.spec_from_file_location("q35_drill_queue", DRILL / "q35_drill_queue.py")
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


q = _load()
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="the KAT file's header gives the model's terms")

# real output of `nsys stats --report cuda_gpu_kern_sum --format csv` on P12's nsys_fit_one_row_33 (2026-11-18), cut
KERN_CSV = """Processing [nsys_fit_one_row_33.sqlite] with [/opt/nvidia/nsight-systems/2025.6.3/host-linux-x64/reports/cuda_gpu_kern_sum.py]...
Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name
53.8,528302674,1320,400229.3,356639.5,1856,7749656,495374.4,"wait_flag_kernel(const volatile unsigned int *, unsigned int, unsigned int *)"
7.7,75181431,990,75940.8,75904.0,75072,78816,309.4,"void qgemv2_pair_kernel<(int)4, (int)1, (int)2, (bool)0>(const int *, const float *, const int *, const unsigned int *, const __half *, const __half *, const __half *, __half *, int, int, int, int, const unsigned int *, const __half *, const __half *, const __half *, __half *, int)"
6.6,65041190,990,65698.2,65696.0,64736,66784,317.7,"dn_step_kernel(const float *, const float *, const float *, float *, const long *, float *, int, int, int, int, int, int)"
4.9,48202638,33,1460686.0,1460543.0,1459839,1461887,512.8,"void qgemv2_kernel<(int)4, (int)1, (int)2, (bool)0>(const int *, const float *, const int *, const unsigned int *, const __half *, const __half *, const __half *, __half *, int, int, int, int)"
1.8,17951825,1320,13599.9,13600.0,13120,14144,175.3,"void moe_logits_kernel<float>(const __half *, const T1 *, int, int, float *)"
0.1,1454686,330,4408.1,4640.0,3008,5888,681.3,"void decode_attention_kv1_kernel<(int)8, (int)2>(const __half *, const __half *, const __half *, const long *, const long *, __half *, int, int, int, float, int, float)"
0.1,995104,330,3015.5,3072.0,2720,3456,148.9,"void rope_kv_norm_kv1_kernel<float>(__half *, __half *, const __half *, const T1 *, const T1 *, float, const T1 *, const T1 *, const long *, const long *, __half *, __half *, __half *, int, int, int, int, int)"
0.0,61728,32,1929.0,1952.0,1792,2048,67.6,"argmax_final_kernel(const float *, const int *, int *)"
"""
# real output of `nsys stats --report cuda_gpu_mem_time_sum --format csv` on the same trace
MEM_CSV = """Processing [nsys_fit_one_row_33.sqlite] with [/opt/nvidia/nsight-systems/2025.6.3/host-linux-x64/reports/cuda_gpu_mem_time_sum.py]...
Time (%),Total Time (ns),Count,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Operation
98.5,1392299171,4989,279073.8,256543.0,256,187744386,2752440.0,[CUDA memcpy Host-to-Device]
1.2,16898126,5177,3264.1,928.0,640,76160,4778.6,[CUDA memcpy Device-to-Host]
0.3,3784315,144,26280.0,12112.0,416,153664,48088.4,[CUDA memset]
"""


def test_kernel_names_keep_template_arguments_and_drop_the_argument_list():
    k = q.kernel_times(KERN_CSV)
    assert list(k) == ["wait_flag_kernel", "qgemv2_pair_kernel<4, 1, 2, 0>", "dn_step_kernel", "qgemv2_kernel<4, 1, 2, 0>",
                       "moe_logits_kernel<float>", "decode_attention_kv1_kernel<8, 2>", "rope_kv_norm_kv1_kernel<float>",
                       "argmax_final_kernel"]
    assert k["dn_step_kernel"] == {"ns": 65041190, "n": 990} and k["argmax_final_kernel"]["n"] == 32
    assert q.kernel_name("void carthage::(anonymous namespace)::qgemv2_pair<(int)4>(float const *, int)") == "qgemv2_pair<4>"
    assert q.kernel_name("carthage::<unnamed>::argmax_final_kernel(int)") == "argmax_final_kernel"
    groups = {n: q.group_of(n) for n in k}
    assert groups["wait_flag_kernel"] == "host_wait" and groups["dn_step_kernel"] == "dn_step"
    assert groups["decode_attention_kv1_kernel<8, 2>"] == groups["rope_kv_norm_kv1_kernel<float>"] == "attention"
    assert groups["qgemv2_pair_kernel<4, 1, 2, 0>"] == "linears" and groups["moe_logits_kernel<float>"] == "moe"
    assert q.group_of("prefill_attention_kv1_kernel<8>") == "attention" and q.group_of("dn_conv_kernel") == "deltanet_other"
    with pytest.raises(ValueError, match="no CSV header"):
        q.kernel_times("Processing [x]...\nnothing here\n")


def test_mem_times_on_the_real_report_and_an_empty_one():
    m = q.mem_times(MEM_CSV)
    assert m["h2d_ns"] == 1392299171 and m["h2d_n"] == 4989 and m["d2h_ns"] == 16898126 and m["memset_ns"] == 3784315
    assert q.mem_times("Processing [x]... SKIPPED: does not contain CUDA memory data.\n")["h2d_ns"] == 0


def test_the_difference_arithmetic():
    """(G 33 - G 9) / 24 per kernel; the prompt pass is G 9 less its 8 decoded tokens; a kernel only one run has
    counts 0 in the other."""
    g9 = {"att": {"ns": 1000 + 8 * 10, "n": 1 + 8 * 2}, "pf": {"ns": 5000, "n": 3}}
    g33 = {"att": {"ns": 1000 + 32 * 10, "n": 1 + 32 * 2}, "pf": {"ns": 5000, "n": 3}, "new": {"ns": 240, "n": 24}}
    tok = q.diff_per(g9, g33, 24)
    assert tok == {"att": {"ns": 10.0, "n": 2.0}, "new": {"ns": 10.0, "n": 1.0}, "pf": {"ns": 0.0, "n": 0.0}}
    pre = q.prefill_of(g9, tok, 8)
    assert pre["att"] == {"ns": 1000.0, "n": 1.0} and pre["pf"] == {"ns": 5000.0, "n": 3.0} and pre["new"]["ns"] == -80.0
    with pytest.raises(ValueError):
        q.diff_per(g9, g33, 0)
    a = {"decode_attention_kv1_kernel<8, 2>": {"ns": 1e6, "n": 10}, "dn_step_kernel": {"ns": 2e6, "n": 30}}
    b = {"decode_attention_kv1_kernel<8, 2>": {"ns": 7e6, "n": 10}, "dn_step_kernel": {"ns": 2.1e6, "n": 30}}
    top = q.top_added(a, b)
    assert top[0]["kernel"].startswith("decode_attention") and top[0]["added"] == 6.0 and top[0]["group"] == "attention"
    assert q.by_group(b) == {"attention": 7e6, "dn_step": 2.1e6}


def test_cover_counts_the_copies_inside_an_interval():
    c = q.Cover([(10, 20), (15, 30), (50, 60), (70, 70)])  # merged: [10, 30], [50, 60]; an empty copy is dropped
    assert (c.s, c.e) == ([10, 50], [30, 60])
    assert c.covered(0, 100) == 30 and c.covered(12, 55) == 18 + 5 and c.covered(30, 50) == 0
    assert c.covered(25, 26) == 1 and c.covered(55, 52) == 0 and c.covered(61, 99) == 0


def test_windows_end_at_each_decoded_tokens_argmax():
    """Window 0 = the prompt pass and decoded token 1 (the pass's own token is the host's argmax); idle is span less
    the union of kernels; idle under an H2D copy and wait_flag are kept apart."""
    ks = [(100, 200, "gemm"), (150, 250, "gemm"),    # overlapping: busy 150, kern 200
          (300, 400, "attn"), (400, 410, "argmax_final_kernel"),
          (500, 600, "wait_flag_kernel"), (600, 610, "argmax_final_kernel"), (700, 710, "late")]
    w = q.windows(ks, [(250, 280), (420, 450)])
    assert len(w["windows"]) == 2 and w["tail_kernels"] == 1
    w0, w1 = w["windows"]
    assert (w0["start"], w0["span"], w0["kern"], w0["busy"], w0["idle"]) == (100, 310, 310, 260, 50)
    assert w0["idle_copy"] == 30 and w0["copy"] == 30 and w0["by_kernel"]["gemm"] == {"ns": 200, "n": 2}
    assert (w1["start"], w1["span"], w1["busy"], w1["idle"], w1["idle_copy"], w1["host_wait"]) == (410, 200, 110, 90, 30, 100)
    assert "by_kernel" not in w1
    s = q.window_sums(w["windows"], 0, 2)
    assert s["span"] == 510 and s["host_wait"] == 100 and s["n"] == 6


@pytest.mark.skipif(not P12_TRACE.exists(), reason="P12's trace is in its scratch directory on the measuring host")
def test_the_trace_reader_on_p12s_real_trace():
    """P12's fitted one-row `G 33`: 32 decoded tokens, so 32 argmax windows, nothing after the last; the windows'
    kernel time is the report's total to the nanosecond (982,265,399 ns by cuda_gpu_kern_sum on this trace)."""
    tr = q.read_trace(P12_TRACE)
    assert len(tr["windows"]) == 32 and tr["tail_kernels"] == 0
    assert sum(w["kern"] for w in tr["windows"]) == 982265399
    w = tr["windows"][5]
    assert 0 < w["busy"] <= w["span"] and w["idle"] == w["span"] - w["busy"] and w["host_wait"] > 0


def test_the_cpu_time_of_other_processes():
    """G606: the stamp tells this process tree's CPU from everyone else's; a busy process outside the tree shows."""
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        a = q.cpu_stamp(root=sleeper.pid)
        t0 = time.process_time()
        while time.process_time() - t0 < 0.6:  # this process is outside the sleeper's tree
            pass
        b = q.cpu_stamp(root=sleeper.pid)
        o = q.others_cpu(a, b)
        assert o["others_cpu_s"] >= 0.45 and o["wall_s"] >= 0.5 and len(o["loadavg"]) == 2
        mine = q.cpu_stamp()
        t0 = time.process_time()
        while time.process_time() - t0 < 0.3:
            pass
        assert (q.cpu_stamp()["tree"] - mine["tree"]) / q.TICK >= 0.25  # the tree counts this process
    finally:
        sleeper.kill()
        sleeper.wait()


def test_the_prompts_budget_and_steps():
    assert q.PROMPTS == {"4096": 4031, "24576": 24447} and q.TOKENS == 24
    assert all(n + q.LONG <= q.p12.MAX_LEN for n in q.PROMPTS.values())
    assert sum(q.BUDGET_MIN.values()) <= 20 and list(q.BUDGET_MIN) == q.STEPS
    assert "CARTHAGE_MOE_PROF" not in q.fit_env() and q.fit_env()["CARTHAGE_EXPERT_GPU_MB"] == "auto"


def _dry(tmp_path, *extra):
    rc = q.main(["--dry-run", "--scratch", str(tmp_path), *extra])
    text = (tmp_path / "dry_results" / "q35_drill.json").read_text()
    q.p12.assert_clean(text)
    assert str(tmp_path) not in text and str(ROOT) not in text
    return rc, json.loads(text), (tmp_path / "dry_results" / "queue.log").read_text()


@needs_model
def test_the_dry_run_builds_every_command_and_feeds_every_parser(tmp_path):
    rc, d, log = _dry(tmp_path)
    assert rc == 0 and d["verdict"] == "done" and d["dry_run"] is True
    assert [s["step"] for s in d["steps"]] == q.STEPS
    assert all("others_cpu_s" in s and "loadavg" in s for s in d["steps"][1:-1])
    cmds = [" ".join(c["cmd"]) for c in d["commands"]]
    assert d["commands"][0]["tag"] == "gemv_cache" and "nsys" not in cmds[0]  # one untraced load first
    assert sum("nsys profile" in c for c in cmds) == 4 and sum("nsys stats" in c for c in cmds) == 12
    assert sum("--force-export=true" in c for c in cmds if "stats" in c) == 4  # one export per trace
    prof = [c for c in d["commands"] if "profile" in c["cmd"]]
    assert [c["tag"] for c in prof] == ["nsys_4096_G9", "nsys_4096_G33", "nsys_24576_G9", "nsys_24576_G33"]
    assert all(c["env"]["CARTHAGE_EXPERT_GPU_MB"] == "auto" and "CARTHAGE_MOE_PROF" not in c["env"] for c in prof)
    an = d["analysis"]
    dec = an["decode"]
    assert dec["added_ms"][0]["kernel"].startswith("decode_attention") and dec["added_ms"][0]["added"] > 0
    assert dec["4096"]["per_token_ms"]["host_wait_wait_flag"] == 18.0  # the fake's wait_flag, kept apart
    assert dec["4096"]["per_token_ms"]["kernel_sum_without_host_wait"] == pytest.approx(
        dec["4096"]["per_token_ms"]["kernel_sum"] - 18.0, abs=1e-3)
    assert dec["attention_vs_kv_model"]["added_ms"]["predicted"] == d["predictions"]["decode"]["added_kv_read_ms"]
    for ctx in ("4096", "24576"):
        p = an["prefill"][ctx]
        assert p["window_check_max_dev_s"] < 0.01 and p["busy_s"] <= p["gpu_span_s"] + 0.01
        assert p["cpu_experts_s"]["measured"] == 0.0 and p["ttft_s"]["predicted"] == d["predictions"]["prefill"][ctx]["ttft_s"]
        assert set(p["groups_s"]) >= {"attention", "dn_step", "linears"}
    assert an["prefill"]["growth_per_row"]["attention"] > 2  # the fake's attention grows with rows x positions
    # the dry run reads the prefill record as it stands (recalibrated since, G605); the baseline this queue ran
    # against is the committed result's, held as the literal it was
    g605 = json.loads(q.PREFILL_RECORD.read_text())["arms"]["512"]["prompts"]
    assert d["predictions"]["g605_record_ttft_s"] == {k: g605[k]["ttft_s"] for k in ("4096", "24576")}
    ran = json.loads((q.HERE / "results" / "q35_drill.json").read_text())["predictions"]["g605_record_ttft_s"]
    assert ran == {"4096": 15.53, "24576": 105.02}
    assert "DRY RUN" in log and "others' CPU" in log


@needs_model
def test_a_traced_load_that_tunes_fails_its_step_by_name(tmp_path, monkeypatch):
    """G589: after the cache-writing load no traced load may tune."""
    real = q.DrillFake.run
    line = "carthage: GEMV W4 512 x 2048 (group 128): rule 7.00 us (timed)\n"

    def tuning(self, tag, cmd, extra, stdin="", timeout=600):
        res = real(self, tag, cmd, extra, stdin, timeout)
        return {**res, "stderr": line + res["stderr"]} if tag == "nsys_4096_G33" else res
    monkeypatch.setattr(q.DrillFake, "run", tuning)
    rc, d, _ = _dry(tmp_path)
    assert rc == 3 and d["verdict"] == "error" and d["error"]["step"] == "trace_4096" and "4096_G33" in d["error"]["error"]


def test_a_real_run_needs_the_lock(tmp_path, monkeypatch):
    monkeypatch.delenv("CARTHAGE_GPU_LOCK_HELD", raising=False)
    probe = {"lock_held": False, "binary": (True, "ok"), "nsys": "nsys", "model_bytes": 1, "ram_gib": 25.0,
             "disk_gb": 100.0, "gpu_pids": [], "prompt_ids": 30813}
    monkeypatch.setattr(q.p12, "gather_probe", lambda scratch: probe)
    monkeypatch.setattr(q, "RESULTS", tmp_path / "results")
    assert q.main(["--scratch", str(tmp_path)]) == 2
    d = json.loads((tmp_path / "results" / "q35_drill.json").read_text())
    assert d["verdict"] == "refused" and "lock" in d["refused"][0] and d["commands"] == []
    assert set(os.listdir(tmp_path / "results")) == {"queue.log", "q35_drill.json"}
