"""N35 P11, second half: the real KAT file's first tokens through build/carthage-native against its two references.

One command per process, never two real-model processes together (the engine pins the experts, 15.94 GiB):

  oracle   CPU. The float oracle (runtime/engine.py FloatOracle over the file's own dequantised weights,
           tests/q35_tiny.py file_oracle) on the mapped file, teacher-forced on --ids: logits of every row from the
           prompt's last on. With the prompt alone it is Q6's dry run: the file mapped read-only, RSS recorded.
  ref      GPU, under the lock. The kernel reference (tests/q35_model_ref.py, mapped): the prompt in one pass, then
           one row per token, greedy; tokens, every row's logits, the digests of `carthage-native session`, and the
           stream after every layer of the prompt pass. --wide: also a 20-row pass against its rows one at a time
           (the reassociation of N5 G540 on the real file).
  native   GPU, under the lock. `carthage-native session` (tokens and digests; device memory, host RSS and the time
           to READY) or, with --dump, `carthage-native dump` (the stream before every layer and the logits).
  local    CPU. Level B's local reading (N5 G529): each layer of the float oracle on the native engine's own input
           rows (the dump), its output against the native output.
  compare  the record q35_real.json from the files above.

Scratch files go to --scratch (never the repository); the record names it <scratch>. Not a benchmark: no timed row.

  python3 -P research/n5/results/n35/p11/q35_real.py oracle --scratch <scratch> --tag prompt
  python3 tools/measuring_lock.py run -- python3 -P research/n5/results/n35/p11/q35_real.py ref --scratch <scratch>
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "tools"), str(ROOT)]

MODEL = Path("/models/carthage-archive/cbin-kat-dev/kat-dev.cbin")
SOURCE = Path("/models/carthage-archive/models/KAT-Coder-V2.5-Dev")  # config.json only (the oracle's geometry)
EXE = ROOT / "build/carthage-native"
# the first rows of the `unique` task of ../route/seqs10.json (the rendered system prompt): real ids, one pass
SEQ = [248045, 8678, 198, 2, 13455, 271, 2523, 599, 2528, 310, 279, 2614, 5568, 25, 271, 27, 15449, 29, 198, 4754]
PROMPT, WIDE = SEQ[:12], SEQ[:20]  # 12 rows: the row-wise kernels; 20: the GEMM above 16 rows
TOKENS = 64
REF_MAX_LEN = 128
ORACLE_RAM_MB = 4000.0  # FloatOracle's kept weights (least recently used layers dropped above it)
# Level B, fixed before the run (README "Real model"): the local bound is the largest layer-output error over the
# stream of ../precision (tiny model, convention a) [measured]; the end-to-end one is docs/GATES.md G1's 0.05 nats.
LOCAL_BOUND, NLL_BOUND = 0.106, 0.05


def status(pid: Any = "self") -> Dict[str, float]:
    """GiB: VmRSS, its anonymous and file-backed parts, and the peak."""
    out = {}
    for ln in Path(f"/proc/{pid}/status").read_text().splitlines():
        k, _, v = ln.partition(":")
        if k in ("VmRSS", "RssAnon", "RssFile", "RssShmem", "VmHWM", "VmLck", "VmPin"):
            out[k] = round(int(v.split()[0]) / 2**20, 3)
    return out


def available_gib() -> float:
    for ln in Path("/proc/meminfo").read_text().splitlines():
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1]) / 2**20
    raise RuntimeError("no MemAvailable")


def host() -> Dict[str, Any]:
    return {"loadavg": os.getloadavg()[0], "mem_available_gib": round(available_gib(), 2)}


def argmax(row: torch.Tensor) -> int:
    return int(np.argmax(row.float().numpy()))  # the lowest index of the largest logit, as the device's


def write(scratch: Path, name: str, obj: Dict[str, Any]) -> None:
    (scratch / name).write_text(json.dumps(obj, indent=1) + "\n")
    print(json.dumps(obj)[:2000], flush=True)


# ---- the float oracle ------------------------------------------------------------------------------------------------
def make_oracle(max_len: int, whole: bool = False) -> Any:
    """whole: the head and the embedding dequantised in one piece, as tests/q35_tiny.py does (the first run: 21.2 GiB
    peak RSS on the real file, six temporaries of 1.9 GiB each); otherwise the same values in column pieces."""
    import q35_tiny
    from runtime.qlinear import dequantize_weight

    class Pieces(q35_tiny.FileCheckpoint):
        def get(self, name: str, rows: Any = None) -> torch.Tensor:
            if name != "model.embed_tokens.weight" or rows is None:
                return super().get(name, rows)
            qw, sc, off, bits, group = self.c.linear("embed")
            i = torch.tensor(rows)
            return dequantize_weight(qw[:, i], sc[:, i], None if off is None else off[:, i], bits, group).T.contiguous()

        def _lin(self, name: str) -> torch.Tensor:
            if name != "lm_head":
                return super()._lin(name)
            qw, sc, off, bits, group = self.c.linear(name)
            out = torch.empty(qw.shape[1], self.c.config["hidden"])
            for a in range(0, qw.shape[1], 8192):
                b = slice(a, a + 8192)
                out[b] = dequantize_weight(qw[:, b], sc[:, b], None if off is None else off[:, b], bits, group).T
            return out

    c = q35_tiny.Cbin(MODEL, mapped=True)
    eng = q35_tiny.file_oracle(str(SOURCE), c, dtype=torch.float32, max_len=max_len)
    if not whole:
        eng.ckpt = Pieces(c)
    eng.ram_budget = ORACLE_RAM_MB * 2**20
    eng.n_layers = len(c.config["layer_types"])  # --model: a truncated file (the dry run)
    return eng


def cmd_oracle(a: argparse.Namespace) -> None:
    ids: List[int] = json.loads(a.ids) if a.ids else PROMPT
    first = a.first if a.first is not None else len(PROMPT) - 1
    t0 = time.perf_counter()
    marks = {"start": status()}
    eng = make_oracle(len(ids) + 1, a.whole)
    marks["mapped"] = status()
    eng._capture_layer = []
    with torch.no_grad():
        logits = eng.forward(ids)
    routed = [sorted(set(idx.reshape(-1).tolist())) for _, _, idx, _ in eng._capture_layer]
    marks["after_pass"] = status()
    np.save(a.scratch / f"oracle_{a.tag}.npy", logits[first:].numpy())
    write(a.scratch, f"oracle_{a.tag}.json", {
        "ids": ids, "first_row": first, "rows": len(ids) - first, "seconds": round(time.perf_counter() - t0, 1),
        "argmax": [argmax(r) for r in logits[first:]], "status_gib": marks,
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3),
        "experts_routed": sum(map(len, routed)), "experts_routed_per_layer_max": max(map(len, routed)),
        "slot_bytes": eng.ckpt.c.config["moe"]["slot_bytes"], "ram_budget_mb": ORACLE_RAM_MB,
        "threads": torch.get_num_threads(), "host": host()})


def read_dump(path: Path, rows: int, chunk: int = 512) -> Dict[str, np.ndarray]:
    """`carthage-native dump`: per pass of `chunk` rows the fp16 stream [rows, hidden] before every layer and after the
    last, then the last row's logits, fp32 -> hidden [layers + 1, rows, hidden]."""
    import q35_tiny
    g = q35_tiny.Cbin(MODEL, mapped=True).config
    raw = path.read_bytes()
    n = (len(g["layer_types"]) + 1) * rows * g["hidden"] * 2
    flat, parts, at = np.frombuffer(raw[:n], np.float16), [], 0
    for r in [min(chunk, rows - i) for i in range(0, rows, chunk)]:
        size = (len(g["layer_types"]) + 1) * r * g["hidden"]
        parts.append(flat[at:at + size].reshape(-1, r, g["hidden"]))
        at += size
    hid = np.concatenate(parts, 1)
    logits = np.frombuffer(raw[n:], np.float32)
    assert logits.size == g["vocab"], (logits.size, g["vocab"])
    return {"hidden": hid, "logits": logits}


def cmd_local(a: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    ids = json.loads(a.ids) if a.ids else PROMPT  # --ids: the rows of `native --dump --ids` under the same --tag
    d = read_dump(a.scratch / (f"native_{a.tag}.bin" if a.ids else "native_dump.bin"), len(ids), 16)
    eng = make_oracle(len(ids) + 1)
    by_row = np.zeros((eng.n_layers, len(ids)))
    chain: List[Dict[str, float]] = []  # --ids: the oracle run on from the engine's embedding rows, layer after layer
    xo = torch.from_numpy(d["hidden"][0].astype(np.float32))
    layers = []
    with torch.no_grad():
        for li in range(eng.n_layers):
            x = torch.from_numpy(d["hidden"][li].astype(np.float32))
            want = eng.layer(li, x, 0).double()
            got = torch.from_numpy(d["hidden"][li + 1].astype(np.float64))
            by_row[li] = ((got - want).norm(dim=1) / want.norm(dim=1)).numpy()
            if a.ids:
                xo = eng.layer(li, xo, 0)
                e = (got - xo.double()).norm(dim=1) / xo.double().norm(dim=1)
                chain.append({"layer": li, "row_median": round(float(e.median()), 5), "row_max": round(float(e.max()), 5)})
            layers.append({"layer": li, "type": eng.ckpt.c.config["layer_types"][li],
                           "stream": float((got - want).norm() / want.norm()),
                           "last_row": float((got[-1] - want[-1]).norm() / want[-1].norm())})
        eng._enter(-1)
        xf = torch.from_numpy(d["hidden"][-1][-1:].astype(np.float32))
        head = (E().rms_norm_ref(xf, eng._t(-1, "model.norm.weight", gain=True), eng.cfg.eps)
                @ eng._t(-1, "lm_head.weight").T)[0].double()
    got = torch.from_numpy(d["logits"].astype(np.float64))
    s = sorted(r["stream"] for r in layers)
    write(a.scratch, f"local_{a.tag}.json" if a.ids else "local.json", {
        "rows": len(ids), "end_to_end": chain, "row_max": [round(float(v), 5) for v in by_row.max(0)],
        "row_max_layer": [int(v) for v in by_row.argmax(0)],
        "layers": layers, "stream_max": s[-1], "stream_median": s[len(s) // 2],
        "head_rel_max": float((got - head).abs().max() / head.abs().max()),
        "seconds": round(time.perf_counter() - t0, 1),
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3), "host": host()})


def E() -> Any:
    import runtime.engine as engine
    return engine


# ---- the kernel reference --------------------------------------------------------------------------------------------
def cmd_ref(a: argparse.Namespace) -> None:
    from q35_model_ref import ModelRef
    from test_native_q35_tiny import reference
    t0 = time.perf_counter()
    marks = {"start": status()}
    ref = ModelRef(MODEL, REF_MAX_LEN, mapped=True)
    marks["loaded"] = status()
    load_s = time.perf_counter() - t0
    ref.trace = []
    run, rows = reference(ref, [PROMPT], tokens=a.tokens)
    trace, ref.trace = ref.trace, None
    L = len(ref.types)
    first = trace[:3 * L]  # the prompt pass: (mixer, experts, moe) per layer
    assert [s for s, _ in first[2::3]] == [f"{li}.moe" for li in range(L)]
    np.savez(a.scratch / "ref.npz", logits=torch.stack(rows).numpy(), hidden=torch.stack([x for _, x in first[2::3]]).numpy(),
             mixer=torch.stack([x for _, x in first[0::3]]).numpy(), experts=torch.stack([x for _, x in first[1::3]]).numpy())
    out: Dict[str, Any] = {"prompt": PROMPT, **run, "load_seconds": round(load_s, 1)}
    marks["after_tokens"] = status()
    if a.wide:  # N5 G540 on the real file: one 20-row pass (the GEMM) against the same rows one at a time
        n = a.wide_tokens
        wide, wrows = reference(ref, [WIDE], tokens=n)
        ref.trace = []
        ref.reset()
        wl = ref.forward(WIDE)
        tw, ref.trace = ref.trace, []
        np.savez(a.scratch / "ref_wide.npz", logits=wl.numpy(), hidden=torch.stack([x for _, x in tw[2::3]]).numpy(),
                 mixer=torch.stack([x for _, x in tw[0::3]]).numpy(), experts=torch.stack([x for _, x in tw[1::3]]).numpy())
        ref.reset()
        ol = torch.cat([ref.forward([i]) for i in WIDE])
        to, ref.trace = ref.trace, None
        one, orows = reference(ref, [[i] for i in WIDE], tokens=n)
        stages = []
        for (s, x), k in zip(tw, range(len(tw)), strict=True):
            y = torch.cat([to[j * len(tw) + k][1] for j in range(len(WIDE))])
            if s.endswith(".experts"):
                stages.append({"stage": s, "rows_same_experts": int((x == y).all(1).sum())})
            else:
                d = (x.double() - y.double()).abs()
                stages.append({"stage": s, "rel_max": float(d.max() / y.double().abs().max()),
                               "bytes_equal": bool((x == y).all())})
        rel = [float((p.double() - q.double()).abs().max() / q.double().abs().max()) for p, q in zip(wrows, orows, strict=True)]
        margin = [float(q.double().topk(2).values.diff().abs()) / float(q.double().abs().max()) for q in orows]
        out["wide"] = {"ids": WIDE, "wide": wide, "one_row": one, "stages": stages,
                       "prompt_rows_rel_max": float((wl.double() - ol.double()).abs().max() / ol.double().abs().max()),
                       "logits_rel_per_token": rel, "one_row_margin_rel_per_token": margin,
                       "note": "logits_rel_per_token past the first differing token compares different sequences"}
    marks["end"] = status()
    out.update({"status_gib": marks, "seconds": round(time.perf_counter() - t0, 1),
                "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3),
                "torch_cuda_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1), "host": host()})
    write(a.scratch, "ref.json", out)


# ---- the native engine -----------------------------------------------------------------------------------------------
def native_env(**env: str) -> Dict[str, str]:
    """The caller's without its engine knobs (the launcher's defaults are what runs), as tests/test_native_q35_tiny.py."""
    e = {k: v for k, v in os.environ.items()
         if (not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD") and k != "CUDA_MODULE_LOADING"}
    return {**e, "CARTHAGE_Q35_LAYOUT": "1", **env}


def smi() -> Dict[str, Any]:
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=30).stdout.strip().split(",")
    return {"used_mib": int(q[0]), "total_mib": int(q[1])}


def cmd_native(a: argparse.Namespace) -> None:
    assert os.environ.get("CARTHAGE_GPU_LOCK_HELD"), "run under tools/measuring_lock.py"
    assert available_gib() >= 19, f"{available_gib():.1f} GiB available: the engine pins 17.1 GiB"
    env = dict(kv.split("=", 1) for kv in a.env)
    rec: Dict[str, Any] = {"tag": a.tag, "env": env, "max_len": a.max_len, "host_before": host(), "smi_before": smi()}
    err = open(a.scratch / f"native_{a.tag}.stderr", "w")
    t0 = time.perf_counter()
    if a.dump:
        out = a.scratch / f"native_{a.tag}.bin"  # --wide: the 20 rows in one pass (a chunk above 16)
        out.unlink(missing_ok=True)  # N5 G593 (a): an earlier run's rows are never read as this one's
        p = subprocess.Popen(["nice", "-n", "19", str(EXE), "dump", str(MODEL), str(out),
                              ",".join(map(str, json.loads(a.ids) if a.ids else WIDE if a.wide else PROMPT)),
                              "512" if a.wide else "16"],
                             stderr=err, stdout=subprocess.PIPE, text=True, env=native_env(CARTHAGE_MAX_LEN=str(a.max_len), **env))
        killer = threading.Timer(a.timeout, p.kill)
        killer.start()
        _, rc, ru = os.wait4(p.pid, 0)
        killer.cancel()
        rec.update({"returncode": rc, "seconds": round(time.perf_counter() - t0, 1), "peak_rss_gib": round(ru.ru_maxrss / 2**20, 3)})
        write(a.scratch, f"native_{a.tag}.json", rec)
        assert rc == 0, f"the engine exited with wait status {rc}"
        return
    lines = [f"G {a.tokens} " + " ".join(map(str, PROMPT))]
    if a.wide:  # the 20-row pass, then the same rows one per pass (C appends to the context without a reset)
        lines.append(f"G {a.wide_tokens} " + " ".join(map(str, WIDE)))
        lines.append(f"G 1 {WIDE[0]}")
        lines += [f"C 1 {i}" for i in WIDE[1:-1]] + [f"C {a.wide_tokens} {WIDE[-1]}"]
    p = subprocess.Popen(["nice", "-n", "19", str(EXE), "session", str(MODEL), "1", str(a.max_len), "512"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, env=native_env(CARTHAGE_GATE_DIGEST="1", **env))
    killer = threading.Timer(a.timeout, p.kill)
    killer.start()
    assert p.stdout is not None and p.stdin is not None
    got: List[Dict[str, Any]] = []
    try:
        for ln in p.stdout:
            if ln.startswith("READY"):
                rec.update({"ready_seconds": round(time.perf_counter() - t0, 1), "status_ready_gib": status(p.pid),
                            "smi_ready": smi(), "host_ready": host()})
                p.stdin.write("\n".join(lines) + "\n")
                p.stdin.flush()
                t1 = time.perf_counter()
            elif ln.startswith("{"):
                got.append(json.loads(ln))
                if len(got) == 2:
                    rec.update({"first_line_seconds": round(time.perf_counter() - t1, 1), "smi_after_tokens": smi(),
                                "status_after_tokens_gib": status(p.pid)})
                if len(got) == 2 * len(lines):
                    p.stdin.close()
    finally:
        killer.cancel()
    _, rc, ru = os.wait4(p.pid, 0)
    rec.update({"returncode": rc, "seconds": round(time.perf_counter() - t0, 1), "peak_rss_gib": round(ru.ru_maxrss / 2**20, 3),
                "lines": lines, "out": got, "host_after": host()})
    write(a.scratch, f"native_{a.tag}.json", rec)
    assert rc == 0, f"the engine exited with wait status {rc}"


def cmd_block(a: argparse.Namespace) -> None:
    """Where the 20-row pass leaves the reference (layer 0, one value of row 13): the reference's own post-norm rows
    of layer 0 through `carthage-native moeblock`, against the reference block fed the 20 rows at once and fed the
    engine's sub-chunks (tools/carthage_cost/moe.py MOE_ROWS)."""
    import struct

    import carthage_qlinear as ext
    import q35_tiny
    from carthage_cost import moe
    from q35_moe_ref import MoeRef
    assert os.environ.get("CARTHAGE_GPU_LOCK_HELD"), "run under tools/measuring_lock.py"
    assert available_gib() >= 19, f"{available_gib():.1f} GiB available: the engine pins 17.1 GiB"
    z = np.load(a.scratch / "ref_wide.npz")
    c = q35_tiny.Cbin(MODEL, mapped=True)
    x = torch.from_numpy(z["mixer"][0]).cuda()
    hm = ext.rms_norm(x.contiguous(), c.get("layers.0.post_norm").cuda(), float(c.config["eps"]))
    ref = MoeRef(c)
    whole = ref.block(0, hm)[2].cpu()
    split = torch.cat([ref.block(0, hm[i:i + moe.MOE_ROWS].contiguous())[2].cpu() for i in range(0, len(hm), moe.MOE_ROWS)])
    h = hm.cpu().numpy()
    (a.scratch / "block_in.bin").write_bytes(struct.pack("<ii", 0, h.shape[0]) + h.tobytes())
    p = subprocess.run(["nice", "-n", "19", str(EXE), "moeblock", str(MODEL), str(a.scratch / "block_in.bin"),
                        str(a.scratch / "block_out.bin"), "64", "64", "0.0"], capture_output=True, text=True,
                       timeout=a.timeout, env=native_env())
    assert p.returncode == 0, p.stdout[-1000:] + p.stderr[-2000:]
    raw = (a.scratch / "block_out.bin").read_bytes()
    (n,) = struct.unpack_from("<i", raw, 0)
    got = torch.from_numpy(np.frombuffer(raw, np.float16, h.size, 4 + 8 * n).reshape(h.shape).copy())
    wide = read_dump(a.scratch / "native_dump_wide.bin", len(WIDE))["hidden"][1]
    diff = lambda p_, q_: {"values": int((p_ != q_).sum()), "rows": sorted(set((p_ != q_).nonzero()[:, 0].tolist()))}  # noqa: E731
    stream = lambda y: (x.cpu().float() + y.float()).half()  # noqa: E731
    write(a.scratch, "block.json", {
        "layer": 0, "rows": h.shape[0], "sub_chunk_rows": moe.MOE_ROWS,
        "native_vs_reference_whole": diff(got, whole), "native_vs_reference_sub_chunks": diff(got, split),
        "reference_whole_vs_sub_chunks": diff(whole, split),
        "stream_after_layer_0_native_pass_vs_reference_sub_chunks": diff(torch.from_numpy(wide.copy()), stream(split)),
        "stream_after_layer_0_native_pass_vs_reference_whole": diff(torch.from_numpy(wide.copy()), stream(whole))})


# ---- the record ------------------------------------------------------------------------------------------------------
def kl(ref: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    a, b = torch.log_softmax(ref.double(), -1), torch.log_softmax(q.double(), -1)
    return (a.exp() * (a - b)).sum(-1)


def level_b(got: torch.Tensor, oracle: torch.Tensor, tok: Sequence[int]) -> Dict[str, Any]:
    """got [n, vocab] (the engine's rows) against the float oracle's on the same tokens; tok: the engine's choices."""
    o, g = oracle.double(), got.double()
    t = torch.tensor(list(tok))
    nll = lambda x: -torch.log_softmax(x, -1).gather(1, o.argmax(1, keepdim=True))[:, 0]  # noqa: E731
    top = o.topk(2, dim=1).values
    rel = (g - o).abs().amax(1) / o.abs().amax(1)
    lead = top[:, 0] - o.gather(1, t[:, None])[:, 0]  # the oracle's lead of its own choice over the engine's token
    same = o.argmax(1) == t
    return {"rows": len(tok), "top1_equal": int(same.sum()), "rel_max_per_row": [round(float(v), 5) for v in rel],
            "rel_max": float(rel.max()), "rel_max_median": float(rel.median()),
            "kl_nats_mean": float(kl(o, g).mean()), "kl_nats_max": float(kl(o, g).max()),
            "delta_nll_oracle_token_mean": float((nll(g) - nll(o)).mean()),
            # the margin rule: a token may differ only where the oracle's lead is within twice the largest difference
            "margin_rule_broken_rows": [int(i) for i in (lead > 2 * (g - o).abs().amax(1)).nonzero()[:, 0]],
            "oracle_margin_abs": [round(float(v), 4) for v in top[:, 0] - top[:, 1]],
            "differing_rows": [{"row": int(i), "engine": int(t[i]), "oracle": int(o[i].argmax()),
                                "oracle_lead_abs": float(lead[i]), "logit_diff_max_abs": float((g[i] - o[i]).abs().max())}
                               for i in (~same).nonzero()[:, 0]]}


def cmd_compare(a: argparse.Namespace) -> None:
    s = a.scratch
    load = lambda n: json.loads((s / n).read_text()) if (s / n).exists() else None  # noqa: E731
    ref, refz = load("ref.json"), np.load(s / "ref.npz") if (s / "ref.npz").exists() else None
    out: Dict[str, Any] = {"what": "N35 P11 second half: the real KAT file in build/carthage-native against the kernel "
                           "reference (level A, bytes) and the float oracle (level B)",
                           "model": f"{MODEL.name} ({MODEL.stat().st_size:,} B, qwen3_5_moe)", "scratch": "<scratch>",
                           "prompt": PROMPT, "labels": "every figure here is [measured] unless its key says calc",
                           "bounds": {"local_stream": LOCAL_BOUND, "delta_nll_nats": NLL_BOUND}}
    for name in ("oracle_prompt_first", "oracle_prompt", "oracle_tokens", "local", "ref", "native_cache0", "native_dump",
                 "native_dump_wide", "block", "native_fit", "native_dump75", "local_dump75"):
        out[name] = load(name + ".json")
    n0, nf = out["native_cache0"], out["native_fit"]
    if ref and n0 and n0.get("out"):
        t, d = n0["out"][0], n0["out"][1]
        eq = [x == y for x, y in zip(t["tok"], ref["tok"], strict=False)]
        out["level_a"] = {"tokens_equal": t["tok"] == ref["tok"], "tokens": len(t["tok"]),
                          "first_divergence": eq.index(False) if False in eq else None,
                          "logits_digest_equal": d["logits_fnv64"] == ref["logits"][0],
                          "state_digest_equal": d["kv_fnv64"] == ref["state"][0],
                          "native": {"tok": t["tok"], **d}, "ref": {k: ref[k] for k in ("tok", "logits", "state")}}
        if ref.get("wide") and len(n0["out"]) > 2:
            w = ref["wide"]
            got_w, got_o = n0["out"][2:4], n0["out"][-2:]
            out["level_a"]["wide"] = {
                "wide_tokens_equal": got_w[0]["tok"] == w["wide"]["tok"], "wide_digest_equal": got_w[1]["logits_fnv64"] == w["wide"]["logits"][0],
                "wide_state_equal": got_w[1]["kv_fnv64"] == w["wide"]["state"][0],
                "one_row_tokens_equal": got_o[0]["tok"] == w["one_row"]["tok"],
                "one_row_digest_equal": got_o[1]["logits_fnv64"] == w["one_row"]["logits"][0],
                "one_row_state_equal": got_o[1]["kv_fnv64"] == w["one_row"]["state"][0],
                "wide_vs_one_row_tokens_equal_native": got_w[0]["tok"] == got_o[0]["tok"],
                "native_wide_tok": got_w[0]["tok"], "native_one_row_tok": got_o[0]["tok"]}
    if nf and n0 and nf.get("out") and n0.get("out"):
        key = lambda x: (x.get("tok"), x.get("logits_fnv64"), x.get("kv_fnv64"))  # noqa: E731
        out["cache_fit"] = {"tokens_equal_cache0": nf["out"][0]["tok"] == n0["out"][0]["tok"],
                            "digests_equal_cache0": nf["out"][1] == n0["out"][1],
                            "every_line_equal_cache0": all(key(x) == key(y) for x, y in zip(nf["out"], n0["out"], strict=False)),
                            "lines": len(n0["out"]) // 2,
                            "kv_state": next((o["kv_state"] for o in nf["out"] if "kv_state" in o), None)}
    if (s / "native_dump.bin").exists():
        d = read_dump(s / "native_dump.bin", len(PROMPT))
        dump: Dict[str, Any] = {}
        if refz is not None:
            same = [bool((d["hidden"][li + 1].view(np.uint16) == refz["hidden"][li].view(np.uint16)).all()) for li in range(refz["hidden"].shape[0])]
            dump["level_a"] = {"layers_bytes_equal": sum(same), "first_layer_differing": same.index(False) if False in same else None,
                               "logits_bytes_equal": bool((d["logits"] == refz["logits"][0].astype(np.float32)).all()),
                               "logits_max_abs_diff": float(np.abs(d["logits"] - refz["logits"][0].astype(np.float32)).max())}
        if (s / "oracle_prompt.npy").exists():
            o = torch.from_numpy(np.load(s / "oracle_prompt.npy"))[:1]
            g = torch.from_numpy(d["logits"].copy())[None]
            dump["level_b_first_token"] = level_b(g, o, [argmax(g[0])])
        out["dump"] = dump
    if (s / "native_dump_wide.bin").exists() and (s / "ref_wide.npz").exists():
        d, z = read_dump(s / "native_dump_wide.bin", len(WIDE)), np.load(s / "ref_wide.npz")
        same = [bool((d["hidden"][li + 1].view(np.uint16) == z["hidden"][li].view(np.uint16)).all()) for li in range(z["hidden"].shape[0])]
        out["dump_wide"] = {"layers_bytes_equal": sum(same), "first_layer_differing": same.index(False) if False in same else None,
                            "note": "the 20 rows in one pass; the reference's head here ran on all 20 rows (the GEMM), so "
                            "its last row is not the engine's one-row head: the digests of level_a.wide compare that"}
    if refz is not None and (s / "oracle_tokens.npy").exists() and out["oracle_tokens"]:
        o = torch.from_numpy(np.load(s / "oracle_tokens.npy"))
        fed = out["oracle_tokens"]["ids"]
        assert ref is not None and fed == PROMPT + ref["tok"][:-1], "the oracle was fed other tokens than the reference's"
        out["level_b_tokens"] = dict(level_b(torch.from_numpy(refz["logits"]), o, ref["tok"]),
                                     rows_from="the kernel reference's logits (the engine prints digests only; they are "
                                     "the engine's bytes where level A's digest is equal)")
    (HERE / "q35_real.json").write_text(json.dumps(out, indent=1) + "\n")
    brief = {k: out.get(k) for k in ("level_a", "cache_fit", "dump", "level_b_tokens")}
    print(json.dumps(brief, indent=1)[:6000])


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("cmd", choices=("oracle", "ref", "native", "local", "block", "compare"))
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--tag", default="prompt")
    ap.add_argument("--model", type=Path, help="another file of the family (the dry run on the two-layer one)")
    ap.add_argument("--ids", help="oracle: a JSON list (default: the prompt)")
    ap.add_argument("--first", type=int, help="oracle: the first row whose logits are kept (default: the prompt's last)")
    ap.add_argument("--tokens", type=int, default=TOKENS)
    ap.add_argument("--wide", action="store_true")
    ap.add_argument("--wide-tokens", type=int, default=8)
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--whole", action="store_true", help="oracle: the head and embedding dequantised in one piece")
    ap.add_argument("--max-len", type=int, default=24576)
    ap.add_argument("--env", action="append", default=[], help="native: KEY=VALUE for the engine")
    ap.add_argument("--timeout", type=float, default=1500)
    a = ap.parse_args()
    if a.model:
        global MODEL
        MODEL = a.model
    a.scratch.mkdir(parents=True, exist_ok=True)
    {"oracle": cmd_oracle, "ref": cmd_ref, "native": cmd_native, "local": cmd_local, "block": cmd_block, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
