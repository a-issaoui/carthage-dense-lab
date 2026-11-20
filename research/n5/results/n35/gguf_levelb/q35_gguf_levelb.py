"""N5 G631: how close llama.cpp's KAT GGUF (the Q4_K_M file behind the 26/32 E2E-2 row) is to the bf16 model, by
Level B's method (../p11/q35_levelb_native.py, N5 G544 / G614): the five held-out tasks teacher-forced in the `serve`
schedule, pooled delta-NLL of the next token on output tokens (part == 2), full-vocabulary KL and top-1 agreement,
the t-interval over the five task means.

Two references, both fp32 FloatOracle hidden states on the same 12,003-token streams:
  w4    the fp32 oracle over kat-dev.cbin's own dequantised W4 weights (/var/tmp/kat_p11/levelb_oracle_hidden.npz):
        Level B's reference. Native's +0.0026 / +0.0032 are against it: they measure the kernels, not the format.
  bf16  the fp32 oracle over the bf16 safetensors (S3's held-out reference, s3/held/final___ref__.pt, the same five
        tasks and 7,766 output tokens): the original model. Both engines are scored against it.
Sources scored: `native` (the G614 levers logits, the +0.0032 run), `gguf` (this file's run), `w4oracle` (the w4
oracle's own head on its hidden states: the cbin format alone, no kernels).

The GGUF side: tf_llama (tf_llama.cpp next to this file, linked to the libllama / libllama-common of the build that
served the 26/32 row) with the row's server flags verbatim, the serve schedule's prompt pieces split into batches by
the server's own rule (n_batch, and the checkpoint breaks n_ubatch + 4 and 4 tokens before a prompt's end;
server-context.cpp update_slots), each output token a one-token decode with logits, as the server's generation step.

  python3 -I  q35_gguf_levelb.py meta --gguf GGUF --vocab-json VOCAB.json --out META.json      (stdlib only)
  python3 tools/measuring_lock.py run -- python3 -P q35_gguf_levelb.py run --scratch S [--tasks unique --limit-outputs 64 --tag dry]
  CUDA_VISIBLE_DEVICES= nice -n 19 python3 -P q35_gguf_levelb.py score --scratch S --source gguf --ref bf16
  python3 -P q35_gguf_levelb.py report --scratch S
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
P11 = HERE.parent / "p11"
SENS = HERE.parent / "sens"
GGUF = Path("/models/carthage-archive/gguf/kat-coder-v2.5-dev/Kwaipilot_KAT-Coder-V2.5-Dev-Q4_K_M.gguf")
BF16_DIR = Path("/models/carthage-archive/models/KAT-Coder-V2.5-Dev")
BF16_REF = Path("/models/carthage-archive/cbin-kat-dev/s2/s3/held/final___ref__.pt")
W4_HIDDEN = Path("/var/tmp/kat_p11/levelb_oracle_hidden.npz")
NATIVE_DIR = Path("/var/tmp/kat_levers/run1/levelb")   # levelb_native_levers.{f32,json}: G614's gate run
NATIVE_RECORD = HERE.parent / "levers/results/levelb_score_levers.json"
NATIVE_FULL_TOKENS = Path("/var/tmp/kat_p11/levelb_tokens_full.npz")  # G544's run: its logits were not kept
NATIVE_FULL_RECORD = P11 / "q35_levelb_native.json"
TASKS = ("movefn", "roman", "undo", "unique", "weekdays")
# The 26/32 row (research/n5/gpu_queue_n34a.sh row kat_off; e2e1.py's llama30b command): the server's flags that
# reach the model and the context. --jinja, the chat-template kwargs and the sampling flags only shape text and
# sampling, which teacher forcing replaces with the stored ids.
SERVER_ARGS = ["-c", "24576", "-np", "1", "--temp", "0", "--seed", "0", "-ngl", "99", "--n-cpu-moe", "39"]
N_BATCH, N_UBATCH = 2048, 512            # common_params' defaults; tf_llama prints what the context took
OUTPUT = 2
PREDICTION = {
    "label": "estimate, written 2026-11-19 before any GGUF run",
    "gguf_vs_bf16": {"output_delta_nll_pooled": 0.012, "range": [0.005, 0.04], "output_kl_pooled": 0.022,
                     "top1_agreement": 0.975},
    "native_vs_bf16": {"output_delta_nll_pooled": 0.017, "range": [0.01, 0.03], "output_kl_pooled": 0.028,
                       "top1_agreement": 0.972},
    "gguf_vs_w4": {"output_kl_pooled": 0.045},
    "basis": "S3 held out (fp32 emulation against the bf16 oracle): set A +0.0216, KL 0.030; set D +0.0115, KL 0.022 "
             "[measured]; native adds its kernels, +0.0032 / KL 0.0045 against its own W4 oracle [measured, G614]. "
             "Q4_K_M keeps more bits than the cbin (21.39 GB against 18.77 GB; Q6_K for part of ffn_down and attn_v, "
             "the head at Q6_K): a smaller format error, so GGUF a little closer [estimate]. Against the w4 oracle the "
             "two formats' errors are independent, so the KLs add [estimate].",
    "gpu_run": {"seconds": 600, "basis": "7,736 one-token decodes at 52.8 ms (the n39 fit's 18.92 tok/s [measured]) "
                "= 409 s, 9,214 prefill rows about 90 s, load about 60 s [calc]"},
    "miss_rule": "a delta-NLL more than 0.0075 nats (15% of the 0.05 gate) from its prediction is explained before "
                 "the verdict is claimed"}


# ---- the GGUF header (stdlib only: run with python3 -I; the file is untrusted data) -----------------------------------
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
              11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 30: "BF16"}
MAX_STR, MAX_ARR, MAX_KV, MAX_TENSORS = 1 << 24, 1 << 22, 1 << 16, 1 << 20


def read_gguf_header(f: Any, keep_array: Sequence[str] = ("tokenizer.ggml.tokens",)) -> Dict[str, Any]:
    """The key-value metadata and the tensor table of a GGUF stream, bounded: every length is checked before it is
    read. Arrays are kept only for the keys in keep_array; the others are skipped and recorded by their length."""
    def rd(fmt: str) -> Any:
        n = struct.calcsize(fmt)
        b = f.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF header")
        return struct.unpack(fmt, b)[0]

    def rstr() -> str:
        n = rd("<Q")
        if n > MAX_STR:
            raise ValueError(f"a string of {n} bytes")
        b = f.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF string")
        return b.decode("utf-8", "replace")

    def value(t: int, keep: bool) -> Any:
        if t in _SCALAR:
            return rd(_SCALAR[t])
        if t == 8:
            return rstr()
        if t == 9:
            et, n = rd("<I"), rd("<Q")
            if n > MAX_ARR or et == 9:
                raise ValueError(f"an array of {n} elements of type {et}")
            vals = [value(et, keep) for _ in range(n)]
            return vals if keep else {"array_len": n, "type": et}
        raise ValueError(f"unknown GGUF value type {t}")

    if f.read(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version, n_t, n_kv = rd("<I"), rd("<Q"), rd("<Q")
    if n_kv > MAX_KV or n_t > MAX_TENSORS:
        raise ValueError(f"{n_kv} keys, {n_t} tensors")
    kv: Dict[str, Any] = {}
    for _ in range(n_kv):
        k = rstr()
        kv[k] = value(rd("<I"), k in keep_array)
    tensors = []
    for _ in range(n_t):
        name, nd = rstr(), rd("<I")
        if nd > 8:
            raise ValueError(f"{name}: {nd} dimensions")
        dims = [rd("<Q") for _ in range(nd)]
        tensors.append({"name": name, "dims": dims, "type": GGML_TYPES.get(rd("<I"), "other"), "offset": rd("<Q")})
    return {"version": version, "kv": kv, "tensors": tensors}


def cmd_meta(a: argparse.Namespace) -> None:
    with open(a.gguf, "rb") as f:
        h = read_gguf_header(f)
    toks = h["kv"].pop("tokenizer.ggml.tokens")
    hf = json.loads(Path(a.vocab_json).read_text())
    seqs = json.loads(Path(a.seqs).read_text())["sequences"]
    used = sorted({i for n in TASKS for i in seqs[n]["ids"]})
    inv = {v: k for k, v in hf.items()}
    mism = [i for i in used if i not in inv or i >= len(toks) or toks[i] != inv[i]]
    added = json.loads(Path(a.vocab_json).with_name("tokenizer.json").read_text()).get("added_tokens", [])
    added_ids = {t["id"]: t["content"] for t in added}
    mism = [i for i in mism if not (i in added_ids and i < len(toks) and toks[i] == added_ids[i])]
    types: Dict[str, int] = {}
    for t in h["tensors"]:
        types[t["type"]] = types.get(t["type"], 0) + 1
    kv = {k: v for k, v in h["kv"].items() if not isinstance(v, (dict, list)) or k == "general.architecture"}
    out = {"file": Path(a.gguf).name, "bytes": os.path.getsize(a.gguf), "version": h["version"],
           "architecture": kv.get("general.architecture"), "n_tokens_vocab": len(toks), "tensors": len(h["tensors"]),
           "tensor_types": types, "head_type": next((t["type"] for t in h["tensors"] if t["name"] == "output.weight"), None),
           "ids_used": len(used), "ids_used_mismatched": mism[:20], "n_mismatched": len(mism),
           "metadata": {k: v for k, v in kv.items() if k.startswith(("general.", "qwen", "tokenizer.ggml.model",
                                                                       "tokenizer.ggml.pre", "general.file_type"))
                        and k not in ("general.name",)}}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


# ---- the server's prompt batching (pure) -----------------------------------------------------------------------------
def server_batches(n: int, n_batch: int = N_BATCH, n_ubatch: int = N_UBATCH) -> List[int]:
    """The batch sizes the server cuts an n-token prompt piece into (update_slots, context checkpoints on: a hybrid
    model's recurrent state cannot be rolled back): a batch ends at n_batch tokens, or when the tokens left equal
    min(n_batch, n_ubatch + 4) or min(n_batch, 4). The breaks at user-message starts need the chat spans, which a
    stored token stream does not carry: not modelled (a batch boundary only, so the reassociation tier)."""
    offs = {min(n_batch, n_ubatch + 4), min(n_batch, 4)}
    out, cur, done = [], 0, 0
    while done < n:
        cur += 1
        done += 1
        if cur == n_batch or done == n or (n - done) in offs:
            out.append(cur)
            cur = 0
    return out


def client_lines(ids: Sequence[int], cmds: Sequence[Tuple[str, int, int]]) -> List[str]:
    """The serve schedule's (command, first, end) list (q35_levelb_native.schedule) -> tf_llama's command lines:
    a P piece as the server's batches (only the last writes its row), an S run as one-token decodes."""
    lines = ["R"]
    for c, s, e in cmds:
        if c == "P":
            at = s
            sizes = server_batches(e - s)
            for k, n in enumerate(sizes):
                lines.append(("B1 " if k == len(sizes) - 1 else "B0 ") + " ".join(map(str, ids[at:at + n])))
                at += n
            assert at == e
        else:
            assert c == "S"
            lines.append("S " + " ".join(map(str, ids[s:e])))
    return lines


def lines_rows(lines: Sequence[str]) -> int:
    return sum(1 if ln.startswith("B1") else len(ln.split()) - 1 if ln.startswith("S") else 0 for ln in lines)


def truncate(task: Dict[str, List[int]], n: int) -> Dict[str, List[int]]:
    """A task cut just after its n-th output token (the dry run; the first tokens of a task are the shared prefix,
    which has none): a token's logits depend only on earlier tokens."""
    k = [i for i, p in enumerate(task["part"]) if p == OUTPUT][:n]
    end = k[-1] + 1 if len(k) == n else len(task["ids"])
    return {"ids": task["ids"][:end], "part": task["part"][:end]}


# ---- the GPU run -----------------------------------------------------------------------------------------------------
def _lb() -> Any:
    sys.path[:0] = [str(P11), str(SENS), str(ROOT / "tests"), str(ROOT / "tools"), str(ROOT)]
    import q35_levelb_native as LB
    return LB


def cmd_run(a: argparse.Namespace) -> None:
    LB = _lb()
    import q35_real as R
    assert os.environ.get("CARTHAGE_GPU_LOCK_HELD"), "run under tools/measuring_lock.py"
    assert R.available_gib() >= 19, f"{R.available_gib():.1f} GiB available, 19 needed"
    assert shutil.disk_usage(a.scratch).free >= 20e9, "under 20 GB free for the logits"
    tasks = LB.load_tasks(TASKS)
    lines: List[str] = []
    index: List[Dict[str, Any]] = []
    at = 0
    for name in a.tasks.split(","):
        t = truncate(tasks[name], a.limit_outputs) if a.limit_outputs else tasks[name]
        cmds, rows = LB.schedule(t["part"], "serve")
        ls = client_lines(t["ids"], cmds)
        assert lines_rows(ls) == len(rows)
        lines += ls
        index.append({"task": name, "mode": "serve", "first_row": at, "rows": len(rows), "commands": len(ls) - 1,
                      "batches": sum(ln[0] == "B" for ln in ls), "prefill_rows": sum(e - s for c, s, e in cmds if c == "P"),
                      "tokens": len(t["ids"])})
        at += len(rows)
    out = a.scratch / f"gguf_{a.tag}.f32"
    rec: Dict[str, Any] = {"tag": a.tag, "runs": index, "rows": at, "gguf": GGUF.name, "server_args": SERVER_ARGS,
                           "limit_outputs": a.limit_outputs, "host_before": R.host(), "smi_before": R.smi()}
    err = open(a.scratch / f"gguf_{a.tag}.stderr", "w")
    t0 = time.perf_counter()
    p = subprocess.Popen([str(a.client), str(out), "-m", str(GGUF), *SERVER_ARGS], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=err, text=True)
    killer = threading.Timer(a.timeout, p.kill)
    killer.start()
    assert p.stdout is not None and p.stdin is not None
    got: List[Dict[str, Any]] = []
    peak = {"smi_mib": 0}

    def feed() -> None:
        assert p.stdin is not None
        try:
            p.stdin.write("\n".join(lines) + "\n")
            p.stdin.close()
        except BrokenPipeError:
            pass
    t_ready = None
    try:
        for ln in p.stdout:
            if ln.startswith("READY"):
                t_ready = time.perf_counter()
                rec.update({"ready_seconds": round(t_ready - t0, 1), "context": json.loads(ln[5:]),
                            "status_ready_gib": R.status(p.pid), "smi_ready": R.smi(), "host_ready": R.host()})
                threading.Thread(target=feed, daemon=True).start()
            elif ln.startswith("{"):
                got.append(json.loads(ln))
                if len(got) % 20 == 0:
                    peak["smi_mib"] = max(peak["smi_mib"], R.smi()["used_mib"])
                if len(got) % 100 == 0 or len(got) == len(lines):
                    print(f"{len(got)}/{len(lines)} commands, {time.perf_counter() - t0:.0f} s, load "
                          f"{os.getloadavg()[0]:.1f}", flush=True)
    finally:
        killer.cancel()
    _, rc, ru = os.wait4(p.pid, 0)
    rec.update({"returncode": rc, "seconds": round(time.perf_counter() - t0, 1),
                "scoring_seconds_after_ready": round(time.perf_counter() - t_ready, 1) if t_ready else None,
                "peak_rss_gib": round(ru.ru_maxrss / 2**20, 3), "smi_peak_sampled_mib": peak["smi_mib"],
                "commands_answered": len(got), "rows_written": sum(g["rows"] for g in got),
                "file_bytes": out.stat().st_size if out.exists() else 0, "host_after": R.host()})
    (a.scratch / f"gguf_{a.tag}.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "runs"}, indent=1))
    assert rc == 0 and rec["rows_written"] == at and len(got) == len(lines), "the client did not answer every command"
    assert rec["file_bytes"] == at * rec["context"]["n_vocab"] * 4


# ---- scoring ---------------------------------------------------------------------------------------------------------
class W4Ref:
    """Level B's reference: the fp32 oracle over the cbin's dequantised weights, its head (q35_levelb_native)."""
    name = "w4"

    def __init__(self, LB: Any, hidden: Path = W4_HIDDEN) -> None:
        import q35_real as R
        import numpy as np
        self.LB, self.np = LB, np
        self.hid = np.load(hidden)
        self.eng = R.make_oracle(8)
        self.vocab = self.eng.ckpt.c.config["vocab"]

    def rows(self, task: str, pos: Any) -> Any:
        import torch
        return torch.from_numpy(self.hid[task])[pos]

    def head(self, h: Any) -> Any:
        return self.LB.oracle_head(self.eng, h)


class Bf16Ref:
    """S3's held-out reference: the fp32 FloatOracle over the bf16 safetensors; its final hidden states as a list
    [prefix, then each held-out task's rows past the prefix] (q35_s2.Study.run_pass); the head as q35_s2.Study.score."""
    name = "bf16"

    def __init__(self, prefix_len: int, ref: Path = BF16_REF, model_dir: Path = BF16_DIR) -> None:
        import torch
        import runtime.engine as E
        self.E, self.P = E, prefix_len
        xs = torch.load(ref, weights_only=True)
        assert len(xs) == 1 + len(TASKS) and xs[0].shape[0] == prefix_len, [tuple(x.shape) for x in xs]
        self.prefix, self.rest = xs[0], dict(zip(TASKS, xs[1:], strict=True))
        self.eng = E.FloatOracle(str(model_dir), dtype=torch.float32, device="cpu", ram_budget_mb=1, max_len=8)
        self.gain = self.eng._t(-1, "model.norm.weight", True)
        self.W = self.eng.ckpt.get("lm_head.weight").float()
        self.vocab = self.W.shape[0]

    def rows(self, task: str, pos: Any) -> Any:
        import torch
        if getattr(self, "_task", None) != task:
            self._task, self._full = task, torch.cat([self.prefix, self.rest[task]])
        full = self._full
        assert int(pos.max()) < full.shape[0]
        return full[pos]

    def head(self, h: Any) -> Any:
        return self.E.rms_norm_ref(h, self.gain, self.eng.cfg.eps) @ self.W.T


def score_runs(LB: Any, runs: Sequence[Dict[str, Any]], tasks: Dict[str, Dict[str, List[int]]], ref: Any,
               got_rows: Callable[[Dict[str, Any], int, int, Any], Any]) -> List[Dict[str, Any]]:
    """Per run: the per-token arrays of q35_levelb_native.score_rows over the run's rows, chunk by chunk as
    q35_levelb_native.cmd_score does. got_rows(run, first, count, pos) -> the source's [count, vocab] logits."""
    import numpy as np
    import torch
    import q35_s2
    out = []
    with torch.no_grad():
        for r in runs:
            t = tasks[r["task"]]
            _, rows = LB.schedule(t["part"], r["mode"])
            assert len(rows) == r["rows"], (r["task"], len(rows), r["rows"])
            pos = np.array(rows)
            gold = torch.tensor(t["ids"])[pos + 1]
            parts: Dict[str, List[Any]] = {}
            for c0 in range(0, len(rows), q35_s2.SCORE_CHUNK):
                p = pos[c0:c0 + q35_s2.SCORE_CHUNK]
                got = got_rows(r, c0, len(p), p)
                assert bool(torch.isfinite(got).all()), "a non-finite logit"
                for k, v in LB.score_rows(ref.head(ref.rows(r["task"], torch.from_numpy(p))), got,
                                          gold[c0:c0 + len(p)]).items():
                    parts.setdefault(k, []).append(v)
            tok = {k: np.concatenate(v) for k, v in parts.items()}
            tok["pos"], tok["cat"] = pos + 1, np.array(t["part"])[pos + 1]
            out.append(tok)
    return out


def output_summary(LB: Any, runs: Sequence[Dict[str, Any]], per_run: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The serve runs' output tokens -> q35_levelb_native.summarise and classes (its record's `serve` block)."""
    import numpy as np
    sel = [(r, tok) for r, tok in zip(runs, per_run, strict=True) if r["mode"] == "serve"]
    names = [r["task"] for r, _ in sel]
    outs = [{k: v[tok["cat"] == OUTPUT] for k, v in tok.items()} for _, tok in sel]
    pooled = {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
    task = np.concatenate([np.full(o["nll"].size, i) for i, o in enumerate(outs)])
    return {"output": LB.summarise(pooled, task, names), "output_classes": LB.classes(pooled)}


def logits_reader(path: Path, vocab: int, first_rows: Dict[Tuple[str, str], int]) -> Callable[..., Any]:
    import numpy as np
    import torch
    m = np.memmap(path, np.float32, "r").reshape(-1, vocab)

    def got(r: Dict[str, Any], c0: int, n: int, _pos: Any) -> Any:
        a = first_rows[(r["task"], r["mode"])] + c0
        return torch.from_numpy(np.array(m[a:a + n]))
    return got


def cmd_score(a: argparse.Namespace) -> None:
    import numpy as np
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    LB = _lb()
    import torch
    torch.set_num_threads(a.threads)
    t0 = time.perf_counter()
    tasks = LB.load_tasks(TASKS)
    P = json.loads(LB.SEQS.read_text())["sequences"][TASKS[0]]["prefix_tokens"]
    ref = W4Ref(LB) if a.ref == "w4" else Bf16Ref(P)
    if a.source == "native":
        rec = json.loads((NATIVE_DIR / "levelb_native_levers.json").read_text())
        runs = [r for r in rec["runs"] if r["mode"] == "serve"]
        got = logits_reader(NATIVE_DIR / "levelb_native_levers.f32", ref.vocab,
                            {(r["task"], r["mode"]): r["first_row"] for r in rec["runs"]})
    elif a.source == "gguf":
        rec = json.loads((a.scratch / f"gguf_{a.tag}.json").read_text())
        assert rec["context"]["n_vocab"] == ref.vocab, (rec["context"]["n_vocab"], ref.vocab)
        runs = rec["runs"]
        tasks = {n: truncate(t, rec["limit_outputs"]) if rec["limit_outputs"] else t for n, t in tasks.items()}
        got = logits_reader(a.scratch / f"gguf_{a.tag}.f32", ref.vocab,
                            {(r["task"], r["mode"]): r["first_row"] for r in runs})
    else:
        assert a.source == "w4oracle" and a.ref == "bf16"
        w4 = W4Ref(LB)
        runs = [{"task": n, "mode": "serve", "rows": len(LB.schedule(tasks[n]["part"], "serve")[1])} for n in TASKS]

        def got(r: Dict[str, Any], c0: int, n: int, pos: Any) -> Any:
            return w4.head(w4.rows(r["task"], torch.from_numpy(pos)))
    per_run = score_runs(LB, runs, tasks, ref, got)
    tag = f"{a.source}_vs_{a.ref}" + ("" if a.tag == "full" else f"_{a.tag}")
    np.savez(a.scratch / f"tokens_{tag}.npz",
             **{f"{r['task']}.{k}": v for r, tok in zip(runs, per_run, strict=True) for k, v in tok.items()})
    out = output_summary(LB, runs, per_run)
    out.update({"source": a.source, "ref": a.ref, "rows": int(sum(r["rows"] for r in runs)),
                "scoring_seconds": round(time.perf_counter() - t0, 1), "threads": a.threads})
    (a.scratch / f"score_{tag}.json").write_text(LB.dumps(out) + "\n")
    print(json.dumps({k: v for k, v in out.get("output", {}).items() if k != "tasks"}, indent=1))
    print(json.dumps(out.get("output", {}).get("tasks"), indent=1), out["scoring_seconds"])


# ---- the record ------------------------------------------------------------------------------------------------------
def paired(LB: Any, a_tok: Any, b_tok: Any) -> Dict[str, Any]:
    """Per output token, source a's delta-NLL minus source b's against the same reference, clustered by task."""
    import numpy as np
    import q35_s2
    d, kl, task = [], [], []
    for t, n in enumerate(TASKS):
        ca, cb = a_tok[f"{n}.cat"] == OUTPUT, b_tok[f"{n}.cat"] == OUTPUT
        assert np.array_equal(a_tok[f"{n}.pos"][ca], b_tok[f"{n}.pos"][cb])
        assert np.array_equal(a_tok[f"{n}.nll_ref"][ca], b_tok[f"{n}.nll_ref"][cb])
        d.append((a_tok[f"{n}.nll"] - a_tok[f"{n}.nll_ref"])[ca] - (b_tok[f"{n}.nll"] - b_tok[f"{n}.nll_ref"])[cb])
        kl.append(a_tok[f"{n}.kl"][ca] - b_tok[f"{n}.kl"][cb])
        task.append(np.full(int(ca.sum()), t))
    st = q35_s2.cluster_stats(np.concatenate(d), np.concatenate(kl), np.concatenate(task), list(TASKS))
    st["kl_difference_pooled"] = st.pop("kl_pooled")
    st.pop("kl_task_means")
    return st


def cmd_report(a: argparse.Namespace) -> None:
    import numpy as np
    LB = _lb()
    s = {}
    for f in sorted(a.scratch.glob("score_*_vs_*.json")):
        if f.stem.count("_") == 3:
            s[f.stem[len("score_"):]] = json.loads(f.read_text())
    keep = ("n", "pooled", "ci95_t", "ci95_boot_pooled", "mean_of_tasks", "kl_pooled", "top1_agreement", "ref_nll")
    table = {k: {**{x: v["output"][x] for x in keep}, "tasks": v["output"]["tasks"]} for k, v in s.items()}
    tok = {k: np.load(a.scratch / f"tokens_{k}.npz") for k in s}
    pairs = {}
    for ref in ("bf16", "w4"):
        if f"gguf_vs_{ref}" in tok and f"native_vs_{ref}" in tok:
            pairs[f"gguf_minus_native_vs_{ref}"] = paired(LB, tok[f"gguf_vs_{ref}"], tok[f"native_vs_{ref}"])
    if "w4oracle_vs_bf16" in tok and "native_vs_bf16" in tok:
        pairs["native_minus_w4oracle_vs_bf16"] = paired(LB, tok["native_vs_bf16"], tok["w4oracle_vs_bf16"])
    run = json.loads((a.scratch / "gguf_full.json").read_text()) if (a.scratch / "gguf_full.json").exists() else {}
    proof = json.loads((a.scratch / "reproduce.json").read_text()) if (a.scratch / "reproduce.json").exists() else None
    meta = json.loads((a.scratch / "gguf_meta.json").read_text()) if (a.scratch / "gguf_meta.json").exists() else None
    out = {
        "what": "N5 G631: llama.cpp's KAT GGUF (Q4_K_M, the 26/32 row's file and flags) and native Carthage, each "
                "teacher-forced in Level B's serve schedule on the five held-out tasks, against the bf16 model's fp32 "
                "oracle and against Level B's W4 oracle; delta-NLL of the next token on the 7,766 output tokens, nats",
        "label": "every figure is [measured] unless its key says prediction",
        "prediction": PREDICTION, "references": {
            "bf16": "fp32 FloatOracle over the bf16 safetensors: S3's held-out reference final hidden states",
            "w4": "fp32 oracle over kat-dev.cbin's dequantised weights: Level B's reference (G544, G614)"},
        "sources": {"native": "G614's gate run (levelb_native_levers.f32: build/carthage-native tfdump, serve)",
                    "gguf": f"{GGUF.name} through tf_llama (libllama 5a4afd8), flags {' '.join(SERVER_ARGS)}",
                    "w4oracle": "the W4 oracle's own head on its hidden states: the cbin format without kernels"},
        "scorer_proof": proof, "gguf_meta": meta,
        "gguf_run": {k: run[k] for k in ("context", "ready_seconds", "seconds", "peak_rss_gib", "smi_peak_sampled_mib",
                                          "rows", "status_ready_gib", "host_before", "host_after") if k in run},
        "table": table, "paired": pairs}
    (HERE / "q35_gguf_levelb.json").write_text(LB.dumps(out) + "\n")
    print(json.dumps({k: {x: v[x] for x in ("pooled", "ci95_t", "kl_pooled", "top1_agreement")} for k, v in table.items()}, indent=1))
    print(json.dumps({k: {x: v[x] for x in ("pooled", "ci95_t", "ci95_boot_pooled")} for k, v in pairs.items()}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("cmd", choices=("meta", "run", "score", "report"))
    ap.add_argument("--scratch", type=Path, default=Path("/var/tmp/kat_gguf_levelb"))
    ap.add_argument("--tag", default="full")
    ap.add_argument("--gguf", default=str(GGUF))
    ap.add_argument("--vocab-json", default=str(BF16_DIR / "vocab.json"))
    ap.add_argument("--seqs", default=str(HERE.parent / "route/seqs10.json"))
    ap.add_argument("--out", default="/var/tmp/kat_gguf_levelb/gguf_meta.json")
    ap.add_argument("--client", type=Path, default=Path("/var/tmp/kat_gguf_levelb/tf_llama"))
    ap.add_argument("--limit-outputs", type=int, default=0, help="run: each task up to its N-th output token (dry)")
    ap.add_argument("--tasks", default=",".join(TASKS), help="run: the tasks")
    ap.add_argument("--timeout", type=float, default=2700)
    ap.add_argument("--source", choices=("native", "gguf", "w4oracle"))
    ap.add_argument("--ref", choices=("w4", "bf16"))
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    if a.cmd != "meta":
        a.scratch.mkdir(parents=True, exist_ok=True)
    {"meta": cmd_meta, "run": cmd_run, "score": cmd_score, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
