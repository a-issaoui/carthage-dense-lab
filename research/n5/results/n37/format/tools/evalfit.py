"""Candidate KAT weight formats against the bf16 model's fp32 oracle, offline (CPU), on S2's FIT tasks (never the
held-out Level B tasks): S2's Study (worktree copy, so runtime.qlinear / tools.convert_q35 carry the search), its
reference final hidden states reused, a width spec (bits, group[, "s"]) where "s" = the error-minimising search
weighted by the converter's Importance of the calibration file.

    CUDA_VISIBLE_DEVICES= Q35_THREADS=8 nice -n 19 python3 evalfit.py SCRATCH IMPORTANCE.pt ROWS.json [--dry]
"""
import json
import os
import sys
import time
from pathlib import Path

WT = Path("/var/tmp/kat_format/wt")
SENS = WT / "research/n5/results/n35/sens"
sys.path[:0] = [str(SENS), str(WT), str(WT / "tools")]
import q35_s2 as S2  # noqa: E402
import q35_sens as S  # noqa: E402
import torch  # noqa: E402

MODEL = "/models/carthage-archive/models/KAT-Coder-V2.5-Dev"
SEQS = str(WT / "research/n5/results/n35/route/seqs10.json")
S2_SCRATCH = Path("/models/carthage-archive/cbin-kat-dev/s2")


class FStudy(S2.Study):
    def __init__(self, scratch: Path, imp_path: str, sample=None) -> None:  # noqa: ANN001
        super().__init__(SEQS, MODEL, scratch, sample)
        self.imp = self.C.Importance(imp_path)
        Q = self.Q
        E = self.cfg.num_experts

        def qdq(W: torch.Tensor, bits: int, group: int, method=None, name=None, li=None) -> torch.Tensor:  # noqa: ANN001
            N, K = W.shape
            imp = None
            if method == "s":
                if name is None:  # the head (S2's score() passes no name)
                    imp = self.imp.dense("lm_head.weight", K)
                elif name.startswith("mlp.experts."):
                    e, part = int(name.split(".")[2]), name.split(".")[3].split("_")[0]
                    imp = self.imp.expert(li, e, part, K, E)
                else:
                    imp = self.imp.dense(f"model.layers.{li}.{name}", K)
            elif method is not None:
                raise ValueError(method)
            rows = max(1, S.CHUNK // K)
            out = torch.empty(N, K, dtype=torch.float32)
            for n0 in range(0, N, rows):
                qw, sc, off = Q.quantize_weight(W[n0:n0 + rows], bits, group, imp=imp, search=method == "s")
                out[n0:n0 + rows] = Q.dequantize_weight(qw, sc, off, bits, group).t()
            return out
        self.qdq = qdq

    def _one(self, li: int, name: str, sp):  # noqa: ANN001, ANN201
        key = (name, "full", sp)
        if key not in self.qc:
            t0 = time.time()
            W = self._raw(li, name)
            if sp == "id":
                self.qc[key] = W.float().clone()
            else:
                self.qc[key] = self.qdq(W, sp[0], sp[1], sp[2] if len(sp) > 2 else None, name=name, li=li)
            self.quant_s += time.time() - t0
        return self.qc[key]


def main() -> int:
    scratch, imp_path, rows_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    dry = "--dry" in sys.argv
    scratch.mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(rows_path).read_text())
    sample = None
    if dry:  # a slice of the real fit inputs: the path, not the model
        seqs = json.loads(Path(SEQS).read_text())["sequences"]
        P = seqs[S2.FIT[0]]["prefix_tokens"]
        sample = {"prefix": seqs[S2.FIT[0]]["ids"][P - 64:P],
                  "tasks": {n: {"ids": seqs[n]["ids"][P:P + 40], "part": seqs[n]["part"][P:P + 40]} for n in S2.FIT}}
    else:
        ref = scratch / "final___ref__.pt"
        if not ref.exists():
            os.symlink(S2_SCRATCH / "final___ref__.pt", ref)
    st = FStudy(scratch, imp_path, sample)
    base = {c: list(w) for c, w in st.default.items()}
    rows = {n: {"w": {**base, **{c: list(w) for c, w in r.items()}}} for n, r in spec.items()}
    t0 = time.time()
    last = 3 if dry else None
    todo = {n: r for n, r in rows.items() if not st.final_path(n).exists()}
    if todo:
        st.run_pass("E" + ("dry" if dry else ""), todo, dry, last=last)
    if dry:
        print(json.dumps({"dry": "pass ok", "seconds": round(time.time() - t0, 1), "peak_gib": round(S.peak_gib(), 2)}))
        return 0
    scored, timing = st.score(rows, st.load_final)
    out = {"what": "candidate formats against the bf16 fp32 oracle, fit tasks (S2's sample), output tokens",
           "label": "measured", "rows": rows, "timing": timing, "imp": st.imp.record,
           "results": {n: {"output": v["output"], "top1_changed": v["top1_changed"]} for n, v in scored.items()},
           "peak_gib": round(S.peak_gib(), 2)}
    (scratch / "evalfit.json").write_text(json.dumps(out, indent=1) + "\n")
    for n, v in scored.items():
        o = v["output"]
        print(n, f"dnll {o['mean_of_tasks']:.5f} pooled {o['pooled']:.5f} ci {o['ci95_t']} kl {o['kl_pooled']:.5f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
