"""vLLM adapter (0.6.x and current): engine-level add_request / step loop, so every token's host arrival is observed.

config keys: enforce_eager (bool), gpu_memory_utilization, attention_backend (None = default), cpu_offload_gb,
max_model_len (1024), max_num_seqs (16), quantization (None = from the checkpoint), dtype ("float16").

Copied 2026-10-26 verbatim from the historical tree's bench/phase3/adapter_vllm.py (/home/anarchy/Dev/gpu @ deea3db).
"""
import os
import time


class Adapter:
    def __init__(self, model, cfg):
        if cfg.get("attention_backend"):
            os.environ["VLLM_ATTENTION_BACKEND"] = cfg["attention_backend"]
        # vllm lives in the opponent's own environment (third_party/vllm-*), not in this checker's
        import vllm  # pyright: ignore[reportMissingImports]
        from vllm import LLM, SamplingParams  # pyright: ignore[reportMissingImports]
        self.vllm, self.SP = vllm, SamplingParams
        kw = dict(model=model, dtype=cfg.get("dtype", "float16"), enforce_eager=cfg.get("enforce_eager", False),
                  gpu_memory_utilization=cfg.get("gpu_memory_utilization", 0.80),
                  max_model_len=cfg.get("max_model_len", 1024), max_num_seqs=cfg.get("max_num_seqs", 16),
                  enable_prefix_caching=False, seed=0, trust_remote_code=False)
        if cfg.get("cpu_offload_gb"):
            kw["cpu_offload_gb"] = cfg["cpu_offload_gb"]
        if cfg.get("quantization"):
            kw["quantization"] = cfg["quantization"]
        self.llm = LLM(**kw)
        self.eng = self.llm.llm_engine
        self.cfg_score = cfg.get("score", True)
        self.n = 0

    def info(self):
        import torch
        return {"engine": "vllm", "version": self.vllm.__version__, "torch": torch.__version__,
                "backend": os.environ.get("VLLM_ATTENTION_BACKEND")}

    def _prompt(self, ids):
        return {"prompt_token_ids": list(ids)}

    def _params(self, n, **kw):
        return self.SP(temperature=0.0, max_tokens=n, min_tokens=n, ignore_eos=True, detokenize=False, **kw)

    def _run(self, prompts, n, **kw):
        """Submit all prompts at once; step until done. Returns per-request token times, tokens, final outputs."""
        rids = []
        t0 = time.perf_counter()
        for p in prompts:
            self.n += 1
            rid = f"r{self.n}"
            self.eng.add_request(rid, self._prompt(p), self._params(n, **kw))
            rids.append(rid)
        times = {r: [] for r in rids}
        seen = {r: 0 for r in rids}
        final = {}
        while self.eng.has_unfinished_requests():
            outs = self.eng.step()
            now = time.perf_counter() - t0
            for o in outs:
                k = len(o.outputs[0].token_ids)
                times[o.request_id] += [now] * (k - seen[o.request_id])
                seen[o.request_id] = k
                if o.finished:
                    final[o.request_id] = o
        return [times[r] for r in rids], [list(final[r].outputs[0].token_ids) for r in rids], [final[r] for r in rids]

    def gen(self, ids, n):
        t, toks, _ = self._run([ids], n)
        return t[0], toks[0]

    def batch(self, prompts, n):
        t, toks, _ = self._run(prompts, n)
        return t, toks

    def score(self, ids):
        if self.cfg_score is False:  # SCORE infeasible under the cap for this cell: gate GEN-only (A3)
            return None
        _, _, out = self._run([ids], 1, prompt_logprobs=1)
        pl = out[0].prompt_logprobs  # [None, {id: Logprob}, ...]
        lp, am = [], []
        for pos in range(1, len(ids)):
            d = pl[pos]
            lp.append(d[ids[pos]].logprob)
            am.append(max(d.items(), key=lambda kv: kv[1].logprob)[0])  # top-1 of the prediction for pos
        return {"logprob": lp, "argmax": am}

    def consumed(self, ids):
        _, _, out = self._run([ids], 1)
        return len(out[0].prompt_token_ids)

    def close(self):
        pass
