# Baseline comparison: Carthage vs llama.cpp and vLLM (Qwen3-0.6B, GTX 1650)

Head-to-head speed and quality on the same card, same model, same token ids. The protocol is the historical tree's
Phase 3 protocol (`/home/anarchy/Dev/gpu/docs/phase3/PROTOCOL.md`, rev 3, at commit `deea3db`), copied here with its
harness; nothing in that tree is modified or imported at run time.

## What was copied, and what changed

| File here | From `/home/anarchy/Dev/gpu` | Change |
| --- | --- | --- |
| `common.py` | `bench/phase3/common.py` | repository paths; Qwen3-0.6B only; LONG passages (2,048 / 4,096 tokens) |
| `driver.py` | `bench/phase3/driver.py` | `wlong:N` and `gsm8k:FILE` workloads; the adapter is closed on any exit |
| `adapter_{carthage,llamacpp,vllm}.py` | `bench/phase3/adapter_*.py` | none, except `tokens()` in the llama.cpp adapter (non-streamed GSM8K generation) |
| `run.py` | `bench/phase3/run.py` | paths; the engine's context limit set from the workload; Carthage's resolved KV cache recorded |
| `make_reference.py` | `bench/phase3/make_reference.py` | dense path only; `verify` and `long` commands |
| `score_llamacpp.py`, `score_carthage.py`, `ppl_from_score.py`, `smoke_eval.py` | same names | paths; the 3.1 GB llama.cpp logits file goes to the system temp directory |
| `env_guard.py` | `tools/env_guard.py` | none |
| `reports/baselines/reference/qwen3-0.6b/{manifest,reference}.*` | `results/phase3/reference/qwen3-0.6b/` | the LONG passages added |
| `engines.py` | `bench/phase3/engines.py` | the engines and artifacts of this comparison |
| `gsm8k.py`, `analyze.py` | new | GSM8K through every engine; result tables |
| `tier_claims.py` | new | the GATES section 3 tier table (`reports/baselines/tier_claims.json`) |

Guards added after the 2026-10-26 Codex red-team (`reports/redteam/2026-10-26.md`, tests in
`tests/test_baselines_harness.py`): the driver runs in its own session and the whole session is killed after every
run; a GPU process outside that session, or one in `apps.csv` that the watcher never attributed, rejects the row
(`FOREIGN_GPU_PROCESS`); no VRAM samples reject it (`MONITOR_FAIL`); `VRAM_KILL_MB` must be declared and within the
machine cap; a configured context limit below the workload's need is refused; artifact hashes are keyed by inode and
ctime and recorded in perplexity outputs with the scorer's hash; perplexity comes only from an accepted score run, and
an unvalidated one is shown without a band; `make_reference.py verify` also checks the smoke, W2 and long windows.
Every engine passed its smoke run (`runs/*/qwen3-0.6b/smoke/s1`) before its timed rows.
From 2026-10-27 (ROADMAP V1) a Carthage row is refused unless the kernels of `build/carthage-native` and
`build/libcarthage_dense.so` match a gated build in `reports/release/gated.json` (a frozen release, or a candidate
that passed `tools/release_gate.py check`); `BASELINE_UNGATED=1` times it anyway and `run.json` records
`release_gate` with the reason.

The reference was re-verified on this checkout (`make_reference.py verify`): same checkpoint files, same token stream,
perplexity 19.449896 against the stored 19.449894 (max |dNLL| 6.7e-5).

## Protocol in brief

- **Reference:** the original Qwen3-0.6B weights (bf16) computed in fp32 on the CPU with transformers. bf16 itself is
  not run: the GTX 1650 (sm_75) has no bf16 arithmetic, and vLLM refuses bf16 below sm_80. vLLM therefore runs fp16,
  which scores identically to the reference here (smoke gate: NLL x1.000, top-1 1.000).
- **Correctness gate (smoke):** every engine consumes a 256-token prompt exactly and its 32 greedy tokens must stay
  within the reference NLL limit (GEN) or match its NLL / top-1 (SCORE).
- **Perplexity:** WikiText-2 test, 40 chunks of 512 tokens, the second half of each chunk scored (llama-perplexity's
  protocol), on identical token ids for every engine. Quality bands vs the reference: Q1 <= +3%, Q2 <= +8%, Q3 above.
- **Speed:** single user, greedy, EOS ignored, 128 generated tokens, host arrival time of every token id. Warm-ups
  until 60 s have passed and the last three agree within 3%; then 3 timed runs. Cool-down to GPU <= 55 C and CPU <= 70 C
  before each run, one GPU job at a time, the measuring lock, a declared VRAM cap of 3,400 MiB (`VRAM_KILL_MB`).
  - W1: 512-token prompts (3 passages), as Phase 3.
  - wlong: one 2,048 and one 4,096-token prompt (new).
  - W2: closed batches of 4 and 8 users with 128-token prompts (aggregate tok/s).
- **GSM8K:** the pinned 500-problem set C (`data/quality/gsm8k_ext.json`), 4-shot, greedy, 256 tokens, scored by
  `tools/gsm8k_eval.extract`; prompts tokenized once and passed as token ids.
- Each engine runs its best configuration from a short tuning pass (`tune` workload, never reported as a result).

## Engines

| Id | Build | Artifact |
| --- | --- | --- |
| `carthage` | this repository (`build/carthage-native`) | `qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin`, its recommended configuration (KV8V when max_len >= 2048) |
| `llamacpp-{q4km,q5km,q8_0}` | llama.cpp `6050b46` (2026-10-25), built in `third_party/llama.cpp` for sm_75 | Qwen's official Q4_K_M; Q5_K_M; Q8_0 converted here from the same HF checkpoint |
| `llamacpp-oct02-*` | llama.cpp `bed0a85` (2026-10-02), the historical install, run read-only | same GGUF files |
| `vllm` | vLLM 0.32.0, PyTorch 2.13, `third_party/vllm-0.32` | the HF checkpoint in fp16 |
| `vllm-0.30` | vLLM 0.30.0, the historical install, run read-only | same |

## Reproduce

```bash
export VRAM_KILL_MB=3400
cd bench/baselines
python3 run.py ENGINE qwen3-0.6b smoke TAG '{}'            # correctness gate
python3 run.py ENGINE qwen3-0.6b w1 TAG 'CONFIG_JSON' 3     # also wlong:2048, wlong:4096, w2, gsm8k:../../reports/baselines/gsm8k_C_ids.json
python3 score_llamacpp.py ../../third_party/llama.cpp/build/bin GGUF qwen3-0.6b ../../reports/baselines/ppl/NAME.json -ngl 99
python3 score_carthage.py CBIN qwen3-0.6b ../../reports/baselines/ppl/carthage.json KEY=VALUE ...
python3 run.py vllm qwen3-0.6b score TAG '{}' && python3 ppl_from_score.py RUN/driver.jsonl qwen3-0.6b ../../reports/baselines/ppl/vllm.json
python3 gsm8k.py score OUT.json RUN_DIR [RUN_DIR ...]         # --set D for the confirmatory set (gsm8k_d.sh runs it)
python3 tier_claims.py
python3 analyze.py
```

`third_party/` (engines, converted GGUF) is gitignored and machine-local.
