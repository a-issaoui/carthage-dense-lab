"""Baseline engine registry: interpreter, adapter, artifact, fixed config.

Adapted 2026-10-26 from the historical tree's bench/phase3/engines.py (/home/anarchy/Dev/gpu @ deea3db). Current
builds live in third_party/ (gitignored); the historical installs under /home/anarchy/engines are run read-only as
the dated rows they were in Phase 3. Each GGUF quantisation is a separate engine id so every row names its artifact.
"""
import sys

from common import ROOT, THIRD

sys.path.insert(0, str(ROOT))
from runtime.production_config import (QWEN3_06B_ACCEPTED_ENV, QWEN3_06B_QUALITY_ARTIFACT,  # noqa: E402
                                       QWEN3_06B_RECOMMENDED_ENV)

OLD = "/home/anarchy/engines"
HF = str(ROOT / "models/hf/Qwen3-0.6B")  # vLLM: the original checkpoint (bf16 weights), served in fp16 on sm_75
CBIN = str(ROOT / "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin")
CBIN_DOWN6 = str(ROOT / "models/cbin" / QWEN3_06B_QUALITY_ARTIFACT)  # the quality option: W6 down projections
GGUF = {
    "q4km": "/models/carthage-archive/gguf/Qwen3-0.6B-Q4_K_M.gguf",  # Qwen's official file (Phase 3's artifact)
    "q5km": "/models/gpu/gguf/Qwen3-0.6B-Q5_K_M.gguf",
    "q8_0": str(THIRD / "models/Qwen3-0.6B-Q8_0.gguf"),          # converted here: convert_hf_to_gguf --outtype q8_0
}
LLAMA_NEW = str(THIRD / "llama.cpp/build/bin")
LLAMA_OLD = OLD + "/llama.cpp/build/bin"
# N5 G181: llama.cpp's frozen tuned config (campaign.sh LLAMA, tuning pass t0: t1 / t3 within 0.2%, fa off -13%), the
# default of every full-offload llama.cpp entry, so a run given '{}' times the tuned opponent, not the adapter's fa off
LLAMA_TUNED = {"fa": "on", "ub": 256, "threads": 6}
PY = "/usr/bin/python3"

ENGINES = {
    # id: python interpreter, adapter, model path, fixed config
    "carthage": (PY, "carthage", CBIN, {"env": dict(QWEN3_06B_RECOMMENDED_ENV)}),
    "carthage-down6": (PY, "carthage", CBIN_DOWN6, {"env": dict(QWEN3_06B_ACCEPTED_ENV)}),  # its configured flags (FP16 cache)
    "vllm": (str(THIRD / "vllm-0.32/bin/python"), "vllm", HF, {"dtype": "float16"}),
    "vllm-0.30": (OLD + "/vllm/bin/python", "vllm", HF, {"dtype": "float16"}),
}
# the 2026-10-19 W5 / W6 recipes (historical r52d finalists, never through the full gates here): standard fusion flags,
# which fall back per tensor where a format has no fused kernel
for r in ("all5h6", "all6h6", "v6d6k6h6"):
    ENGINES[f"carthage-{r}"] = (PY, "carthage", str(ROOT / f"models/cbin/qwen3-0.6b-r52d-{r}.cbin"),
                                {"env": dict(QWEN3_06B_ACCEPTED_ENV)})
# Q2 Q8_0-class candidate (2026-10-27): every linear and the head W8 g128 symmetric, Hadamard-rotated, round to nearest
ENGINES["carthage-w8"] = (PY, "carthage", str(ROOT / "models/cbin/qwen3-0.6b-w8g128-had.cbin"),
                          {"env": dict(QWEN3_06B_ACCEPTED_ENV)})
# the same with layer 2's down projection (the attention-sink token's massive activation) GPTQ-calibrated at W8
# (tools/patch_w8_cbin.py --only layers.2.down; same bytes)
ENGINES["carthage-w8g"] = (PY, "carthage", str(ROOT / "models/cbin/qwen3-0.6b-w8g128-had-gptq2d.cbin"),
                           {"env": dict(QWEN3_06B_ACCEPTED_ENV)})
# and the tied head / embedding table GPTQ-calibrated at W8 too (--only layers.2.down,lm_head)
ENGINES["carthage-w8gh"] = (PY, "carthage", str(ROOT / "models/cbin/qwen3-0.6b-w8g128-had-gptq2dh.cbin"),
                            {"env": dict(QWEN3_06B_ACCEPTED_ENV)})
# Q2 C4-class candidate (preregistered: GATES amendment 2026-10-28): every layer linear W5 g64 act-order + MSE GPTQ, the
# default artifact's production W4 g256 head and W8 lookup table kept byte for byte (tools/make_hb_cbin.py)
ENGINES["carthage-c4a5"] = (PY, "carthage", str(ROOT / "models/cbin/qwen3-0.6b-c4a5.cbin"),
                            {"env": dict(QWEN3_06B_ACCEPTED_ENV)})
# the same artifacts and flags through the C library (adapter_carthage_lib): the sampled-decode cell (w1s), which the
# greedy-only session cannot run; w1 through both adapters checks that the two timing paths agree
for e in ("carthage", "carthage-c4a5", "carthage-all6h6"):
    ENGINES[e + "-lib"] = (PY, "carthage_lib") + ENGINES[e][2:]
# ROADMAP M0 (GATES amendment 2026-10-28b, preregistered): Qwen2.5-1.5B / 3B, GPTQ + Hadamard W4 g64, V W8, GPTQ W4
# head, the engine's default flags; against Qwen's official Q4_K_M files. Engine ids carry the model (cells qwen2.5-*)
for m in ("1.5b", "3b"):
    ENGINES[f"carthage-m0-q25-{m}"] = (PY, "carthage", str(ROOT / f"models/cbin/qwen2.5-{m}-m0.cbin"), {"env": {}})
    # M0b (amendment 2026-10-28c): M0's body, the tied head and lookup as one W8 table
    ENGINES[f"carthage-m0h8-q25-{m}"] = (PY, "carthage", str(ROOT / f"models/cbin/qwen2.5-{m}-m0h8.cbin"), {"env": {}})
    g = f"/models/carthage-archive/gguf/qwen2.5-{m}-instruct-q4_k_m.gguf"
    ENGINES[f"llamacpp-q4km-q25-{m}"] = (PY, "llamacpp", g, {"bin": LLAMA_NEW, "gguf": g, **LLAMA_TUNED})
# X5 L1 (research/x5/PLAN.md): Qwen2.5-7B on GPU + CPU. Carthage BPTS at the historical served config (results/step5/
# config_of_record.json of the read-only historical tree: K3, low-plane cache 240 MB, tau 0.4, OpenMP 10 active);
# llama.cpp with partial offload at its frozen tuned config there (fa on, ngl 20, threads 6; cell qwen2.5-7b)
# N5 G204 Stage 2 (2026-11-10): the served file is the requantized one (act-order + MSE body, GPTQ head, G215) by the
# frozen serve rule (queue 58, GSM8K C paired vs the previous file +0.2 [-2.8, +3.2]); runs before that date under this
# name used qwen2.5-7b-bpts-gptq-had.cbin (each run.json records the artifact sha256)
ENGINES["carthage-bpts-q25-7b"] = (PY, "bpts", str(ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin"),
                                   {"K": 3, "env": {"CARTHAGE_LO_CACHE_MB": 240, "CARTHAGE_DRAFT_TAU": 0.4,
                                                    "OMP_WAIT_POLICY": "ACTIVE", "OMP_NUM_THREADS": "10"}})
# the R1 candidate's name (queues 56-58), the same file
ENGINES["carthage-bpts-r1gh-q25-7b"] = (PY, "bpts", ENGINES["carthage-bpts-q25-7b"][2], {**ENGINES["carthage-bpts-q25-7b"][3]})
# the rollback: the previously served file at the same config
ENGINES["carthage-bpts-s0-q25-7b"] = (PY, "bpts", str(ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin"),
                                      {**ENGINES["carthage-bpts-q25-7b"][3]})
ENGINES["carthage-bpts-k0-q25-7b"] = (PY, "bpts", ENGINES["carthage-bpts-q25-7b"][2],
                                      {"K": 0, "env": {"CARTHAGE_LO_CACHE_MB": 240, "OMP_WAIT_POLICY": "ACTIVE",
                                                       "OMP_NUM_THREADS": "10"}})
_g7 = "/models/carthage-archive/gguf/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
ENGINES["llamacpp-q4km-q25-7b"] = (PY, "llamacpp", _g7, {"bin": LLAMA_NEW, "gguf": _g7, "fa": "on", "ngl": 20,
                                                         "threads": 6})
for q, path in GGUF.items():
    ENGINES[f"llamacpp-{q}"] = (PY, "llamacpp", path, {"bin": LLAMA_NEW, "gguf": path, **LLAMA_TUNED})
    ENGINES[f"llamacpp-oct02-{q}"] = (PY, "llamacpp", path, {"bin": LLAMA_OLD, "gguf": path, **LLAMA_TUNED})
