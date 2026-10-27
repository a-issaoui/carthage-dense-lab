# Q1 error budget: Qwen3-0.6B production artifact (P06)

Artifact `models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin` (Hadamard-rotated; W4 g64 x155, W4 g128 x26
= gate / up of 13 layers, W8 g64 x16 = V of 15 layers and the embedding, W4 g256 GPTQ LM head; int8 activations).

## Method

`tools/cbin_sim.py` runs the artifact's own dequantised weights in a PyTorch emulation of the engine (64-block
Hadamard input rotation, per-token per-64 int8 activation quantisation, the unrotated int8-quantised head input; norms,
RoPE, attention and the residual in fp32) and can put any tensor type back to the fp16 source weights (`--fp`, in
`--layers` only if given). Items: `data/q1-wt2-256x256.llscore` (sha256 `b1b9cb0a40ab5607...`, rebuilt by
`python3 tools/cbin_sim.py items MODEL data/q1-wt2-256x256.llscore` from the committed
`reports/quality/longctx/items_wt2.txt`): 256 WikiText-2 windows, 256 context tokens then 256 scored tokens each,
65,536 scored tokens. All runs: `reports/quality/q1/runs.jsonl` (one JSON line per run).

**Validation** (`cbin_sim.py validate`, the engine's own `llscore` on the same snapshot of the items, per-item token
counts checked): simulator 22.0276, native 22.0299, relative difference -0.010% (limit 0.5%).

## Budget

Reference: every type restored and no activation quantisation, 20.9595. The artifact is 22.0276: **+5.10% perplexity,
49.71 millinats per scored token**. Shares are log(artifact / restored) over that gap, one type restored at a time:

| restored to fp16 | perplexity | millinats / token | share of the gap |
| --- | ---: | ---: | ---: |
| LM head (W4 g256 GPTQ) | 21.7791 | 11.35 | 22.8% |
| down (W4 g64, 28 layers) | 21.7958 | 10.58 | 21.3% |
| up (W4 g64 / g128) | 21.7977 | 10.49 | 21.1% |
| o | 21.9219 | 4.81 | 9.7% |
| k | 21.9221 | 4.80 | 9.7% |
| gate (W4 g64 / g128) | 21.9494 | 3.56 | 7.2% |
| v (W4 x13, W8 x15) | 21.9500 | 3.53 | 7.1% |
| q | 21.9626 | 2.96 | 5.9% |
| activation quantisation | 22.0016 | 1.18 | 2.4% |
| embedding (W8 g64) | 22.0209 | 0.31 | 0.6% |

The single restorations sum to 107.8% of the gap: the parts interact a little (restoring one shrinks what another
costs), so the shares are attributions to within about that overlap, not an exact partition.

The three components named in the ROADMAP:

| component | restored | perplexity | share of the gap |
| --- | --- | ---: | ---: |
| g256 W4 head | `--fp head` | 21.7791 | 22.8% |
| gate / up at g128 (13 layers) | `--fp gate,up --layers 2,3,5,6,7,12,15,19,20,21,22,23,25` | 21.8565 | 15.7% |
| W4 V (13 layers) | `--fp v --layers 1,2,4,5,8,10,12,13,14,21,22,25,26` | 21.9846 | 3.9% |

## Reading

1. Three tensors carry two thirds of the loss: the head (22.8%), down (21.3%) and up (21.1%). Attention projections
   together are about a third; the W8 embedding and the int8 activations are nearly free (3.0% together).
2. The g128 choice for 13 gate / up layers is expensive: those 26 matrices alone cost 15.7%, more than half of what
   all 56 gate and up matrices cost together (28.3% as singles). Reverting them to g64 is the first Q2 candidate,
   priced by its bytes per decode step.
3. The 13 W4 V layers cost 3.9%; V is a small lever either way.
4. down is W4 g64 in every layer and still costs 21.3%: a W5 / W6 down (the existing W6 down option) or better
   calibration targets it directly.
5. The head's 22.8% is the largest single item: it is also the largest matrix in the decode step (S1: 16.7% of
   GPU-busy time at batch 1), so a finer head trades directly against speed.

These deltas are exact for these 65,536 tokens (the simulator is deterministic); how far they generalise beyond this
WikiText-2 slice is not estimated here (per-token log-probabilities were not recorded, so no bootstrap interval).
Q2's tier decisions are measured on the native engine with the preregistered gates, not on this simulator.
