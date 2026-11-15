# MoE expert-cache LRU replay (N5 G428), 2026-11-15, CPU only

Question: the engine's adaptive cache (NE1) holds 45% of picks; arXiv 2608.18261 (abstract only) reports an LRU over
13.4% of Qwen3-30B's experts serving 66% of "requests" [source]. Policy gap or definition?

## Data (recorded traces, Qwen3-Coder-30B-A3B, 48 MoE layers x 128 experts, k = 8)
- `n32/qg/route_adapt.bin` (0.98 MB): 511 decoded tokens, one-row calls only: the trace of the engine's 45% run.
- `n32/qb/route_gen.bin`, `n32/qc/route_py.bin`, `n32/qc/route_cpp.bin` (0.29 / 1.31 / 1.33 MB): 183 / 842 / 850
  generated tokens re-scored by `routedump` in passes of up to 16 rows.
- `n32/qa/route_code.bin` (22.3 MB): 14,280 tokens of repo source in passes of up to 16 rows.
- No trace has true prefill (M > 16) or a one-row call outside qg. The multi-row traces are replayed both as batched
  calls and `--rows-as-tokens` (each row as a decoded token; a row's routing is the same in both).
- Not used: `n32/qq/*` (8-pass batch-width probes).

## Method
`replay.py` (`python3 -P`; numpy lives in the user site, which `-I` drops): global LRU over all 6,144 blocks, and
per-layer LRU with C // 48 per layer, from an empty cache. pick = each of the k picks hit; request = a token's layer
call with all k picks resident. Comparison: the engine's adaptive policy (moe_route_stats.adaptive, margin 1,
half-life 128). Outputs: `qg.json`, `qg_716.json`, `rows_gen.json`, `rows_code.json`, `batched.json`.
C = 823 (13.4%) and 1,021 (16.6%); per-layer gets 816 / 1,008 (17 / 21 per layer).

## Decode hit share [measured] (pick / request, %)
| trace (tokens)        | C    | global LRU  | per-layer LRU | adaptive (pick) |
|-----------------------|------|-------------|---------------|-----------------|
| qg decode (511)       | 716  | 48.2 / 1.9  | 49.8 / 2.7    | 46.4            |
| qg decode (511)       | 823  | 52.8 / 3.7  | 55.4 / 5.0    | 50.0            |
| qg decode (511)       | 1021 | 59.9 / 7.3  | 61.5 / 9.0    | 55.8            |
| qb gen rows (183)     | 823  | 55.6 / 3.0  | 57.7 / 4.1    | 49.1            |
| qc py rows (842)      | 823  | 50.2 / 2.3  | 53.3 / 3.1    | 46.9            |
| qc cpp rows (850)     | 823  | 52.3 / 2.5  | 55.1 / 3.8    | 48.7            |
| qa code rows (14,280) | 823  | 55.5 / 4.3  | 58.7 / 5.6    | not run         |
| qa code rows (14,280) | 1021 | 63.2 / 8.3  | 64.9 / 10.0   | not run         |

Batched (16-row passes, pick share): global LRU 0.0% at both C (a pass touches more distinct blocks than C, so the
global LRU is flushed before any reuse); per-layer 19.5-24.9% at 823, 26.1-32.2% at 1,021 [measured]. All-k
requests: <= 0.3% batched.

## The engine's 45%
Definition: NE1 counts, on one-row (decode) calls only, routed experts served from the cache / picks
(`ne1_hits_` in engine_moe.cu, `ne1_picks_ += experts_per_tok` when `hg1_M_ == 1`): a per-pick share.
Its value: qg/ne1_adapt.json: 88,974 / 196,224 = 45.3% [measured], with `CARTHAGE_EXPERT_GPU_MB=1712`, i.e.
~716 blocks at 2.39 MiB a block = 11.7% of the experts [calc], not 16.6%. The replay of the same policy at 716
gives 46.4% [measured] (1.1 points off; the block count is an estimate). G428's premise "45% at 16.6%" is
wrong: at 1,021 blocks the same policy gives 55.8% on the same trace.

## Conclusion
- Closest to 66% at 13.4%: per-pick, per-layer LRU on decode: 53.3-58.7% (55.4% on qg) [measured]. "Request" as
  all k experts resident gives 2-6%, so the paper's "requests" must be single expert picks.
- Matched definition, same model family: 55-59% vs 66% [source] = 7-13 points, 11-19% relative. Cold start costs
  ~3 tokens and does not explain it; workload (code and agent traffic here, unknown in the paper) may. Not a clear
  > 15% policy gap; at the engine's real budget the 45% is consistent with its block count.
- Policy finding [measured]: plain LRU beats the adaptive policy on every trace: per-layer LRU by 3.4 points at 716
  (qg), 5.4-8.6 at 823 (5.4 on qg), 5.7 at 1,021 (qg); global LRU by 1.8 / 2.8-6.5 / 4.1. Per-layer LRU is
  1.6-3.2 points above global LRU.
  This is a policy change candidate under G427 (b) (to register; not done here).
