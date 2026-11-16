# N35 KAT: is speculative decoding predicted to pay? (offline model, 2026-11-17)

CPU-only study on measured data. No model was run, nothing here is a measured KAT speed.
Labels: [measured] (file), [calc], [estimate].

    nice -n 19 python3 -B q35_spec_accept.py    # part 1  -> spec_accept.json  (4 s)
    nice -n 19 python3 -B q35_spec_model.py     # parts 2-3 -> spec_model.json (1 min)

Inputs: `../route/seqs10.json` + `../route/routes10.npz` (10 E2E-2 tasks, 12,525 output tokens, real routing),
`../decode_model/q35_decode_model.py` (rates, imported), `tools/moe_route_stats.py` (adaptive cache, replay asserted
equal token by token), the 30B's multi-row passes in `results/n32/qs` and `results/n32/qu`.

## Verdict

| lever | prediction | verdict |
|---|---|---|
| copy-from-context drafts | x1.12 ideal kernels (A), x1.02 with the 30B's built row class (B), x0.95 (C) | do not build now; measure the multi-row pass cost first |
| forced-token fast-forward | x1.11 (A), x1.06 (B), x0.99 (C) | build only on top of a batched pass that exists; never loses much, needs no rollback |
| 0.8B draft model | needs 86-97% per-token acceptance at 200 tok/s; a CPU draft (about 40 tok/s) never breaks even | do not build |

One input decides all three: what a second, third, ... row costs in one pass. Under the ideal scenario a 9-row pass
costs 4.9 plain tokens, under the 30B carry-over 6.4. The 30B's own real traffic sat at 5.7 [measured].

## 1. Acceptance [measured, spec_accept.json]

Exact under greedy: the transcript is the model's own greedy output, so accepted counts are counted, not estimated.
Output mix: bash command 38.0%, scaffold (tags, parameter names) 30.6%, edit arguments 21.5%, prose 5.5%,
description 3.2%, paths 1.3%.

Copy drafts, source = longest suffix match (most recent among equals), draft only when the match is >= n_min:

| n_min, K | output from accepted drafts | per task | accepted / attempt | attempts / token | attempts with 0 accepted |
|---|---|---|---|---|---|
| 2, 8 | 56.8% | 38.6-65.8% | 2.96 | 0.192 | 37% |
| 4, 8 | 48.2% | 27.6-57.8% | 4.07 | 0.119 | 19% |
| 6, 4 | 38.1% | 19.8-46.0% | 3.02 | 0.126 | 13% |
| 8, 16 | 37.5% | 17.8-48.5% | 6.29 | 0.060 | 16% |
| 16, 4 | 19.6% | 7.5-31.3% | 3.35 | 0.058 | 8% |
| 16, 32 | 23.4% | 9.0-37.9% | 11.84 | 0.020 | 18% |

By class at (2, 8): scaffold 74%, paths 61%, bash command 55%, edit arguments 51%, description 26%, prose 10%.
"Most recent occurrence of the last n_min tokens" is 1-4 points worse than "longest" at small n_min and equal from 6 up.
K = match length is no better than a fixed K. All 63 configurations are in the JSON.

Forced tokens [estimate]: 21.6% of output tokens (13.5-39.7% per task), 70.7% of the scaffold, in 694 runs of mean
3.9 tokens (max 9). Method: a context of 1-6 tokens that in the other nine tasks was seen >= 10 times in >= 3 tasks,
always with the same next token, counted only inside the tool-call scaffold; held-out precision 2,707 of 2,708. It
cannot tell a grammar's forced token from a habit of this model on ten Python tasks, and no grammar was parsed.

Draft model: its acceptance cannot be measured without running it. Section 3 gives what it must reach.

Limits: one client, one system prompt, ten Python tasks. Tool results past 300 characters are cut in the stored
transcripts, so copies from long results are missing: the copy numbers are a lower bound on those tasks.

## 2. Cost of a pass of R rows [calc / estimate, spec_model.json]

R = 1 reproduces plain decode: 30.41 ms = 32.88 tok/s [calc], equal to `t_cpu_split` to 1e-6 ms, adaptive hit 0.4312
equal to `summary10.json`.

Distinct experts per pass and their resident share [measured routing, adaptive cache 1,069 blocks], then pass ms:

| rows | picks | distinct | not resident | resident share of distinct | A ms (plain tokens) | B ms | C ms |
|---|---|---|---|---|---|---|---|
| 1 | 320 | 320 | 182 | 43.1% | 30.4 (1.00) | 30.4 (1.00) | 30.4 (1.00) |
| 2 | 640 | 553 | 333 | 39.8% | 47.7 (1.57) | 60.8 (2.00) | 73.4 (2.41) |
| 3 | 960 | 757 | 473 | 37.6% | 64.0 (2.10) | 81.6 (2.68) | 102.7 (3.38) |
| 5 | 1,600 | 1,112 | 727 | 34.6% | 94.5 (3.11) | 121.0 (3.98) | 158.3 (5.20) |
| 9 | 2,880 | 1,687 | 1,166 | 30.9% | 149.5 (4.91) | 193.2 (6.35) | 260.2 (8.56) |
| 17 | 5,440 | 2,544 | 1,865 | 26.7% | 244.1 (8.03) | 321.4 (10.57) | 441.1 (14.50) |
| 33 | 10,560 | 3,689 | 2,858 | 22.5% | 398.7 (13.11) | 540.6 (17.78) | 750.4 (24.68) |

The number in brackets is also the number of tokens the pass must yield to break even.
Routing is nearly flat (G490), so rows share few experts: 9 rows need 5.3 times the distinct experts of one, and the
cache serves a falling share of them (the cache holds what single rows repeat, not what a batch adds).

Terms (ms): resident one row 10.24; each distinct missing expert 0.096 on the CPU, each further row of it 0.010;
each distinct resident expert 0.0105 on the GPU, concurrent with the CPU; DeltaNet state read + write 1.05 per row.

- A [calc]: ideal batched kernels that do not exist. Further row = 2.04 ms (0.99 resident GEMM + 1.05 state);
  snapshot by buffer swap; a partial acceptance costs one state sweep.
- B [estimate]: the 30B's built 2-16-row class carried over as shares (`results/n32/qs/vprof_hg1rows1_k*`
  [measured]): further row = 49% of the one-row resident work (5.58 ms with the state), a fixed 7.35 ms for any
  multi-row pass, CPU expert time x1.07 (measured over this formula: 1.04 at 16 rows, 1.10 at 4); one state copy per
  drafted pass, the recurrence replayed per accepted row on a partial acceptance.
- C [estimate]: B with every further row x1.41, the 30B's real-traffic excess over its synthetic rows (G388,
  unexplained). It probably counts the falling resident share twice, since that is measured here: on the 30B's real
  traffic 9 rows cost 5.69 plain tokens and 16 cost 8.6 [measured], between A and B. C is a pessimistic bound.

Not the same as G497's 31.5 tok/s: that priced demand loading of the misses over PCIe; here misses run on the CPU.

## 3. Predicted tok/s [calc on A, estimate on B and C]

Copy drafts, simulated pass by pass over the ten real sequences (plain 32.88):

| config (longest) | A | B | C |
|---|---|---|---|
| n2 K8 (most tokens drafted) | 27.6 (x0.84) | 22.2 (x0.68) | 17.3 (x0.53) |
| n6 K4 (best A) | 36.8 (x1.12) | 32.6 (x0.99) | 28.2 (x0.86) |
| n16 K4 (best B, C) | 35.3 (x1.07) | 33.4 (x1.02) | 31.1 (x0.95) |
| oracle (drafts exactly the accepted run) | 49.6 (x1.51) | 41.7 (x1.27) | 35.2 (x1.07) |

The best configuration is chosen on the same ten tasks, so its gain is an upper estimate. Per task at the best A
setting: 32.9-39.2 tok/s. High acceptance does not mean speed: the setting that drafts 57% of the output loses 16%
even with ideal kernels, because rejected rows cost almost a full plain token each.

Draft model, break-even acceptance per token (independent per token), draft on the host with the cache intact:

| K | A: 100 / 200 / 400 tok/s / free | B: 100 / 200 / 400 tok/s / free |
|---|---|---|
| 2 | 0.92 / 0.80 / 0.74 / 0.67 | none / none / 0.96 / 0.91 |
| 4 | 0.94 / 0.86 / 0.82 / 0.77 | none / 0.97 / 0.93 / 0.90 |
| 8 | 0.96 / 0.91 / 0.88 / 0.84 | none / 0.96 / 0.94 / 0.92 |
| 16 | 0.97 / 0.94 / 0.92 / 0.90 | 0.99 / 0.97 / 0.96 / 0.94 |

At 40 tok/s (the CPU bandwidth ceiling of a 0.8B at 4.5 bits: 450 MB per token at 17.37 GB/s [calc]) no K breaks even
in any scenario. On the GPU the draft takes about 430 MiB [estimate] = 269 cache blocks; with 800 blocks the A column
moves up by 0.01-0.06. C: none below 0.98. At 80% acceptance, K 4, 200 tok/s: 29.1 tok/s (A), 23.4 (B).

Forced-token fast-forward (21.6% of tokens [estimate], f forced rows + the next decode in one pass, no rollback):
36.6 tok/s x1.11 (A), 34.8 x1.06 (B), 32.5 x0.99 (C). With the best copy setting: 38.6 x1.17 (A), 34.9 x1.06 (B).

## Sensitivity (gain of copy best / forced; A, B)

| input | A copy | A forced | B copy | B forced |
|---|---|---|---|---|
| central | 1.120 | 1.114 | 1.016 | 1.058 |
| further-row resident cost x0.5 | 1.141 | 1.123 | 1.043 | 1.080 |
| further-row resident cost x2 | 1.079 | 1.096 | 0.974 | 1.015 |
| rollback re-runs the accepted rows | 1.051 | 1.114 | 0.989 | 1.058 |
| rejected rows share no expert | 1.087 | 1.114 | 1.010 | 1.058 |
| R_cpu 14.09 / 20.0 GB/s | 1.103 / 1.132 | 1.107 / 1.118 | 1.014 / 1.017 | 1.056 / 1.059 |
| CPU further expert row x2 | 1.111 | 1.109 | 1.012 | 1.053 |

The two weakest inputs: (1) the cost of a further row in a pass (the A-B-C spread, x1.12 to x0.95: no KAT kernel
exists, and the 30B's real excess is unexplained); (2) the rollback of the DeltaNet state on a partial acceptance
(62.8 MiB [calc], x1.12 to x1.04 in A). R_cpu moves plain decode, not the gain.

Not modelled: the adaptive cache is replayed on single rows (a batch would train it differently); the draft lookup is
priced at zero; rejected rows use the true continuation's routing as a stand-in.

## What to measure first

One number settles the copy and forced levers: the time of a 2-, 3- and 5-row pass on real consecutive rows once a KAT
decode exists (prediction: 47.7 / 64.0 / 94.5 ms ideal, 60.8 / 81.6 / 121.0 ms carried over). Until then the predicted
gain is inside the model's own uncertainty.
