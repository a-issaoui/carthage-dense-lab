# N35 KAT stage 4, P12: the timed trace (prediction written 2026-11-18, before any run)

The queue `q35_p12_queue.py` measures the real KAT file (`kat-dev.cbin`, behind `CARTHAGE_Q35_LAYOUT=1`, max_len
24,576, one slot) in the native engine against the figures below. Nothing here is measured by P12 yet: every figure
is [calc] from the cost model's records, or [measured] by an earlier package where it says so.

    python3 tools/measuring_lock.py run -- python3 -P research/n5/results/n35/p12/q35_p12_queue.py --scratch <scratch>
    python3 -P research/n5/results/n35/p12/q35_p12_queue.py --dry-run --scratch <scratch>

The queue creates `results/` beside this file (`queue.log`, `q35_p12.json`). Traces and raw outputs stay in
`<scratch>`. The dry run starts no process and writes to `<scratch>/dry_results/`.

## Predictions

Sources: `../decode_model/q35_decode_prediction_p1.json` (regenerated 2026-11-18, G541 and G548),
`../p11/q35_token_prediction.json` (`kat_shaped`), and section 4.1 of
`research/n5/plans/2026-11-17_kat_stage4_native_decode.md` as written before the engine.

| Quantity | Predicted | Label |
|---|---|---|
| Decoded token, no resident block: launches / event waits / stream waits | 966 / 41 / 1 | calc |
| Each layer holding at least one resident block adds | 6 launches, 1 event wait | calc |
| Decoded token, a resident block in every layer (the bound) | 1,206 / 81 / 1 | calc |
| 20-row prefill pass: launches / event waits / stream waits | 1,414 / 1 / 81 | calc |
| Bare tok/s at context 4,096: central (construction C) | 32.3 | calc, the plan |
| Bare tok/s at context 4,096: range | 29.8 to 39.5 (the plan); 27.5 to 36.7 (restated, G541) | calc |
| Bare tok/s at context 24,576: central (construction C) | 29.2 | calc, the plan |
| Bare tok/s at context 24,576: range | 27.1 to 35.8 (the plan); 25.2 to 36.7 (restated, G541) | calc |
| Device memory above idle with the fitted cache | 3,545.9 MiB | calc (P11 measured 3,578) |
| CPU experts per token without the cache | 30.79 ms | calc |
| Engine cache counters against the replay of the same route dump | equal picks, hits, uploads | calc |

The miss rule: a measured value more than 15% from its prediction is a model bug, written as `"miss": true` in the
record and listed under `misses`. The queue's exit code is 0 for a pass, 1 for a miss, 2 for a refusal, 3 for a
failed step. Tok/s is held to the plan's central figure. The record also gives both ranges, every construction and
the nearest one.

How resident blocks enter the launch count: the fitted cache places its blocks adaptively, so the number of layers
holding one is not fixed in advance. The queue reads that number from the trace's extra event waits (above 41) and
holds the launches to 966 + 6 x that number; the two readings must agree (`rule.consistent`). The load line on stderr
(`resident over N layers`) is recorded beside it. P11 measured 6 layers at load, which gives 1,002 [calc].

No prediction exists for TTFT at prompts of 4,031 and 24,447 rows: the plan states no prefill time for this family.
The queue records TTFT as measured only.

## Steps and budget [estimate]

| Step | What | Budget |
|---|---|---|
| preflight | the lock, the binary's source stamp, nsys, the file, RAM >= 19 GiB, scratch disk >= 20 GB, GPU idle, prompt ids | 1 min |
| nsys | one untraced load (writes the GEMV choice cache), then six traced loads of `session`: load only, `G 1` of 20 rows, `G 9` and `G 33` of one row; the last two again with the fitted cache | 15 min |
| split_cache0 | `bench 16 64` under `CARTHAGE_MOE_PROF` (no cache, context 1) | 3 min |
| timed | one session, fitted cache: 5 repeat rows (noise floor), 3 rows at 4,096, 1 row at 24,576; memory and load read between rows | 22 min |
| route | one row at 4,096 with `CARTHAGE_ROUTE_DUMP`, then `tools/moe_route_stats.py --adaptive` at the engine's block count | 5 min |
| g539 | no GPU work: why none of G539's four open items fits this load | 0 min |
| verdict | `q35_p12.json`, scrubbed | 1 min |

Total 47 minutes. A step is killed at three times its budget (a stated bound).

Counts are taken by difference of runs, as P11: a token is (`G 33` - `G 9`) / 24 on a one-row prompt, and the 20-row
pass is (`G 1` of 20 rows) - (load only), so the load cancels. `nsys_counts.py` beside this file builds the commands
and counts the traces, for the queue and for a hand run (`python3 -P nsys_counts.py --rep <scratch>/name --stdin "G 9
11" -- <carthage-native session ...>`).

The load cancels only if every traced load does the same work (N5 G589). A load whose GEMV choice cache (G191 2b,
`~/.cache/carthage/gemv-<gpu>-<driver>-<binary hash>.json`) holds no entry for this binary times every candidate on
every one-row linear shape: 10 x I x 8 launches and 70 event waits per shape of I instances for one row, 3 x I x 22
and 63 for the 5-7-row band, and one stream sync each [calc, `gemv_tune_calc`]. On the tiny model (4 shapes, 5
instances) that is 730 launches and 532 event waits, and a `session` with no command traced on a cold cache issues
exactly that [measured, tests/test_native_driver_p12.py]; on a warm cache it issues none. The first load after a
build is cold, so the queue first runs one untraced load, and refuses by name any traced load whose stderr still says
`(timed)`. The record holds the load-only launches against 0 [calc] and each run's tuning lines.

The timed rows: 128 timed tokens per row. At 4,096 the prompt has 4,031 real token ids, so the timed tokens are
centred on position 4,096. At 24,576 the prompt has 24,447 ids, so the last token sits on the slot's last position.
The ids are the first rows of `../route/routes10.npz` (the ten E2E-2 sequences).

## Not measured by this queue

- (Measured since G572.) The per-token split at 4,096 and 24,576: `session` prints one line per row on stderr, in
  `bench`'s format (CPU experts, GPU work before the MoE waits, the rest; three decimals), from the host timestamps
  the engine takes around its existing waits, so no wait or launch is added (the tiny model's token stays 78
  launches, 4 event waits, 1 stream sync [measured]). The record holds the median over each context's rows.
- The layers holding resident blocks after the timed rows: the driver prints the engine's load-time line only (`NE1:
  ... resident over N layers`, now from `bench` too); the adaptive cache's later layer count has no accessor.
- Decode-only kernel times at long context: the traces cover whole processes, and only counts are taken from them.
- G539's four open items: two are engine refusals, one is another engine, and one needs the 30B through the served
  admission.
