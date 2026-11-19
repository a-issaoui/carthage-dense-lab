# Stage 7: native KAT through Carthage on the 32 E2E-2 tasks (2026-11-19)

Two rows of `e2e1.py run --engine kat --suite e2e2 --variant run,short,terse --task-timeout 375`, each under
`tools/measuring_lock.py run`, at git 883aec73 with build/carthage-server sha256 02a43bbb... (the same binary as the
G621 dry rows). Driver: `tools/row.sh`. Read-out: `tools/analyse.py` -> `analysis.json`.

## Setup equivalence with the llama.cpp reference row (n34/qa/e2e2_kat_off.json, 26/32)
The reference came from research/n5/gpu_queue_n34a.sh: the same e2e1.py, `--suite e2e2 --variant run,short,terse`,
`--task-timeout 375` (300 x 23.7 / 18.92 tok/s; not 600 s as plan E3.7 says), `-c 24576`, thinking off by
`--chat-template-kwargs {"enable_thinking":false}`. Only the backend changed here [measured, from the records]:
- the same suite_sha256 (7fdcc9de...), client 2.1.322, system_prompt_sha256 (81e514dc...), pinned date, the same 34
  client flags, and the same client environment apart from the loopback port;
- the first request of every task is byte-identical to the reference's (32 of 32, metadata and ids dropped);
- the server: `--thinking off`, `--messages-greedy`, `--max-len 24576`, `--reuse 512`, the default expert fit.
- One difference that stays: on those identical first requests native counts 26-28 fewer prompt tokens than
  llama.cpp (1,238 against 1,266 on slugify). The two servers render the same request differently; where is not known.

The current hardened scorer, run on copies of all eight saved llama.cpp KAT row trees, changes no verdict: 26, 24,
23, 23, 26, 22, 23, 22 again (`rescore_reference_trees.json`).

Preflight: the exact command on drynegate (outside the 32) through a module shim (`tools/preflight_e2e2_tasks_shim.py`):
pass in 21.5 s, thinking off, 1,345 blocks, 3,584 MiB.

## Rows [measured]
| row | solved | wall s | tasks/h | timeouts | turns | output tok | median TTFT s | median decode tok/s | peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|
| native r1 | 20 | 3,766 | 19.12 | 5 | 376 | 77,099 | 3.37 | 32.5 | 3,588 |
| native r2 | 20 | 3,868 | 18.61 | 6 | 377 | 79,663 | 3.23 | 32.3 | 3,588 |
| llama.cpp kat_off | 26 | 3,802 | 24.62 | 2 | 219 | 47,491 | 4.11 | 18.3 | 3,136 |
| llama.cpp, 8 KAT rows | 23.6 +- 1.6 | 3,802-5,076 | 16.3-24.6 | 1-4 | | | | | |

No infrastructure failure in either row (rc 0, no proxy failures, no non-200 turns, no rejected tool call), so nothing
was rerun. Host: load 0.4-0.5 at each start and 4.6-4.9 during the rows (the engine's CPU experts), no builds,
24-25 GiB RAM available, 52 GB free on /var/tmp (`queue.log`). Reuse over r1: 1,650,688 of 1,892,849 prompt tokens
restored (87%), 374 restores, 285 snapshots, 1 miss, 0 evicted, 0 refused, repeat_turn_total 105.

## Prediction against measurement (prediction.md)
Per-turn model held: decode 1,198 s against 1,310 predicted (-9%), TTFT 670 s against 710 (-6%) on r1's 27
non-timeout tasks. The row missed: wall 3,766 s against 3,150 (+20%), 19.1 tasks/h against 27 (-29%), 20 solved at the
bottom of the predicted 20-27. The cause is behavioural: 5-6 timeouts (1,876-2,251 s) against the 2-4 assumed.

## Run-to-run
The engine is deterministic: across the two rows, 222 requests with identical inputs gave 222 identical outputs
(`determinism.json`). The rows still diverge on 12 tasks, and every divergence starts in the client's environment: `ls -la`
times (6 tasks), the order of parallel tool results (5) and unittest's run time (1). Solved counts: 20 and 20. Three
task verdicts flip between the rows (config, movefn; logstats fails both ways).

## Native against llama.cpp
Native solved 20.0 against 23.6 +- 1.6 for the 8 llama.cpp rows (-3.6, about 2.3 of their sd) and 26 for kat_off.
That is beyond the llama.cpp row-to-row band but about the size of G473's 4-pass band for a prompt change.
With two native rows (spread 0) against eight llama.cpp rows, it is a provisional ranking: G473's rule asks for 3+
rows per side, compared task by task.

Tasks where native and kat_off differ (native r1 / r2; llama.cpp passes of 8):
| task | kat_off | native | llama /8 | category |
|---|---|---|---|---|
| ringbuffer | pass | timeout / timeout | 8 | timeout: 24-25 identical turns |
| weekdays | pass | timeout / timeout | 8 | timeout: 18 identical turns |
| movefn | pass | timeout / pass | 8 | timeout: 48 identical turns (r1) |
| undo | pass | timeout / timeout | 4 | timeout: 10-18 identical turns |
| template | pass | timeout / timeout | 6 | timeout, no repeat: long exploration |
| table | pass | wrong / wrong | 6 | wrong answer |
| version | pass | wrong / wrong | 2 | wrong answer |
| winner | pass | wrong / wrong | 1 | wrong answer |
| config | timeout | pass / timeout | 5 | r2: timeout |
| getpath | timeout | pass / pass | 0 | native better |
There are no tool-call errors and no infrastructure failures. In 4 of the 5 timeout tasks native repeats the same
tool call with the same result, and llama.cpp passes 3 of those tasks in all 8 rows.
