# Plan: G410 + G340 - a cancel stops a prefill at the next group, and what was computed is kept for reuse

Status: plan, 2026-11-15. Code map: a read-only study of the 30B's path (this session), file:line below.

## Today
- One /v1/messages request on the 30B: server_main.cpp `eng->run` -> `Dense::run` (:256-286) -> `cdense_stream` /
  `cdense_stream_ex` -> `prepare()` (capi_dense.cpp:121-145) -> `Engine::prefill` / `prefill_greedy`
  (engine_forward.cu:1021, :1026) -> `prefill_rows` (:949-1019). The prompt is cut at absolute multiples of 512
  (FRESH_CHUNK); consecutive batched pieces run as one `forward()` of up to `share_` = 3 pieces (G366 d), so one group
  is up to 1,536 rows. Nothing between groups can stop it: the server's `job.cancel` is read only in the token
  callback, after the prefill (G410).
- The reuse record (`Dense::prev`, `valid`) is committed only when a run does not end on a callback stop:
  `if (finish != 2) commit(d, prompt, n)` (capi_dense.cpp:624, :718); `prepare` sets `valid = false` first (:129).
  The 7B commits on every finish (capi_bpts.cpp:550-562) (G340: two rules for one thing).

## Change
1. Engine (engine_forward.cu, engine.h): a stop flag the engine reads, `const std::atomic<bool>* stop_` (null: never),
   checked at the top of each group of `prefill_rows` after the first. When set, the loop returns with `lens_[slot]`
   at the rows done (whole groups, so absolute multiples of 512 from the reuse point), and `prefill_stopped_` is set;
   `prefill` / `prefill_greedy` return without reading logits. `prefill_rows` clears `prefill_stopped_` on entry.
2. C ABI (capi_dense.cpp): `cdense_set_stop(h, const void* flag)` sets the engine's flag (the server's
   `std::atomic<bool>` job.cancel). After `prepare`, a stopped prefill ends the run: finish 2, 0 tokens, and the
   record becomes the rows done: `prev = p[0, seq_len(0))`, `valid = align != 0`.
3. G340, one rule: after any finish of a run whose prefill completed, `commit(d, prompt, n)`: rows [0, n) are the
   prompt's prefill whatever the decode did (decode rows sit above n and are never reused: reuse_k caps the LCP at
   n - 1 of the next prompt and `rollback` drops rows above k). An exception still clears the record.
4. Server (server_main.cpp): `Backend::set_stop(const std::atomic<bool>*)` (default no-op), set by the worker to
   `&job->cancel` around `run` and cleared after; Dense forwards it through `cdense_set_stop`. The fake engine models a
   prefill: `--fake-prefill-ms N` per 512 prompt rows, checking the flag between pieces, with the same partial-commit
   rule, so the server tests can cancel during a prefill.
5. Not in scope (registered): the 7B's prefill (capi_bpts.cpp) gets the same flag in its own row; a stop inside a
   group would need the group split (G366 d) and is not done.

## Why the kept rows are exact (tier byte_identical)
The rows kept are whole 512-row pieces of a prefill cut at absolute multiples of 512: a fresh prefill of any later
prompt that shares them computes those rows in whole 512-row pieces too (same kernel class: GEMM), and the existing
reuse path already relies on rows being independent of how pieces are grouped (a reused prompt's tail is grouped
differently from a fresh prefill's, and E2E rows are equal turn for turn: queue n32z). reuse_k is unchanged: the next
prompt reuses at most LCP(prev, p) aligned down, which is <= the rows done.

## Tests first
- Fake engine, server level (tests/test_server_messages.py): a streaming request with a long prompt and
  `--fake-prefill-ms` is dropped by the client during its prefill; the server's engine is free within one piece
  (a second request starts within piece time + 1 s), and the second request with the same prompt reports
  `cache_read_input_tokens` = the pieces done (a multiple of 512, > 0); a stop-string run is then reused (G340: the
  test that expected 0 changes, with the reason).
- tests/test_ec1v1_reuse.py::test_invalidation encodes "no reuse after a callback stop": changed to "reuse after a
  callback stop equals a fresh prefill" (tokens and logits), under the measuring lock.
- Real engine, short, under the lock (the 30B or the small dense model the reuse tests use): set the stop flag from a
  thread after the first group; the next request with the same prompt reuses the rows done, and its tokens and
  logits equal a fresh prefill's (byte_identical).
- dispatch.json: no kernel selection changes (the test stays green); no device allocation (VRAM model unchanged).

## Prediction [calc]
- Abort latency during a prefill: from the whole prefill (up to 128 s at the 24,576 window and 192 tok/s) to one group
  (1,536 rows: 8.0 s) + the writer's 1 s detection.
- The next request after an abort prefills only the rows not done: an abort at 50% of a 20,000-token prompt saves
  about 52 s.
- No change to any run that is not cancelled: tokens, timings and the E2E row unchanged (the flag is one relaxed load
  per group).
- After a stop-string or cancelled decode (G340), the next turn reuses the prompt instead of prefilling it again.
