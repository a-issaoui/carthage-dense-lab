# T1 of the batch: checklist before the first edit, duplicate-call drop, tool results in call order, pinned repository times, no refusal sentence (written 2026-11-20 before the run)

Register: G698 (a), G695 (a), G700 (a) (b) (c), G703 (a). Plans: research/n5/plans/2026-11-20_g698_clause_checklist.md,
_g695a_dup_calls.md, _g629_tool_result_order.md. Configuration: `free` (G703), greedy, thinking off, Claude Code
2.1.322, one server binary for all four rows. Engine numerics: byte_identical (no kernel, dispatch or VRAM change);
the prompt changes only where the client's result order differs from the call order, and where a reply held a copy.
Reference: t2_free (24 of 32) and t1_g695/g695_a [measured].

| Row | Variant | Tasks | Time [estimate from t2_free walls] |
|---|---|---|---|
| b_clauses | run,short,terse,validator,clauses,lessons,free | paginate, inventory, wordfreq, winner, version, logstats + slugify, median, csvreport, ringbuffer | 15 min |
| b_srv1 | run,short,terse,validator,selfcheck,lessons,free | weekdays, template, slugify, median, csvreport, ringbuffer, base | 21 min |
| b_srv2 | the same, again | the same | 21 min |
| b_noval | run,short,terse,selfcheck,lessons,free | slugify, median, csvreport, ringbuffer, template, roman, flatten | 13 min |

Total about 75 min with server starts.

Predictions:
- **b_clauses.** The six targets fail in every recorded row (0 of 6 in t2_free). With the list written before the
  first edit: 2 of 6 pass, range 1 to 3 [estimate; 5 of 6 break a clause that the documentation states]. logstats is
  the least likely (its clause is implied only). The list (`->` lines before the first Edit) appears in at least 5 of
  6 targets [estimate]. Guards 4 of 4 pass; their output grows by the list, under 300 tokens each [estimate].
- **b_srv1 against b_srv2.** With results in call order and fixed repository times: slugify, median and csvreport give
  identical requests and replies in both rows [calc from the cause: their first difference was the result order].
  ringbuffer and template identical if `ls` times were their only cause [estimate]. base and weekdays: not predicted
  (cause not located). Results: at least 6 of 7 pass in each row (weekdays has failed in every `free` row).
  `carthage_dup_calls_dropped_total` above zero only in tasks whose replies doubled a call; no guard loses a turn's
  only call. `carthage_tool_results_reordered_total` above zero (the order differed in 3 of 7 tasks between rows).
- **b_noval.** The sentence describes refusals that do not occur under `free` (0 in 528 replies), so removing it
  changes no result: 7 of 7 as in t2_free, at least 6 of 7.

Decision rules, fixed now:
- clauses: confirmed for T2 if at least 2 targets pass and 4 of 4 guards pass. Cancelled if 0 targets pass, or 2
  guards fail. Otherwise undecided: the targets rerun once.
- determinism (G700): met if at least 5 of 7 tasks are identical request for request and reply for reply. Every
  task that differs is read at its first differing request and its cause registered. Not met does not cancel the
  order rule (it is byte_identical where the order was already the call order); it keeps "equal reply for reply"
  invalid as a guard.
- duplicate drop: cancelled if a guard fails at a turn where a call was dropped; otherwise confirmed for T2.
- no refusal sentence: confirmed for T2 if at least 6 of 7 pass; cancelled if 2 or more fail.
- Not claimed from this run: a score. One full `free` row (T2) follows with what is confirmed.
