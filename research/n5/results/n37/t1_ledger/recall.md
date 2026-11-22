# Model-written requirement lists vs oracle lists (n37 t1_ledger vs t1_oracle), 10 tasks

Everything below is [measured by reading]: no task code was run. Sources: t1_oracle/notes, t1_oracle/coverage.md,
t1_ledger/notes, stage_t0/defs, and the last Edit inputs of wordfreq / table / getpath in t1_ledger.json.

Method. An oracle line is "covered" (C) when a model line states the same behaviour or an example of the same rule;
"partial" (P) when only part of the line's behaviours appear; "missing" (M) otherwise. Implied/unstated oracle lines are
the 8 flagged in coverage.md: logstats 1 (unstated), grep 6, 11, 12, winner 13, table 7, 9, undo 13. getpath line 4
only defines D and is left out (125 stated lines, 8 implied/unstated). A "false entry" contradicts a docstring or a
hidden test as written; lines that invent unspecified behaviour are listed separately and not counted.

## Recall per task

| task | run result | stated C / P / M (of) | implied C / P / M (of) | oracle lines not covered (P = partial) |
|---|---|---|---|---|
| paginate | pass | 11 / 0 / 1 (12) | - | 12 shipped tests |
| version | pass | 7 / 4 / 3 (14) | - | M: 6 leading zeros, 10 invalid 2nd argument, 14 shipped; P: 4, 7 swap, 8 grammar rule, 9 (5 of 9 strings) |
| logstats | pass | 12 / 1 / 0 (13) | 0 / 0 / 1 (1) | P: 14 "no other keys"; implied M: 1 one-pass iterator |
| grep | pass | 8 / 0 / 2 (10) | 1 / 1 / 1 (3) | M: 7 nothing else on stdout, 13 any directory; implied M: 6 final newline; P: 12 empty stdout on unreadable file |
| winner | pass | 11 / 1 / 1 (13) | 0 / 0 / 1 (1) | P: 6 full board with a line; M: 14 shipped; implied M: 13 invalid beats a line |
| table | FAIL | 8 / 0 / 4 (12) | 0 / 1 / 1 (2) | M: 8 header aligned like its column, 11, 12 four-column example, 13 header-only = 2 lines; implied M: 7 "" and "-" not integers; P: 9 trailing padding kept |
| getpath | FAIL | 6 / 3 / 4 (13) | - | M: 3 key characters (space, hyphen), 6 a[00], 8 found None/0 returned, 14 ValueError with a default; P: 2 grammar, 5 several indexes, 13 (6 of 12 paths) |
| inventory | pass | 9 / 1 / 3 (13) | - | M: 5 qty default 1, 12 add after unlisting, 13 shipped; P: 1 new inventory |
| wordfreq | FAIL | 10 / 0 / 2 (12) | - | M: 8 fewer than n words, 9 order before cut |
| undo | pass | 8 / 1 / 4 (13) | 0 / 0 / 1 (1) | M: 8 undo chain, 10 redo chain, 11 redo then undo, 14 raising delete keeps redo; P: 5; implied M: 13 no-op delete discards redo |
| **total** | 7 / 10 | **90 / 11 / 24 (125)** | **1 / 2 / 5 (8)** | 4 of the 24 are the "shipped tests still pass" lines |

## False entries (5)

| task | model line | quote | contradicts |
|---|---|---|---|
| table | 3 | "Returns a list with one line for a single-row input containing only the header." | hidden: ["id | name", "---+-----"] (2 lines) |
| table | 8 | "Right-aligns a column if its header is an integer and all data cells are integers." | docstring: only cells below the header decide; the example right-aligns "qty" |
| wordfreq | 14 | "Includes apostrophes within words but not at boundaries alone." | docstring: apostrophes are word characters anywhere (no hidden test on it) |
| undo | 13 | "After `undo()`, subsequent `undo()` calls return `False` until a new change occurs." | hidden: three undos in a row return True |
| undo | 14 | "After `redo()`, subsequent `redo()` calls return `False` until a new change occurs." | hidden: two redos in a row return True |

Not counted, misleading: table 7 "Left-aligns all other columns, including those with headers that are not integers."
and table 4 "Pads each cell with trailing spaces" (wrong for a right-aligned column).
Not counted, invented (unspecified, untested): paginate 13 "page_count(10, 0) raises ZeroDivisionError"; version 12
"newest with empty list raises an appropriate exception"; undo 4 "delete(0) ... does not consume undo history".

## The three failures

| task | hidden tests failed | most plausible failing assertion | list status | evidence in the final Edit | confidence |
|---|---|---|---|---|---|
| wordfreq | 1 of 1 | 2nd: t("b a c a b c", 3) == [("a",2),("b",2),("c",2)] (4th, "zeta alpha", would fail next) | present and right (model line 8): the code lost it | returns `counter.most_common(n)`, ties in first-seen order; no sort | high |
| table | 2 of 4 | test_example and test_alignment: "bolt   |   5" needs "qty" right-aligned | present but wrong (lines 8 and 7 make the header a condition) | `all(is_int(cell) ...) and is_int(rows[0][c])`; the same line iterates rows, not column cells (TypeError on any data row) | medium-high: 10 later Bash calls were not read and may have changed the file |
| getpath | 1 of 3 | test_found: g(DATA, "k y.z-1", "d") == 0 raises ValueError | missing from the list (oracle line 3; the docstring states it) | key pattern `[A-Za-z_][A-Za-z0-9_]*` rejects the space and the hyphen | high |

## Summary
1. Recall of stated oracle lines: 90 of 125 fully covered, 11 partly, 24 missing; of the 8 implied/unstated lines: 1 covered, 2 partly, 5 missing.
2. The model's lists are mostly restated docstring sentences; they miss the hidden edge cases (iterator input, final newline, "" and "-", key characters, undo/redo chains).
3. False entries: 5 (table 2, wordfreq 1, undo 2); 2 more table lines mislead and 3 lines invent unspecified behaviour.
4. The three failures have three different causes: wordfreq = list right, code lost it; table = list wrong (header condition); getpath = behaviour missing from the list.
5. Only table is a failure caused by a false entry; undo passed despite two false lines, and 4 of the 7 passing tasks (logstats, grep, winner, undo) passed with an implied line missing.
