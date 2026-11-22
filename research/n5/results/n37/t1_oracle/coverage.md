# Oracle lists: coverage of the hidden tests (suite e2e2, 10 tasks)

Source: /var/tmp/carthage-think/stage_t0/defs/NAME.txt. Nothing from the tasks was executed; the mapping is by reading.
"Assertions" = assert calls executed at run time (loop iterations counted), with the static statement count in brackets.
Line limits checked by script: every list <= 14 lines, <= 25 words per line after the number, ASCII only.
"Shipped tests still pass" appears only where the task ships a test file (paginate, version, winner, inventory);
logstats, grep, table, getpath, wordfreq and undo ship none.

## paginate (12 lines) - 9 assertions (4 statements + 1 loop of 3, 2 statements)
- test_pages: paginate values -> lines 5, 6, 7, 8, 9; ValueError for (0,3), (-1,3) -> 10; (1,0) -> 11
- test_count: page_count over 0,1,3,4,9,10 at 3 -> lines 1, 2, 3; page_count(10,5) -> 4
- shipped test_pager.py -> 12 (also 6 and 3)
- Not derivable from visible text: none.

## version (14 lines) - 44 assertions (22 + 18 + 4)
- test_compare: the 11 pairs -> lines 1-6; each pair swapped -> 7 (with 1)
- test_invalid: 9 strings -> 8, 9; each on both sides -> 10
- test_newest -> 11, 12, 13
- shipped test_version.py -> 14
- Not derivable: none. Derivable only from the general rule "any other string" (no example in the docstring):
  ".1", "1.2-rc1", "v1", "1. 2" (inner space), and leading zeros "1.01" == "1.1" ("parts compare as numbers").

## logstats (14 lines) - 6 assertions
- test_counts -> 2, 3, 4 (tab line), 5 (INFO without message), 6, 7 (blank "\n", "   "), 8 ("error"), 9 ("garbage"), 10, 11
- test_empty_and_no_error -> 13; 14 (with 3, 5, 7, 10)
- test_error_without_message -> 12 (with 3, 10)
- test_malformed -> first call 8, 9; second call (an iterator) -> 1, 3, 6, 10
- NOT stated anywhere visible: lines may be a one-pass iterator (the docstring only says "lines"; the prompt says nothing).
  Covered by line 1.

## grep (13 lines) - 12 assertions (3 + 1 + 4x2)
- test_matches: "milk" -> 1, 2, 3, 4, 5, 6, 7, 9; "THE" -> 2, 4, 6, 7, 9
- test_no_match -> 10
- test_errors: 0, 1, 3 arguments -> 11; unreadable file -> 12; the test starts find.py by absolute path -> 13
- Implied, not stated: the last line of the file has no trailing newline and must still be printed as "6:soy-milk\n"
  (docstring: "each as N:LINE" only). Covered by line 6.
- Implied, not stated: stdout must be empty on the error paths (docstring: "print a message to stderr"; "nothing else is
  printed" is said of the match output). Covered by lines 11, 12. Also the stderr message must be non-empty after strip.

## winner (14 lines) - 21 assertions (8 + 1 + 4 + 8)
- test_lines: rows -> 2 (and shipped example by rule); columns -> 3; diagonals -> 4, 5; full boards with a line -> 6
- test_draw_and_unfinished: draw -> 7; four None boards -> 8, 9
- test_invalid: [], 2 rows, 4 rows -> 10; "XO", "OXXX" -> 11; 'x', ' ' -> 12; "XO?" with a full row -> 13 (and 12)
- shipped test_board.py -> 14
- Not derivable: none. One precedence is only implied: an invalid character wins over a completed row ("XO?","XXX","...");
  the docstring states both rules without ordering them. Covered by line 13.

## table (14 lines) - 9 assertions (1 + 3 + 2 + 3)
- test_example -> 10
- test_alignment: 4-column table -> 4, 5, 6, 7, 8, 11, 12; [["a"],["1.5"],["22"]] -> 9; "wide header" -> 13
- test_header_only_and_empty -> 13 (header only), 2
- test_ragged -> 14
- Not derivable: none. Two readings are only implied: the empty cell "" and a lone "-" are not integers (docstring:
  "digits with an optional leading '-'", one-or-more not said); trailing padding is kept, not stripped (shown by the
  docstring example only for a left column that is not last). Covered by lines 7 and 9.

## getpath (14 lines) - 46 assertions (9 + 13 + 24)
- test_found -> 1, 5, 3 ("k y.z-1"), 8 ("a.none"), 7 (both empty-path cases), 6 ("a[00]")
- test_default: g(DATA,"x") is None -> 9; "x","a.x" -> 9; "a.b[2]","m[0][5]" -> 10; "a.b[0].c","m.x","a.b[1].c.d",
  "a.none.x" -> 11; "a[0]","a.b[1].c[0]" -> 12; g([1,2],"a","d") -> 11; g("text","a[0]","d") -> 12 (also 11)
- test_malformed: 12 paths on DATA -> 13; the same on {} with a default -> 14
- Not derivable: none. Derivable only from the grammar (no example in the docstring): "a]", "a[]", "a.[0]", ".",
  and "a[00]" == index 0.

## inventory (13 lines) - 7 assertions (1 + 5 + 1)
- test_remove -> 4, 5, 6 (with 3)
- test_errors_leave_stock: qty 6 -> 10; 0, -1 -> 9; "washer" -> 8; stock afterwards -> 11
- test_add_after_unlisting -> 12
- shipped test_inventory.py -> 13 (also 4, 7, 10, 11)
- Not derivable: none (add after unlisting follows from add() and the class docstring).

## wordfreq (12 lines) - 8 assertions
- test_cases, in order: -> 5 (with 1, 2, 4); 7; 6; 8 (with 7); 10; 11; 12; 3
- Not derivable: none. Note: the result items are compared with tuples; "pairs" in the docstring, tuples in the shipped
  code. Covered by line 1.

## undo (14 lines) - 19 assertions (4 + 9 + 3 + 3)
- test_insert_delete -> 1, 2, 3, 4
- test_undo_redo: new editor -> 7, 11; undo chain -> 6, 8; redo chain -> 9, 10; undo x4 after the redos -> 11, 8
- test_a_change_discards_redo: insert case -> 12; delete(1) on empty text -> 13
- test_bad_delete_changes_nothing -> 5, 14
- Not derivable: none. One reading is only implied: a delete that removes nothing (empty text) still discards the
  redoable changes ("Any insert or delete discards"). Covered by line 13.

## Summary
Stated nowhere visible to the agent: logstats - a one-pass iterator as input.
Implied only (no sentence states it): grep - last line without a newline is still printed with one; grep - empty stdout
on error paths; winner - invalid character takes precedence over a completed line; table - "" and "-" are not integers,
trailing padding kept; undo - a no-op delete still discards redo.
Examples in the lists that are not from the docstrings or hidden tests (written by reading, not executed):
version 7, grep 8, wordfreq 9, undo 13, inventory 5 and 7.
