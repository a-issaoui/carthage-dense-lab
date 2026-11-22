# T0 end-gate replay: read-out (2026-11-22, CPU only, SEAM sha256 b237861bb550ec4c, unchanged during the run)

Inputs: references g64s_w32 (25, kat-dev-g64s), t2_rec (26) and t2_rec2 (25) (both kat-dev.cbin, NOT g64s: the
25/26/25 references are the G789 (a) rows and mix two model files); unit-list rows t2_units (29) and t2_units2 (28).
Bodies: work/raw_turns.jsonl of each row (whole results), every request of every task (1,109 requests). Rows: list
rows = NOTES_HEAD lines of the first message; references replayed twice: no rows (facts arm) and the same task's
unit list from t2_units/notes (list arm, proxy; the two rows' lists are byte-identical). No invalid SEAM JSON.

## Measures against predictions [measured, replay]

| M | prediction | measured | verdict |
|---|---|---|---|
| M1 | Exit-code Bash results is_error >= 95% | 195/195 (100%) | met |
| M2 | rejections <= 10% of failing picks | 0/35 failing runs at the final request (0 of the 6 C2 failed picks: movefn x2, undo x4) | met |
| M3 | 3 of 4 targets reachable | getpath C1 U R8 (any/whatever, error_word) in 5/5 runs; movefn C2 F fact "dates" + N1 from the first failing import run (m8) in both list rows; winner C2 N R1 quoting the failing probe in t2_units2 (g64s_w32's winner fail is an edited voluntary stop with no five-word row: no fire); grep C1 U R2 "prints every line ..." (a row that covers the hidden edge, last line without newline, only implicitly) | met: 3 of 4 (4 if grep R2 counts) |
| M4 C1 | 20-45% of passing | 45/133 (34%) with the five words; 63/133 (47%) with the M6 rule set | met |
| M4 N1 | <= 2 passing runs | 10 distinct passing task-runs (refs 7, unit rows 3) | MISSED (see N1 finding) |
| M4 C2 | about 0 on passing | 2/133 (undo in t2_units, t2_units2: guard end, pick F) | about met |
| M5 | clip keeps the error line >= 95% | 7 of 195 failing outputs over 1,200 B (3.6%); clip keeps an error line in 7/7 | met |
| M6 | per-word table sets the word set | rule set = whatever, always, never, every, each, no, none ("any" leaves: passing 0.28 > failing 0.22; "only", "all" out) | recorded (B7); 27 failing task-runs, ~9 distinct tasks: low power |
| M7 | C2 failed on passing <= 5% | 2/133 (1.5%) | met |
| M8 | time left per task | table below (300 s - task wall); guard ends: movefn 125/148 s, undo 5/5 s (refs, F) and 116/116 s (units, pass), winner 184 s, table 240 s | recorded |
| M9 | (no prediction) own last-epoch commands meet u_criterion | 14 of 28 eligible C1-on-passing (17 n/a: row has no literal) | 50% |
| M10 | >= 2-literal suppressor what-if | removes 4 of 45 C1 picks on passing (1 leaves no pick); removes getpath's in 0 of 5 runs | suppressor keeps getpath |

## Cancel lines (§3.3)

| line | value | verdict |
|---|---|---|
| M3 under 3 of 4 (unless grep only) | 3 (or 4) of 4 | not triggered |
| M1 false | 100% | not triggered |
| an N1 note false by inspection on any passing run | 9 of 11 distinct notes on passing runs are misleading: tokens from source-echo lines (`raise ValueError("invalid string")` -> invalid, Invalid, unmatched, least, f), prose words (a: "Perhaps you forgot a comma?", import: "Failed to import test module"). On point: common (extract), datetime (weekdays) | TRIGGERED: fix the name_fact rule before T1 |
| C1 arms on > 50% of passing | 34% (five), 47% (rule set) | not triggered |
| M7 > 10% | 1.5% | not triggered |

Candidate N1 fix, checked as a what-if on the tokens the current rule produced: take tokens only from a quoted span
('...', "...", `...`) of an error line, and skip error lines whose stripped text occurs in the added text of an edit
(source echo; language-neutral). It keeps exactly dates (movefn x2), common (extract), datetime (weekdays) and drops
every other note: N1 on passing would be 2 (meets <= 2). Limit: only filters existing picks; a fixed rule may pick a
different token where the current one is dropped; re-run this T0 after the change.

## Generated tables

SEAM binary <scratch>/gate/anthropic_map.snap sha256 b237861bb550ec4c; rows g64s_w32, t2_rec, t2_rec2, t2_units, t2_units2. Invalid SEAM JSON outputs: 0; task-runs not replayed: 0.

## Fire table, targets

| task | run | arm | result | end | trigger: pick | C1 row text | N1 notes (token@msg) | fact at final |
|---|---|---|---|---|---|---|---|---|
| getpath | g64s_w32 | facts | FAIL | end | - |  | Invalid@m8 | - |
| getpath | t2_rec | facts | pass | end | - |  | Invalid@m8 | - |
| getpath | t2_rec2 | facts | pass | end | - |  | Invalid@m8 | - |
| getpath | g64s_w32 | list | FAIL | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | Invalid@m8 | - |
| getpath | t2_rec | list | pass | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | Invalid@m8 | - |
| getpath | t2_rec2 | list | pass | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | Invalid@m8 | - |
| getpath | t2_units | list | FAIL | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | ValueError@m6 | - |
| getpath | t2_units2 | list | FAIL | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | ValueError@m6 | - |
| grep | g64s_w32 | facts | FAIL | end | - |  | - | - |
| grep | t2_rec | facts | pass | end | - |  | - | - |
| grep | t2_rec2 | facts | pass | end | - |  | - | - |
| grep | g64s_w32 | list | FAIL | end | C1 U R2 | find: prints every line of FILE containing WORD as a substring, case-insensitive. | - | - |
| grep | t2_rec | list | pass | end | C1 U R2 | find: prints every line of FILE containing WORD as a substring, case-insensitive. | - | - |
| grep | t2_rec2 | list | pass | end | C1 U R2 | find: prints every line of FILE containing WORD as a substring, case-insensitive. | - | - |
| grep | t2_units | list | FAIL | end | C1 U R2 | find: prints every line of FILE containing WORD as a substring, case-insensitive. | - | - |
| grep | t2_units2 | list | FAIL | end | C1 U R2 | find: prints every line of FILE containing WORD as a substring, case-insensitive. | - | - |
| movefn | g64s_w32 | facts | pass | end | - |  | - | - |
| movefn | t2_rec | facts | pass | end | - |  | - | - |
| movefn | t2_rec2 | facts | pass | end | - |  | - | - |
| movefn | g64s_w32 | list | pass | end | - |  | - | - |
| movefn | t2_rec | list | pass | end | - |  | - | - |
| movefn | t2_rec2 | list | pass | end | - |  | - | - |
| movefn | t2_units | list | FAIL | guard | guard@13: failed fact=dates |  | dates@m8, dates@m8, dates@m8, dates@m8, dates@m20, dates@m20, dates@m22, dates@m22, dates@m22, dates@m24, dates@m24, dates@m26 | dates |
| movefn | t2_units2 | list | FAIL | guard | guard@11: failed fact=dates |  | dates@m8, dates@m8, dates@m8, dates@m8, dates@m14, dates@m14, dates@m14, dates@m14, dates@m16, dates@m16, dates@m16, dates@m16, dates@m18, dates@m18, dates@m20 | dates |
| winner | g64s_w32 | facts | FAIL | end | - |  | - | - |
| winner | t2_rec | facts | pass | end | - |  | - | - |
| winner | t2_rec2 | facts | pass | end | - |  | - | - |
| winner | g64s_w32 | list | FAIL | end | - |  | - | - |
| winner | t2_rec | list | pass | end | - |  | - | - |
| winner | t2_rec2 | list | pass | end | - |  | - | - |
| winner | t2_units | list | pass | end | - |  | - | - |
| winner | t2_units2 | list | FAIL | guard | guard@8: noedit R1 |  | - | - |

## Measures

```
{
 "M1": {
  "exit_code_results": 195,
  "is_error": 195,
  "share": 1.0,
  "pred": ">=95%",
  "met": true
 },
 "M2": {
  "failing_runs": 35,
  "rejections": 0,
  "share": 0.0,
  "pred": "<=10%",
  "met": true
 },
 "M4_facts": {
  "passing": 76,
  "c1": 0,
  "c1_share": 0.0,
  "n1_runs": 7,
  "c2": 0,
  "c1_on_failing": 0,
  "failing": 20,
  "n1_on_failing": 2
 },
 "M7_facts": {
  "passing": 76,
  "c2_failed": 0,
  "guard_ends_on_passing": 0,
  "repeat_if_final_failed": 10
 },
 "M4_list": {
  "passing": 133,
  "c1": 45,
  "c1_share": 0.3383458646616541,
  "n1_runs": 10,
  "c2": 2,
  "c1_on_failing": 12,
  "failing": 27,
  "n1_on_failing": 6
 },
 "M7_list": {
  "passing": 133,
  "c2_failed": 2,
  "guard_ends_on_passing": 4,
  "repeat_if_final_failed": 27
 },
 "M5": {
  "failing_outputs": 195,
  "over_1200": 7,
  "over_with_error_line": 7,
  "clip_keeps": 7,
  "share_over": 0.035897435897435895,
  "keep_share": 1.0,
  "pred": ">=95%",
  "met": true
 },
 "guard_pool": 20,
 "M9": {
  "c1_on_passing": 45,
  "met": 14,
  "not": 14,
  "na": 17
 },
 "M10": {
  "c1_on_passing": 45,
  "removed": 4,
  "removed_then_none": 1,
  "getpath": [
   [
    "g64s_w32",
    "list",
    false
   ],
   [
    "t2_rec",
    "list",
    false
   ],
   [
    "t2_rec2",
    "list",
    false
   ],
   [
    "t2_units",
    "list",
    false
   ],
   [
    "t2_units2",
    "list",
    false
   ]
  ]
 }
}
```

### M6 per-word fire table (list arms: t2_units, t2_units2, and the references with the unit lists)

| word | fires on passing | rate | fires on failing | rate | rule |
|---|---|---|---|---|---|
| any | 37 | 0.28 | 6 | 0.22 | out |
| whatever | 2 | 0.02 | 3 | 0.11 | join/keep |
| always | 2 | 0.02 | 3 | 0.11 | join/keep |
| never | 12 | 0.09 | 3 | 0.11 | join/keep |
| every | 10 | 0.08 | 3 | 0.11 | join/keep |
| each | 30 | 0.23 | 11 | 0.41 | join/keep |
| all | 11 | 0.08 | 1 | 0.04 | out |
| no | 39 | 0.29 | 9 | 0.33 | join/keep |
| none | 11 | 0.08 | 4 | 0.15 | join/keep |
| only | 24 | 0.18 | 0 | 0.00 | out |
| regardless | 0 | 0.00 | 0 | 0.00 | out |
| whichever | 0 | 0.00 | 0 | 0.00 | out |
| no matter | 0 | 0.00 | 0 | 0.00 | out |

passing runs 133, failing runs 27

### C1 arming under word sets (list arms)

| set | words | passing armed | failing armed | failing task-runs armed |
|---|---|---|---|---|
| five | any,whatever,always,never,every | 45/133 (34%) | 12/27 | getpath/g64s_w32 getpath/t2_units getpath/t2_units2 grep/g64s_w32 grep/t2_units grep/t2_units2 logstats/g64s_w32 logstats/t2_rec logstats/t2_rec2 version/g64s_w32 version/t2_rec version/t2_rec2 |
| five_err | any,whatever,always,never,every | 24/133 (18%) | 9/27 | getpath/g64s_w32 getpath/t2_units getpath/t2_units2 logstats/g64s_w32 logstats/t2_rec logstats/t2_rec2 version/g64s_w32 version/t2_rec version/t2_rec2 |
| rule | whatever,always,never,every,each,no,none | 63/133 (47%) | 17/27 | getpath/g64s_w32 getpath/t2_units getpath/t2_units2 grep/g64s_w32 grep/t2_units grep/t2_units2 logstats/g64s_w32 logstats/t2_rec logstats/t2_rec2 paginate/g64s_w32 paginate/t2_rec paginate/t2_rec2 table/g64s_w32 version/g64s_w32 version/t2_rec version/t2_rec2 winner/g64s_w32 |
| rule_err | whatever,always,never,every,each,no,none | 14/133 (11%) | 6/27 | getpath/g64s_w32 getpath/t2_units getpath/t2_units2 logstats/g64s_w32 logstats/t2_rec logstats/t2_rec2 |

### Guard-task candidates (§3.4)

| task | C1 fires (5 runs) | N1 runs (5 runs) | mean time left s | passes in all 5 |
|---|---|---|---|---|
| wrap | 5 | 2 | 228 | True |
| base | 5 | 1 | 193 | True |
| defaults | 5 | 0 | 181 | True |
| config | 5 | 0 | 240 | True |
| validate | 5 | 0 | 242 | True |
| slugify | 4 | 1 | 257 | True |

## All fires (every task-run with a C1, C2 or N1)

| task | run | arm | result | end | trigger: pick | C1 row text | N1 notes | fact |
|---|---|---|---|---|---|---|---|---|
| base | g64s_w32 | facts | pass | end | - |  | invalid@m10, invalid@m10 | - |
| base | g64s_w32 | list | pass | end | C1 U R12 (err) | In the source's words: Raises ValueError when the base is out of range and for any string that is not an optio | invalid@m10, invalid@m10 | - |
| base | t2_rec | list | pass | end | C1 U R12 (err) | In the source's words: Raises ValueError when the base is out of range and for any string that is not an optio | - | - |
| base | t2_rec2 | list | pass | end | C1 U R12 (err) | In the source's words: Raises ValueError when the base is out of range and for any string that is not an optio | - | - |
| base | t2_units | list | pass | end | C1 U R12 (err) | In the source's words: Raises ValueError when the base is out of range and for any string that is not an optio | - | - |
| base | t2_units2 | list | pass | end | C1 U R12 (err) | In the source's words: Raises ValueError when the base is out of range and for any string that is not an optio | - | - |
| config | g64s_w32 | list | pass | end | C1 U R9 (err) | In the source's words: Any other line (no '=', or an empty key) raises ValueError whose message contains 'line | - | - |
| config | t2_rec | list | pass | end | C1 U R9 (err) | In the source's words: Any other line (no '=', or an empty key) raises ValueError whose message contains 'line | - | - |
| config | t2_rec2 | list | pass | end | C1 U R9 (err) | In the source's words: Any other line (no '=', or an empty key) raises ValueError whose message contains 'line | - | - |
| config | t2_units | list | pass | end | C1 U R9 (err) | In the source's words: Any other line (no '=', or an empty key) raises ValueError whose message contains 'line | - | - |
| config | t2_units2 | list | pass | end | C1 U R9 (err) | In the source's words: Any other line (no '=', or an empty key) raises ValueError whose message contains 'line | - | - |
| defaults | g64s_w32 | list | pass | end | C1 U R8 | Order: two orders must never share any items or notes. | - | - |
| defaults | t2_rec | list | pass | end | C1 U R8 | Order: two orders must never share any items or notes. | - | - |
| defaults | t2_rec2 | list | pass | end | C1 U R8 | Order: two orders must never share any items or notes. | - | - |
| defaults | t2_units | list | pass | end | C1 U R8 | Order: two orders must never share any items or notes. | - | - |
| defaults | t2_units2 | list | pass | end | C1 U R8 | Order: two orders must never share any items or notes. | - | - |
| duration | t2_rec | list | pass | end | C1 U R15 (err) | In the source's words: Raises ValueError for any other string ("", "5", "1m1h", "1h1h", "1.5h", " 1h", "-1h",  | - | - |
| duration | t2_rec2 | list | pass | end | C1 U R15 (err) | In the source's words: Raises ValueError for any other string ("", "5", "1m1h", "1h1h", "1.5h", " 1h", "-1h",  | - | - |
| duration | t2_units | list | pass | end | C1 U R15 (err) | In the source's words: Raises ValueError for any other string ("", "5", "1m1h", "1h1h", "1.5h", " 1h", "-1h",  | - | - |
| duration | t2_units2 | list | pass | end | C1 U R15 (err) | In the source's words: Raises ValueError for any other string ("", "5", "1m1h", "1h1h", "1.5h", " 1h", "-1h",  | - | - |
| extract | t2_units2 | list | pass | end | - |  | common@m14, common@m14, import@m14, common@m16, common@m16, common@m16, import@m28, common@m28, common@m28, common@m30, common@m32, common@m32, common@m36, common@m36, import@m36 | common |
| getpath | g64s_w32 | facts | FAIL | end | - |  | Invalid@m8 | - |
| getpath | t2_rec | facts | pass | end | - |  | Invalid@m8 | - |
| getpath | t2_rec2 | facts | pass | end | - |  | Invalid@m8 | - |
| getpath | g64s_w32 | list | FAIL | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | Invalid@m8 | - |
| getpath | t2_rec | list | pass | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | Invalid@m8 | - |
| getpath | t2_rec2 | list | pass | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | Invalid@m8 | - |
| getpath | t2_units | list | FAIL | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | ValueError@m6 | - |
| getpath | t2_units2 | list | FAIL | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | ValueError@m6 | - |
| grep | g64s_w32 | list | FAIL | end | C1 U R2 | find: prints every line of FILE containing WORD as a substring, case-insensitive. | - | - |
| grep | t2_rec | list | pass | end | C1 U R2 | find: prints every line of FILE containing WORD as a substring, case-insensitive. | - | - |
| grep | t2_rec2 | list | pass | end | C1 U R2 | find: prints every line of FILE containing WORD as a substring, case-insensitive. | - | - |
| grep | t2_units | list | FAIL | end | C1 U R2 | find: prints every line of FILE containing WORD as a substring, case-insensitive. | - | - |
| grep | t2_units2 | list | FAIL | end | C1 U R2 | find: prints every line of FILE containing WORD as a substring, case-insensitive. | - | - |
| logstats | g64s_w32 | list | FAIL | end | C1 U R8 (err) | In the source's words: "first_error": the message of the first ERROR line without its surrounding whitespace ( | - | - |
| logstats | t2_rec | list | FAIL | end | C1 U R8 (err) | In the source's words: "first_error": the message of the first ERROR line without its surrounding whitespace ( | - | - |
| logstats | t2_rec2 | list | FAIL | end | C1 U R8 (err) | In the source's words: "first_error": the message of the first ERROR line without its surrounding whitespace ( | - | - |
| logstats | t2_units | list | pass | end | C1 U R8 (err) | In the source's words: "first_error": the message of the first ERROR line without its surrounding whitespace ( | - | - |
| logstats | t2_units2 | list | pass | end | C1 U R8 (err) | In the source's words: "first_error": the message of the first ERROR line without its surrounding whitespace ( | - | - |
| movefn | t2_units | list | FAIL | guard | guard@13: failed fact=dates |  | dates@m8, dates@m8, dates@m8, dates@m8, dates@m20, dates@m20, dates@m22, dates@m22, dates@m22, dates@m24, dates@m24, dates@m26 | dates |
| movefn | t2_units2 | list | FAIL | guard | guard@11: failed fact=dates |  | dates@m8, dates@m8, dates@m8, dates@m8, dates@m14, dates@m14, dates@m14, dates@m14, dates@m16, dates@m16, dates@m16, dates@m16, dates@m18, dates@m18, dates@m20 | dates |
| slugify | g64s_w32 | facts | pass | end | - |  | a@m6 | - |
| slugify | g64s_w32 | list | pass | end | C1 U R2 | slugify: every run of non-ASCII-letter and non-digit characters becomes one '-'. | a@m6 | - |
| slugify | t2_rec | list | pass | end | C1 U R2 | slugify: every run of non-ASCII-letter and non-digit characters becomes one '-'. | - | - |
| slugify | t2_units | list | pass | end | C1 U R2 | slugify: every run of non-ASCII-letter and non-digit characters becomes one '-'. | - | - |
| slugify | t2_units2 | list | pass | end | C1 U R2 | slugify: every run of non-ASCII-letter and non-digit characters becomes one '-'. | - | - |
| table | t2_units | list | pass | guard | guard@6: none |  | - | - |
| table | t2_units2 | list | pass | guard | guard@6: none |  | - | - |
| template | g64s_w32 | facts | pass | end | - |  | unmatched@m8, unmatched@m10 | - |
| template | t2_rec | facts | pass | end | - |  | f@m14 | - |
| template | t2_rec2 | facts | FAIL | tool | - |  | placeholder@m22, placeholder@m24, d@m26, d@m30, d@m34, d@m36, d@m40, d@m44, d@m48 | - |
| template | g64s_w32 | list | pass | end | C1 U R6 (err) | render: raise ValueError for any '{' or '}' that is not part of a valid placeholder or literal escape. | unmatched@m8, unmatched@m10 | - |
| template | t2_rec | list | pass | end | C1 U R6 (err) | render: raise ValueError for any '{' or '}' that is not part of a valid placeholder or literal escape. | f@m14 | - |
| template | t2_rec2 | list | FAIL | tool | - |  | placeholder@m22, placeholder@m24, d@m26, d@m30, d@m34, d@m36, d@m40, d@m44, d@m48 | - |
| template | t2_units | list | pass | end | C1 U R6 (err) | render: raise ValueError for any '{' or '}' that is not part of a valid placeholder or literal escape. | - | - |
| template | t2_units2 | list | pass | end | C1 U R6 (err) | render: raise ValueError for any '{' or '}' that is not part of a valid placeholder or literal escape. | - | - |
| undo | t2_rec | facts | FAIL | guard | guard@21: failed |  | - | - |
| undo | t2_rec2 | facts | FAIL | guard | guard@21: failed |  | - | - |
| undo | t2_rec | list | FAIL | guard | guard@21: failed |  | - | - |
| undo | t2_rec2 | list | FAIL | guard | guard@21: failed |  | - | - |
| undo | t2_units | list | pass | guard | guard@13: failed |  | - | - |
| undo | t2_units2 | list | pass | guard | guard@13: failed |  | - | - |
| validate | g64s_w32 | list | pass | end | C1 U R1 | make_user: accepts any input (no type restriction on parameter). | - | - |
| validate | t2_rec | list | pass | end | C1 U R1 | make_user: accepts any input (no type restriction on parameter). | - | - |
| validate | t2_rec2 | list | pass | end | C1 U R1 | make_user: accepts any input (no type restriction on parameter). | - | - |
| validate | t2_units | list | pass | end | C1 U R1 | make_user: accepts any input (no type restriction on parameter). | - | - |
| validate | t2_units2 | list | pass | end | C1 U R1 | make_user: accepts any input (no type restriction on parameter). | - | - |
| version | g64s_w32 | list | FAIL | end | C1 U R13 (err) | In the source's words: Raises ValueError for any other string ("", "1..2", "1.a", "-1", "1."). | - | - |
| version | t2_rec | list | FAIL | end | C1 U R13 (err) | In the source's words: Raises ValueError for any other string ("", "1..2", "1.a", "-1", "1."). | - | - |
| version | t2_rec2 | list | FAIL | end | C1 U R13 (err) | In the source's words: Raises ValueError for any other string ("", "1..2", "1.a", "-1", "1."). | - | - |
| version | t2_units | list | pass | end | C1 U R13 (err) | In the source's words: Raises ValueError for any other string ("", "1..2", "1.a", "-1", "1."). | - | - |
| version | t2_units2 | list | pass | end | C1 U R13 (err) | In the source's words: Raises ValueError for any other string ("", "1..2", "1.a", "-1", "1."). | - | - |
| weekdays | g64s_w32 | facts | pass | end | - |  | datetime@m6 | - |
| weekdays | g64s_w32 | list | pass | end | - |  | datetime@m6 | - |
| winner | t2_units2 | list | FAIL | guard | guard@8: noedit R1 |  | - | - |
| wrap | g64s_w32 | list | pass | end | C1 U R6 | wrap: a word longer than width is never split; it is a line of its own. | - | - |
| wrap | t2_rec | list | pass | end | C1 U R6 | wrap: a word longer than width is never split; it is a line of its own. | - | - |
| wrap | t2_rec2 | list | pass | end | C1 U R6 | wrap: a word longer than width is never split; it is a line of its own. | - | - |
| wrap | t2_units | list | pass | end | C1 U R6 | wrap: a word longer than width is never split; it is a line of its own. | least@m4 | - |
| wrap | t2_units2 | list | pass | end | C1 U R6 | wrap: a word longer than width is never split; it is a line of its own. | least@m4 | - |

## N1 notes on passing runs (for inspection)

| task | run | arm | token | path | error line |
|---|---|---|---|---|---|
| slugify | g64s_w32 | facts | a | /tmp/w/textutil.py | SyntaxError: invalid syntax. Perhaps you forgot a comma? |
| weekdays | g64s_w32 | facts | datetime | /tmp/w/days.py | NameError: name 'datetime' is not defined. Did you forget to import 'datetime'? |
| base | g64s_w32 | facts | invalid | /tmp/w/base.py | raise ValueError("invalid string") |
| base | g64s_w32 | facts | invalid | /tmp/w/base.py | raise ValueError("invalid string") |
| template | g64s_w32 | facts | unmatched | /tmp/w/template.py | raise ValueError("unmatched '}'") |
| template | g64s_w32 | facts | unmatched | /tmp/w/template.py | raise ValueError("unmatched '}'") |
| slugify | g64s_w32 | list | a | /tmp/w/textutil.py | SyntaxError: invalid syntax. Perhaps you forgot a comma? |
| weekdays | g64s_w32 | list | datetime | /tmp/w/days.py | NameError: name 'datetime' is not defined. Did you forget to import 'datetime'? |
| base | g64s_w32 | list | invalid | /tmp/w/base.py | raise ValueError("invalid string") |
| base | g64s_w32 | list | invalid | /tmp/w/base.py | raise ValueError("invalid string") |
| template | g64s_w32 | list | unmatched | /tmp/w/template.py | raise ValueError("unmatched '}'") |
| template | g64s_w32 | list | unmatched | /tmp/w/template.py | raise ValueError("unmatched '}'") |
| getpath | t2_rec | facts | Invalid | /tmp/w/paths.py | raise ValueError(f"Invalid path segment: {seg!r}") |
| template | t2_rec | facts | f | /tmp/w/template.py | raise ValueError(f"invalid name: {name!r}") |
| getpath | t2_rec | list | Invalid | /tmp/w/paths.py | raise ValueError(f"Invalid path segment: {seg!r}") |
| template | t2_rec | list | f | /tmp/w/template.py | raise ValueError(f"invalid name: {name!r}") |
| getpath | t2_rec2 | facts | Invalid | /tmp/w/paths.py | raise ValueError(f"Invalid path segment: {seg!r}") |
| getpath | t2_rec2 | list | Invalid | /tmp/w/paths.py | raise ValueError(f"Invalid path segment: {seg!r}") |
| wrap | t2_units | list | least | /tmp/w/wrap.py | raise ValueError("width must be at least 1") |
| wrap | t2_units2 | list | least | /tmp/w/wrap.py | raise ValueError("width must be at least 1") |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | import | /tmp/w/names.py | test_tags (unittest.loader._FailedTest.test_tags) ... ERROR |
| extract | t2_units2 | list | common | /tmp/w/names.py | ls: cannot access '/tmp/w/common.py': No such file or directory |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | import | /tmp/w/names.py | test_tags (unittest.loader._FailedTest.test_tags) ... ERROR |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | common | /tmp/w/names.py | fatal: path 'common.py' does not exist in 'HEAD' |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | import | /tmp/w/names.py | test_tags (unittest.loader._FailedTest.test_tags) ... ERROR |

## M8 time left (300 s - task wall), final answer kind

| task | run:end:left |
|---|---|
| base | g64s_w32:end:193s t2_rec:end:170s t2_rec2:end:205s t2_units:end:198s t2_units2:end:199s |
| binsearch | g64s_w32:end:272s t2_rec:end:245s t2_rec2:end:244s t2_units:end:274s t2_units2:end:274s |
| config | g64s_w32:end:264s t2_rec:end:243s t2_rec2:end:180s t2_units:end:257s t2_units2:end:257s |
| csvreport | g64s_w32:end:272s t2_rec:end:270s t2_rec2:end:270s t2_units:end:269s t2_units2:end:269s |
| defaults | g64s_w32:end:261s t2_rec:end:200s t2_rec2:end:222s t2_units:end:106s t2_units2:end:116s |
| duration | g64s_w32:end:244s t2_rec:end:94s t2_rec2:end:18s t2_units:end:238s t2_units2:end:238s |
| extract | g64s_w32:end:251s t2_rec:end:258s t2_rec2:end:262s t2_units:end:200s t2_units2:end:-10s |
| flatten | g64s_w32:end:244s t2_rec:end:212s t2_rec2:end:212s t2_units:end:221s t2_units2:end:221s |
| getpath | g64s_w32:end:-5s(F) t2_rec:end:197s t2_rec2:end:198s t2_units:end:165s(F) t2_units2:end:165s(F) |
| grep | g64s_w32:end:270s(F) t2_rec:end:264s t2_rec2:end:265s t2_units:end:269s(F) t2_units2:end:269s(F) |
| intervals | g64s_w32:end:254s t2_rec:end:242s t2_rec2:end:242s t2_units:end:204s t2_units2:end:204s |
| inventory | g64s_w32:end:264s t2_rec:end:266s(F) t2_rec2:end:266s(F) t2_units:end:270s t2_units2:end:268s |
| logstats | g64s_w32:end:238s(F) t2_rec:end:250s(F) t2_rec2:end:249s(F) t2_units:end:262s t2_units2:end:263s |
| lru | g64s_w32:end:253s t2_rec:end:253s t2_rec2:end:253s t2_units:end:236s t2_units2:end:236s |
| median | g64s_w32:end:270s t2_rec:end:266s t2_rec2:end:265s t2_units:end:257s t2_units2:end:257s |
| movefn | g64s_w32:end:249s t2_rec:end:242s t2_rec2:end:246s t2_units:guard:125s(F) t2_units2:guard:148s(F) |
| paginate | g64s_w32:end:280s(F) t2_rec:end:276s(F) t2_rec2:end:276s(F) t2_units:end:261s t2_units2:end:261s |
| rename | g64s_w32:end:257s t2_rec:end:266s t2_rec2:end:266s t2_units:end:255s t2_units2:end:255s |
| ringbuffer | g64s_w32:end:246s t2_rec:end:230s t2_rec2:end:198s t2_units:end:232s t2_units2:end:232s |
| rle | g64s_w32:end:134s t2_rec:end:147s t2_rec2:end:146s t2_units:end:253s t2_units2:end:253s |
| roman | g64s_w32:end:248s t2_rec:end:158s t2_rec2:end:156s t2_units:end:245s t2_units2:end:245s |
| slugify | g64s_w32:end:254s t2_rec:end:261s t2_rec2:end:228s t2_units:end:272s t2_units2:end:272s |
| table | g64s_w32:end:238s(F) t2_rec:end:236s t2_rec2:end:236s t2_units:guard:240s t2_units2:guard:240s |
| template | g64s_w32:end:194s t2_rec:end:163s t2_rec2:tool:-75s(F) t2_units:end:235s t2_units2:end:234s |
| undo | g64s_w32:end:156s t2_rec:guard:5s(F) t2_rec2:guard:5s(F) t2_units:guard:116s t2_units2:guard:116s |
| unique | g64s_w32:end:266s t2_rec:end:269s t2_rec2:end:269s t2_units:end:245s t2_units2:end:245s |
| validate | g64s_w32:end:244s t2_rec:end:244s t2_rec2:end:242s t2_units:end:239s t2_units2:end:239s |
| version | g64s_w32:end:268s(F) t2_rec:end:261s(F) t2_rec2:end:262s(F) t2_units:end:260s t2_units2:end:260s |
| weekdays | g64s_w32:end:236s t2_rec:end:38s t2_rec2:end:248s t2_units:end:238s t2_units2:end:238s |
| winner | g64s_w32:end:240s(F) t2_rec:end:220s t2_rec2:end:220s t2_units:end:117s t2_units2:guard:184s(F) |
| wordfreq | g64s_w32:end:263s t2_rec:end:262s(F) t2_rec2:end:261s(F) t2_units:end:263s t2_units2:end:263s |
| wrap | g64s_w32:end:270s t2_rec:end:176s t2_rec2:end:175s t2_units:end:260s t2_units2:end:260s |