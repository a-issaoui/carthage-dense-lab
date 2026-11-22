# T0 end-gate replay, run 2: read-out (2026-11-22, CPU only)

SEAM rebuilt (sha256 c3ea8f6d73e19944, mtime 1795387207; run 1: b237861bb550ec4c): new N1 rule, universal default
whatever/always/never/every/each/no/none, reworded templates. Script, inputs and rules unchanged (the op's default
word set is used; the script passes none). 1,109 requests, 0 invalid SEAM outputs.

## Measures against predictions [measured, replay]; change against run 1

| M | prediction | run 2 | run 1 | verdict |
|---|---|---|---|---|
| M1 | >= 95% | 195/195 | same | met |
| M2 | <= 10% | 0/35 | same | met |
| M3 | 3 of 4 | getpath C1 U R8 (5/5); movefn C2 F fact dates + N1 m8 (both unit rows); winner C2 N R1 in t2_units2 AND now C1 U R5 "winner: returns None otherwise." in all 5 runs (incl. g64s_w32's fail); grep C1 U R2 | winner newly reached at g64s_w32 | met (3-4 of 4) |
| M4 C1 | 20-45% of passing | 63/133 (47%) | 45/133 (34%) | MISSED by 2 points (above the band, below the 50% cancel line) |
| M4 N1 | <= 2 passing runs | 2 (weekdays/g64s_w32 "datetime", extract/t2_units2 "common") | 10 | met |
| M4 C2 | about 0 | 2/133 (undo, unit rows) | same | about met |
| M5 | >= 95% | 7/7 kept | same | met |
| M6 | word set | the default now equals the rule set of run 1 | - | recorded |
| M7 | <= 5% | 2/133 (1.5%) | same | met |
| M8 | time left | unchanged (same recordings) | same | recorded |
| M9 | - | met 5, not 18, n/a 40 of 63 C1-on-passing | 14/14/17 of 45 | the new words pick rows without literals |
| M10 | - | removes 1 of 63 (leaves none); getpath's never | 4 of 45 | getpath kept |

## Cancel lines

| line | run 2 | verdict |
|---|---|---|
| M3 < 3 of 4 | 3-4 of 4 | not triggered |
| M1 false | 100% | not triggered |
| N1 false by inspection on a passing run | 2 notes remain on passing runs: weekdays (g64s_w32) "datetime" from `NameError: name 'datetime' is not defined`; extract (t2_units2) "common" from `No module named 'common'` / `cannot access '/tmp/w/common.py'`. Both true and on point. All 9 misleading notes of run 1 are gone | not triggered |
| C1 > 50% of passing | 47% | not triggered (margin 4 passing runs) |
| M7 > 10% | 1.5% | not triggered |

Remaining N1 on failing runs: movefn "dates" (both unit rows, true, the target) and ONE NEW misleading note:
getpath g64s_w32 (FAIL, facts and list arms) token "a" from `ValueError: Invalid path: 'a.b[1].c'` (a quoted span
whose dot-separated component "a" is a path-expression step, not a name). Not a passing run, so not a cancel, but
false by inspection: a single-letter / data-literal component should not qualify (e.g. skip quoted spans that are
the input value echoed in the error, or require length >= 2 and an identifier use in the added code).

Universal-word finding: "none" matches the code literal None case-insensitively. 14 of 80 C1 picks (list arms) rest
only on a capitalised None: winner R5 (5 runs; by luck the hidden edge), unique R1 "defaulting to None" (5 passing
runs), logstats. This is most of the C1 rise from 34% to 47% on passing runs together with "each"/"no".

## Generated tables

SEAM binary <scratch>/gate/anthropic_map.snap2 sha256 c3ea8f6d73e19944; rows g64s_w32, t2_rec, t2_rec2, t2_units, t2_units2. Invalid SEAM JSON outputs: 0; task-runs not replayed: 0.

## Fire table, targets

| task | run | arm | result | end | trigger: pick | C1 row text | N1 notes (token@msg) | fact at final |
|---|---|---|---|---|---|---|---|---|
| getpath | g64s_w32 | facts | FAIL | end | - |  | a@m8 | - |
| getpath | t2_rec | facts | pass | end | - |  | - | - |
| getpath | t2_rec2 | facts | pass | end | - |  | - | - |
| getpath | g64s_w32 | list | FAIL | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | a@m8 | - |
| getpath | t2_rec | list | pass | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | - | - |
| getpath | t2_rec2 | list | pass | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | - | - |
| getpath | t2_units | list | FAIL | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | - | - |
| getpath | t2_units2 | list | FAIL | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | - | - |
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
| winner | g64s_w32 | list | FAIL | end | C1 U R5 | winner: returns None otherwise. | - | - |
| winner | t2_rec | list | pass | end | C1 U R5 | winner: returns None otherwise. | - | - |
| winner | t2_rec2 | list | pass | end | C1 U R5 | winner: returns None otherwise. | - | - |
| winner | t2_units | list | pass | end | C1 U R5 | winner: returns None otherwise. | - | - |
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
  "n1_runs": 1,
  "c2": 0,
  "c1_on_failing": 0,
  "failing": 20,
  "n1_on_failing": 1
 },
 "M7_facts": {
  "passing": 76,
  "c2_failed": 0,
  "guard_ends_on_passing": 0,
  "repeat_if_final_failed": 10
 },
 "M4_list": {
  "passing": 133,
  "c1": 63,
  "c1_share": 0.47368421052631576,
  "n1_runs": 2,
  "c2": 2,
  "c1_on_failing": 17,
  "failing": 27,
  "n1_on_failing": 3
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
  "c1_on_passing": 63,
  "met": 5,
  "not": 18,
  "na": 40
 },
 "M10": {
  "c1_on_passing": 63,
  "removed": 1,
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
| defaults | 5 | 0 | 181 | True |
| ringbuffer | 5 | 0 | 228 | True |
| wrap | 5 | 0 | 228 | True |
| config | 5 | 0 | 240 | True |
| validate | 5 | 0 | 242 | True |
| unique | 5 | 0 | 259 | True |

## All fires (every task-run with a C1, C2 or N1)

| task | run | arm | result | end | trigger: pick | C1 row text | N1 notes | fact |
|---|---|---|---|---|---|---|---|---|
| config | g64s_w32 | list | pass | end | C1 U R9 (err) | In the source's words: Any other line (no '=', or an empty key) raises ValueError whose message contains 'line | - | - |
| config | t2_rec | list | pass | end | C1 U R9 (err) | In the source's words: Any other line (no '=', or an empty key) raises ValueError whose message contains 'line | - | - |
| config | t2_rec2 | list | pass | end | C1 U R9 (err) | In the source's words: Any other line (no '=', or an empty key) raises ValueError whose message contains 'line | - | - |
| config | t2_units | list | pass | end | C1 U R9 (err) | In the source's words: Any other line (no '=', or an empty key) raises ValueError whose message contains 'line | - | - |
| config | t2_units2 | list | pass | end | C1 U R9 (err) | In the source's words: Any other line (no '=', or an empty key) raises ValueError whose message contains 'line | - | - |
| csvreport | g64s_w32 | list | pass | end | C1 U R6 | report: each line contains the name, a space, and the sum of its amounts. | - | - |
| csvreport | t2_rec | list | pass | end | C1 U R6 | report: each line contains the name, a space, and the sum of its amounts. | - | - |
| csvreport | t2_rec2 | list | pass | end | C1 U R6 | report: each line contains the name, a space, and the sum of its amounts. | - | - |
| csvreport | t2_units | list | pass | end | C1 U R6 | report: each line contains the name, a space, and the sum of its amounts. | - | - |
| csvreport | t2_units2 | list | pass | end | C1 U R6 | report: each line contains the name, a space, and the sum of its amounts. | - | - |
| defaults | g64s_w32 | list | pass | end | C1 U R3 | add_item: when no basket is provided, return a new list containing only the item. | - | - |
| defaults | t2_rec | list | pass | end | C1 U R3 | add_item: when no basket is provided, return a new list containing only the item. | - | - |
| defaults | t2_rec2 | list | pass | end | C1 U R3 | add_item: when no basket is provided, return a new list containing only the item. | - | - |
| defaults | t2_units | list | pass | end | C1 U R3 | add_item: when no basket is provided, return a new list containing only the item. | - | - |
| defaults | t2_units2 | list | pass | end | C1 U R3 | add_item: when no basket is provided, return a new list containing only the item. | - | - |
| duration | t2_rec | list | pass | end | C1 U R3 | parse_duration: each unit appears at most once. | - | - |
| duration | t2_rec2 | list | pass | end | C1 U R3 | parse_duration: each unit appears at most once. | - | - |
| duration | t2_units | list | pass | end | C1 U R3 | parse_duration: each unit appears at most once. | - | - |
| duration | t2_units2 | list | pass | end | C1 U R3 | parse_duration: each unit appears at most once. | - | - |
| extract | t2_units2 | list | pass | end | - |  | common@m14, common@m14, common@m14, common@m16, common@m16, common@m16, common@m28, common@m28, common@m28, common@m30, common@m32, common@m32, common@m36, common@m36, common@m36 | common |
| getpath | g64s_w32 | facts | FAIL | end | - |  | a@m8 | - |
| getpath | g64s_w32 | list | FAIL | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | a@m8 | - |
| getpath | t2_rec | list | pass | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | - | - |
| getpath | t2_rec2 | list | pass | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | - | - |
| getpath | t2_units | list | FAIL | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | - | - |
| getpath | t2_units2 | list | FAIL | end | C1 U R8 (err) | In the source's words: Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", " | - | - |
| grep | g64s_w32 | list | FAIL | end | C1 U R2 | find: prints every line of FILE containing WORD as a substring, case-insensitive. | - | - |
| grep | t2_rec | list | pass | end | C1 U R2 | find: prints every line of FILE containing WORD as a substring, case-insensitive. | - | - |
| grep | t2_rec2 | list | pass | end | C1 U R2 | find: prints every line of FILE containing WORD as a substring, case-insensitive. | - | - |
| grep | t2_units | list | FAIL | end | C1 U R2 | find: prints every line of FILE containing WORD as a substring, case-insensitive. | - | - |
| grep | t2_units2 | list | FAIL | end | C1 U R2 | find: prints every line of FILE containing WORD as a substring, case-insensitive. | - | - |
| logstats | g64s_w32 | list | FAIL | end | C1 U R7 (err) | summarize: dict has "first_error" key with value equal to the message of the first ERROR line with surrounding | - | - |
| logstats | t2_rec | list | FAIL | end | C1 U R7 (err) | summarize: dict has "first_error" key with value equal to the message of the first ERROR line with surrounding | - | - |
| logstats | t2_rec2 | list | FAIL | end | C1 U R7 (err) | summarize: dict has "first_error" key with value equal to the message of the first ERROR line with surrounding | - | - |
| logstats | t2_units | list | pass | end | C1 U R7 (err) | summarize: dict has "first_error" key with value equal to the message of the first ERROR line with surrounding | - | - |
| logstats | t2_units2 | list | pass | end | C1 U R7 (err) | summarize: dict has "first_error" key with value equal to the message of the first ERROR line with surrounding | - | - |
| movefn | t2_units | list | FAIL | guard | guard@13: failed fact=dates |  | dates@m8, dates@m8, dates@m8, dates@m8, dates@m20, dates@m20, dates@m22, dates@m22, dates@m22, dates@m24, dates@m24, dates@m26 | dates |
| movefn | t2_units2 | list | FAIL | guard | guard@11: failed fact=dates |  | dates@m8, dates@m8, dates@m8, dates@m8, dates@m14, dates@m14, dates@m14, dates@m14, dates@m16, dates@m16, dates@m16, dates@m16, dates@m18, dates@m18, dates@m20 | dates |
| paginate | g64s_w32 | list | FAIL | end | C1 U R3 | In the source's words: Pages needed for `total` items at `per_page` items per page (0 when there are no items) | - | - |
| paginate | t2_rec | list | FAIL | end | C1 U R3 | In the source's words: Pages needed for `total` items at `per_page` items per page (0 when there are no items) | - | - |
| paginate | t2_rec2 | list | FAIL | end | C1 U R3 | In the source's words: Pages needed for `total` items at `per_page` items per page (0 when there are no items) | - | - |
| paginate | t2_units | list | pass | end | C1 U R3 | In the source's words: Pages needed for `total` items at `per_page` items per page (0 when there are no items) | - | - |
| paginate | t2_units2 | list | pass | end | C1 U R3 | In the source's words: Pages needed for `total` items at `per_page` items per page (0 when there are no items) | - | - |
| ringbuffer | g64s_w32 | list | pass | end | C1 U R8 (err) | RingBuffer.__getitem__: raises IndexError when there is no such item. | - | - |
| ringbuffer | t2_rec | list | pass | end | C1 U R8 (err) | RingBuffer.__getitem__: raises IndexError when there is no such item. | - | - |
| ringbuffer | t2_rec2 | list | pass | end | C1 U R8 (err) | RingBuffer.__getitem__: raises IndexError when there is no such item. | - | - |
| ringbuffer | t2_units | list | pass | end | C1 U R8 (err) | RingBuffer.__getitem__: raises IndexError when there is no such item. | - | - |
| ringbuffer | t2_units2 | list | pass | end | C1 U R8 (err) | RingBuffer.__getitem__: raises IndexError when there is no such item. | - | - |
| slugify | g64s_w32 | list | pass | end | C1 U R2 | slugify: every run of non-ASCII-letter and non-digit characters becomes one '-'. | - | - |
| slugify | t2_rec | list | pass | end | C1 U R2 | slugify: every run of non-ASCII-letter and non-digit characters becomes one '-'. | - | - |
| slugify | t2_units | list | pass | end | C1 U R2 | slugify: every run of non-ASCII-letter and non-digit characters becomes one '-'. | - | - |
| slugify | t2_units2 | list | pass | end | C1 U R2 | slugify: every run of non-ASCII-letter and non-digit characters becomes one '-'. | - | - |
| table | g64s_w32 | list | FAIL | end | C1 U R2 | In the source's words: Format a table as a list of text lines. rows is a list of rows, each a list of strings; | - | - |
| table | t2_rec | list | pass | end | C1 U R2 | In the source's words: Format a table as a list of text lines. rows is a list of rows, each a list of strings; | - | - |
| table | t2_rec2 | list | pass | end | C1 U R2 | In the source's words: Format a table as a list of text lines. rows is a list of rows, each a list of strings; | - | - |
| table | t2_units | list | pass | guard | guard@6: none |  | - | - |
| table | t2_units2 | list | pass | guard | guard@6: none |  | - | - |
| template | g64s_w32 | list | pass | end | C1 U R1 | render: replace every {name} with str(values[name]), where name is one or more ASCII letters, digits, or under | - | - |
| template | t2_rec | list | pass | end | C1 U R1 | render: replace every {name} with str(values[name]), where name is one or more ASCII letters, digits, or under | - | - |
| template | t2_units | list | pass | end | C1 U R1 | render: replace every {name} with str(values[name]), where name is one or more ASCII letters, digits, or under | - | - |
| template | t2_units2 | list | pass | end | C1 U R1 | render: replace every {name} with str(values[name]), where name is one or more ASCII letters, digits, or under | - | - |
| undo | t2_rec | facts | FAIL | guard | guard@21: failed |  | - | - |
| undo | t2_rec2 | facts | FAIL | guard | guard@21: failed |  | - | - |
| undo | g64s_w32 | list | pass | end | C1 U R7 | Editor.undo: revert latest undone insert or delete, return True; return False and change nothing when none. | - | - |
| undo | t2_rec | list | FAIL | guard | guard@21: failed |  | - | - |
| undo | t2_rec2 | list | FAIL | guard | guard@21: failed |  | - | - |
| undo | t2_units | list | pass | guard | guard@13: failed |  | - | - |
| undo | t2_units2 | list | pass | guard | guard@13: failed |  | - | - |
| unique | g64s_w32 | list | pass | end | C1 U R1 | unique: accepts optional key argument defaulting to None. | - | - |
| unique | t2_rec | list | pass | end | C1 U R1 | unique: accepts optional key argument defaulting to None. | - | - |
| unique | t2_rec2 | list | pass | end | C1 U R1 | unique: accepts optional key argument defaulting to None. | - | - |
| unique | t2_units | list | pass | end | C1 U R1 | unique: accepts optional key argument defaulting to None. | - | - |
| unique | t2_units2 | list | pass | end | C1 U R1 | unique: accepts optional key argument defaulting to None. | - | - |
| validate | g64s_w32 | list | pass | end | C1 U R1 | make_user: accepts any input (no type restriction on parameter). | - | - |
| validate | t2_rec | list | pass | end | C1 U R1 | make_user: accepts any input (no type restriction on parameter). | - | - |
| validate | t2_rec2 | list | pass | end | C1 U R1 | make_user: accepts any input (no type restriction on parameter). | - | - |
| validate | t2_units | list | pass | end | C1 U R1 | make_user: accepts any input (no type restriction on parameter). | - | - |
| validate | t2_units2 | list | pass | end | C1 U R1 | make_user: accepts any input (no type restriction on parameter). | - | - |
| version | g64s_w32 | list | FAIL | end | C1 U R4 | In the source's words: Compare two version strings, each one or more non-negative integers separated by dots ( | - | - |
| version | t2_rec | list | FAIL | end | C1 U R4 | In the source's words: Compare two version strings, each one or more non-negative integers separated by dots ( | - | - |
| version | t2_rec2 | list | FAIL | end | C1 U R4 | In the source's words: Compare two version strings, each one or more non-negative integers separated by dots ( | - | - |
| version | t2_units | list | pass | end | C1 U R4 | In the source's words: Compare two version strings, each one or more non-negative integers separated by dots ( | - | - |
| version | t2_units2 | list | pass | end | C1 U R4 | In the source's words: Compare two version strings, each one or more non-negative integers separated by dots ( | - | - |
| weekdays | g64s_w32 | facts | pass | end | - |  | datetime@m6 | - |
| weekdays | g64s_w32 | list | pass | end | - |  | datetime@m6 | - |
| winner | g64s_w32 | list | FAIL | end | C1 U R5 | winner: returns None otherwise. | - | - |
| winner | t2_rec | list | pass | end | C1 U R5 | winner: returns None otherwise. | - | - |
| winner | t2_rec2 | list | pass | end | C1 U R5 | winner: returns None otherwise. | - | - |
| winner | t2_units | list | pass | end | C1 U R5 | winner: returns None otherwise. | - | - |
| winner | t2_units2 | list | FAIL | guard | guard@8: noedit R1 |  | - | - |
| wrap | g64s_w32 | list | pass | end | C1 U R5 | wrap: words of a line are joined by one space, and each line takes as many next words as fit. | - | - |
| wrap | t2_rec | list | pass | end | C1 U R5 | wrap: words of a line are joined by one space, and each line takes as many next words as fit. | - | - |
| wrap | t2_rec2 | list | pass | end | C1 U R5 | wrap: words of a line are joined by one space, and each line takes as many next words as fit. | - | - |
| wrap | t2_units | list | pass | end | C1 U R5 | wrap: words of a line are joined by one space, and each line takes as many next words as fit. | - | - |
| wrap | t2_units2 | list | pass | end | C1 U R5 | wrap: words of a line are joined by one space, and each line takes as many next words as fit. | - | - |

## N1 notes on passing runs (for inspection)

| task | run | arm | token | path | error line |
|---|---|---|---|---|---|
| weekdays | g64s_w32 | facts | datetime | /tmp/w/days.py | NameError: name 'datetime' is not defined. Did you forget to import 'datetime'? |
| weekdays | g64s_w32 | list | datetime | /tmp/w/days.py | NameError: name 'datetime' is not defined. Did you forget to import 'datetime'? |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | common | /tmp/w/names.py | test_tags (unittest.loader._FailedTest.test_tags) ... ERROR |
| extract | t2_units2 | list | common | /tmp/w/names.py | ls: cannot access '/tmp/w/common.py': No such file or directory |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | common | /tmp/w/names.py | test_tags (unittest.loader._FailedTest.test_tags) ... ERROR |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | common | /tmp/w/names.py | fatal: path 'common.py' does not exist in 'HEAD' |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | common | /tmp/w/names.py | ModuleNotFoundError: No module named 'common' |
| extract | t2_units2 | list | common | /tmp/w/names.py | test_tags (unittest.loader._FailedTest.test_tags) ... ERROR |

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