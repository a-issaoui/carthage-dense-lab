# R1: commands the client refuses for want of a permission rule (G684 R1, G687, G699 a) (2026-11-20)

Register: FIXES G684 R1 (with G687, G699 a). Evidence: research/n5/results/n37/r1_t0/rejections.txt, written by
rejections.py beside it (read-only; the refusal classes are tools/t0_replay.py's).

Status: written, **not built, not run**. No test, lint or client run was made (a timed GPU queue held the host);
the three changed Python files compile. The client's rule syntax is proved only by the real-client test below.

## Evidence [measured]
13 recorded E2E-2 rows of n37 (held-out and dry runs excluded): 7 in the standard permission condition, 6 `free`.

| | Standard, 7 rows | `free`, 6 rows |
|---|---|---|
| Task runs / replies | 142 / 1,344 | 65 / 528 |
| Permission refusals (`requires approval`, alone or as the named part of a compound command) | 84 | 0 |
| Every other client refusal (newline in quotes 153, brace with quote 31, redirection 11, blocked path 2) | 197 | 0 |
| Replies that held a refused call | 48 (3.6%) | 0 |
| Their output tokens / wall | 7,757 / 402 s | 0 |

Per row (refusals, in failing tasks, refused replies, tokens, seconds): combined r1 23, 14, 11, 1,832, 91; r2 13, 1,
7, 1,038, 55; r3 17, 1, 10, 1,615, 87; armA 11, 3, 10, 1,419, 79; armB 4, 4, 2, 297, 15; t1_noselfcheck 16, 14, 8,
1,556, 75; preflight_slugify 0. A full row loses 7 to 11 replies and 55 to 91 s of about 3,000 to 3,300 s.

Refused parts by form (85 parts in 84 refusals): `echo "exit: $?"` after an allowed command 33; `git -C DIR ls-files`
10; `git -C DIR ls-tree` 8 and plain `git ls-tree` 4; `git -C DIR branch -a` 7; `stash list` 5; `fsck` 4; bare
`tag` 3; `xxd` 3; `find` under /tmp outside the work directory 3; bare `reflog` 2; `git add` + `git commit` 2; 1 not
attributed.

Per task (standard rows; `free` outcome beside it):

| Task | Runs / pass | Refusals | Runs with one (failing) | Refused replies / all | Tokens | Seconds | `free` |
|---|---|---|---|---|---|---|---|
| template | 6 / 2 | 37 | 5 (3) | 18 / 107 | 2,740 | 144 | 2 of 3 |
| grep | 3 / 3 | 18 | 3 (0) | 6 / 24 | 1,317 | 57 | 2 of 2 |
| csvreport | 4 / 4 | 8 | 4 (0) | 4 / 20 | 634 | 32 | 3 of 3 |
| undo | 5 / 2 | 5 | 1 (0) | 4 / 130 | 454 | 25 | 0 of 2 |
| flatten | 4 / 0 | 3 | 1 (1) | 3 / 25 | 767 | 36 | 4 of 4 |
| getpath | 4 / 0 | 3 | 3 (3) | 3 / 102 | 459 | 26 | 4 of 4 |
| logstats | 5 / 0 | 3 | 1 (1) | 3 / 36 | 311 | 18 | 0 of 2 |
| rle | 3 / 3 | 3 | 3 (0) | 3 / 27 | 318 | 23 | 2 of 2 |
| movefn, base, config | 15 / 15 | 4 | 3 (0) | 4 / 134 | 757 | 42 | 5 of 5 |
| slugify, median, ringbuffer | 15 / 15 | 0 | 0 | 0 | 0 | 0 | 8 of 8 |

8 failing runs hold a refusal; 37 of the 84 refusals are in them, 29 of those in the three failing template runs
(13 refusals in 6 of 14 replies, 11 in 4 of 8, 4 in 2 of 11). getpath's three are one refusal each at reply 22 of
24 or 25 in a run that times out: not its cause. After a refused reply the next reply is refused again 17 times of
48 (35%), 8 of them with the same call.

## Mechanism (from the harness source and the records)
- `claude_cmd` (research/n5/results/claude_backend/e2e1/e2e1.py) starts the client with `-p --bare --tools
  Bash,Read,Edit --permission-mode acceptEdits --allowedTools <ALLOWED + git_read_rules + run> --disallowedTools
  <DENIED>`. In `-p` nobody answers a prompt, so a Bash command that neither the client's own read-only check nor an
  allow rule admits comes back as `This command requires approval`. row.sh adds nothing: it passes the variant.
- The client checks each part of a compound command by itself and names the part it refuses. `python3 X; echo
  "exit: $?"`: python3 has a rule, the echo part is named (33). Plain echo with a literal argument ran 33 times with
  no rule, so the client's own check stops at the `$?`.
- G635's rules cover `git -C DIR` for log, show, diff, status, blame, rev-parse only: those ran (show 20, log 18,
  diff 5, with -C). ls-files has a rule in its plain form only. Plain `git branch -a` (2) and `git stash list` (1)
  ran by the client's own check; their -C forms were refused. Plain `git ls-tree` was refused 4 times.
- `free` (and `open`) replace all of it by `--permission-mode bypassPermissions`: 0 refusals of any class in 528
  replies. The cause is therefore wholly the client configuration the harness sets.

## Decision: (a) the harness's client rules. No server reminder for this class.
1. The refusal is decided in the client before the server sees anything; the server reads it one request later.
   A tail reminder cannot give back the refused reply, which is the cost measured above (48 replies). It could act
   only on the 17 follow-up refusals.
2. With the rules below, 69 of the 84 refusals have a rule [calc, prefix model]. What a reminder could still act
   on is about 15 refusals in 7 rows: under what a T1 can show.
3. The remaining route, `free`, is measured and not confirmed as a configuration (t2_free: 24 of 32 against 22, 21,
   22, weekdays lost three times of three once no multi-line command was refused). This change leaves the
   validator classes as they are, so that loss is not expected here.
4. A reminder that names an admissible form would have to carry the harness's allow list inside the server. The
   allow list belongs to whoever starts the client; the server stays unaware of it.

A server reminder remains the candidate for the validator classes (197 refusals, no rule can lift them, the
VALIDATOR sentence in the system prompt notwithstanding): a separate row with its own T0, not this change.

## Change (harness only; no server, kernel, dispatch or VRAM change)
research/n5/results/claude_backend/e2e1/e2e1.py:
- `GIT_READ` gains `ls-files`, `ls-tree`, `fsck`, `stash list`, `branch -a` (the -C rules on `.` and SHORT follow
  from `git_read_rules`, unchanged).
- `ALLOWED` gains `Bash(git ls-tree:*)`, `Bash(git fsck:*)`, `Bash(echo:*)`.
- `DENIED` gains `Bash(git *--lost-found*)` (fsck's one writing flag) and, for each flag that turns `branch -a ...`
  into a write (`BRANCH_WRITE`: delete, move, copy, force, upstream, description), `Bash(git *branch -a* FLAG*)`.
- Left refused on purpose: bare `tag` and `reflog` (a prefix rule would also pass `tag NAME`), `xxd`, any git write,
  paths outside the work directory.

Rule syntax: only forms the repository already uses and its real-client test already proves: the prefix rule
`Bash(PREFIX:*)` and the deny glob `Bash(git *X*)`. Not proved anywhere in the repository, so the real-client test
decides and nothing is claimed before it runs: (1) whether an allow rule on echo admits an argument with `$?`;
(2) whether a deny glob with three `*` matches as written; (3) whether an exact rule (no `:*`) exists, which would
let bare `tag` and `reflog` in: to look up in the client's documentation, not guessed here.

The box is untouched: same bubblewrap mounts, same network namespace, same permission mode. Under the `run` variant
the agent already executes any python3 inside the box, so the allow list is no boundary there; the rules still add
only read-only forms, and the deny rules keep that true for the prefixes that could be extended into a write.

User-settable: the same three lists are plain `--allowedTools` / `--disallowedTools` arguments; anyone running the
client non-interactively against Carthage can pass them. tools/claude_code.py (the interactive launcher) sets no
permission flag and needs none: there the user answers the prompt.

## Prediction
- Numerics tier: none. No engine or server byte changes; the prompt bytes are unchanged (the rules are client
  flags, not prompt text). Tokens differ only downstream of a command that now runs instead of being refused.
- T0 [calc, prefix model in rejections.py]: 84 refusals become 15 (bare tag 3, xxd 3, find outside the work
  directory 3, bare reflog 2, git add / commit 2, fsck --lost-found 1, unattributed 1). If the echo rule does not
  admit `$?`: 48 remain, and the cancel rule below applies to the echo part.
- Per full row [calc from the measured rows]: 6 to 9 fewer refused replies, 900 to 1,500 fewer output tokens, 45 to
  75 s, about 2% of the row's wall.
- Score [estimate]: template is the one task whose failing runs are mostly refusals (2 of 6 pass; 2 of 3 in
  `free`): +0 to +1 task per row. flatten, getpath: no change expected from this alone (their `free` recoveries
  came with the validator refusals gone too). No always-passing task changes: grep, csvreport, rle, movefn, base,
  config pass in every run with their refusals and in every `free` run without them.

## Tests first
tests/test_e2e1_harness.py:
1. `test_r1_the_refused_read_only_forms_have_a_rule_and_their_writing_forms_a_deny` (new, CPU, no client): each new
   form has its -C rule on both directories; the three plain rules; no duplicate; no rule is the bare name of a
   subcommand that also writes; no rule names a path beyond SHORT; the deny list holds --lost-found and every
   BRANCH_WRITE flag; `free` and the plan mode carry none of it.
2. `test_g635_read_only_git_with_dash_c_is_allowed_and_every_writing_form_denied`: its set of allowed git forms is
   now exact (equality, where it was a subset).
3. `test_g635_the_clients_own_matcher_runs_read_only_git_and_denies_every_writing_form` (the real client on the fake
   engine, CPU only): GIT_READ_CMDS gains the ten refused shapes of T0 (both `; echo "exit: $?"` tails among
   them); `R1_WRITE_CMDS` must be refused: `branch -a` followed by -m, -c, --copy, `fsck --lost-found`, `stash list;
   stash drop`, `stash push`, and a commit inside `echo "$(...)"` and inside backticks; afterwards the repository
   still has one commit, the one branch and no lost-found directory.

Test 3 is the proof of the rule syntax. If a new read form is refused or a write form runs, the rule is corrected
or dropped before any GPU row.

## Validation
Tier 1 is harness-only: lint, the three tests, and the real-client test (no GPU, about a minute). Codex review of
the diff. Then T1, rule written first, in the standard combined condition
(`run,short,terse,validator,selfcheck,lessons`), same server binary as the reference:
- Targets (most refusals): template, grep, csvreport, undo, flatten, getpath, logstats, rle.
- Guards: slugify, median, csvreport, ringbuffer, base.
- Reference: the three combined rows already recorded on the same server and variant (no rerun; valid while the
  binary and the suite digest are unchanged), read through rejections.py.
- Confirm: permission refusals on the targets fall by at least 70% against the reference mean, every guard passes,
  no target that passed 3 of 3 fails.
- Cancel: a guard fails; or a target that passed 3 of 3 fails twice of two (one rerun alone); or the refusals fall
  by less than 50% (then the prefix model is wrong: read the remaining wordings before anything else).
- Echo part alone: if test 3 shows the rule does not admit `$?`, the echo rule is removed and that part (33 of 84)
  goes to the validator-class reminder row instead.

## Not in this change
The validator classes (197). Bare `tag` and `reflog` (5), pending the exact-rule lookup. `xxd` (3; it can write with
-r). The `Error: ` prefix arm (G687).
