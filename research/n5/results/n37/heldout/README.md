# The held-out task set (n37)

**This set is held out.** It is never used for diagnosis, prompt design, lessons, approach lists, config figures or
any other tuning. It is run only to confirm a result already decided on the 32 E2E-2 tasks: a gain counts only if it
also holds here, on tasks nobody tuned against. Nobody reads its transcripts to find out why a task failed: a failure
found here is diagnosed on E2E-2 or on a dry-run task, never on this set.

## What it is

The 34 Python exercises of the Aider Polyglot benchmark (exercism practice exercises), in E2E-2's task shape:

| field | content |
|---|---|
| `name` | the exercise slug (`zebra-puzzle`) |
| `prompt` | the exercise's `.docs/introduction.md`, `instructions.md` and `instructions.append.md` (those present, in that order, as aider's benchmark joins them; `hints.md` left out), unedited, joined by a blank line, then `Write your solution in <module>.py.` |
| `files` | the stub `<module>.py`, plus any other top-level `.py` file the tests import (paasio: `test_utils.py`) |
| `editable` | `<module>.py` |
| `hidden` | `<module>_test.py`, unedited, never shown to the agent |
| `solution` | `.meta/example.py`, as `<module>.py`, never shown to the agent |

- Source: https://github.com/Aider-AI/polyglot-benchmark at commit `7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f`, path
  `python/exercises/practice`.
- Licence: MIT, from the upstream track (exercism/python). The polyglot-benchmark repository has no licence file at
  this commit. Its README credits all content to Exercism's tracks and points to their licences.
- Validation: the harness's own scorer (`e2e1.check_hidden`: bubblewrap box, own network namespace, strict unittest
  runner), run twice with identical results. Every stub fails its hidden test and every reference passes it, so none
  was dropped.
- Identity: `suite_sha256` `d168388cccb9c65f3e50543303135a1c2a68b73679be46aae3db7cfd4486e111`, over every field of
  every task (`e2e1.heldout_sha256`). The trusted copy is the constant `e2e1.HELDOUT_SHA256` in the code, not the
  digest inside the file. Per-task hashes and the file's own hash are in `MANIFEST.json`.

`heldout_tasks.json` holds the hidden tests and the reference solutions in clear text. It is listed in
`e2e1.PROTECTED`, so no agent box may show it, and it is loaded as JSON data only (`e2e1.heldout_tasks`), never imported.
It is refused if its tasks no longer give `e2e1.HELDOUT_SHA256`.

## Running it (confirmation only)

```
python3 tools/measuring_lock.py run -- python3 research/n5/results/claude_backend/e2e1/e2e1.py run \
    --engine kat --suite heldout --work /var/tmp/carthage-e2e/<row> --out <record>.json
python3 research/n5/results/claude_backend/e2e1/e2e1.py run --engine fake --suite heldout --work ... --out ...  # dry run
```

The search loop's prompts, its approach list and any lessons file must name no task, file or function of this set:
`python3 research/n5/results/n36/evolve/evolve.py hygiene --config <config.json> [--lessons FILE ...]`
(evolve `run` and `score` refuse such a config).
