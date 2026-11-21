# The second development set (n37, N5 G744 b)

**This set is for development.** Unlike the held-out set it may be diagnosed freely: transcripts read, failures
classified, server rules switched on and off against it. It exists because rules developed on the 32 E2E-2 tasks did
not transfer to the held-out set (G744). It shares no exercise with either: `tests/test_devset2.py` checks the names.

## What it is

23 exercises of the Aider Polyglot benchmark (exercism practice exercises) in Go and Rust, in the held-out set's task
shape plus two fields:

| field | content |
|---|---|
| `name` | the exercise slug |
| `lang` | `rust` / `go` |
| `check` | the hidden-test runner, a key of `lang_runners.RUNNERS` (`cargo-test`, `go-test`); a name, never a command |
| `prompt` | the exercise's `.docs/introduction.md`, `instructions.md` and `instructions.append.md` (those present, in that order), unedited, joined by a blank line, then `Write your solution in <files.solution of .meta/config.json>.` |
| `files` | every file of the exercise outside its dot directories that is not a test: the stub, `go.mod` / `Cargo.toml`, support files |
| `editable` | `files.solution` of `.meta/config.json` |
| `hidden` | the test files, unedited, never shown to the agent (Go: every `*_test.go`, the case tables included; Rust: `tests/*.rs`) |
| `solution` | the track's reference (`.meta/example.*`) under the solution file's name, never shown to the agent |

- Source: https://github.com/Aider-AI/polyglot-benchmark at commit `7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f` (the held-out set's commit), paths `<lang>/exercises/practice`.
- Licence: MIT, from the upstream tracks (exercism/go, exercism/rust). The polyglot-benchmark repository has no licence
  file at this commit. Its README credits all content to Exercism's tracks and points to their licences.
- Tasks per language: rust 12, go 11. An exercise present in several kept languages is kept once, in the first of
  ['rust', 'go'] that validates it.
- Validation: the harness's own scorer (`e2e1.check_hidden` -> `check_runner`: bubblewrap box, own network namespace,
  the runner's command), run twice with identical results. Every kept stub fails its hidden tests and every kept
  reference passes them. Toolchains: go version go1.26.5 (Red Hat 1.26.5-1.el10_2) linux/amd64; cargo 1.92.0 (344c4567c 2025-10-21) (Red Hat 1.92.0-1.el10); rustc 1.92.0 (ded5c06cf 2025-12-08) (Red Hat 1.92.0-1.el10).
- Dropped: 46 exercises of the kept languages, each with its reason in `MANIFEST.json` (`dropped`), and whole
  languages (`languages_dropped`):
  - a held-out exercise: go/beer-song, go/book-store, go/bottle-song, go/bowling, go/connect, go/dominoes, go/food-chain, go/forth, go/paasio, go/pig-latin, go/poker, go/pov, go/react, go/scale-generator, go/simple-linked-list, go/transpose, go/tree-building, go/two-bucket, go/variable-length-quantity, go/wordy, go/zebra-puzzle, rust/book-store, rust/bowling, rust/dot-dsl, rust/forth, rust/grade-school, rust/grep, rust/pig-latin, rust/poker, rust/react, rust/robot-name, rust/scale-generator, rust/two-bucket, rust/variable-length-quantity, rust/wordy
  - needs external crates: rust/alphametics, rust/decimal, rust/gigasecond, rust/simple-cipher
  - the reference fails its hidden tests: go/counter
  - the same exercise is kept in rust: go/say
  - the stub already passes its hidden tests: go/ledger, go/markdown
  - the stub's visible signature contradicts the reference's, which the hidden tests follow: go/hexadecimal, go/octal, go/trinary
  - language python: the held-out set itself (never opened here)
  - language cpp: every stub is an empty namespace: the API exists only in the test file, which is hidden, so a task would be underdetermined (two exercises also need Boost, which is not installed)
  - language java: the tests need Gradle with junit-bom 5.10.0 and assertj-core 3.25.1; neither Gradle nor those jars are available offline inside the box
  - language javascript: the tests need jest and babel from npm; not installed, and rewriting the tests for `node --test` would not be the upstream tests
- Identity: `suite_sha256` `483aafde523ae8e436ff3617d128615aa7cfead2d144bd84b877c0f428e17b61`, over every field of every task (`e2e1.heldout_sha256(tasks, DEVSET2_FIELDS)`).
  The trusted copy is the constant `e2e1.DEVSET2_SHA256`. Per-task hashes are in `MANIFEST.json`.

`devset2_tasks.json` holds the hidden tests and the reference solutions in clear text. It is listed in
`e2e1.PROTECTED`, so no agent box may show it, and it is loaded as JSON data only (`e2e1.devset2_tasks`).

## Scoring

A task is passed when its runner's command exits 0 in the box, every test its hidden files define ran, and none did
not pass (a skipped or ignored test is not passed). Go: `go test -json -vet=off -count=1 .` Rust:
`cargo test --offline --test <each hidden target> -- --include-ignored` (upstream marks every test but the first
`#[ignore]`). The scored copy leaves out the agent's own test files, build output and build scripts, and restores
every shipped file that is not editable.

## Running it

```
python3 tools/measuring_lock.py run -- python3 research/n5/results/claude_backend/e2e1/e2e1.py run \
    --engine kat --suite devset2 --variant build,<the row's other variants> --work <scratch>/<row> --out <record>.json
```

`build` lets the agent run `go` and `cargo` itself on the visible files, offline. Rebuild (same digest expected):
`python3 -I research/n5/results/n37/devset2/build_devset2.py --src <clone>`.
