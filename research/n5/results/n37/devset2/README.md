# The second development set (n37, N5 G744 b; version 2: G751 a)

**This set is for development.** Unlike the held-out set it may be diagnosed freely: transcripts read, failures
classified, server rules switched on and off against it. It exists because rules developed on the 32 E2E-2 tasks did
not transfer to the held-out set (G744). It shares no exercise with either: `tests/test_devset2.py` checks the names.

## What it is

60 exercises of the Aider Polyglot benchmark (exercism practice exercises) in cpp, go, java, javascript, rust, in the held-out set's task
shape plus two fields:

| field | content |
|---|---|
| `name` | the exercise slug |
| `lang` | `cpp` / `go` / `java` / `javascript` / `rust` |
| `check` | the hidden-test runner, a key of `lang_runners.RUNNERS` (`cargo-test`, `cmake-test`, `go-test`, `gradle-test`, `jest-test`); a name, never a command |
| `prompt` | the exercise's `.docs/introduction.md`, `instructions.md` and `instructions.append.md` (those present, in that order), unedited, joined by a blank line, then `Write your solution in <files.solution>.` |
| `files` | every file of the exercise outside its dot directories that is not a test: the stub and the build files |
| `editable` | `files.solution` of `.meta/config.json` |
| `hidden` | the test files, unedited, never shown to the agent (see `MANIFEST.json`, `conversion.hidden`) |
| `solution` | the track's reference under the solution file's name, never shown to the agent |

- Source: https://github.com/Aider-AI/polyglot-benchmark at commit `7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f` (the held-out set's commit), paths `<lang>/exercises/practice`.
- Licence: MIT, from the upstream tracks (exercism/cpp, go, java, javascript, rust). The polyglot-benchmark repository
  has no licence file at this commit. Its README credits all content to Exercism's tracks and points to their licences.
- Tasks per language: cpp 9, go 12, java 13, javascript 13, rust 13. An exercise is kept once. Its language is chosen by a fixed rule over the validation
  results alone (`build_devset2.assign`): exercises with the fewest validated languages first, each to the language
  with the fewest tasks so far, a tie to the first of ['cpp', 'go', 'java', 'javascript', 'rust'].
- **C++ is the last resort**: it keeps an exercise only when no other language validates it. All 22 C++ stubs outside
  the held-out names declare no function (measured at this commit), so the names and signatures a C++ task is judged
  on appear only in its hidden test file and, in part, in its statement. A C++ result is read apart from the others.
- Validation: the harness's own scorer (`e2e1.check_hidden` -> `check_runner`: bubblewrap box, own network namespace,
  the runner's command), run twice with identical results, on every exercise in every language before the choice.
  Every kept stub fails its hidden tests and every kept reference passes them. Toolchains: go version go1.26.5 (Red Hat 1.26.5-1.el10_2) linux/amd64; cargo 1.92.0 (344c4567c 2025-10-21) (Red Hat 1.92.0-1.el10); rustc 1.92.0 (ded5c06cf 2025-12-08) (Red Hat 1.92.0-1.el10); v22.23.4; openjdk 21.0.12 2026-07-21 LTS; cmake version 3.31.8; GNU Make 4.4.1; c++ (GCC) 14.3.1 20251022 (Red Hat 14.3.1-4); boost-devel-1.83.0-8.el10.x86_64.
- Offline dependencies: `e2e1.DEVSET2_DEPS` (the environment variable `CARTHAGE_DEVSET2_DEPS`, else its default),
  prepared by `prepare_deps.py` from `deps_recipe/` and pinned by `e2e1.DEVSET2_DEPS_SHA256` `25e4fb1c1423d53b9f6cd4165ad936fc0903da411acbd01ecfc56d9e4d49c221`. A run or a
  score with another directory is refused. Parts and their digests: `MANIFEST.json`, `deps`.
- Dropped: 131 (language, exercise) pairs, each with its reason in `MANIFEST.json` (`dropped`):
  - a held-out exercise (90): cpp/grade-school, cpp/phone-number, cpp/robot-name, cpp/zebra-puzzle, go/beer-song,
    go/book-store, go/bottle-song, go/bowling, go/connect, go/dominoes, go/food-chain, go/forth, go/paasio,
    go/pig-latin, go/poker, go/pov, go/react, go/scale-generator, go/simple-linked-list, go/transpose,
    go/tree-building, go/two-bucket, go/variable-length-quantity, go/wordy, go/zebra-puzzle, java/affine-cipher,
    java/book-store, java/bottle-song, java/bowling, java/connect, java/dominoes, java/food-chain, java/forth,
    java/go-counting, java/hangman, java/phone-number, java/pig-latin, java/poker, java/pov, java/react,
    java/rest-api, java/sgf-parsing, java/simple-linked-list, java/transpose, java/tree-building, java/two-bucket,
    java/variable-length-quantity, java/wordy, java/zebra-puzzle, java/zipper, javascript/affine-cipher,
    javascript/beer-song, javascript/book-store, javascript/bottle-song, javascript/bowling, javascript/connect,
    javascript/food-chain, javascript/forth, javascript/go-counting, javascript/grade-school, javascript/grep,
    javascript/list-ops, javascript/phone-number, javascript/pig-latin, javascript/poker, javascript/react,
    javascript/rest-api, javascript/robot-name, javascript/scale-generator, javascript/simple-linked-list,
    javascript/transpose, javascript/two-bucket, javascript/variable-length-quantity, javascript/wordy,
    javascript/zebra-puzzle, javascript/zipper, rust/book-store, rust/bowling, rust/dot-dsl, rust/forth,
    rust/grade-school, rust/grep, rust/pig-latin, rust/poker, rust/react, rust/robot-name, rust/scale-generator,
    rust/two-bucket, rust/variable-length-quantity, rust/wordy
  - the reference fails its hidden tests (3): cpp/parallel-letter-frequency, go/counter,
    javascript/palindrome-products
  - the same exercise is kept (31): cpp/all-your-base, cpp/bank-account, cpp/circular-buffer, cpp/complex-numbers,
    cpp/crypto-square, cpp/dnd-character, cpp/gigasecond, cpp/kindergarten-garden, cpp/meetup, cpp/queen-attack,
    cpp/space-age, cpp/sublist, java/alphametics, java/kindergarten-garden, java/ocr-numbers,
    java/palindrome-products, java/protein-translation, java/resistor-color-trio, java/twelve-days, java/word-search,
    javascript/alphametics, javascript/house, javascript/ocr-numbers, javascript/queen-attack,
    javascript/rational-numbers, javascript/say, javascript/state-of-tic-tac-toe, javascript/word-search,
    rust/alphametics, rust/parallel-letter-frequency, rust/say
  - the stub already passes its hidden tests (4): go/ledger, go/markdown, java/ledger, javascript/ledger
  - the stub's visible signature contradicts the reference's, which the hidden tests follow (3): go/hexadecimal,
    go/octal, go/trinary
  - language python: the held-out set itself (never opened here)
- Identity: `suite_sha256` `fe523fd8ae6de0fa4933f3ebf0353ce6a0b2da387a66c4ef424aa66922a6fac0`, over every field of every task (`e2e1.heldout_sha256(tasks, DEVSET2_FIELDS)`).
  The trusted copy is the constant `e2e1.DEVSET2_SHA256`. Per-task hashes are in `MANIFEST.json`.

`devset2_tasks.json` holds the hidden tests and the reference solutions in clear text. It is listed in
`e2e1.PROTECTED`, so no agent box may show it, and it is loaded as JSON data only (`e2e1.devset2_tasks`). A file that
several tasks ship with the same bytes (the C++ test framework's header) is stored once, under `shared`.

## Scoring

A task is passed when its runner's command exits 0 in the box, every test its hidden files define ran, and none did
not pass (a skipped or ignored test is not passed). The scored copy takes the language's source files from the
agent's tree and nothing else: no test file, build file, build output or tool configuration of the agent's. Every
shipped file that is not editable is written back as shipped, then the hidden tests are written.

| runner | command in the box | tests upstream ships disabled |
|---|---|---|
| `go-test` | `go test -json -vet=off -count=1 .` | none |
| `cargo-test` | `cargo --config <deps>/cargo/config.toml test --offline --test <each hidden target> -- --include-ignored` | `#[ignore]`: run by the flag |
| `jest-test` | `node <deps>/js/node_modules/jest/bin/jest.js --ci --json --runTestsByPath <hidden>` | `xtest(` becomes `test(` in the scored copy, as the benchmark's `npm-test.sh` does |
| `gradle-test` | `<deps>/gradle-8.7/bin/gradle --offline --no-daemon test` | the `@Disabled("...")` lines are removed in the scored copy, as the benchmark does |
| `cmake-test` | `cmake -DEXERCISM_RUN_ALL_TESTS=1 -G "Unix Makefiles"` then `make` (the build runs the tests) | the define enables them |

## Running it

```
python3 tools/measuring_lock.py run -- python3 research/n5/results/claude_backend/e2e1/e2e1.py run \
    --engine kat --suite devset2 --variant build,<the row's other variants> --work <scratch>/<row> --out <record>.json
```

`build` lets the agent run `cargo`, `cmake`, `make`, `go`, `gradle`, `node`, `npm`, `npx`, `jest` itself on the visible files, offline, with the same dependency directory
read-only in its box. Rebuild (same digest expected):
`python3 -I research/n5/results/n37/devset2/build_devset2.py --src <clone>`. Check every task again (minutes):
`CARTHAGE_TEST_DEVSET2_SET=1 python3 -m pytest -q tests/test_devset2.py`.
