#!/usr/bin/env python3
"""Build the second development set (N5 G744 b; version 2: G751 a) from a clone of the Aider Polyglot benchmark.

    python3 -I build_devset2.py --src <clone of polyglot-benchmark at COMMIT, without python/> [--jobs N]

Reads the clone as data (nothing of it is imported or run on the host), converts the exercises of the kept languages
to the held-out set's task shape plus `lang` and `check`, validates each one with the harness's own scorer
(e2e1.check_hidden -> check_runner: the bubblewrap box, no network, the pinned offline dependency directory) twice,
gives each exercise one language (assign) and writes devset2_tasks.json, MANIFEST.json and README.md beside this
file. It prints the suite digest: the trusted copy is the constant e2e1.DEVSET2_SHA256.
The python/ directory of the clone is the held-out set's source and is never opened: only the held-out NAMES are
read, from that set's MANIFEST.json. The dependency directory is prepared by prepare_deps.py.
"""
import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import tomllib
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
URL = "https://github.com/Aider-AI/polyglot-benchmark"
COMMIT = "7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f"
FETCHED = "2026-11-21, shallow sparse clone (python/ excluded)"
DOCS = ("introduction.md", "instructions.md", "instructions.append.md")  # the held-out set's recipe, in this order
# The kept languages, in the order that breaks a tie of the balance rule (assign). hidden: the test files; omit:
# files that are not part of a task (Java: the Gradle wrapper, which would download Gradle and holds a binary jar;
# the scorer and the agent's box have that Gradle version unpacked, offline).
TRACKS: dict[str, dict[str, Any]] = {
    "cpp": {"check": "cmake-test", "hidden": lambda rel: "/" not in rel and rel.endswith("_test.cpp")},
    "go": {"check": "go-test", "hidden": lambda rel: rel.endswith("_test.go")},
    "java": {"check": "gradle-test", "hidden": lambda rel: rel.startswith("src/test/"),
             "omit": lambda rel: rel in ("gradlew", "gradlew.bat") or rel.startswith("gradle/")},
    "javascript": {"check": "jest-test", "hidden": lambda rel: rel.endswith(".spec.js")},
    "rust": {"check": "cargo-test", "hidden": lambda rel: rel.startswith("tests/")},
}
# A language whose stubs declare nothing keeps an exercise only when no other language validates it (assign): measured
# at this commit, 22 of the 22 C++ stubs outside the held-out names declare no function, so the names and signatures
# a C++ task is judged on exist only in its hidden test file (the reason version 1 dropped the language).
LAST_RESORT = ("cpp",)
LANGUAGES_DROPPED = {"python": "the held-out set itself (never opened here)"}
SHARED_MIN = 50_000  # a shipped file of at least this many characters that several tasks hold is stored once


def load_e2e1() -> Any:
    spec = importlib.util.spec_from_file_location("e2e1", ROOT / "research/n5/results/claude_backend/e2e1/e2e1.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def excluded_names(e2e1: Any) -> dict[str, str]:
    """Exercise slugs the set may not hold, with the reason: the held-out names (from its manifest: the same slug in
    another language is the same statement) and the E2E-2 names."""
    held = json.loads((ROOT / "research/n5/results/n37/heldout/MANIFEST.json").read_text())["tasks"]
    out = {t["name"]: "the name of an E2E-2 task" for t in e2e1.e2e2_tasks().TASKS}
    out.update({t["name"]: "a held-out exercise (the same statement in another language)" for t in held})
    return out


def read_text(d: Path, rel: str) -> str:
    """A file of the exercise's dot directories (its statement, its reference), never through a link (G751 j)."""
    p = d
    for part in Path(rel).parts:
        p = p / part
        if p.is_symlink():
            raise SystemExit(f"{d.name}: {rel} is reached through a symbolic link: refused")
    return p.read_bytes().decode("utf-8")


def read_tree(d: Path, omit: Any = lambda rel: False) -> dict[str, str] | str:
    """The exercise's regular files outside its dot directories, as text; a string = why it cannot be read as such."""
    out = {}
    for p in sorted(d.rglob("*")):
        rel = p.relative_to(d)
        if rel.parts[0].startswith(".") or omit(rel.as_posix()):
            continue
        if p.is_symlink():
            return f"{rel.as_posix()} is a symbolic link"
        if p.is_file():
            try:
                out[rel.as_posix()] = p.read_bytes().decode("utf-8")
            except UnicodeDecodeError:
                return f"{rel.as_posix()} is not UTF-8 text"
    return out


def crates(text: str) -> list[str]:
    """The external crates a Cargo.toml names."""
    data = tomllib.loads(text)
    tables = ("dependencies", "dev-dependencies", "build-dependencies")
    return sorted({name for key in tables for name in data.get(key, {})})


def go_arity(text: str) -> dict[str, tuple[int, int]]:
    """Each top-level Go function or method of a file: name -> (number of parameters, number of results)."""
    def closing(i: int) -> int:  # the index of the parenthesis that closes the one at i
        depth = 0
        for j in range(i, len(text)):
            depth += {"(": 1, ")": -1}.get(text[j], 0)
            if depth == 0:
                return j
        return len(text) - 1

    def count(inner: str) -> int:  # the comma-separated items of a list, nested brackets apart
        depth, n = 0, 1 if inner.strip() else 0
        for c in inner:
            depth += {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}.get(c, 0)
            n += c == "," and depth == 0
        return n

    out = {}
    for m in re.finditer(r"^func (?:\([^)]*\) )?(\w+)\(", text, re.M):
        end = closing(m.end() - 1)
        results = text[end + 1:text.find("{", end)].strip()
        n_results = count(results[1:results.rfind(")")]) if results.startswith("(") else 1 if results else 0
        out[m.group(1)] = (count(text[m.end():end]), n_results)
    return out


def reference(lang: str, d: Path, examples: list[str], editable: list[str]) -> dict[str, str] | str:
    """The reference solution, under the names it is written at; a string = why there is none."""
    solution = {}
    for ex in examples:
        if lang == "java":  # .meta/src/reference/java/<path> is src/main/java/<path> (a reference may add classes)
            parts = Path(ex).parts
            if parts[:4] != (".meta", "src", "reference", "java"):
                return f"the reference {ex} is not under .meta/src/reference/java"
            solution[Path("src/main/java", *parts[4:]).as_posix()] = read_text(d, ex)
            continue
        same = [n for n in editable if Path(n).suffix == Path(ex).suffix]  # the solution file of the same type
        if len(same) != 1 or same[0] in solution:
            return f"no single solution file for the reference {ex}"
        solution[same[0]] = read_text(d, ex)
    if lang == "rust" and (d / ".meta/Cargo-example.toml").is_file():  # the reference's own crates
        if "Cargo.toml" not in editable:
            return "the reference needs its own Cargo.toml, which is not a solution file"
        solution["Cargo.toml"] = read_text(d, ".meta/Cargo-example.toml")
    return solution


def convert(lang: str, d: Path, vendored: set[str]) -> dict | str:
    """One exercise as a task (the held-out recipe); a string = why it is dropped before validation."""
    track = TRACKS[lang]
    files = json.loads(read_text(d, ".meta/config.json"))["files"]
    tree = read_tree(d, track.get("omit", lambda rel: False))
    if isinstance(tree, str):
        return tree
    docs = [read_text(d, f".docs/{n}").strip("\n") for n in DOCS if (d / ".docs" / n).is_file()]
    editable = list(files["solution"])
    hidden = {rel: text for rel, text in tree.items() if track["hidden"](rel)}
    shown = {rel: text for rel, text in tree.items() if rel not in hidden}
    if not hidden or not set(files["test"]) <= set(hidden) or not set(editable) <= set(shown):
        return "its test or solution files are not where the track's layout puts them"
    solution = reference(lang, d, files["example"], editable)
    if isinstance(solution, str):
        return solution
    if set(solution) & (set(shown) - set(editable)) or set(solution) & set(hidden):
        return "the reference rewrites a shipped file that is not a solution file"
    if lang == "go" and re.search(r"^\s*require\b", shown.get("go.mod", ""), re.M):
        return "go.mod requires a module outside the standard library: none is vendored and the box has no network"
    if lang == "go":  # the hidden tests follow the reference: a stub that declares another shape misleads
        stub, ref = [go_arity("\n".join(text[n] for n in sorted(solution))) for text in (shown, solution)]
        clash = sorted(n for n in stub if n in ref and stub[n] != ref[n])
        if clash:
            return ("the stub's visible signature contradicts the reference's, which the hidden tests follow "
                    f"({clash[0]}: {stub[clash[0]][0]} parameters and {stub[clash[0]][1]} results against "
                    f"{ref[clash[0]][0]} and {ref[clash[0]][1]})")
    if lang == "rust":
        need = set(crates(shown["Cargo.toml"])) | set(crates(solution.get("Cargo.toml", "")))
        if need - vendored:
            return (f"needs external crates that are not vendored ({', '.join(sorted(need - vendored))}; the stub's "
                    "Cargo.toml or the reference's Cargo-example.toml) and the box has no network")
    prompt = "\n\n".join([*docs, "Write your solution in " + " and ".join(editable) + "."])
    return {"name": d.name, "lang": lang, "check": track["check"], "prompt": prompt, "files": shown, "hidden": hidden,
            "solution": solution, "editable": editable}


def assign(valid: dict[str, list[str]]) -> dict[str, str]:
    """One language per exercise (exercise -> the languages that validated it, to exercise -> its language), so that
    the languages are as even as the exercises allow. In order of (number of languages to choose from, name), an
    exercise goes to the language that has the fewest so far among those that validated it, a tie to the first of
    TRACKS; a LAST_RESORT language is a choice only when it is the only one. No input but the validation results."""
    count = {lang: 0 for lang in TRACKS}
    choices = {name: [x for x in langs if x not in LAST_RESORT] or list(langs) for name, langs in valid.items()}
    out = {}
    for name in sorted(choices, key=lambda n: (len(choices[n]), n)):
        out[name] = min(choices[name], key=lambda lang: (count[lang], list(TRACKS).index(lang)))
        count[out[name]] += 1
    return out


def validate(e2e1: Any, task: dict, work: Path) -> tuple[str | None, dict]:
    """(why the task is dropped or None, what was measured): the stub must fail and the reference pass, in the box,
    twice with identical results."""
    runs = []
    for i in range(2):
        repo = work / f"{task['lang']}-{task['name']}-{i}" / "repo"
        e2e1.make_repo(repo, task["files"])
        stub = e2e1.check_hidden(task, repo)
        for name, text in task["solution"].items():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text(text)
        runs.append((stub, e2e1.check_hidden(task, repo)))
        shutil.rmtree(repo.parent)
    (stub, ref), info = runs[0], {"stub_result": runs[0][0][1], "reference_result": runs[0][1][1]}
    if runs[0] != runs[1]:
        return f"two validation runs differ: {runs[0]} then {runs[1]}", info
    if stub[0]:
        return "the stub already passes its hidden tests (nothing to solve that the scorer can see)", info
    if not ref[0]:
        return f"the reference fails its hidden tests ({ref[1]})", info
    return None, info


def tool_versions() -> dict[str, str]:
    """The toolchains the validation ran on (the box's PATH)."""
    out = {}
    for name, cmd in (("go", ["go", "version"]), ("cargo", ["cargo", "--version"]), ("rustc", ["rustc", "--version"]),
                      ("node", ["node", "--version"]), ("java", ["java", "--version"]),
                      ("cmake", ["cmake", "--version"]),
                      ("make", ["make", "--version"]), ("c++", ["c++", "--version"])):
        exe = shutil.which(cmd[0], path="/usr/local/bin:/usr/bin:/bin")
        text = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True).stdout if exe else "missing"
        out[name] = (text.strip().splitlines() or ["missing"])[0]
    boost = subprocess.run(["rpm", "-q", "boost-devel"], capture_output=True, text=True)
    out["boost"] = boost.stdout.strip() if boost.returncode == 0 else "missing"  # C++: gigasecond, meetup
    return out


def sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


README = """# The second development set (n37, N5 G744 b; version 2: G751 a)

**This set is for development.** Unlike the held-out set it may be diagnosed freely: transcripts read, failures
classified, server rules switched on and off against it. It exists because rules developed on the 32 E2E-2 tasks did
not transfer to the held-out set (G744). It shares no exercise with either: `tests/test_devset2.py` checks the names.

## What it is

{n} exercises of the Aider Polyglot benchmark (exercism practice exercises) in {langs}, in the held-out set's task
shape plus two fields:

| field | content |
|---|---|
| `name` | the exercise slug |
| `lang` | {lang_names} |
| `check` | the hidden-test runner, a key of `lang_runners.RUNNERS` ({checks}); a name, never a command |
| `prompt` | the exercise's `.docs/introduction.md`, `instructions.md` and `instructions.append.md` (those present, \
in that order), unedited, joined by a blank line, then `Write your solution in <files.solution>.` |
| `files` | every file of the exercise outside its dot directories that is not a test: the stub and the build files |
| `editable` | `files.solution` of `.meta/config.json` |
| `hidden` | the test files, unedited, never shown to the agent (see `MANIFEST.json`, `conversion.hidden`) |
| `solution` | the track's reference under the solution file's name, never shown to the agent |

- Source: {url} at commit `{commit}` (the held-out set's commit), paths `<lang>/exercises/practice`.
- Licence: MIT, from the upstream tracks (exercism/cpp, go, java, javascript, rust). The polyglot-benchmark repository
  has no licence file at this commit. Its README credits all content to Exercism's tracks and points to their licences.
- Tasks per language: {per_lang}. An exercise is kept once. Its language is chosen by a fixed rule over the validation
  results alone (`build_devset2.assign`): exercises with the fewest validated languages first, each to the language
  with the fewest tasks so far, a tie to the first of {order}.
- **C++ is the last resort**: it keeps an exercise only when no other language validates it. All 22 C++ stubs outside
  the held-out names declare no function (measured at this commit), so the names and signatures a C++ task is judged
  on appear only in its hidden test file and, in part, in its statement. A C++ result is read apart from the others.
- Validation: the harness's own scorer (`e2e1.check_hidden` -> `check_runner`: bubblewrap box, own network namespace,
  the runner's command), run twice with identical results, on every exercise in every language before the choice.
  Every kept stub fails its hidden tests and every kept reference passes them. Toolchains: {tools}.
- Offline dependencies: `e2e1.DEVSET2_DEPS` (the environment variable `CARTHAGE_DEVSET2_DEPS`, else its default),
  prepared by `prepare_deps.py` from `deps_recipe/` and pinned by `e2e1.DEVSET2_DEPS_SHA256` `{deps}`. A run or a
  score with another directory is refused. Parts and their digests: `MANIFEST.json`, `deps`.
- Dropped: {n_dropped} (language, exercise) pairs, each with its reason in `MANIFEST.json` (`dropped`):
{dropped_summary}
- Identity: `suite_sha256` `{suite}`, over every field of every task (`e2e1.heldout_sha256(tasks, DEVSET2_FIELDS)`).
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
| `cargo-test` | `cargo --config <deps>/cargo/config.toml test --offline --test <each hidden target> -- \
--include-ignored` | `#[ignore]`: run by the flag |
| `jest-test` | `node <deps>/js/node_modules/jest/bin/jest.js --ci --json --runTestsByPath <hidden>` | `xtest(` \
becomes `test(` in the scored copy, as the benchmark's `npm-test.sh` does |
| `gradle-test` | `<deps>/gradle-8.7/bin/gradle --offline --no-daemon test` | the `@Disabled("...")` lines are \
removed in the scored copy, as the benchmark does |
| `cmake-test` | `cmake -DEXERCISM_RUN_ALL_TESTS=1 -G "Unix Makefiles"` then `make` (the build runs the tests) | the\
 define enables them |

## Running it

```
python3 tools/measuring_lock.py run -- python3 research/n5/results/claude_backend/e2e1/e2e1.py run \\
    --engine kat --suite devset2 --variant build,<the row's other variants> --work <scratch>/<row> --out <record>.json
```

`build` lets the agent run {tool_names} itself on the visible files, offline, with the same dependency directory
read-only in its box. Rebuild (same digest expected):
`python3 -I research/n5/results/n37/devset2/build_devset2.py --src <clone>`. Check every task again (minutes):
`CARTHAGE_TEST_DEVSET2_SET=1 python3 -m pytest -q tests/test_devset2.py`.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=3, help="tasks validated at a time")
    a = ap.parse_args()
    head = (a.src / ".git/HEAD").read_text().strip()
    if head != COMMIT:
        raise SystemExit(f"{a.src}: at {head}, not the pinned commit {COMMIT}")
    e2e1 = load_e2e1()
    e2e1.devset2_deps()  # refused before anything runs when the dependency directory is not the pinned one
    deps_sha, deps_parts = e2e1.deps_sha256(e2e1.DEVSET2_DEPS)
    vendored = set(crates((e2e1.DEVSET2_DEPS / "cargo/Cargo.toml").read_text()))
    excluded = excluded_names(e2e1)
    dropped: list[dict[str, str]] = []
    candidates: list[dict] = []
    for lang in TRACKS:
        for d in sorted((a.src / lang / "exercises/practice").iterdir()):
            task = excluded[d.name] if d.name in excluded else convert(lang, d, vendored)
            if isinstance(task, str):
                dropped.append({"lang": lang, "name": d.name, "reason": task})
            else:
                candidates.append(task)
    work = Path(tempfile.mkdtemp(prefix="devset2-"))
    valid: dict[str, dict[str, dict]] = {}
    measured: dict[tuple[str, str], dict] = {}
    t0 = time.monotonic()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
            results = pool.map(lambda t: validate(e2e1, t, work), candidates)
            for t, (why, info) in zip(candidates, results, strict=True):
                print(f"devset2: {t['lang']} {t['name']}: {why or 'valid'} ({info})", flush=True)
                if why:
                    dropped.append({"lang": t["lang"], "name": t["name"], "reason": why, **info})
                else:
                    valid.setdefault(t["name"], {})[t["lang"]] = t
                    measured[t["lang"], t["name"]] = info
    finally:
        shutil.rmtree(work, ignore_errors=True)
    wall = time.monotonic() - t0
    chosen = assign({name: list(by_lang) for name, by_lang in valid.items()})
    tasks = [valid[name][chosen[name]] for name in sorted(valid)]
    for name, by_lang in valid.items():
        dropped += [{"lang": lang, "name": name, "reason": f"the same exercise is kept in {chosen[name]}",
                     **measured[lang, name]} for lang in by_lang if lang != chosen[name]]
    suite = e2e1.heldout_sha256(tasks, e2e1.DEVSET2_FIELDS)
    seen: dict[str, int] = {}
    for t in tasks:
        for body in t["files"].values():
            seen[body] = seen.get(body, 0) + 1
    shared = {hashlib.sha256(body.encode()).hexdigest(): body for body, n in seen.items()
              if n > 1 and len(body) >= SHARED_MIN}
    ref = {body: {"shared": key} for key, body in shared.items()}
    stored = [{**t, "files": {name: ref.get(body, body) for name, body in t["files"].items()}} for t in tasks]
    text = json.dumps({"format": "carthage-devset2/2", "suite_sha256": suite, "shared": shared, "tasks": stored},
                      indent=1) + "\n"
    (HERE / "devset2_tasks.json").write_text(text)
    per_lang = {lang: sum(t["lang"] == lang for t in tasks) for lang in sorted(TRACKS)}
    per_lang = {lang: n for lang, n in per_lang.items() if n}
    dropped.sort(key=lambda x: (x["lang"], x["name"]))
    tools = tool_versions()
    manifest = {
        "format": "carthage-devset2-manifest/2",
        "version": 2,
        "source": {"url": URL, "commit": COMMIT, "paths": [f"{lang}/exercises/practice" for lang in TRACKS],
                   "fetched": FETCHED,
                   "licence": "MIT (exercism/cpp, go, java, javascript and rust, the upstream tracks). The "
                              "polyglot-benchmark repository has no licence file at this commit; its README attributes "
                              "all content to Exercism's tracks and defers to their licences."},
        "conversion": {
            "prompt": "the exercise's .docs/introduction.md, instructions.md and instructions.append.md (those present,"
                      " in that order; hints.md left out), joined by a blank line, unedited, then the line 'Write your "
                      "solution in <files.solution, joined by and>.'",
            "files": "every regular file outside the dot directories that is not hidden (Java: without the Gradle "
                     "wrapper, gradlew, gradlew.bat and gradle/)",
            "editable": ".meta/config.json files.solution",
            "hidden": "cpp: the top-level *_test.cpp; go: every *_test.go; java: src/test/**; javascript: *.spec.js; "
                      "rust: tests/*; unedited (the runner's switch for the tests upstream ships disabled is applied "
                      "in the scored copy only)",
            "solution": ".meta/config.json files.example, each under the solution file of the same suffix (java: "
                        ".meta/src/reference/java/<path> under src/main/java/<path>; rust: .meta/Cargo-example.toml, "
                        "when there is one, as Cargo.toml)",
            "duplicates": "one language per exercise, by build_devset2.assign over the validation results: exercises "
                          "with the fewest validated languages first (then by name), each to the language with the "
                          f"fewest tasks so far, a tie to the first of {list(TRACKS)}; {list(LAST_RESORT)} only when "
                          "no other language validates the exercise (its stubs declare no function)"},
        "validation": "e2e1.check_hidden -> check_runner (bwrap box, own network namespace, lang_runners.RUNNERS), "
                      "twice with identical results, every candidate in every language: every kept stub fails its "
                      "hidden tests, every kept reference passes them",
        "validation_wall_s": round(wall),
        "validation_jobs": a.jobs,
        "candidates_validated": len(candidates),
        "toolchains": tools,
        "deps": {"sha256": deps_sha, "parts": deps_parts, "recipe": "prepare_deps.py, deps_recipe/",
                 "recipe_sha256": {p.name: e2e1.file_sha256(p) for p in sorted((HERE / "deps_recipe").iterdir())},
                 "rule": "e2e1.deps_sha256: sha256 over the digests of the parts, each the digest of every entry's "
                         "path, kind, executable bit and bytes; checked against the constant e2e1.DEVSET2_DEPS_SHA256"},
        "suite_sha256": suite,
        "suite_sha256_rule": "sha256 of json.dumps([{name, prompt, files, hidden, solution, editable, lang, check} per "
                             "task], sort_keys=True), every shared file's text in place: e2e1.heldout_sha256(tasks, "
                             "e2e1.DEVSET2_FIELDS), checked against the constant e2e1.DEVSET2_SHA256",
        "file_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "languages": per_lang,
        "api_only_in_hidden_tests": sorted(t["name"] for t in tasks if t["lang"] in LAST_RESORT),
        "tasks": [{"name": t["name"], "lang": t["lang"], "check": t["check"], "sha256": sha(t),
                   "solution_sha256": sha(t["solution"]),
                   **measured[t["lang"], t["name"]]} for t in tasks],
        "dropped": dropped,
        "languages_dropped": LANGUAGES_DROPPED,
    }
    (HERE / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    groups: dict[str, list[str]] = {}
    for x in dropped:
        key = re.sub(r" \(.*|: .*| in \w+$", "", x["reason"])  # the reason without its per-exercise detail
        groups.setdefault(key, []).append(f"{x['lang']}/{x['name']}")
    summary = [f"  - {why} ({len(names)}): {', '.join(names)}" for why, names in sorted(groups.items())]
    summary += [f"  - language {lang}: {why}" for lang, why in LANGUAGES_DROPPED.items()]
    width = textwrap.TextWrapper(width=118, subsequent_indent="    ", break_long_words=False, break_on_hyphens=False)
    runners = {t["check"] for t in tasks}
    (HERE / "README.md").write_text(README.format(
        n=len(tasks), langs=", ".join(per_lang), lang_names=" / ".join(f"`{x}`" for x in per_lang),
        checks=", ".join(f"`{c}`" for c in sorted(runners)), url=URL, commit=COMMIT,
        per_lang=", ".join(f"{k} {v}" for k, v in per_lang.items()), order=list(TRACKS),
        tools="; ".join(tools.values()), n_dropped=len(dropped), deps=deps_sha,
        tool_names=", ".join(f"`{x}`" for c in sorted(runners) for x in e2e1.RUNNERS[c].tools),
        dropped_summary="\n".join(width.fill(line) for line in summary), suite=suite))
    print(f"devset2: {len(tasks)} tasks {per_lang}, {len(dropped)} dropped, validation {wall:.0f} s", file=sys.stderr)
    print(f"devset2: suite_sha256 {suite}" + ("" if suite == e2e1.DEVSET2_SHA256 else
                                             "  <- set e2e1.DEVSET2_SHA256 to this"), file=sys.stderr)


if __name__ == "__main__":
    main()
