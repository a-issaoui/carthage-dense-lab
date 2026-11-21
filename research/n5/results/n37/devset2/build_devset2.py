#!/usr/bin/env python3
"""Build the second development set (N5 G744 b) from a clone of the Aider Polyglot benchmark.

    python3 -I build_devset2.py --src <clone of polyglot-benchmark at COMMIT, without python/> [--jobs N]

Reads the clone as data (nothing of it is imported or run on the host), converts the exercises of the kept languages
to the held-out set's task shape plus `lang` and `check`, validates each one with the harness's own scorer
(e2e1.check_hidden -> check_runner: the bubblewrap box, no network) twice, and writes devset2_tasks.json, MANIFEST.json
and README.md beside this file. It prints the suite digest: the trusted copy is the constant e2e1.DEVSET2_SHA256.
The python/ directory of the clone is the held-out set's source and is never opened: only the held-out NAMES are
read, from that set's MANIFEST.json.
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
# The kept languages, in the order that decides which one keeps an exercise present in several (same statement).
TRACKS: dict[str, dict[str, Any]] = {
    "rust": {"check": "cargo-test", "hidden": lambda rel: rel.startswith("tests/")},
    "go": {"check": "go-test", "hidden": lambda rel: rel.endswith("_test.go")},
}
LANGUAGES_DROPPED = {
    "python": "the held-out set itself (never opened here)",
    "cpp": "every stub is an empty namespace: the API exists only in the test file, which is hidden, so a task would "
           "be underdetermined (two exercises also need Boost, which is not installed)",
    "java": "the tests need Gradle with junit-bom 5.10.0 and assertj-core 3.25.1; neither Gradle nor those jars are "
            "available offline inside the box",
    "javascript": "the tests need jest and babel from npm; not installed, and rewriting the tests for `node --test` "
                  "would not be the upstream tests",
}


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


def read_tree(d: Path) -> dict[str, str] | str:
    """The exercise's regular files outside its dot directories, as text; a string = why it cannot be read as such."""
    out = {}
    for p in sorted(d.rglob("*")):
        rel = p.relative_to(d)
        if rel.parts[0].startswith("."):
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


def convert(lang: str, d: Path) -> dict | str:
    """One exercise as a task (the held-out recipe); a string = why it is dropped before validation."""
    track = TRACKS[lang]
    files = json.loads((d / ".meta/config.json").read_text())["files"]
    tree = read_tree(d)
    if isinstance(tree, str):
        return tree
    docs = [(d / ".docs" / n).read_text().strip("\n") for n in DOCS if (d / ".docs" / n).is_file()]
    editable = list(files["solution"])
    hidden = {rel: text for rel, text in tree.items() if track["hidden"](rel)}
    shown = {rel: text for rel, text in tree.items() if rel not in hidden}
    if not hidden or not set(files["test"]) <= set(hidden) or not set(editable) <= set(shown):
        return "its test or solution files are not where the track's layout puts them"
    solution = {}
    for ex in files["example"]:  # each reference file replaces the solution file of the same type
        same = [n for n in editable if Path(n).suffix == Path(ex).suffix]
        if len(same) != 1 or same[0] in solution:
            return f"no single solution file for the reference {ex}"
        solution[same[0]] = (d / ex).read_text()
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
        example_toml = d / ".meta/Cargo-example.toml"
        need = crates(shown["Cargo.toml"]) + (crates(example_toml.read_text()) if example_toml.is_file() else [])
        if need:
            return (f"needs external crates ({', '.join(sorted(set(need)))}; the stub's Cargo.toml or the reference's "
                    "Cargo-example.toml): none is vendored and the box has no network")
    prompt = "\n\n".join([*docs, "Write your solution in " + " and ".join(editable) + "."])
    return {"name": d.name, "lang": lang, "check": track["check"], "prompt": prompt, "files": shown, "hidden": hidden,
            "solution": solution, "editable": editable}


def validate(e2e1: Any, task: dict, work: Path) -> tuple[str | None, dict]:
    """(why the task is dropped or None, what was measured): the stub must fail and the reference pass, in the box,
    twice with identical results."""
    runs = []
    for i in range(2):
        repo = work / f"{task['lang']}-{task['name']}-{i}" / "repo"
        e2e1.make_repo(repo, task["files"])
        stub = e2e1.check_hidden(task, repo)
        for name, text in task["solution"].items():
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
    for name, cmd in (("go", ["go", "version"]), ("cargo", ["cargo", "--version"]), ("rustc", ["rustc", "--version"])):
        exe = shutil.which(cmd[0], path="/usr/local/bin:/usr/bin:/bin")
        out[name] = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True).stdout.strip() if exe else "missing"
    return out


def sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


README = """# The second development set (n37, N5 G744 b)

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
| `prompt` | the exercise's `.docs/introduction.md`, `instructions.md` and `instructions.append.md` (those present, in that order), unedited, joined by a blank line, then `Write your solution in <files.solution of .meta/config.json>.` |
| `files` | every file of the exercise outside its dot directories that is not a test: the stub, `go.mod` / `Cargo.toml`, support files |
| `editable` | `files.solution` of `.meta/config.json` |
| `hidden` | the test files, unedited, never shown to the agent (Go: every `*_test.go`, the case tables included; Rust: `tests/*.rs`) |
| `solution` | the track's reference (`.meta/example.*`) under the solution file's name, never shown to the agent |

- Source: {url} at commit `{commit}` (the held-out set's commit), paths `<lang>/exercises/practice`.
- Licence: MIT, from the upstream tracks (exercism/go, exercism/rust). The polyglot-benchmark repository has no licence
  file at this commit. Its README credits all content to Exercism's tracks and points to their licences.
- Tasks per language: {per_lang}. An exercise present in several kept languages is kept once, in the first of
  {order} that validates it.
- Validation: the harness's own scorer (`e2e1.check_hidden` -> `check_runner`: bubblewrap box, own network namespace,
  the runner's command), run twice with identical results. Every kept stub fails its hidden tests and every kept
  reference passes them. Toolchains: {tools}.
- Dropped: {n_dropped} exercises of the kept languages, each with its reason in `MANIFEST.json` (`dropped`), and whole
  languages (`languages_dropped`):
{dropped_summary}
- Identity: `suite_sha256` `{suite}`, over every field of every task (`e2e1.heldout_sha256(tasks, DEVSET2_FIELDS)`).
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
python3 tools/measuring_lock.py run -- python3 research/n5/results/claude_backend/e2e1/e2e1.py run \\
    --engine kat --suite devset2 --variant build,<the row's other variants> --work <scratch>/<row> --out <record>.json
```

`build` lets the agent run `go` and `cargo` itself on the visible files, offline. Rebuild (same digest expected):
`python3 -I research/n5/results/n37/devset2/build_devset2.py --src <clone>`.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=2, help="tasks validated at a time")
    a = ap.parse_args()
    head = (a.src / ".git/HEAD").read_text().strip()
    if head != COMMIT:
        raise SystemExit(f"{a.src}: at {head}, not the pinned commit {COMMIT}")
    e2e1 = load_e2e1()
    excluded = excluded_names(e2e1)
    dropped: list[dict[str, str]] = []
    candidates: dict[str, list[dict]] = {}
    for lang in TRACKS:
        for d in sorted((a.src / lang / "exercises/practice").iterdir()):
            task = excluded[d.name] if d.name in excluded else convert(lang, d)
            if isinstance(task, str):
                dropped.append({"lang": lang, "name": d.name, "reason": task})
            else:
                candidates.setdefault(lang, []).append(task)
    work = Path(tempfile.mkdtemp(prefix="devset2-"))
    kept: dict[str, dict] = {}
    measured: dict[str, dict] = {}
    t0 = time.monotonic()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
            for lang in TRACKS:  # in order: a later language only keeps what no earlier one kept
                todo = []
                for t in candidates.get(lang, []):
                    if t["name"] in kept:
                        dropped.append({"lang": lang, "name": t["name"], "reason":
                                        f"the same exercise is kept in {kept[t['name']]['lang']}"})
                    else:
                        todo.append(t)
                for t, (why, info) in zip(todo, pool.map(lambda t: validate(e2e1, t, work), todo), strict=True):
                    print(f"devset2: {lang} {t['name']}: {why or 'kept'} ({info})", flush=True)
                    if why:
                        dropped.append({"lang": lang, "name": t["name"], "reason": why, **info})
                    else:
                        kept[t["name"]], measured[t["name"]] = t, info
    finally:
        shutil.rmtree(work, ignore_errors=True)
    wall = time.monotonic() - t0
    tasks = [kept[n] for n in sorted(kept)]
    suite = e2e1.heldout_sha256(tasks, e2e1.DEVSET2_FIELDS)
    text = json.dumps({"format": "carthage-devset2/1", "suite_sha256": suite, "tasks": tasks}, indent=1) + "\n"
    (HERE / "devset2_tasks.json").write_text(text)
    per_lang = {lang: sum(t["lang"] == lang for t in tasks) for lang in TRACKS}
    dropped.sort(key=lambda x: (x["lang"], x["name"]))
    tools = tool_versions()
    manifest = {
        "format": "carthage-devset2-manifest/1",
        "source": {"url": URL, "commit": COMMIT, "paths": [f"{lang}/exercises/practice" for lang in TRACKS],
                   "fetched": FETCHED,
                   "licence": "MIT (exercism/go and exercism/rust, the upstream tracks). The polyglot-benchmark "
                              "repository has no licence file at this commit; its README attributes all content to "
                              "Exercism's tracks and defers to their licences."},
        "conversion": {
            "prompt": "the exercise's .docs/introduction.md, instructions.md and instructions.append.md (those present,"
                      " "
                      "in that order; hints.md left out), joined by a blank line, unedited, then the line 'Write your "
                      "solution in <files.solution, joined by and>.'",
            "files": "every regular file outside the dot directories that is not hidden",
            "editable": ".meta/config.json files.solution",
            "hidden": "go: every top-level *_test.go; rust: tests/*; unedited",
            "solution": ".meta/config.json files.example, each under the solution file of the same suffix",
            "duplicates": f"an exercise in several kept languages is kept once, in the first of {list(TRACKS)} that "
                          "validates it"},
        "validation": "e2e1.check_hidden -> check_runner (bwrap box, own network namespace, lang_runners.RUNNERS), "
                      "twice with identical results: every kept stub fails its hidden tests, every kept reference "
                      "passes them",
        "toolchains": tools,
        "suite_sha256": suite,
        "suite_sha256_rule": "sha256 of json.dumps([{name, prompt, files, hidden, solution, editable, lang, check} per "
                             "task], sort_keys=True): e2e1.heldout_sha256(tasks, e2e1.DEVSET2_FIELDS), checked against "
                             "the constant e2e1.DEVSET2_SHA256",
        "file_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "tasks_per_language": per_lang,
        "tasks": [{"name": t["name"], "lang": t["lang"], "check": t["check"], "sha256": sha(t),
                   "solution_sha256": sha(t["solution"]),
                   **measured[t["name"]]} for t in tasks],
        "dropped": dropped,
        "languages_dropped": LANGUAGES_DROPPED,
    }
    (HERE / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    groups: dict[str, list[str]] = {}
    for x in dropped:
        key = re.sub(r" \(.*|: .*", "", x["reason"])  # the reason without its per-exercise detail
        groups.setdefault(key, []).append(f"{x['lang']}/{x['name']}")
    summary = [f"  - {why}: {', '.join(names)}" for why, names in sorted(groups.items())]
    summary += [f"  - language {lang}: {why}" for lang, why in LANGUAGES_DROPPED.items()]
    (HERE / "README.md").write_text(README.format(
        n=len(tasks), langs=" and ".join(x.capitalize() for x in sorted(TRACKS)),
        lang_names=" / ".join(f"`{x}`" for x in TRACKS),
        checks=", ".join(f"`{t['check']}`" for t in TRACKS.values()), url=URL, commit=COMMIT,
        per_lang=", ".join(f"{k} {v}" for k, v in per_lang.items()), order=list(TRACKS),
        tools="; ".join(tools.values()), n_dropped=len(dropped), dropped_summary="\n".join(summary), suite=suite))
    print(f"devset2: {len(tasks)} tasks {per_lang}, {len(dropped)} dropped, validation {wall:.0f} s", file=sys.stderr)
    print(f"devset2: suite_sha256 {suite}" + ("" if suite == e2e1.DEVSET2_SHA256 else
                                             "  <- set e2e1.DEVSET2_SHA256 to this"), file=sys.stderr)


if __name__ == "__main__":
    main()
