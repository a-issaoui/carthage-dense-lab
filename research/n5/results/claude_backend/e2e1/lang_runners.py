"""The hidden-test runners of the tasks that are not Python (N5 G744 b, the second development set).

A task names its runner in its `check` field: a key of RUNNERS, never a command. The task file is data that came from
outside, so it chooses among the runners written here and nothing else. e2e1.check_runner does the plumbing every
runner shares (the copy of the tree, the box, the time limit, the verdict); a runner only says what differs per
language:

  argv(hidden names)   the test command, started in the copy of the tree, inside the box
  env                  what the toolchain needs to work offline with every writable path under the box's own /tmp
  drop(rel)            entries of the agent's tree that are left out of the scored copy: its own test files (the
                       hidden ones are written afterwards), build output and build scripts
  want(hidden, stdout) how many tests the hidden files define. Go: counted in their text. Rust: what each test
                       binary announces before it runs any ("running N tests"), since a count of #[test] in the
                       text is wrong for tests behind a feature the task does not enable; the text's count when
                       not every hidden target announced itself (a build failure)
  counts(stdout)       (tests that ran, tests that did not pass) as the tool reports them

The verdict is one rule for all: the command exits 0, every defined test ran, none did not pass. A skipped or ignored
test is not passed. As for the Python runner, this guards against accidents (a build failure, a test binary that
exits early, a test left out), not against code written to forge the tool's report.
"""
import json
import re
from typing import Callable, Iterable, Mapping, NamedTuple


class Runner(NamedTuple):
    lang: str
    tool: str  # the command the agent may run itself on the visible files (the `build` variant allows it)
    argv: Callable[[list[str]], list[str]]
    env: Mapping[str, str]
    drop: Callable[[str], bool]
    want: Callable[[Mapping[str, str], str], int]
    counts: Callable[[str], tuple[int, int]]


GO_TEST = re.compile(r"^func (Test\w*)\(\w+ \*testing\.T\)", re.M)


def go_counts(stdout: str) -> tuple[int, int]:
    """`go test -json`: the last event of each top-level test (a subtest's name has a '/')."""
    last: dict[str, str] = {}
    for line in stdout.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if isinstance(ev, dict) and isinstance(ev.get("Test"), str) and "/" not in ev["Test"] \
                and ev.get("Action") in ("pass", "fail", "skip"):
            last[ev["Test"]] = ev["Action"]
    return len(last), sum(a != "pass" for a in last.values())


CARGO_RESULT = re.compile(r"^test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored;", re.M)


def cargo_counts(stdout: str) -> tuple[int, int]:
    """`cargo test`: the summary line of each test binary."""
    passed = failed = ignored = 0
    for p, f, i in CARGO_RESULT.findall(stdout):
        passed, failed, ignored = passed + int(p), failed + int(f), ignored + int(i)
    return passed + failed + ignored, failed + ignored


def cargo_targets(hidden: Iterable[str]) -> list[str]:
    """The integration test targets among the hidden files: tests/<target>.rs (a file deeper in tests/ is data)."""
    return sorted(m.group(1) for m in (re.fullmatch(r"tests/([^/]+)\.rs", n) for n in hidden) if m)


def cargo_argv(hidden: list[str]) -> list[str]:
    """The hidden integration tests only (--test <target> each), the ignored ones included: the upstream track marks
    every test but the first #[ignore]."""
    targets = [x for t in cargo_targets(hidden) for x in ("--test", t)]
    return ["cargo", "test", "--offline", "--color", "never", *targets, "--", "--include-ignored"]


def cargo_want(hidden: Mapping[str, str], stdout: str) -> int:
    announced = re.findall(r"^running (\d+) tests?$", stdout, re.M)
    if len(announced) == len(cargo_targets(hidden)) and all(int(n) for n in announced):
        return sum(map(int, announced))
    return sum(len(re.findall(r"^\s*#\[test\]", text, re.M)) for text in hidden.values())


RUNNERS: dict[str, Runner] = {
    # vet is off: the verdict is the hidden tests', not the toolchain's lint of a later Go than the task's go.mod
    "go-test": Runner(
        lang="go", tool="go",
        argv=lambda hidden: ["go", "test", "-json", "-vet=off", "-count=1", "."],
        env={"GOFLAGS": "-mod=mod", "GOPROXY": "off", "GOTOOLCHAIN": "local", "GOENV": "off", "GOWORK": "off",
             "GOCACHE": "/tmp/go-cache", "GOPATH": "/tmp/go"},
        drop=lambda rel: rel.endswith("_test.go"),
        want=lambda hidden, stdout: sum(len(GO_TEST.findall(text)) for text in hidden.values()),
        counts=go_counts),
    "cargo-test": Runner(
        lang="rust", tool="cargo",
        argv=cargo_argv,
        env={"CARGO_HOME": "/tmp/cargo", "CARGO_TARGET_DIR": "/tmp/target", "CARGO_NET_OFFLINE": "true"},
        drop=lambda rel: rel in ("target", "tests", "build.rs", ".cargo"),
        want=cargo_want,
        counts=cargo_counts),
}

# What the agent's own box sets so that the same tools never look for the network (its HOME is writable, so the
# caches stay at their defaults there).
AGENT_ENV = {"GOFLAGS": "-mod=mod", "GOPROXY": "off", "GOTOOLCHAIN": "local", "CARGO_NET_OFFLINE": "true"}
AGENT_ALLOWED = sorted({f"Bash({r.tool}:*)" for r in RUNNERS.values()})
