"""The hidden-test runners of the tasks that are not Python (N5 G744 b, the second development set).

A task names its runner in its `check` field: a key of RUNNERS, never a command. The task file is data that came from
outside, so it chooses among the runners written here and nothing else. e2e1.check_runner does the plumbing every
runner shares (the copy of the tree, the box, the time limit, the verdict); a runner only says what differs per
language:

  argv(hidden names)   the test command, started in the copy of the tree, inside the box
  env                  what the toolchain needs to work offline with every writable path under the box's own /tmp
  drop(rel)            entries of the agent's tree that are left out of the scored copy: its own test files (the
                       hidden ones are written afterwards), build output, build scripts and tool configuration. The
                       runners of version 2 keep the language's source files only (an allow-list)
  want(hidden, stdout) how many tests the hidden files define. Go, Java, C++: counted in their text. Rust and
                       JavaScript: what the tool announces ("running N tests", numTotalTests), since a count in the
                       text is wrong for tests behind a feature or made in a loop; the text's count when the tool
                       announced nothing (a build failure)
  counts(stdout)       (tests that ran, tests that did not pass) as the tool reports them
  scored(text)         the hidden test file as it is written into the scored copy: the benchmark's own switch for
                       the tests upstream ships disabled (aider benchmark/npm-test.sh and benchmark.py), nothing else
  deps                 the parts of the offline dependency directory it reads (e2e1.DEVSET2_DEPS, in every box at
                       DEPS_AT, read-only): downloaded once, pinned by hash, never fetched by a run
  warm                 a command that fills a build cache with the toolchain's own libraries (Go: the standard
                       library). The harness runs it once per toolchain version and gives each check a private copy
                       at `cache`, so a check compiles the task only

The verdict is one rule for all: the command exits 0, every defined test ran, none did not pass. A skipped or ignored
test is not passed. As for the Python runner, this guards against accidents (a build failure, a test binary that
exits early, a test left out), not against code written to forge the tool's report.
"""
import json
import re
from typing import Callable, Iterable, Mapping, NamedTuple


DEPS_AT = "/run/devset2_deps"  # where every box that gets the offline dependency directory sees it


def as_shipped(text: str) -> str:
    return text


class Runner(NamedTuple):
    lang: str
    tools: tuple[str, ...]  # the commands the agent may run itself on the visible files (the `build` variant)
    argv: Callable[[list[str]], list[str]]
    env: Mapping[str, str]
    drop: Callable[[str], bool]
    want: Callable[[Mapping[str, str], str], int]
    counts: Callable[[str], tuple[int, int]]
    scored: Callable[[str], str] = as_shipped
    deps: tuple[str, ...] = ()
    warm: tuple[str, ...] = ()
    cache: str = ""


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


def cargo_test_argv(hidden: list[str]) -> list[str]:
    """cargo_argv with the vendored crates as the only registry (a path of the box, so a fixed argument)."""
    argv = cargo_argv(hidden)
    return [argv[0], "--config", f"{DEPS_AT}/cargo/config.toml", *argv[1:]]


JEST_TEST = re.compile(r"^\s*(?:x?test|x?it)\(", re.M)
JEST_FILE = re.compile(r"[^/]+\.(?:js|mjs|cjs)")
JEST_CONFIG = re.compile(r"(?:jest|babel)\.config\.|.*\.(?:spec|test)\.")


def jest_report(stdout: str) -> dict:
    """`jest --json`: the one JSON object it prints on stdout ({} when it printed none)."""
    for line in reversed(stdout.splitlines()):
        try:
            out = json.loads(line)
        except ValueError:
            continue
        if isinstance(out, dict) and isinstance(out.get("numTotalTests"), int):
            return out
    return {}


def jest_counts(stdout: str) -> tuple[int, int]:
    r = jest_report(stdout)
    passed, failed = r.get("numPassedTests", 0), r.get("numFailedTests", 0)
    idle = r.get("numPendingTests", 0) + r.get("numTodoTests", 0)  # a pending (xtest, .skip) or todo test: not passed
    return passed + failed + idle, failed + idle


def jest_want(hidden: Mapping[str, str], stdout: str) -> int:
    r = jest_report(stdout)
    if r.get("numTotalTests") and not r.get("numRuntimeErrorTestSuites"):
        return r["numTotalTests"]
    return sum(len(JEST_TEST.findall(text)) for text in hidden.values())


def jest_drop(rel: str) -> bool:
    """Kept: the .js files that are not tests or tool configuration, and the directories that may hold them."""
    name = rel.rsplit("/", 1)[-1]
    if name.startswith((".", "__")) or name == "node_modules" or JEST_CONFIG.match(name):
        return True
    return "." in name and not JEST_FILE.fullmatch(name)


GRADLE_EVENT = re.compile(r"^\S+ > .* (PASSED|FAILED|SKIPPED)$", re.M)
JAVA_SOURCES = ("src", "main", "java")


def gradle_counts(stdout: str) -> tuple[int, int]:
    """`gradle test` with the exercises' testLogging: one line per test, `<class> > <method>() PASSED`."""
    events = GRADLE_EVENT.findall(stdout)
    return len(events), sum(e != "PASSED" for e in events)


def gradle_drop(rel: str) -> bool:
    """Kept: src/main/java, its packages and their .java files."""
    parts = tuple(rel.split("/"))
    if len(parts) <= len(JAVA_SOURCES):
        return parts != JAVA_SOURCES[:len(parts)]
    return parts[:3] != JAVA_SOURCES or ("." in parts[-1] and not parts[-1].endswith(".java"))


CATCH_ALL = re.compile(r"^All tests passed \(\d+ assertions? in (\d+) test cases?\)", re.M)
CATCH_SOME = re.compile(r"^test cases:\s*(\d+)\s*\|(?:\s*(\d+) passed)?", re.M)
CPP_FILE = re.compile(r"[^/]+\.(?:cpp|h|hpp)")
# The benchmark's two commands (benchmark/cpp-test.sh: cmake -DEXERCISM_RUN_ALL_TESTS=1 -G "Unix Makefiles" .. and
# make, in build/), with the build directory under the box's /tmp. The exercise's CMakeLists.txt runs the test binary
# as the last step of the build and names the project after the directory, so the copy is bound at the task's name.
CMAKE_SH = 'cmake -S . -B /tmp/build -G "Unix Makefiles" -DEXERCISM_RUN_ALL_TESTS=1 && make -C /tmp/build'


def catch_counts(stdout: str) -> tuple[int, int]:
    """Catch2's summary line, as the build's last step prints it."""
    m = CATCH_ALL.search(stdout)
    if m:
        return int(m.group(1)), 0
    m = CATCH_SOME.search(stdout)
    return (int(m.group(1)), int(m.group(1)) - int(m.group(2) or 0)) if m else (0, 0)


RUNNERS: dict[str, Runner] = {
    # vet is off: the verdict is the hidden tests', not the toolchain's lint of a later Go than the task's go.mod
    "go-test": Runner(
        lang="go", tools=("go",),
        argv=lambda hidden: ["go", "test", "-json", "-vet=off", "-count=1", "."],
        env={"GOFLAGS": "-mod=mod", "GOPROXY": "off", "GOTOOLCHAIN": "local", "GOENV": "off", "GOWORK": "off",
             "GOCACHE": "/tmp/go-cache", "GOPATH": "/tmp/go"},
        drop=lambda rel: rel.endswith("_test.go"),
        want=lambda hidden, stdout: sum(len(GO_TEST.findall(text)) for text in hidden.values()),
        counts=go_counts,
        warm=("go", "build", "std"), cache="/tmp/go-cache"),
    "cargo-test": Runner(
        lang="rust", tools=("cargo",),
        argv=cargo_test_argv,
        env={"CARGO_HOME": "/tmp/cargo", "CARGO_TARGET_DIR": "/tmp/target", "CARGO_NET_OFFLINE": "true"},
        drop=lambda rel: rel in ("target", "tests", "build.rs", ".cargo"),
        want=cargo_want,
        counts=cargo_counts,
        deps=("cargo",)),
    # upstream: `jest ./*` (package.json), after `sed -i 's/\bxtest(/test(/g' *.spec.js` (benchmark/npm-test.sh)
    "jest-test": Runner(
        lang="javascript", tools=("node", "npm", "npx", "jest"),
        argv=lambda hidden: ["node", f"{DEPS_AT}/js/node_modules/jest/bin/jest.js", "--ci", "--watchman=false",
                             "--json", "--runTestsByPath", *hidden],
        env={"NODE_PATH": f"{DEPS_AT}/js/node_modules", "CI": "true"},
        drop=jest_drop,
        want=jest_want,
        counts=jest_counts,
        scored=lambda text: re.sub(r"\bxtest\(", "test(", text),
        deps=("js",)),
    # upstream: `./gradlew test` after removing the @Disabled("...") lines (benchmark.py). The wrapper would download
    # Gradle, so the box has the wrapper's version (gradle/wrapper/gradle-wrapper.properties: 8.7) unpacked instead
    "gradle-test": Runner(
        lang="java", tools=("gradle",),
        argv=lambda hidden: [f"{DEPS_AT}/gradle-8.7/bin/gradle", "--offline", "--no-daemon", "--console=plain",
                             "--project-cache-dir", "/tmp/gradle-project", "test"],
        env={"GRADLE_USER_HOME": "/tmp/gradle-home", "GRADLE_RO_DEP_CACHE": f"{DEPS_AT}/gradle-ro"},
        drop=gradle_drop,
        want=lambda hidden, stdout: sum(len(re.findall(r"^\s*@Test\b", text, re.M)) for text in hidden.values()),
        counts=gradle_counts,
        scored=lambda text: re.sub(r"@Disabled\([^)]*\)\s*\n", "", text),
        deps=("gradle-8.7", "gradle-ro")),
    "cmake-test": Runner(
        lang="cpp", tools=("cmake", "make"),
        argv=lambda hidden: ["sh", "-c", CMAKE_SH],
        env={},
        drop=lambda rel: not CPP_FILE.fullmatch(rel) or rel.endswith("_test.cpp"),
        want=lambda hidden, stdout: sum(len(re.findall(r"^TEST_CASE\(", text, re.M)) for text in hidden.values()),
        counts=catch_counts),
}
DEPS = sorted({d for r in RUNNERS.values() for d in r.deps})  # the pinned parts of the dependency directory

# What the agent's own box sets so that the same tools never look for the network (its HOME is writable, so the
# caches stay at their defaults there) and find the offline dependencies: jest and gradle on its PATH, the packages
# for `require`, Gradle's read-only module cache. Cargo reads its registry from HOME/.cargo/config.toml (AGENT_CARGO,
# bound there by the box). npm_config_offline (N5 G775): without it `npm install` and `npx` retry the registry in a box
# that has no network until the client's 2-minute tool limit (measured: 150 s and 71 s; with it under 1 s, an error
# that names the registry).
AGENT_ENV = {"GOFLAGS": "-mod=mod", "GOPROXY": "off", "GOTOOLCHAIN": "local", "CARGO_NET_OFFLINE": "true",
             "npm_config_offline": "true",
             "PATH": f"{DEPS_AT}/js/node_modules/.bin:{DEPS_AT}/gradle-8.7/bin:/usr/local/bin:/usr/bin:/bin",
             "NODE_PATH": f"{DEPS_AT}/js/node_modules", "GRADLE_RO_DEP_CACHE": f"{DEPS_AT}/gradle-ro"}
NODE_MODULES = "js/node_modules"  # in the dependency directory: bound into a repository that has a package.json
AGENT_CARGO = ("cargo/config.toml", ".cargo/config.toml")  # (in the dependency directory, in the agent's HOME)
AGENT_ALLOWED = sorted({f"Bash({tool}:*)" for r in RUNNERS.values() for tool in r.tools})
