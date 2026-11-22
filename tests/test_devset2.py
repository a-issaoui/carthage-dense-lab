"""The second development set (N5 G744 b, version 2: G751 a; research/n5/results/n37/devset2/: exercises of the Aider
Polyglot benchmark in Go, Rust, JavaScript, Java and C++, in the held-out set's shape plus `lang` and `check`) and the
per-language hidden-test runners (research/n5/results/claude_backend/e2e1/lang_runners.py). CPU only; the boxed tests
need bwrap, the toolchain and, for JavaScript, Java and Rust, the pinned offline dependency directory. The check of
every task of the set (stub fails, reference passes) takes minutes, so it runs only with CARTHAGE_TEST_DEVSET2_SET=1
(once per queue); the default path checks one synthetic task per runner."""
import importlib.util
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
E2E1_PY = ROOT / "research/n5/results/claude_backend/e2e1/e2e1.py"
SPEC = importlib.util.spec_from_file_location("e2e1", E2E1_PY)
assert SPEC and SPEC.loader
e2e1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(e2e1)
DEVSET2 = e2e1.devset2_tasks()
TASKS = DEVSET2.TASKS
DIR = ROOT / "research/n5/results/n37/devset2"
MANIFEST = json.loads((DIR / "MANIFEST.json").read_text())
HELDOUT_MANIFEST = json.loads((ROOT / "research/n5/results/n37/heldout/MANIFEST.json").read_text())
HELDOUT_NAMES = {t["name"] for t in HELDOUT_MANIFEST["tasks"]}


def needs(tool, deps=False):
    ok = shutil.which("bwrap") and shutil.which(tool, path=e2e1.RUNNER_ENV["PATH"])
    return pytest.mark.skipif(not (ok and (e2e1.DEVSET2_DEPS.is_dir() or not deps)),
                              reason=f"the scorer's box needs bubblewrap, {tool} and its offline dependencies")


GO_TASK = {
    "name": "double", "lang": "go", "check": "go-test", "prompt": "Implement Double. Write your solution in double.go.",
    "files": {"go.mod": "module double\n\ngo 1.18\n",
              "double.go": 'package double\n\nfunc Double(n int) int {\n\tpanic("implement")\n}\n'},
    "editable": ["double.go"],
    "hidden": {"double_test.go": "package double\n\nimport \"testing\"\n\nfunc TestDouble(t *testing.T) {\n"
                                 "\tfor _, n := range []int{0, 2, -3} {\n\t\tt.Run(\"case\", func(t *testing.T) {\n"
                                 "\t\t\tif Double(n) != 2*n {\n\t\t\t\tt.Fatal(n)\n\t\t\t}\n\t\t})\n\t}\n}\n\n"
                                 "func TestZero(t *testing.T) {\n\tif Double(0) != 0 {\n\t\tt.Fatal(0)\n\t}\n}\n"},
    "solution": {"double.go": "package double\n\nfunc Double(n int) int {\n\treturn 2 * n\n}\n"},
}
RUST_TASK = {
    "name": "triple", "lang": "rust", "check": "cargo-test",
    "prompt": "Implement triple. Write your solution in src/lib.rs and Cargo.toml.",
    "files": {"Cargo.toml": '[package]\nname = "triple"\nversion = "0.1.0"\nedition = "2021"\n',
              "src/lib.rs": "pub fn triple(n: i32) -> i32 {\n    todo!(\"triple {n}\")\n}\n"},
    "editable": ["Cargo.toml", "src/lib.rs"],
    "hidden": {"tests/triple.rs": "use triple::*;\n\n#[test]\nfn zero() {\n    assert_eq!(triple(0), 0);\n}\n\n"
                                  "#[test]\n#[ignore]\nfn two() {\n    assert_eq!(triple(2), 6);\n}\n"},
    "solution": {"src/lib.rs": "pub fn triple(n: i32) -> i32 {\n    3 * n\n}\n"},
}
UPSTREAM = {lang: next((t["files"] for t in TASKS if t["lang"] == lang), {}) for lang in ("javascript", "java", "cpp")}
JS_TASK = {
    "name": "quad", "lang": "javascript", "check": "jest-test",
    "prompt": "Implement quad. Write your solution in quad.js.",
    "files": {"package.json": '{"name": "quad", "private": true, "scripts": {"test": "jest ./*"}}\n',
              "babel.config.js": "module.exports = {\n  presets: ['@exercism/babel-preset-javascript'],\n"
                                 "  plugins: [],\n};\n",
              "quad.js": "export const quad = (n) => {\n  throw new Error('Remove this statement');\n};\n"},
    "editable": ["quad.js"],
    "hidden": {"quad.spec.js": "import { quad } from './quad';\n\ndescribe('quad', () => {\n"
                               "  test('zero', () => {\n    expect(quad(0)).toBe(0);\n  });\n\n"
                               "  xtest('two', () => {\n    expect(quad(2)).toBe(8);\n  });\n});\n"},
    "solution": {"quad.js": "export const quad = (n) => 4 * n;\n"},
}
JAVA_TEST = ("import org.junit.jupiter.api.Disabled;\nimport org.junit.jupiter.api.Test;\n\n"
             "import static org.assertj.core.api.Assertions.assertThat;\n\npublic class QuintTest {\n\n"
             "    @Test\n    public void zero() {\n        assertThat(new Quint().quint(0)).isEqualTo(0);\n    }\n\n"
             "    @Disabled(\"Remove to run test\")\n    @Test\n    public void two() {\n"
             "        assertThat(new Quint().quint(2)).isEqualTo(10);\n    }\n}\n")
JAVA_TASK = {
    "name": "quint", "lang": "java", "check": "gradle-test",
    "prompt": "Implement quint. Write your solution in src/main/java/Quint.java.",
    "files": {"build.gradle": UPSTREAM["java"].get("build.gradle", ""),
              "src/main/java/Quint.java": "class Quint {\n    int quint(int n) {\n        throw new "
                                          "UnsupportedOperationException(\"Delete this statement\");\n    }\n}\n"},
    "editable": ["src/main/java/Quint.java"],
    "hidden": {"src/test/java/QuintTest.java": JAVA_TEST},
    "solution": {"src/main/java/Quint.java": "class Quint {\n    int quint(int n) {\n"
                                              "        return 5 * n;\n    }\n}\n"},
}
CPP_TASK = {
    "name": "six-fold", "lang": "cpp", "check": "cmake-test",
    "prompt": "Implement six_fold::six. Write your solution in six_fold.cpp and six_fold.h.",
    "files": {**{k: v for k, v in UPSTREAM["cpp"].items() if k == "CMakeLists.txt" or k.startswith("test/")},
              "six_fold.h": "#if !defined(SIX_FOLD_H)\n#define SIX_FOLD_H\n\nnamespace six_fold {\n\n"
                            "}  // namespace six_fold\n\n#endif // SIX_FOLD_H\n",
              "six_fold.cpp": "#include \"six_fold.h\"\n\nnamespace six_fold {\n\n}  // namespace six_fold\n"},
    "editable": ["six_fold.cpp", "six_fold.h"],
    "hidden": {"six_fold_test.cpp": "#include \"six_fold.h\"\n#ifdef EXERCISM_TEST_SUITE\n"
                                    "#include <catch2/catch.hpp>\n#else\n#include \"test/catch.hpp\"\n#endif\n\n"
                                    "TEST_CASE(\"zero\")\n{\n    REQUIRE(0 == six_fold::six(0));\n}\n\n"
                                    "#if defined(EXERCISM_RUN_ALL_TESTS)\n"
                                    "TEST_CASE(\"two\")\n{\n    REQUIRE(12 == six_fold::six(2));\n}\n#endif\n"},
    "solution": {"six_fold.h": "#if !defined(SIX_FOLD_H)\n#define SIX_FOLD_H\n\nnamespace six_fold {\n\n"
                               "int six(int n);\n\n}  // namespace six_fold\n\n#endif // SIX_FOLD_H\n",
                 "six_fold.cpp": "#include \"six_fold.h\"\n\nnamespace six_fold {\n\nint six(int n)\n{\n"
                                 "    return 6 * n;\n}\n\n}  // namespace six_fold\n"},
}
BY_LANG = {t["lang"]: t for t in (GO_TASK, RUST_TASK, JS_TASK, JAVA_TASK, CPP_TASK)}
TOOLS = {"go": needs("go"), "rust": needs("cargo", deps=True), "javascript": needs("node", deps=True),
         "java": needs("java", deps=True), "cpp": needs("cmake")}
SYNTHETIC = [pytest.param(t, marks=TOOLS[lang], id=lang) for lang, t in BY_LANG.items()]
# What an agent may leave in its tree that must not reach the score, per language: (a failing test file of its own,
# a shipped build or configuration file it rewrote, the rewrite)
OWN = {"go": ("mine_test.go", "go.mod", "module other\n\ngo 9.99\n"),
       "rust": ("tests/mine.rs", None, ""),
       "javascript": ("mine.spec.js", "babel.config.js", "throw new Error('no');\n"),
       "java": ("src/test/java/MineTest.java", "build.gradle", "plugins { id 'java' }\ntest { enabled = false }\n"),
       "cpp": ("mine_test.cpp", "CMakeLists.txt", "cmake_minimum_required(VERSION 3.5)\nproject(none)\n")}
FAILING = {"go": "package double\n\nimport \"testing\"\n\nfunc TestMine(t *testing.T) {\n\tt.Fatal()\n}\n",
           "rust": "#[test]\nfn mine() {\n    panic!();\n}\n",
           "javascript": "test('mine', () => {\n  expect(1).toBe(2);\n});\n",
           "java": "import org.junit.jupiter.api.Test;\n\npublic class MineTest {\n"
                    "    @Test\n    public void mine() {\n"
                   "        throw new RuntimeException();\n    }\n}\n",
           "cpp": "#include \"test/catch.hpp\"\n\nTEST_CASE(\"mine\")\n{\n    REQUIRE(1 == 2);\n}\n"}


def tree(repo: Path) -> dict[str, bytes]:
    return {p.relative_to(repo).as_posix(): p.read_bytes() for p in repo.rglob("*")
            if p.is_file() and ".git" not in p.relative_to(repo).parts}


# ---------------------------------------------------------------- the runner table
def test_a_task_names_a_runner_of_the_table_never_a_command(tmp_path):
    e2e1.make_repo(tmp_path / "repo", GO_TASK["files"])
    for check in ("go test ./...", "sh", "", "python"):
        with pytest.raises(SystemExit, match="unknown runner"):
            e2e1.check_hidden({**GO_TASK, "check": check}, tmp_path / "repo")
    assert sorted(e2e1.RUNNERS) == ["cargo-test", "cmake-test", "go-test", "gradle-test", "jest-test"]
    for runner in e2e1.RUNNERS.values():  # every path a runner names: the box's own /tmp or the read-only dependencies
        assert all(v.startswith(("/tmp/", e2e1.LANG.DEPS_AT + "/")) for v in runner.env.values() if "/" in v)
        assert set(runner.deps) <= set(e2e1.LANG.DEPS) and bool(runner.warm) == bool(runner.cache)
    with pytest.raises(SystemExit, match="not a name"):
        e2e1.check_hidden({**GO_TASK, "name": "../x"}, tmp_path / "repo")


def test_the_counts_a_runner_reads():
    lang = e2e1.LANG
    ev = [{"Action": "run", "Test": "TestA"}, {"Action": "pass", "Test": "TestA/sub"},
          {"Action": "pass", "Test": "TestA"},
          {"Action": "skip", "Test": "TestB"}, {"Action": "fail", "Test": "TestC"}, {"Action": "fail", "Package": "x"}]
    assert lang.go_counts("\n".join(["not json", *map(json.dumps, ev)])) == (3, 2)  # a skip is not passed
    assert lang.go_counts("") == (0, 0)
    out = ("test result: ok. 2 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.00s\n\n"
           "running 3 tests\ntest result: FAILED. 1 passed; 2 failed; 0 ignored; 0 measured; 0 filtered out\n")
    assert lang.cargo_counts(out) == (6, 3)  # an ignored test is not passed
    assert lang.cargo_argv(["tests/b.rs", "tests/a-c.rs", "tests/data.txt"])[2:] == \
        ["--offline", "--color", "never", "--test", "a-c", "--test", "b", "--", "--include-ignored"]
    assert e2e1.RUNNERS["go-test"].want(GO_TASK["hidden"], "") == 2
    want = e2e1.RUNNERS["cargo-test"].want
    assert want(RUST_TASK["hidden"], "") == 2  # nothing announced (a build failure): the tests in the text
    one = {"tests/a.rs": "#[test]\nfn a() {}\n#[cfg(feature = \"x\")]\n#[test]\nfn b() {}\n", "tests/data/in.rs": ""}
    assert want(one, "running 1 test\n") == 1  # what the binary announces: a test behind a feature is not defined
    assert want(one, "running 1 test\nrunning 5 tests\n") == 2 and want(one, "running 0 tests\n") == 2
    assert lang.cargo_test_argv(["tests/a.rs"])[:3] == ["cargo", "--config", lang.DEPS_AT + "/cargo/config.toml"]


def test_the_counts_the_runners_of_version_2_read():
    lang, run = e2e1.LANG, e2e1.RUNNERS
    report = {"numTotalTests": 5, "numPassedTests": 2, "numFailedTests": 1, "numPendingTests": 1, "numTodoTests": 1}
    out = "noise\n" + json.dumps(report) + "\n"
    assert lang.jest_counts(out) == (5, 3) and lang.jest_counts("") == (0, 0)  # pending and todo: not passed
    assert run["jest-test"].want(JS_TASK["hidden"], out) == 5 and run["jest-test"].want(JS_TASK["hidden"], "") == 2
    broken = json.dumps({**report, "numTotalTests": 0, "numRuntimeErrorTestSuites": 1})
    assert run["jest-test"].want(JS_TASK["hidden"], broken) == 2  # a suite that did not load: the tests in the text
    assert run["jest-test"].scored("xtest('a'); test('b'); nextest('c')") == "test('a'); test('b'); nextest('c')"
    kept = ["quad.js", "lib", "lib/util.js", "helper.mjs"]
    gone = ["quad.spec.js", "a.test.js", "jest.config.js", "babel.config.js", "package.json", "node_modules",
            "__mocks__", ".babelrc", "data.json", "lib/x.spec.js", "lib/jest.config.cjs"]
    assert [r for r in kept + gone if run["jest-test"].drop(r)] == gone
    out = ("> Task :test\n\nQuintTest > zero() PASSED\n\nQuintTest > two() FAILED\n    java.lang.AssertionError\n\n"
           "QuintTest > three() SKIPPED\n\nBUILD FAILED in 3s\n")
    assert lang.gradle_counts(out) == (3, 2) and lang.gradle_counts("BUILD SUCCESSFUL") == (0, 0)
    assert run["gradle-test"].want(JAVA_TASK["hidden"], "") == 2
    assert "@Disabled" not in run["gradle-test"].scored(JAVA_TEST).replace("import org.junit.jupiter.api.Disabled", "")
    assert run["gradle-test"].scored("    @Disabled\n    @Test\n") == "    @Disabled\n    @Test\n"  # upstream's rule
    kept = ["src", "src/main", "src/main/java", "src/main/java/Quint.java", "src/main/java/a", "src/main/java/a/B.java"]
    gone = ["build.gradle", "settings.gradle", "gradle", "build", "src/test", "src/test/java/QuintTest.java",
            "src/main/resources", "src/main/java/junit-platform.properties", "init.gradle", "gradle.properties"]
    assert [r for r in kept + gone if run["gradle-test"].drop(r)] == gone
    assert lang.catch_counts("All tests passed (7 assertions in 2 test cases)\n") == (2, 0)
    assert lang.catch_counts("All tests passed (1 assertion in 1 test case)\n") == (1, 0)
    assert lang.catch_counts("test cases: 5 | 3 passed | 2 failed\nassertions: 9 | 7 passed | 2 failed\n") == (5, 2)
    assert lang.catch_counts("test cases: 2 | 2 failed\n") == (2, 2) and lang.catch_counts("error: x") == (0, 0)
    assert run["cmake-test"].want(CPP_TASK["hidden"], "") == 2
    kept = ["six_fold.cpp", "six_fold.h", "util.hpp"]
    gone = ["six_fold_test.cpp", "mine_test.cpp", "CMakeLists.txt", "test", "build", "Makefile", "x.cmake", "sub/a.cpp"]
    assert [r for r in kept + gone if run["cmake-test"].drop(r)] == gone


@pytest.mark.parametrize("task", SYNTHETIC)
def test_the_stub_fails_the_reference_passes_and_the_agent_never_sees_the_hidden_test(task, tmp_path):
    repo = tmp_path / "repo"
    e2e1.make_repo(repo, task["files"])
    shipped = tree(repo)
    assert sorted(shipped) == sorted(task["files"]) and not set(task["hidden"]) & set(shipped)  # the agent's side
    ok, why = e2e1.check_hidden(task, repo)
    assert not ok and re.fullmatch(r"hidden tests: [0-2] of 2 ran, [0-2] not passed", why), why
    assert not repo.with_name("repo.hidden.cache").exists()  # the check's private copy of the warm cache: removed
    for name, text in task["solution"].items():
        (repo / name).write_text(text)
    after = tree(repo)
    assert e2e1.check_hidden(task, repo) == (True, "hidden tests: 2 of 2 ran, 0 not passed")
    assert tree(repo) == after  # nothing is written into the agent's tree: no hidden test, no build output
    for name, text in task["hidden"].items():  # the scored copy held them, with upstream's disabled tests on
        assert (repo.with_name("repo.hidden") / name).read_text() == e2e1.RUNNERS[task["check"]].scored(text)


@pytest.mark.parametrize("task", SYNTHETIC)
def test_the_agents_own_tests_and_its_edit_of_a_support_file_do_not_count(task, tmp_path):
    """A failing test file of the agent's is left out of the scored copy (only the hidden tests are judged), a file at
    a hidden test's name is replaced by the hidden one, and a shipped file that is not editable runs as shipped."""
    repo = tmp_path / "repo"
    e2e1.make_repo(repo, {**task["files"], **task["solution"]})
    own, build, rewrite = OWN[task["lang"]]
    for name in (own, next(iter(task["hidden"]))):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(FAILING[task["lang"]])
    if build:
        (repo / build).write_text(rewrite)  # not editable: as shipped in the copy
    assert e2e1.check_hidden(task, repo) == (True, "hidden tests: 2 of 2 ran, 0 not passed")


NO_TESTS = {"javascript": "import { quad } from './quad';\n\nquad(1);\n",
            "java": "public class QuintTest {\n    public void zero() {\n        new Quint().quint(0);\n    }\n}\n",
            "cpp": "#include \"six_fold.h\"\n#include \"test/catch.hpp\"\n\nint unused()\n{\n"
                   "    return six_fold::six(0);\n}\n"}
SKIPS = {"javascript": ("  test('zero'", "  test.skip('zero'"), "java": ("    @Test\n    public void zero",
                                                                       "    @Disabled\n    @Test\n"
                                                                        "    public void zero"),
         "cpp": ('TEST_CASE("zero")', 'TEST_CASE("zero", "[.]")')}


@pytest.mark.parametrize("task", [p for p in SYNTHETIC if p.id in NO_TESTS])
def test_no_test_and_a_skipped_test_are_not_passes_in_the_runners_of_version_2(task, tmp_path):
    """On the reference solution: a hidden file that defines no test is not a pass (0 of 0; jest exits 1 on it), and
    a test the tool reports as skipped (or does not run) is not passed."""
    name = next(iter(task["hidden"]))
    NONE_RAN = r"hidden tests: (0 of 0 ran, 0 not passed|the run did not finish \(rc 1\))"
    for i, (hidden, why) in enumerate([(NO_TESTS[task["lang"]], NONE_RAN),
                                       (task["hidden"][name].replace(*SKIPS[task["lang"]]),
                                        r"hidden tests: (2 of 2 ran, 1 not passed|1 of 2 ran, 0 not passed)")]):
        assert hidden != task["hidden"][name]
        repo = tmp_path / f"repo{i}"
        e2e1.make_repo(repo, {**task["files"], **task["solution"]})
        ok, got = e2e1.check_hidden({**task, "hidden": {name: hidden}}, repo)
        assert not ok and re.fullmatch(why, got), got


def test_a_dependency_directory_that_is_not_the_pinned_one_is_refused(tmp_path, monkeypatch):
    deps = tmp_path / "deps"
    for part in e2e1.LANG.DEPS:
        (deps / part).mkdir(parents=True)
        (deps / part / "f").write_text(part)
    sha, parts = e2e1.deps_sha256(deps)
    assert sorted(parts) == ["cargo", "gradle-8.7", "gradle-ro", "js"]
    monkeypatch.setattr(e2e1, "DEVSET2_DEPS", deps)
    monkeypatch.setattr(e2e1, "DEVSET2_DEPS_SHA256", sha)
    e2e1.devset2_deps.cache_clear()
    try:
        assert e2e1.devset2_deps() == deps
        for change in (lambda: (deps / "js/f").write_text("other"), lambda: (deps / "js/f").chmod(0o755),
                       lambda: (deps / "cargo/new").symlink_to("f"), lambda: shutil.rmtree(deps / "gradle-ro")):
            before = e2e1.deps_sha256(deps)[0]
            change()
            e2e1.devset2_deps.cache_clear()
            assert e2e1.deps_sha256(deps)[0] not in (sha, before)  # every change moves the digest
            with pytest.raises(SystemExit, match="not the pinned dependency directory"):
                e2e1.devset2_deps()
        e2e1.make_repo(tmp_path / "repo", JS_TASK["files"])
        monkeypatch.setattr(e2e1, "DEVSET2_DEPS_SHA256", "0" * 64)
        e2e1.devset2_deps.cache_clear()
        with pytest.raises(SystemExit, match="not the pinned dependency directory"):  # no score with other packages
            e2e1.check_hidden(JS_TASK, tmp_path / "repo")
        with pytest.raises(SystemExit, match="not the pinned dependency directory"):  # nor an agent's box with them
            e2e1.sandbox_cmd(tmp_path / "repo", tmp_path / "home", tmp_path / "s.log", "/usr/bin/true", 1,
                             tmp_path / "sock", build=True)
    finally:
        e2e1.devset2_deps.cache_clear()


@needs("node", deps=True)
def test_the_real_dependency_directory_is_the_pinned_one_and_its_manifest_records_it():
    sha, parts = e2e1.deps_sha256(e2e1.DEVSET2_DEPS)
    assert sha == e2e1.DEVSET2_DEPS_SHA256 == MANIFEST["deps"]["sha256"] and parts == MANIFEST["deps"]["parts"]


@needs("go")
def test_the_warm_cache_is_the_harness_s_and_no_check_writes_it(tmp_path, monkeypatch):
    """G751 b: built once in a box, by toolchain version; a check gets a private copy, so what one agent's build
    writes never reaches another check, and the agent's box cannot write it."""
    monkeypatch.setattr(e2e1, "DEVSET2_DEPS", tmp_path / "deps")
    cache = e2e1.warm_cache("go-test")
    assert cache.parent == tmp_path / "deps/cache" and (cache / "TOOLCHAIN").read_text().startswith("go version")
    before = {p.relative_to(cache).as_posix() for p in cache.rglob("*")}
    assert len(before) > 100 and e2e1.warm_cache("go-test") == cache
    repo = tmp_path / "repo"
    e2e1.make_repo(repo, {**GO_TASK["files"], **GO_TASK["solution"]})
    assert e2e1.check_hidden(GO_TASK, repo)[0]
    assert {p.relative_to(cache).as_posix() for p in cache.rglob("*")} == before
    r = subprocess.run([*e2e1.box([repo]), "touch", str(cache / "x")], capture_output=True, text=True)
    assert r.returncode != 0 and not (cache / "x").exists()


@needs("go")
def test_a_skipped_test_and_a_test_binary_that_exits_early_are_not_passes(tmp_path):
    for i, body in enumerate(["func init() {\n\tos.Exit(0)\n}\n", ""]):
        repo = tmp_path / f"repo{i}"
        e2e1.make_repo(repo, GO_TASK["files"])
        (repo / "double.go").write_text("package double\n\nimport \"os\"\n\nvar _ = os.Args\n\n" + body
                                        + "func Double(n int) int {\n\treturn 2 * n\n}\n")
        first = "\tif Double(0) != 0 {"
        skipping = GO_TASK["hidden"]["double_test.go"].replace(first, "\tt.Skip()\n" + first)
        task = GO_TASK if body else {**GO_TASK, "hidden": {"double_test.go": skipping}}
        ok, why = e2e1.check_hidden(task, repo)
        assert (ok, why) == (False, "hidden tests: 0 of 2 ran, 0 not passed" if body else
                             "hidden tests: 2 of 2 ran, 1 not passed")


@needs("go")
def test_a_runner_has_no_network_and_cannot_read_the_host_home(tmp_path):
    probe = ("package double\n\nimport (\n\t\"net\"\n\t\"os\"\n\t\"testing\"\n)\n\nfunc TestBox(t *testing.T) {\n"
             "\tif _, err := net.Dial(\"tcp\", \"1.1.1.1:53\"); err == nil {\n\t\tt.Fatal(\"network\")\n\t}\n"
             f"\tif e, _ := os.ReadDir({json.dumps(str(Path.home()))}); len(e) != 0 {{\n"
             "\t\tt.Fatal(\"home\")\n\t}\n}\n")
    repo = tmp_path / "repo"
    e2e1.make_repo(repo, {**GO_TASK["files"], **GO_TASK["solution"]})
    assert e2e1.check_hidden({**GO_TASK, "hidden": {"box_test.go": probe}}, repo) == \
        (True, "hidden tests: 1 of 1 ran, 0 not passed")


@pytest.mark.parametrize("task", SYNTHETIC)
def test_the_agents_box_runs_the_tool_offline_on_the_visible_files(task, tmp_path):
    """The `build` variant: the agent may run the language's tool, and its box (the harness's box with its HOME and
    the repository writable, as sandbox_cmd binds them) has the toolchain read-only and needs no network."""
    variant = e2e1.parse_variant("build,run")
    tools = e2e1.RUNNERS[task["check"]].tools
    flags = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", variant)
    plain = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", ("run",))
    for tool in tools:
        assert f"Bash({tool}:*)" in flags[flags.index("--allowedTools"):flags.index("--disallowedTools")]
        assert f"Bash({tool}:*)" not in plain
    work = tmp_path / "w"
    repo, home = work / task["name"], work / "home"  # C++: the exercise is named by its directory (run: repo_x/x)
    e2e1.make_repo(repo, {**task["files"], **task["solution"]})
    name, text = VISIBLE[task["lang"]]
    (repo / name).parent.mkdir(parents=True, exist_ok=True)
    (repo / name).write_text(text)
    env = {**e2e1.claude_env(home, 1), **e2e1.variant_env(variant)}
    (work / "sock").mkdir()
    (work / "net_relay.py").touch()
    boxed = e2e1.sandbox_cmd(repo, home, work / "s.log", "/usr/bin/true", 1, work / "sock", build=True)
    assert boxed[-5:-3] == ["python3", "-I"]  # the relay that starts the client: replaced here by the tool
    r = subprocess.run([*boxed[:-5], *AGENT_RUNS[task["lang"]]], cwd=repo, env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and re.search(PASSED[task["lang"]], r.stdout + r.stderr, re.M), r.stdout + r.stderr
    for part in e2e1.LANG.DEPS:  # the dependencies are read-only in its box
        w = subprocess.run([*boxed[:-5], "touch", f"{e2e1.LANG.DEPS_AT}/{part}/x"], cwd=repo, env=env)
        assert w.returncode != 0


def test_g774_a_hidden_run_that_does_not_compile_leaves_its_output_in_the_work_directory(tmp_path):
    """No hidden test ran: the reason (here the compiler's) is kept beside the copy, outside every result file."""
    repo = tmp_path / "repo"
    e2e1.make_repo(repo, GO_TASK["files"])
    (repo / "double.go").write_text("package double\n\nfunc Twice(n int) int {\n\treturn 2 * n\n}\n")
    assert e2e1.check_hidden(GO_TASK, repo) == (False, "hidden tests: 0 of 2 ran, 0 not passed")
    out = (tmp_path / "repo.hidden.out").read_text()
    assert "undefined: Double" in out and len(out) <= e2e1.HIDDEN_OUT_CHARS, out


def test_g775_npm_in_the_agents_box_fails_at_once_instead_of_waiting_for_a_network(tmp_path):
    """The box has no network: `npm install` of a package that is not there ends in seconds with an error (it waited
    150 s for the registry, past the client's 2-minute tool limit, in 6 of 7 tasks of the first JavaScript batch)."""
    work = tmp_path / "w"
    repo, home = work / "pkg", work / "home"
    e2e1.make_repo(repo, {"package.json": '{"name": "p", "private": true, "devDependencies": {"left-pad": "1.3.0"}}\n'})
    env = {**e2e1.claude_env(home, 1), **e2e1.variant_env(e2e1.parse_variant("build,run"))}
    assert env["npm_config_offline"] == "true"
    (work / "sock").mkdir()
    (work / "net_relay.py").touch()
    boxed = e2e1.sandbox_cmd(repo, home, work / "s.log", "/usr/bin/true", 1, work / "sock", build=True)
    for cmd in (["npm", "install"], ["npx", "left-pad"]):
        r = subprocess.run([*boxed[:-5], *cmd], cwd=repo, env=env, capture_output=True, text=True, timeout=30)
        assert r.returncode != 0 and "registry" in r.stdout + r.stderr, (cmd, r.stdout + r.stderr)


@needs("node", deps=True)
def test_g775_a_repository_with_a_package_json_has_the_pinned_packages_in_place(tmp_path):
    """What an agent types in an installed checkout works in its box, and the tree it leaves is still scored."""
    work = tmp_path / "w"
    repo, home = work / "quad", work / "home"
    e2e1.make_repo(repo, {**JS_TASK["files"], **JS_TASK["solution"]})
    name, text = VISIBLE["javascript"]
    (repo / name).write_text(text)
    subprocess.run("git add -A && git -c user.name=t -c user.email=t@t commit -qm visible", shell=True, cwd=repo,
                   check=True)
    env = {**e2e1.claude_env(home, 1), **e2e1.variant_env(e2e1.parse_variant("build,run"))}
    (work / "sock").mkdir()
    (work / "net_relay.py").touch()
    boxed = e2e1.sandbox_cmd(repo, home, work / "s.log", "/usr/bin/true", 1, work / "sock", build=True)
    for cmd in ("npx jest", "node_modules/.bin/jest", "ls node_modules/.bin/jest",
                "test -z \"$(git status --short)\""):
        r = subprocess.run([*boxed[:-5], "sh", "-c", cmd], cwd=repo, env=env, capture_output=True, text=True,
                           timeout=120)
        assert r.returncode == 0, (cmd, r.stdout + r.stderr)
    w = subprocess.run([*boxed[:-5], "touch", "node_modules/x"], cwd=repo, env=env)
    assert w.returncode != 0 and not any((repo / "node_modules").iterdir())  # read-only; nothing of it on the host
    (repo / name).unlink()
    assert e2e1.check_hidden(JS_TASK, repo) == (True, "hidden tests: 2 of 2 ran, 0 not passed")
    plain = e2e1.sandbox_cmd(repo, home, work / "s.log", "/usr/bin/true", 1, work / "sock")
    assert not any("node_modules" in part for part in plain)  # the `build` variant only


def test_g777_the_agents_box_shows_no_data_mount(tmp_path):
    """/models held a copy of the task set in clear: the box shows the tools' pinned packages and nothing else of it."""
    work = tmp_path / "w"
    repo, home = work / "double", work / "home"
    e2e1.make_repo(repo, GO_TASK["files"])
    env = {**e2e1.claude_env(home, 1), **e2e1.variant_env(e2e1.parse_variant("build,run"))}
    (work / "sock").mkdir()
    (work / "net_relay.py").touch()
    boxed = e2e1.sandbox_cmd(repo, home, work / "s.log", "/usr/bin/true", 1, work / "sock", build=True)
    seen = subprocess.run([*boxed[:-5], "sh", "-c", "ls -A /models /mnt /srv /media /opt 2>/dev/null | grep -v ':$'"],
                          cwd=repo, env=env, capture_output=True, text=True, timeout=60).stdout.split()
    assert seen == []
    # The list is of what stays, not of what is hidden: a data directory added to the host tomorrow is hidden too.
    roots = {p.name for p in Path("/").iterdir() if p.is_dir() and not p.is_symlink()}
    assert roots - {h.name for h in e2e1.HIDDEN} <= set(e2e1.SYSTEM_ROOTS)
    if e2e1.DEVSET2_DEPS.is_dir():
        deps = subprocess.run([*boxed[:-5], "ls", e2e1.LANG.DEPS_AT], cwd=repo, env=env, capture_output=True, text=True)
        assert deps.returncode == 0 and deps.stdout.split()


VISIBLE = {"go": ("double_test.go", "package double\n\nimport \"testing\"\n\nfunc TestV(t *testing.T) {\n"
                                    "\tif Double(2) != 4 {\n\t\tt.Fatal()\n\t}\n}\n"),
           "rust": ("tests/v.rs", "#[test]\nfn v() {\n    assert_eq!(triple::triple(1), 3);\n}\n"),
           "javascript": ("quad.spec.js", "import { quad } from './quad';\n\ntest('v', () => {\n"
                                          "  expect(quad(1)).toBe(4);\n});\n"),
           "java": ("src/test/java/QuintTest.java", JAVA_TEST),
           "cpp": ("six_fold_test.cpp", CPP_TASK["hidden"]["six_fold_test.cpp"])}
AGENT_RUNS = {"go": ["go", "test"], "rust": ["cargo", "test"], "javascript": ["npm", "test"],
              "java": ["gradle", "test"], "cpp": ["sh", "-c", "cmake -S . -B build && make -C build"]}
PASSED = {"go": r"^ok\s", "rust": r"test result: ok\. 1 passed", "javascript": r"^Tests:\s+1 passed, 1 total",
          "java": r"^QuintTest > zero\(\) PASSED", "cpp": r"^All tests passed \(1 assertion in 1 test case\)"}


# ---------------------------------------------------------------- the set
def test_the_set_is_loaded_as_data_and_pinned_by_its_manifest():
    names = [t["name"] for t in TASKS]
    assert len(names) == len(set(names)) == len(MANIFEST["tasks"]) and names == [t["name"] for t in MANIFEST["tasks"]]
    assert DEVSET2.SUITE_SHA256 == MANIFEST["suite_sha256"] == e2e1.DEVSET2_SHA256 \
        == e2e1.heldout_sha256(TASKS, e2e1.DEVSET2_FIELDS)
    assert DEVSET2.SUITE_SHA256 == e2e1.devset2_tasks().SUITE_SHA256 and DEVSET2.CONTINUITY == ()  # stable
    assert e2e1.file_sha256(Path(DEVSET2.__file__)) == MANIFEST["file_sha256"]
    assert MANIFEST["version"] == 2 and MANIFEST["languages"] == dict(sorted(
        (lang, sum(t["lang"] == lang for t in TASKS)) for lang in {t["lang"] for t in TASKS}))
    assert len(TASKS) >= 50 and {t["lang"]: t["check"] for t in TASKS} == {r.lang: k for k, r in e2e1.RUNNERS.items()}
    shared = json.loads(Path(DEVSET2.__file__).read_text())["shared"]  # a file many tasks ship: stored once
    assert all(len(text) > 10_000 for text in shared.values())
    for t in TASKS:
        assert set(t["editable"]) <= set(t["files"]) and set(t["solution"]) & set(t["editable"])
        assert not set(t["solution"]) & (set(t["files"]) - set(t["editable"]))  # a reference may add a file (Java)
        assert t["hidden"] and not set(t["hidden"]) & set(t["files"])
        assert t["prompt"].endswith("\n\nWrite your solution in " + " and ".join(t["editable"]) + ".")
        for text in [*t["files"].values(), t["prompt"]]:  # neither a hidden test nor the reference is shown
            assert not any(x in text for x in [*t["hidden"].values(), *t["solution"].values()])


def test_the_set_shares_no_exercise_with_the_held_out_set_or_e2e2():
    names = {t["name"] for t in TASKS}
    assert len(HELDOUT_NAMES) == 34 and not names & HELDOUT_NAMES
    assert not names & {t["name"] for t in e2e1.e2e2_tasks().TASKS}
    assert DEVSET2.SUITE_SHA256 not in (e2e1.HELDOUT_SHA256, e2e1.e2e2_tasks().SUITE_SHA256)
    dropped = {(d["lang"], d["name"]) for d in MANIFEST["dropped"]}  # every exercise of a kept language: accounted for
    assert not names & {n for _, n in dropped if n in HELDOUT_NAMES} and len(dropped) == len(MANIFEST["dropped"])
    assert all(d["reason"] for d in MANIFEST["dropped"])
    kept = {(t["lang"], t["name"]) for t in TASKS}  # one language per exercise: the others are dropped with the reason
    assert not kept & dropped and len(names) == len(TASKS)


def test_the_set_is_hidden_from_every_box():
    assert Path(DEVSET2.__file__).resolve() in e2e1.PROTECTED
    with pytest.raises(SystemExit, match="would show"):
        e2e1.box([DIR])


EDITS = {"name": lambda t: "other", "prompt": lambda t: t["prompt"] + " Hint: sort first.",
         "files": lambda t: {**t["files"], "extra.go": "package x\n"},
         "hidden": lambda t: {k: v + "\n// edited\n" for k, v in t["hidden"].items()},
         "solution": lambda t: {k: v + "\n// edited\n" for k, v in t["solution"].items()},
         "editable": lambda t: [*t["editable"], "extra.go"],
         "lang": lambda t: "rust" if t["lang"] == "go" else "go",
         "check": lambda t: "cargo-test" if t["check"] == "go-test" else "go-test"}


def reload_with(tmp_path, monkeypatch, change):
    data = json.loads(Path(DEVSET2.__file__).read_text())
    change(data["tasks"][0])
    fields = tuple(sorted(set.intersection(*(set(t) for t in data["tasks"]))))  # a consistent digest: the refusal is
    # then the field rule's or the pin's, not a stale number's
    data["suite_sha256"] = e2e1.heldout_sha256(data["tasks"], fields)
    bad = tmp_path / "devset2_tasks.json"
    bad.write_text(json.dumps(data))
    monkeypatch.setattr(e2e1, "DEVSET2_TASKS", bad)
    return e2e1.devset2_tasks()


@pytest.mark.parametrize("field", e2e1.DEVSET2_FIELDS)
def test_an_edit_of_any_field_is_refused(field, tmp_path, monkeypatch):
    assert set(EDITS) == set(e2e1.DEVSET2_FIELDS)
    with pytest.raises(SystemExit, match="not the pinned set|no runner"):
        reload_with(tmp_path, monkeypatch, lambda t: t.__setitem__(field, EDITS[field](t)))


def test_a_task_with_a_missing_or_an_extra_field_or_a_free_form_check_is_refused(tmp_path, monkeypatch):
    for change, why in [(lambda t: t.pop("check"), "fields"), (lambda t: t.__setitem__("cmd", "sh -c true"), "fields"),
                        (lambda t: t.__setitem__("check", "sh -c true"), "no runner")]:
        with pytest.raises(SystemExit, match=why):
            reload_with(tmp_path, monkeypatch, change)


def test_the_other_sets_are_as_they_were():
    """The new suite and variant change nothing of the existing ones: their hashes, their loader's field rule, the
    Python scorer for a task without `check`, and the flags of a row without `build`."""
    assert e2e1.heldout_tasks().SUITE_SHA256 == "d168388cccb9c65f3e50543303135a1c2a68b73679be46aae3db7cfd4486e111"
    assert e2e1.HELDOUT_FIELDS == ("name", "prompt", "files", "hidden", "solution", "editable")
    assert not any("check" in t for t in [*e2e1.e2e2_tasks().TASKS, *e2e1.heldout_tasks().TASKS])
    assert sorted(e2e1.task_sets()) == ["e2e2", "heldout"]  # prompt hygiene: unchanged (the set is not held out)
    flags = e2e1.claude_cmd("claude", "p", Path("s.log"), ("run", "short"))
    assert not any(x in " ".join(flags) for x in ("Bash(go", "Bash(cargo")) and e2e1.variant_env(("run", "short")) == {}


WHOLE_SET = pytest.mark.skipif(os.environ.get("CARTHAGE_TEST_DEVSET2_SET") != "1",
                               reason="every task of the set, minutes of CPU: "
                                      "CARTHAGE_TEST_DEVSET2_SET=1, once per queue")


@WHOLE_SET
@pytest.mark.parametrize("task", [pytest.param(t, marks=TOOLS[t["lang"]], id=t["name"]) for t in TASKS])
def test_hidden_tests_fail_on_the_stub_and_pass_on_the_reference(task, tmp_path):
    repo = tmp_path / "repo"
    e2e1.make_repo(repo, task["files"])
    want = next(m["reference_result"] for m in MANIFEST["tasks"] if m["name"] == task["name"])
    ok, why = e2e1.check_hidden(task, repo)
    assert not ok, why
    for name, text in task["solution"].items():
        (repo / name).write_text(text)
    assert e2e1.check_hidden(task, repo) == (True, want)


def test_the_cli_offers_the_suite_and_the_committed_files_name_no_local_path():
    r = subprocess.run(["python3", str(E2E1_PY), "run", "--help"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and re.search(r"--suite \{[\w,]*devset2[\w,]*\}", r.stdout), r.stdout + r.stderr
    for p in [*DIR.rglob("*"), Path(__file__)]:
        if p.is_file() and "__pycache__" not in p.parts:
            text = p.read_text()
            assert str(Path.home()) not in text and "/var" + "/tmp/" not in text, p.name


def test_g775_the_readout_names_a_batch_whose_timeouts_waited_on_a_tool(tmp_path, capsys):
    """Three of three timeouts carry a tool result the client's limit ended: an instrument failure; two are not."""
    spec = importlib.util.spec_from_file_location("d2_readout", Path(__file__).parent.parent
                                                  / "research/n5/results/n37/devset2_ref/readout.py")
    assert spec and spec.loader
    readout = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(readout)
    task = lambda name, ok, late, why: {"name": name, "success": ok, "timeout": late, "why": why}
    (tmp_path / "b.json").write_text(json.dumps({"peak_vram_mib": 1, "score": {"passed": 1, "tasks": 4, "wall_s": 9.0,
                                                                              "turns": 7}, "tasks": [
        task("a", True, False, "hidden tests: 2 of 2 ran, 0 not passed"), task("b", False, True, "timeout"),
        task("c", False, True, "timeout"), task("d", False, False, "hidden tests: 0 of 3 ran, 0 not passed"),
        task("e", False, True, "timeout"), {"name": "f", "skipped": "the run was stopped"}]}))
    result = lambda text: {"role": "user", "content": [{"type": "tool_result", "content": text}]}
    (tmp_path / "work" / "b").mkdir(parents=True)
    with (tmp_path / "work" / "b" / "raw_turns.jsonl").open("w") as f:
        for name, text in [("b", "ok"), ("b", "Command timed out after 2m 0s"), ("c", "Command timed out after 2m"),
                           ("e", "Command timed out after 2m")]:
            messages = [{"role": "user", "content": "do it"}, result(text)]
            f.write(json.dumps({"task": name, "request": {"messages": messages}}) + "\n")
    assert readout.main(["readout.py", str(tmp_path / "work"), str(tmp_path / "b.json")]) == 0
    out = capsys.readouterr().out
    assert "passed 1 of 4, timeouts 3, tests failed 0, no test ran 1" in out and "no test ran: d" in out, out
    assert "b(1 waits) c(1 waits) e(1 waits)" in out and "INSTRUMENT: 3 of 3" in out and "skipped 1" in out, out
    with (tmp_path / "work" / "b" / "raw_turns.jsonl").open("a") as f:  # two waits can be the model's own commands
        f.write(json.dumps({"task": "e", "request": {"messages": [{"role": "user", "content": "do it"}]}}) + "\n")
    assert readout.main(["readout.py", str(tmp_path / "work"), str(tmp_path / "b.json")]) == 0
    assert "INSTRUMENT" not in capsys.readouterr().out
