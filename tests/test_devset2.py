"""The second development set (N5 G744 b; research/n5/results/n37/devset2/: exercises of the Aider Polyglot benchmark in
Go and Rust, in the held-out set's shape plus `lang` and `check`) and the per-language hidden-test runners
(research/n5/results/claude_backend/e2e1/lang_runners.py). CPU only; the boxed tests need bwrap and the toolchain."""
import importlib.util
import json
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


def needs(tool):
    return pytest.mark.skipif(not (shutil.which("bwrap") and shutil.which(tool, path=e2e1.RUNNER_ENV["PATH"])),
                              reason=f"the scorer's box needs bubblewrap and {tool}")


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
SYNTHETIC = [pytest.param(GO_TASK, marks=needs("go"), id="go"),
             pytest.param(RUST_TASK, marks=needs("cargo"), id="rust")]


def tree(repo: Path) -> dict[str, bytes]:
    return {p.relative_to(repo).as_posix(): p.read_bytes() for p in repo.rglob("*")
            if p.is_file() and ".git" not in p.relative_to(repo).parts}


# ---------------------------------------------------------------- the runner table
def test_a_task_names_a_runner_of_the_table_never_a_command(tmp_path):
    e2e1.make_repo(tmp_path / "repo", GO_TASK["files"])
    for check in ("go test ./...", "sh", "", "python"):
        with pytest.raises(SystemExit, match="unknown runner"):
            e2e1.check_hidden({**GO_TASK, "check": check}, tmp_path / "repo")
    assert sorted(e2e1.RUNNERS) == ["cargo-test", "go-test"]
    for runner in e2e1.RUNNERS.values():  # every writable path a runner names is under the box's own /tmp
        assert all(v.startswith("/tmp/") for k, v in runner.env.items() if k in ("GOCACHE", "GOPATH", "CARGO_HOME",
                                                                                  "CARGO_TARGET_DIR"))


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


@pytest.mark.parametrize("task", SYNTHETIC)
def test_the_stub_fails_the_reference_passes_and_the_agent_never_sees_the_hidden_test(task, tmp_path):
    repo = tmp_path / "repo"
    e2e1.make_repo(repo, task["files"])
    shipped = tree(repo)
    assert sorted(shipped) == sorted(task["files"]) and not set(task["hidden"]) & set(shipped)  # the agent's side
    ok, why = e2e1.check_hidden(task, repo)
    assert not ok and re.fullmatch(r"hidden tests: [0-2] of 2 ran, [0-2] not passed", why), why
    for name, text in task["solution"].items():
        (repo / name).write_text(text)
    after = tree(repo)
    assert e2e1.check_hidden(task, repo) == (True, "hidden tests: 2 of 2 ran, 0 not passed")
    assert tree(repo) == after  # nothing is written into the agent's tree: no hidden test, no build output
    for name, text in task["hidden"].items():  # the scored copy held them
        assert (repo.with_name("repo.hidden") / name).read_text() == text


@pytest.mark.parametrize("task", SYNTHETIC)
def test_the_agents_own_tests_and_its_edit_of_a_support_file_do_not_count(task, tmp_path):
    """A failing test file of the agent's is left out of the scored copy (only the hidden tests are judged), a file at
    a hidden test's name is replaced by the hidden one, and a shipped file that is not editable runs as shipped."""
    repo = tmp_path / "repo"
    e2e1.make_repo(repo, {**task["files"], **task["solution"]})
    hidden = next(iter(task["hidden"]))
    own = {"go": "mine_test.go", "rust": "tests/mine.rs"}[task["lang"]]
    failing = {"go": "package double\n\nimport \"testing\"\n\nfunc TestMine(t *testing.T) {\n\tt.Fatal()\n}\n",
               "rust": "#[test]\nfn mine() {\n    panic!();\n}\n"}[task["lang"]]
    for name in (own, hidden):
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).write_text(failing)
    if task["lang"] == "go":
        (repo / "go.mod").write_text("module other\n\ngo 9.99\n")  # not editable: restored in the copy
    assert e2e1.check_hidden(task, repo) == (True, "hidden tests: 2 of 2 ran, 0 not passed")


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
    tool = e2e1.RUNNERS[task["check"]].tool
    flags = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", variant)
    assert f"Bash({tool}:*)" in flags[flags.index("--allowedTools"):flags.index("--disallowedTools")]
    assert f"Bash({tool}:*)" not in e2e1.claude_cmd("claude", "p", tmp_path / "s.log", ("run",))
    repo, home = tmp_path / "repo", tmp_path / "home"
    e2e1.make_repo(repo, {**task["files"], **task["solution"]})
    visible = {"go": ("double_test.go", "package double\n\nimport \"testing\"\n\nfunc TestV(t *testing.T) {\n"
                                        "\tif Double(2) != 4 {\n\t\tt.Fatal()\n\t}\n}\n"),
               "rust": ("tests/v.rs", "#[test]\nfn v() {\n    assert_eq!(triple::triple(1), 3);\n}\n")}[task["lang"]]
    (repo / visible[0]).parent.mkdir(exist_ok=True)
    (repo / visible[0]).write_text(visible[1])
    env = {**e2e1.claude_env(home, 1), **e2e1.variant_env(variant)}
    r = subprocess.run([*e2e1.box([home, repo]), tool, "test"], cwd=repo, env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and re.search(r"^ok\s|test result: ok\. 1 passed", r.stdout, re.M), r.stdout + r.stderr


# ---------------------------------------------------------------- the set
def test_the_set_is_loaded_as_data_and_pinned_by_its_manifest():
    names = [t["name"] for t in TASKS]
    assert len(names) == len(set(names)) == len(MANIFEST["tasks"]) and names == [t["name"] for t in MANIFEST["tasks"]]
    assert DEVSET2.SUITE_SHA256 == MANIFEST["suite_sha256"] == e2e1.DEVSET2_SHA256 \
        == e2e1.heldout_sha256(TASKS, e2e1.DEVSET2_FIELDS)
    assert DEVSET2.SUITE_SHA256 == e2e1.devset2_tasks().SUITE_SHA256 and DEVSET2.CONTINUITY == ()  # stable
    assert e2e1.file_sha256(Path(DEVSET2.__file__)) == MANIFEST["file_sha256"]
    assert len({t["lang"] for t in TASKS}) >= 2
    assert {t["lang"]: t["check"] for t in TASKS} == {r.lang: k for k, r in e2e1.RUNNERS.items()}
    for t in TASKS:
        assert set(t["editable"]) <= set(t["files"]) and set(t["solution"]) <= set(t["editable"])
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


TOOLS = {"go": needs("go"), "rust": needs("cargo")}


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
    for p in [*DIR.iterdir(), Path(__file__)]:
        if p.is_file():
            text = p.read_text()
            assert str(Path.home()) not in text and "/var" + "/tmp/" not in text, p.name
