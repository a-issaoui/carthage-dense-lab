"""N35 KAT levers queue (research/n5/results/n35/levers/q35_levers_queue.py): what is held without the GPU. The
predictions' arithmetic, the gate against G544's record, the ABBA summary, the host's busy-process rule, the Level B
commands and the dry run (every command built, every parser fed, the gate's failure stopping before the timed rows).
The queue itself takes the lock, the GPU and about 50 minutes, so it is not a test."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LEVERS = ROOT / "research/n5/results/n35/levers"


def _load():
    spec = importlib.util.spec_from_file_location("q35_levers_queue", LEVERS / "q35_levers_queue.py")
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


q = _load()
P12 = json.loads(q.P12_RECORD.read_text())
G544 = json.loads(q.G544_RECORD.read_text())


def test_predictions_take_p12s_rows_less_each_levers_measured_saving():
    p = q.predictions(P12)
    for ctx in q.PROMPTS:
        base = P12["timed"][ctx]
        s = p["savings_s"][ctx]
        assert p["off"][ctx]["ttft_s"] == pytest.approx(base["ttft_s"]["measured"] - s["dnchunk"], abs=0.01)
        assert p["on"][ctx]["ttft_s"] == pytest.approx(base["ttft_s"]["measured"] - s["dnchunk"] - s["pa2"], abs=0.02)
        assert p["off"][ctx]["tok_s"] == pytest.approx(base["tok_s"]["measured"], abs=0.01)
        assert p["on"][ctx]["tok_s"] > p["off"][ctx]["tok_s"]
    # the stated figures: 24,447 rows about 209 to about 125 s, 4,031 about 21 to about 16 s, decode +3 to +4% at 24,576
    assert 115 < p["on"]["24576"]["ttft_s"] < 135 and 14 < p["on"]["4096"]["ttft_s"] < 17
    assert p["savings_s"]["24576"]["pa2"] == pytest.approx(66.5, abs=0.2)  # (9,988 - 3,337) ms x 10 layers
    assert p["savings_s"]["24576"]["dnchunk"] == pytest.approx(19.44, abs=0.01)
    assert 1.02 < p["on"]["24576"]["tok_s"] / p["off"]["24576"]["tok_s"] < 1.05


def test_the_gate_holds_the_upper_bound_to_the_limit_and_reports_g544s_deltas():
    same = q.gate(G544, G544)
    assert same["passes"] and same["pooled_minus_g544"] == 0.0 and same["upper_bound"] == G544["serve"]["output"]["ci95_t"][1]
    assert set(same["tasks_minus_g544"]) == set(G544["serve"]["output"]["tasks"])
    bad = copy.deepcopy(G544)
    bad["serve"]["output"]["ci95_t"] = [0.0, 0.0501]
    bad["serve"]["output"]["pooled"] = 0.03
    got = q.gate(bad, G544)
    assert not got["passes"] and got["pooled_minus_g544"] == pytest.approx(0.03 - G544["serve"]["output"]["pooled"])
    edge = copy.deepcopy(G544)
    edge["serve"]["output"]["ci95_t"] = [0.0, 0.05]
    assert q.gate(edge, G544)["passes"]  # <= 0.05, G544's rule


def test_the_level_b_commands_use_g544s_runs_and_the_new_tag(tmp_path):
    runs = q.g544_runs(G544)
    assert runs == "movefn:serve,roman:serve,undo:serve,unique:serve,weekdays:serve,unique:rows"
    nat = q.levelb_cmd("native", tmp_path, runs)
    assert nat[:3] == ["nice", "-n", "19"] and "native" in nat and nat[nat.index("--tag") + 1] == q.TAG != "full"
    assert nat[nat.index("--runs") + 1] == runs and "--runs" not in q.levelb_cmd("score", tmp_path, runs)
    oracle = tmp_path / "oracle"
    oracle.mkdir()
    for f in q.ORACLE_FILES:
        (oracle / f).write_text("x")
    d = q.levelb_dir(tmp_path / "s", oracle)
    assert all((d / f).is_symlink() and (d / f).resolve() == (oracle / f) for f in q.ORACLE_FILES)
    assert q.levelb_dir(tmp_path / "s", oracle) == d  # idempotent


def _row(ttft, tok_s, tok):
    return {"ttft_s": ttft, "tok_s": tok_s, "tok": tok}


def test_the_abba_summary():
    p = q.predictions(P12)
    tok_a, tok_b = [1, 2, 3], [1, 2, 4]
    visits = [{"arm": a, "rows": {c: _row(t[c], s[c], tok) for c in q.PROMPTS}}
              for a, t, s, tok in (("on", {"4096": 16.0, "24576": 125.0}, {"4096": 32.4, "24576": 22.6}, tok_a),
                                   ("off", {"4096": 18.0, "24576": 190.0}, {"4096": 32.0, "24576": 21.8}, tok_b),
                                   ("off", {"4096": 18.2, "24576": 192.0}, {"4096": 32.2, "24576": 21.7}, tok_b),
                                   ("on", {"4096": 16.2, "24576": 127.0}, {"4096": 32.6, "24576": 22.5}, tok_a))]
    s = q.ab_summary(visits, p, P12)
    assert s["order"] == list(q.ORDER)
    e = s["24576"]
    assert e["on"]["ttft_s"]["measured"] == 126.0 and e["off"]["ttft_s"]["measured"] == 191.0
    assert e["on_over_off"]["ttft"] == pytest.approx(126 / 191)
    assert e["on"]["tokens_equal_within_arm"] and not e["tokens_equal_on_off"] and e["first_divergence_on_off"] == 2
    assert e["vs_p12_baseline"]["on"]["ttft"] == pytest.approx(126 / P12["timed"]["24576"]["ttft_s"]["measured"])
    assert not e["on"]["ttft_s"]["miss"]
    # the arms decode other tokens: their decode ratio would credit a workload change to a lever, so it is withheld
    assert e["on_over_off"]["tok_s"] == q.DECODE_NOT_COMPARABLE == e["on_over_off"]["predicted_tok_s"]
    assert "q35_levers_as1.json" in q.DECODE_NOT_COMPARABLE
    same = [{**v, "rows": {c: {**r, "tok": tok_a} for c, r in v["rows"].items()}} for v in visits]
    t = q.ab_summary(same, p, P12)["24576"]
    assert t["tokens_equal_on_off"] and t["on_over_off"]["tok_s"] == pytest.approx(22.55 / 21.75)
    # Codex round 2 item 2: one later visit's other tokens withhold the ratio too, not only the first pair's
    later = copy.deepcopy(same)
    later[2]["rows"]["24576"]["tok"] = [1, 2, 9]
    t = q.ab_summary(later, p, P12)["24576"]
    assert not t["tokens_equal_on_off"] and t["on_over_off"]["tok_s"] == q.DECODE_NOT_COMPARABLE
    assert t["first_divergence_on_off"] == 2
    visits[3]["rows"]["24576"]["tok"] = [9]
    assert not q.ab_summary(visits, p, P12)["24576"]["on"]["tokens_equal_within_arm"]


def test_the_session_lines_warm_up_then_p12s_two_prompts():
    ids = list(range(30000))
    rows = q.session_lines(ids)
    assert [r["context"] for r in rows] == ["warmup", "4096", "24576"]
    assert [len(r["line"].split()) - 2 for r in rows] == [12, 4031, 24447]
    assert all(r["line"].startswith(f"G {q.p12.TOKENS} ") for r in rows)


@pytest.mark.parametrize("comm,cmd,busy", [("make", "make -j1", True), ("cicc", "cicc x", True), ("nvcc", "nvcc a.cu", True),
                                           ("python3", "python3 -m pytest tests/x.py", True),
                                           ("pytest", "/usr/bin/python3 /usr/bin/pytest -q", True),
                                           ("python3", "python3 -P q35_levers_queue.py", False), ("bash", "bash", False)])
def test_busy_processes(comm, cmd, busy):
    assert q.is_busy(comm, cmd) is busy


def test_busy_procs_excludes_its_own_tree():
    assert all(p["pid"] != __import__("os").getpid() for p in q.busy_procs())


def test_the_drill_compare():
    on = {"groups_s": {"attention": 33.0, "dn_step": 6.8}}
    off = {"groups_s": {"attention": 99.5, "dn_step": 6.8}}
    c = q.drill_compare(on, off, {"pa2": 66.5})
    assert c["off_minus_on_s"]["attention"] == 66.5 and not c["attention"]["miss"]


def test_the_dry_run_builds_every_command_and_feeds_every_parser(tmp_path):
    oracle = tmp_path / "oracle"
    oracle.mkdir()
    for f in q.ORACLE_FILES:
        (oracle / f).write_text("x")
    assert q.main(["--dry-run", "--scratch", str(tmp_path / "s"), "--oracle", str(oracle)]) == 0
    rec = json.loads((tmp_path / "s/dry_results/q35_levers.json").read_text())
    assert rec["verdict"] == "done" and rec["gate"]["passes"]
    tags = [c["tag"] for c in rec["commands"]]
    assert tags[:3] == ["gemv_cache", "levelb_native", "levelb_score"]
    assert [t for t in tags if t.startswith("timed_")] == [f"timed_{i}_{a}" for i, a in enumerate(q.ORDER)]
    envs = {c["tag"]: c["env"] for c in rec["commands"]}
    assert envs["timed_1_off"]["CARTHAGE_PA2"] == "0" and envs["timed_1_off"]["CARTHAGE_AS1"] == "0"
    assert "CARTHAGE_PA2" not in envs["timed_0_on"]
    assert rec["timed"]["24576"]["on"]["ttft_s"]["measured"] < rec["timed"]["24576"]["off"]["ttft_s"]["measured"]
    assert "<scratch>" in json.dumps(rec["commands"]) and str(tmp_path) not in json.dumps(rec)
    # the fake 4,031-row TTFT misses its prediction: the drill traces both arms there
    assert "drill" in rec and any(t.startswith("nsys_") for t in tags)


def test_a_failed_gate_stops_before_the_timed_rows(tmp_path):
    oracle = tmp_path / "oracle"
    oracle.mkdir()
    for f in q.ORACLE_FILES:
        (oracle / f).write_text("x")
    assert q.main(["--dry-run", "--scratch", str(tmp_path / "s"), "--oracle", str(oracle), "--fake-nll-shift", "0.05"]) == 4
    rec = json.loads((tmp_path / "s/dry_results/q35_levers.json").read_text())
    assert rec["verdict"] == "gate_failed" and not rec["gate"]["passes"] and "timed" not in rec
    assert not any(c["tag"].startswith("timed_") for c in rec["commands"])


def test_the_as1_check_dry_run_runs_only_as1_alone_at_4096(tmp_path):
    oracle = tmp_path / "oracle"
    oracle.mkdir()
    for f in q.ORACLE_FILES:
        (oracle / f).write_text("x")
    assert q.main(["--dry-run", "--as1-check", "--scratch", str(tmp_path / "s"), "--oracle", str(oracle)]) == 0
    rec = json.loads((tmp_path / "s/dry_results/q35_levers_as1.json").read_text())
    tags = [c["tag"] for c in rec["commands"]]
    assert tags == ["gemv_cache"] + [f"timed_{i}_{a}" for i, a in enumerate(q.AS1_ORDER)]
    envs = {c["tag"]: c["env"] for c in rec["commands"]}
    assert envs["timed_1_as1_off"]["CARTHAGE_AS1"] == "0" and "CARTHAGE_PA2" not in envs["timed_1_as1_off"]
    c = rec["as1_check"]
    assert c["tokens_equal_every_visit"] and set(c["tok_s"]) == {"on", "as1_off"} and "gate" not in rec
    assert not (tmp_path / "s/dry_results/q35_levers.json").exists()


def test_the_as1_summary():
    p = q.predictions(P12)
    visits = [{"arm": a, "rows": {"4096": _row(16.0, s, [1, 2])}} for a, s in
              (("on", 30.3), ("as1_off", 30.0), ("as1_off", 30.0), ("on", 30.3))]
    s = q.as1_summary(visits, p)
    assert s["on_over_as1_off"]["measured"] == pytest.approx(1.01) and not s["on_over_as1_off"]["miss"]
    visits[1]["rows"]["4096"]["tok"] = [1, 3]
    bad = q.as1_summary(visits, p)
    assert not bad["tokens_equal_every_visit"]
    assert bad["on_over_as1_off"] == q.AS1_NOT_COMPARABLE  # byte_identical broken: no ratio published


def test_levelb_dir_refuses_links_to_another_oracle(tmp_path):
    first, second = tmp_path / "o1", tmp_path / "o2"
    for o in (first, second):
        o.mkdir()
        for f in q.ORACLE_FILES:
            (o / f).write_text(o.name)
    q.levelb_dir(tmp_path / "s", first)
    with pytest.raises(ValueError, match="levelb_oracle_hidden.npz links to .* not the requested oracle"):
        q.levelb_dir(tmp_path / "s", second)
    assert q.main(["--dry-run", "--scratch", str(tmp_path / "s"), "--oracle", str(second)]) == 2  # the queue refuses
    rec = json.loads((tmp_path / "s/dry_results/q35_levers.json").read_text())
    assert any(b.startswith("oracle link mismatch") for b in rec["refused"]) and "gate" not in rec
    d = tmp_path / "s2" / "levelb"
    d.mkdir(parents=True)
    (d / q.ORACLE_FILES[0]).write_text("a plain file")
    with pytest.raises(ValueError, match="not a link"):
        q.levelb_dir(tmp_path / "s2", first)


def test_missing_oracle_files_are_refused_by_name(tmp_path):
    assert q.main(["--dry-run", "--scratch", str(tmp_path / "s"), "--oracle", str(tmp_path / "none")]) == 2
    rec = json.loads((tmp_path / "s/dry_results/q35_levers.json").read_text())
    assert any("levelb_oracle_hidden.npz" in b for b in rec["refused"])
