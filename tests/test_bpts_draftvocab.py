"""N5 G221: the truncated draft head of the 7B engine (CARTHAGE_DRAFT_VOCAB_N; research/n5/plans/
2026-11-10_g221_draft_head.md). Verify keeps the full head, so greedy speculation must emit the plain verify model's
tokens at every N: N = 64 (most full-head winners absent from the draft vocabulary: rejections, rollbacks and
partial acceptance on every pass) and N = 32768, solo and in a 3-slot batch (the rows draft path). N = 64's acceptance
collapses, which shows the truncated head is really drafting. The startup log names the pinned sidecar; an explicit
bad config fails creation, a tuning-chosen one falls back to the full head; create / close cycles return the device
memory. Plus the native unit test (config matrix, loader, gather byte identity, draft_advance's map, the trap).
GPU: run under tools/measuring_lock.py run --."""
import json
import os
import subprocess
import sys
import threading

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime import native_bpts  # noqa: E402

CBIN = os.path.join(ROOT, "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin")
SIDE = os.path.join(ROOT, "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.draftvocab.bin")
MANIFEST = os.path.join(ROOT, "reports/baselines/reference/qwen2.5-7b/manifest.json")
PROMPTS = os.path.join(ROOT, "research/x5/results/batch_prompts.json")
UNIT = os.path.join(ROOT, "build/test_draftvocab")
NEW, MAX_LEN = 48, 512
ENV = ("CARTHAGE_DRAFT_VOCAB_N", "CARTHAGE_DRAFT_VOCAB", "CARTHAGE_DRAFT_VOCAB_SRC")


def pin(name):
    with open(os.path.join(ROOT, "research/n5/models.sha256")) as f:
        return next(line.split()[0] for line in f if line.split()[1] == name)


def prompts():
    with open(MANIFEST) as f:
        w1 = json.load(f)["w1"][0]
    chat = [151644, 872, 198, 3838, 374, 264, 5175, 1965, 30, 151645, 198, 151644, 77091, 198]  # "What is a hash table?"
    with open(PROMPTS) as f:
        ps = [c["prompt"] for c in json.load(f)["cases"]]
    return [w1, chat] + ps[:3]


def engine(n=None, path=None, src=None, slots=1):
    """An engine created under the given draft-vocabulary env (read at create), the env restored afterwards."""
    saved = {k: os.environ.pop(k, None) for k in ENV}
    try:
        for k, v in zip(ENV, (n, path, src), strict=True):
            if v is not None:
                os.environ[k] = str(v)
        os.environ.setdefault("CARTHAGE_DRAFT_TAU", "0.4")  # the served config
        return native_bpts.NativeBpts(CBIN, max_len=MAX_LEN, lo_cache_mb=240, slots=slots)
    finally:
        for k in ENV:
            os.environ.pop(k, None)
            v = saved[k]
            if v is not None:
                os.environ[k] = v


def gen(e, ids, K):
    out = []
    _, st = e.stream(ids, NEW, K=K, on_token=lambda t: out.append(t) or True)
    return out, st


@pytest.fixture(scope="module")
def plain():
    for p in (CBIN, SIDE, MANIFEST, PROMPTS, native_bpts.LIB):
        assert os.path.exists(p), f"missing {p}"  # fail, not skip (ROADMAP V7)
    e = engine()
    try:
        ref = [gen(e, ids, 0)[0] for ids in prompts()]
        sts = [gen(e, ids, 3)[1] for ids in prompts()]
    finally:
        e.close()
    acc = sum(s["accepted"] for s in sts) / sum(s["drafted"] for s in sts)
    return ref, acc


def test_native_unit():
    assert os.path.exists(UNIT), f"missing {UNIT} (make build/test_draftvocab)"
    r = subprocess.run([UNIT], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "all passed" in r.stdout, r.stdout[-2000:]
    t = subprocess.run([UNIT, "trap"], capture_output=True, text=True, timeout=120)
    assert t.returncode == 3, t.stdout  # the out-of-range id trapped


@pytest.mark.parametrize("n", [64, 32768])
def test_speculation_equals_plain_solo(plain, n, capfd):
    ref, acc0 = plain
    e = engine(n)
    try:
        log = capfd.readouterr().err
        assert f"BPTS draft vocabulary: N {n} of 152064 (explicit)" in log and pin(os.path.basename(SIDE)) in log
        sts = []
        for ids, want in zip(prompts(), ref, strict=True):
            got, st = gen(e, ids, 3)
            assert got == want
            sts.append(st)
    finally:
        e.close()
    acc = sum(s["accepted"] for s in sts) / sum(s["drafted"] for s in sts)
    if n == 64:  # the truncated head really drafts: 64 ids cannot match the full head's winners
        assert acc < 0.5 * acc0, (acc, acc0)
    # no floor at 32768: acceptance there depends on the sidecar corpus's coverage of the prompts' domain (G221 (4):
    # 0.636 vs 0.802 on these chat / markdown prompts) - the queue measures it


@pytest.mark.parametrize("n", [64, 32768])
def test_speculation_equals_plain_batch(plain, n):
    """3 slots: concurrent greedy requests draft through the rows path (start_chains) and still equal plain."""
    ref, _ = plain
    e = engine(n, slots=3)
    res, errs = [None] * len(ref), []

    def go(i, ids):
        try:
            res[i] = gen(e, ids, 3)[0]
        except BaseException as x:  # noqa: BLE001 - reported below
            errs.append(x)
    try:
        th = [threading.Thread(target=go, args=(i, ids)) for i, ids in enumerate(prompts())]
        for t in th:
            t.start()
        for t in th:
            t.join()
    finally:
        e.close()
    assert not errs, errs
    assert res == ref


def test_explicit_bad_config_fails_and_tuning_falls_back(plain, capfd, tmp_path):
    bad = tmp_path / "bad.draftvocab.bin"
    bad.write_bytes(b"not a sidecar")
    with pytest.raises(RuntimeError, match="not a draft-vocabulary sidecar"):
        engine(32768, path=str(bad))
    with pytest.raises(RuntimeError, match="multiple of 64"):
        engine(100)
    e = engine(32768, path=str(bad), src="tuning")
    try:
        assert "BPTS draft vocabulary (tuning) refused, the full head drafts" in capfd.readouterr().err
        assert gen(e, prompts()[1], 3)[0] == plain[0][1]
    finally:
        e.close()


def test_n0_is_off(plain, capfd):
    e = engine(0, path="/nonexistent/never-opened.bin")
    try:
        assert "BPTS draft vocabulary" not in capfd.readouterr().err
        assert gen(e, prompts()[1], 3)[0] == plain[0][1]
    finally:
        e.close()


def used_mib():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                       text=True, timeout=10).stdout.split()
    assert len(r) == 1, r
    return float(r[0])


def test_create_close_cycles_return_device_memory(plain):
    """After plain's engine this process already holds its CUDA context: each cycle must give back all it took."""
    assert plain
    base = used_mib()
    for _ in range(3):
        e = engine(32768)
        gen(e, prompts()[1], 3)
        e.close()
    assert abs(used_mib() - base) <= 2, (base, used_mib())


def test_sampled_drafts_with_the_truncated_head():
    """The sampled path with the truncated head runs end to end and a fixed seed reproduces its tokens (the proposal
    mapping itself is tested in native/test_draftvocab.cu test_map_proposal: emitted tokens cannot show it, since
    verification replaces a rejected proposal)."""
    e = engine(64)
    try:
        runs = []
        for _ in range(2):
            out = []
            _, st = e.stream(prompts()[1], NEW, K=3, temperature=0.7, top_p=0.9, seed=1234,
                             on_token=lambda t, o=out: o.append(t) or True)
            assert st["drafted"] > 0 and out
            runs.append(out)
    finally:
        e.close()
    assert runs[0] == runs[1]
    assert all(0 <= t < 152064 for t in runs[0])
