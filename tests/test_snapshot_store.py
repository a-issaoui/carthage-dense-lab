"""N35 stage 6 P3: the host snapshot store (native/snapshot_store.h), CPU only. build/test_snapshot_store runs its
checks (the key's fields and version, exact ids, the byte ledger and its cap, LRU eviction that never takes a pinned
entry, invalidation, D2's budget formula); each TEST ONLY mutant must fail the check it breaks: a pinned entry
evicted, an evicted entry's index kept on its recycled buffer, a buffer dropped when put throws after taking it
(Codex P3 review: new, spare and evicted buffers each go back, the ledger unchanged), and a key comparison blind to one
field (every field, R and the binary hash among them, must make a miss). Fails, not skips, without the build (make build/test_snapshot_store)."""
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build/test_snapshot_store"
FIELDS = ("model", "binary", "grid", "group", "batch_min", "row_class", "layout", "kv_format", "device", "knobs")


def run(*args: str) -> subprocess.CompletedProcess:
    assert EXE.is_file(), "build/test_snapshot_store missing (make build/test_snapshot_store)"
    return subprocess.run([str(EXE), *args], capture_output=True, text=True, timeout=60)


def failed(p: subprocess.CompletedProcess):
    return [ln[5:] for ln in p.stdout.splitlines() if ln.startswith("FAIL ")]


def test_every_check_passes():
    p = run()
    assert p.returncode == 0 and not failed(p), p.stdout


@pytest.mark.parametrize("mutant, check", [
    ("evict_pinned", "the pinned entry is never evicted"),
    ("evict_keep_index", "an evicted entry's index is gone with it"),
    ("leak_on_throw", "a throw after a new buffer: released, the ledger unchanged"),
])
def test_an_eviction_mutant_fails_its_check(mutant, check):
    p = run(mutant)
    assert p.returncode == 1 and check in failed(p), p.stdout


@pytest.mark.parametrize("field", FIELDS)
def test_a_key_blind_to_one_field_fails(field):
    """R (grid) and the engine binary's hash among them: a key differing only there must be a miss."""
    p = run(f"key_ignores={field}")
    assert p.returncode == 1 and failed(p) == [f"a key differing in {field} is a miss"], p.stdout
