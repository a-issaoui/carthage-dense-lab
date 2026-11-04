import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_environment_variable_is_registered():
    """tools/knob_registry.json must list every variable the engine reads (and nothing it no longer reads)."""
    proc = subprocess.run([sys.executable, "tools/knob_inventory.py", "check"], cwd=ROOT, capture_output=True,
                          text=True)
    assert proc.returncode == 0, proc.stderr


def test_the_knob_table_is_current():
    """docs/KNOBS.md is generated; a source change that moves where a knob is read regenerates it (N5 E9: B4's
    CARTHAGE_ROPE_TABLE read in native/engine_load.cu was missing from the table)."""
    sys.path.insert(0, str(ROOT / "tools"))
    import knob_inventory
    registry = knob_inventory.json.loads(knob_inventory.REG.read_text())
    want = knob_inventory.report(registry, knob_inventory.found_variables()) + "\n"
    assert knob_inventory.OUT.read_text() == want, "docs/KNOBS.md is stale: run python3 tools/knob_inventory.py report"
