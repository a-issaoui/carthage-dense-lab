import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_environment_variable_is_registered():
    """tools/knob_registry.json must list every variable the engine reads (and nothing it no longer reads)."""
    proc = subprocess.run([sys.executable, "tools/knob_inventory.py", "check"], cwd=ROOT, capture_output=True,
                          text=True)
    assert proc.returncode == 0, proc.stderr
