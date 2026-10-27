"""carthage-probe (P4-1c, DESIGN §2.3, §10 R4): measure this machine into its hardware profile.

The probe itself (`--quick`: gpu:benchmarks/hw/hwbench.py; `--full`: --quick then the SECOND_HARDWARE_PROTOCOL §2
kernel probes, gpu:tools/hwprofile/fullprobe.py and its `make probes` binaries) was not carried into this tree:
`python3 -m hwprofile.probe` refuses instead of writing a partial profile. What remains is the atomic profile writer
that tools/hwfacts.py uses.
"""
import json
import os
import tempfile
from pathlib import Path

from . import ProfileError


def write_atomic(path, data):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    if path.exists():
        os.chmod(tmp, path.stat().st_mode & 0o777)  # keep the destination's permissions (Codex 22 #13)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    raise ProfileError("the hardware probe (gpu:benchmarks/hw/hwbench.py, gpu:tools/hwprofile/fullprobe.py) is not "
                       "carried in this tree; profiles here are declared (tools/hardware_profiles/), not probed")


if __name__ == "__main__":
    main()
