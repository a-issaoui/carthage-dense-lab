"""N5 G399: a blocking cudaMemcpy / cudaMemset runs on the default stream, which the engines' non-blocking compute
streams are not ordered against, and a small pageable upload or a device-to-device copy returns before it has landed
(G397: the elastic KV read rows not yet moved). Every such call in the engines is recorded here; a new one must be
followed by a synchronisation before the next launch (or be queued on the compute stream) and then counted."""
import re
from pathlib import Path

NATIVE = Path(__file__).resolve().parent.parent / "native"
# file -> blocking copies / memsets, each audited: load paths end in cudaDeviceSynchronize, readbacks follow a
# stream synchronisation (engine_load.cu 16 and 17: the DeltaNet state and conv window zeroed at allocation, G530,
# before the load's final cudaDeviceSynchronize; engine_moe.cu 6 to 8: the readbacks of debug_moe_layer, G534, after
# its cudaStreamSynchronize)
AUDITED = {"engine_forward.cu": 1, "engine_load.cu": 17, "engine_moe.cu": 8, "engine_bpts.cu": 20}


def test_every_blocking_device_copy_in_the_engines_is_audited():
    for path in sorted(NATIVE.glob("engine*.cu")):
        n = len(re.findall(r"\bcudaMem(?:cpy|set)\(", path.read_text()))
        assert n == AUDITED.get(path.name, 0), f"{path.name}: {n} blocking copies, {AUDITED.get(path.name, 0)} audited"
