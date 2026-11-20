"""q35_gguf_levelb.py's scorer (unchanged) on a native run in another directory: NATIVE_DIR -> argv[1].
    CUDA_VISIBLE_DEVICES= nice -n 19 python3 score.py NATIVE_DIR SCRATCH TAG
"""
import sys
from pathlib import Path
G = Path("<repo-root>/research/n5/results/n35/gguf_levelb")
sys.path.insert(0, str(G))
import q35_gguf_levelb as Q  # noqa: E402
Q.NATIVE_DIR = Path(sys.argv[1])
sys.argv = ["q35_gguf_levelb.py", "score", "--scratch", sys.argv[2], "--source", "native", "--ref", "bf16", "--tag", sys.argv[3]]
Q.main()
