"""G221 confirmation set: 20 GSM8K train questions (never used by any Carthage step), drawn once with a fixed seed
before the draft-vocabulary sidecar is built or any sweep runs (plan 2026-11-10_g221_draft_head.md, round 6 #1)."""
import hashlib
import json
import random
import sys

import pyarrow as pa

ARROW = ("/home/anarchy/.cache/huggingface/datasets/openai___gsm8k/main/0.0.0/"
         "740312add88f781978c0658806c59bc2815b9866/gsm8k-train.arrow")
ARROW_SHA256 = "6146bca074f4c6c5e07de7e96cc968adab3833dbdafeda21830f27558eea3d9b"
SEED, COUNT = 20261110, 20


def main(out):
    if hashlib.sha256(open(ARROW, "rb").read()).hexdigest() != ARROW_SHA256:
        sys.exit("gsm8k-train.arrow: sha256 mismatch")
    with pa.memory_map(ARROW) as f:
        t = pa.ipc.open_stream(f).read_all()
    qs = t.column("question").to_pylist()
    ids = sorted(random.Random(SEED).sample(range(len(qs)), COUNT))
    items = [{"id": i, "question": qs[i], "sha256": hashlib.sha256(qs[i].encode()).hexdigest()} for i in ids]
    doc = {"source": "openai/gsm8k main train (HF arrow, revision 740312ad)", "arrow_sha256": ARROW_SHA256,
           "rows": len(qs), "seed": SEED, "items": items,
           "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
    with open(out, "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print(len(qs), "rows; ids", ids, "ids_sha256", doc["ids_sha256"])


if __name__ == "__main__":
    main(sys.argv[1])
