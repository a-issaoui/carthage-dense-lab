"""G221 confirmation prompts: the 20 frozen GSM8K train questions (confirm_ids.json) in the GSM8K harness's own format
(bench/baselines/gsm8k.py: the same 8-shot prefix as every set D item, then 'Question: ...\\nAnswer:'), token ids by the
qwen2.5 cells' tokenizer (bench/baselines/common.py; identical ids to the harness's, FIXES G224), as a bench oracle file."""
import hashlib
import json
import sys

sys.path.insert(0, "bench/baselines")
import gsm8k  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

conf = json.load(open("research/n5/results/g221/confirm_ids.json"))
d0 = gsm8k.items("D")[0][0]["prompt"]
prefix = d0[:d0.rindex("Question: ")]
tok = AutoTokenizer.from_pretrained("models/hf/Qwen2.5-1.5B-Instruct", local_files_only=True)
cases = []
for it in conf["items"]:
    assert hashlib.sha256(it["question"].encode()).hexdigest() == it["sha256"]
    text = prefix + f"Question: {it['question']}\nAnswer:"
    cases.append({"name": f"gsm8k-train-{it['id']}", "prompt": tok.encode(text, add_special_tokens=True)})
out = {"source": "research/n5/results/g221/confirm_ids.json (ids_sha256 " + conf["ids_sha256"] + ")", "cases": cases}
json.dump(out, open(sys.argv[1], "w"))
print(len(cases), "prompts,", min(len(c["prompt"]) for c in cases), "-", max(len(c["prompt"]) for c in cases), "tokens")
