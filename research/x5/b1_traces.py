"""X5 B1 step 1: record plain greedy traces (prompt ids, output ids) on workload classes, for the offline replay of
exact proposal sources (research/x5/b1_replay.py). Greedy decoding is deterministic, and every proposal is verified
exactly, so a replay over these traces gives the exact accepted tokens per pass of any proposer.

  python3 tools/measuring_lock.py run -- python3 research/x5/b1_traces.py MODEL_CBIN HF_DIR OUT.json [A|B]

Set A (default) is the tuning / development set; set B (X5 PLAN step 0a) is held out: other files, passages,
GSM8K items and questions, used only to report.

Workloads (chat template applied; inputs are this repository's own files and data/ sets):
  code_edit   - a source file + "add type hints / docstrings", full file back
  agent       - three turns on one file, each turn's prompt holding the previous turns (agent loop)
  rag         - WikiText passages + a question answered with quotes
  json        - a passage -> JSON extraction
  math        - GSM8K set A questions, step-by-step answer (zero-shot chat)
  chat        - open questions
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from transformers import AutoTokenizer  # noqa: E402

from runtime import native_dense  # noqa: E402

CBIN, HF, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SET = sys.argv[4] if len(sys.argv) > 4 else "A"
MAX_NEW = 512
tok = AutoTokenizer.from_pretrained(HF)
EOS = sorted({t for t in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>"))
              if isinstance(t, int) and t >= 0})


def chat(msgs):
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)


def src(path, max_lines=90):
    return "\n".join((ROOT / path).read_text().splitlines()[:max_lines])


CODE = ["tools/roofline.py", "bench/baselines/gsm8k.py", "tools/measuring_lock.py", "serving/http_head.py"]
if SET == "B":
    CODE = ["tools/release_gate.py", "runtime/native_dense.py", "tools/hardening_gate.py", "bench/baselines/tier_claims.py"]
wt = (ROOT / "data/wikitext2-valid.raw").read_text().split("\n = ")
passages = [p for p in wt if 1500 < len(p) < 4000][4:8] if SET == "B" else [p for p in wt if 1500 < len(p) < 4000][:4]
gsm = json.loads((ROOT / "data/quality/gsm8k.json").read_text())["A"]
if SET == "B":
    gsm = gsm[6:]

work = []
for f in CODE:
    work.append(("code_edit", f, [{"role": "user", "content": f"Add type hints to every function in this file and a one-line docstring where one is missing. Output the complete updated file only.\n\n```python\n{src(f)}\n```"}]))
for i, p in enumerate(passages):
    q = "What are the main facts stated in this passage? Answer in a few sentences, quoting the exact sentences you rely on."
    work.append(("rag", f"wt{i}", [{"role": "user", "content": f"Passage:\n{p.strip()}\n\n{q}"}]))
    work.append(("json", f"wt{i}", [{"role": "user", "content": f"Extract every person, place, date and number mentioned in this passage as JSON with keys people, places, dates, numbers (each a list of strings, in order of appearance, verbatim).\n\nPassage:\n{p.strip()}"}]))
for it in gsm[:6]:
    q = it["prompt"].split("Question:")[-1].split("\nAnswer:")[0].strip()
    work.append(("math", str(it["i"]), [{"role": "user", "content": f"{q}\nSolve step by step, then give the final answer as a number."}]))
CHAT = ["Explain how a hash map works and when it is a bad choice.", "Write a short story about a lighthouse keeper.",
        "What should I consider when buying a used car?", "Compare TCP and UDP for a game server."]
if SET == "B":
    CHAT = ["Explain what a mutex is and when a lock-free queue is better.", "Write a short poem about autumn rain.",
            "How do I prepare for a job interview as a junior developer?", "Compare SQL and NoSQL databases for a startup."]
for q in CHAT:
    work.append(("chat", q[:24], [{"role": "user", "content": q}]))

e = native_dense.NativeDense(str(ROOT / CBIN) if not CBIN.startswith("/") else CBIN, 4096)
rows = []


def run(cls, name, msgs, turn=0):
    ids = chat(msgs)
    out = []
    e.stream(ids, MAX_NEW, EOS, on_token=lambda t: out.append(t) or True)
    rows.append({"cls": cls, "name": name, "turn": turn, "prompt": ids, "out": out})
    print(f"{cls:9s} {name:22s} t{turn} prompt {len(ids):5d} out {len(out):4d}", flush=True)
    return tok.decode(out, skip_special_tokens=True)


for cls, name, msgs in work:
    run(cls, name, msgs)
for f in CODE[:3]:  # agent: three dependent turns on one file
    msgs = [{"role": "user", "content": f"Here is a file:\n\n```python\n{src(f)}\n```\n\nList its two most bug-prone spots briefly."}]
    for t, ask in enumerate(["Fix the first spot you listed. Output the complete updated file only.",
                             "Now also add a module-level docstring summarising the file. Output the complete updated file only."]):
        msgs.append({"role": "assistant", "content": run("agent", f, msgs, t)})
        msgs.append({"role": "user", "content": ask})
    run("agent", f, msgs, 2)
e.close()
Path(OUT).write_text(json.dumps({"cbin": CBIN, "eos": EOS, "max_new": MAX_NEW, "rows": rows}))
