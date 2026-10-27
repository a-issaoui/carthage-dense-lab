"""S6 prompts for Qwen3: SP1's five task texts (reports/imported/gpu-deea3db/sp1/make_prompts.py, executed only up to
its build() so the texts are the imported ones byte for byte), chat-formatted with the empty think block SP1 used for
Qwen3 (non-thinking mode), tokenized with this repo's models/hf/Qwen3-0.6B/tokenizer.json.

  python3 reports/speculation/s6/make_prompts_qwen3.py   -> reports/speculation/s6/prompts_qwen3.json
"""
import json
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
src = (ROOT / "reports/imported/gpu-deea3db/sp1/make_prompts.py").read_text()
ns: dict = {}
exec(src[:src.index("def build(")], ns)  # the TASKS texts only; build() and its calls point at the historical tree
tk = Tokenizer.from_file(str(ROOT / "models/hf/Qwen3-0.6B/tokenizer.json"))
prompts = [{"name": name, "ids": tk.encode(f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
                                           "<think>\n\n</think>\n\n", add_special_tokens=False).ids}
           for name, text in ns["TASKS"].items()]
eos = [tk.token_to_id("<|im_end|>"), tk.token_to_id("<|endoftext|>")]
out = Path(__file__).with_name("prompts_qwen3.json")
out.write_text(json.dumps({"eos": eos, "prompts": prompts}))
print(out, [len(p["ids"]) for p in prompts], eos)
