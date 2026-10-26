"""SP1 prompt set (2026-10-11; the 2026-09-30 set was not kept): five tasks, chat-formatted token ids per model family.
Qwen3 gets an empty think block (non-thinking mode). EOS: <|im_end|>, <|endoftext|>."""
import json, sys
from tokenizers import Tokenizer
CODE = '''def moving_average(xs, n):
    out = []
    for i in range(len(xs)):
        lo = max(0, i - n + 1)
        window = xs[lo:i + 1]
        out.append(sum(window) / len(window))
    return out


def normalise(rows):
    total = sum(r["value"] for r in rows)
    for r in rows:
        r["share"] = r["value"] / total
    return rows


def top_k(rows, k):
    return sorted(rows, key=lambda r: r["value"], reverse=True)[:k]
'''
ARTICLE = ("The city council met on Tuesday to discuss the new bus network. Under the plan, eleven routes will be merged "
           "into seven, with buses every ten minutes on the four busiest lines between 6 a.m. and 9 p.m. Night service "
           "will be extended to 1 a.m. on Fridays and Saturdays. The transit authority estimates that average waiting "
           "times will fall from fourteen to nine minutes, but some residents in the northern suburbs will have to "
           "walk up to 600 metres further to reach a stop. Councillor Maria Lopez said the trade-off was worth it, "
           "while a residents' group presented a petition with 2,300 signatures asking for a shuttle to the hospital. "
           "The council voted 9 to 4 to approve the plan, which will start on March 3 and cost 4.2 million euros a year.")
TASKS = {
    "code_edit": f"Rename the function `normalise` to `normalize` everywhere and add type hints to every function. "
                 f"Return the complete updated code only.\n\n```python\n{CODE}```",
    "quote": f"Quote the second, third and fourth sentences of this article exactly, word for word, then add one "
             f"sentence of commentary.\n\n{ARTICLE}",
    "json": f"Extract every number in this article into a JSON list of objects with the keys \"value\", \"unit\" and "
            f"\"context\" (the phrase it belongs to). Output only the JSON.\n\n{ARTICLE}",
    "summarise": f"Summarise this article in three sentences.\n\n{ARTICLE}",
    "chat": "Tell me a short original story about a lighthouse keeper who finds a message in a bottle.",
}
def build(tok_path, qwen3, out):
    tk = Tokenizer.from_file(tok_path)
    prompts = []
    for name, text in TASKS.items():
        s = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n" + ("<think>\n\n</think>\n\n" if qwen3 else "")
        prompts.append({"name": name, "ids": tk.encode(s, add_special_tokens=False).ids})
    eos = [tk.token_to_id("<|im_end|>"), tk.token_to_id("<|endoftext|>")]
    json.dump({"eos": eos, "prompts": prompts}, open(out, "w"))
    print(out, [len(p["ids"]) for p in prompts], eos)
build("/models/gpu/Qwen3-0.6B/tokenizer.json", True, sys.argv[1] + "/prompts_qwen3.json")
build("/models/gpu/Qwen2.5-1.5B-Instruct-GPTQ-Int4/tokenizer.json", False, sys.argv[1] + "/prompts_qwen25.json")
