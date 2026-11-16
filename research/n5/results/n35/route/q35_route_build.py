#!/usr/bin/env python3
"""N35 KAT routing study, step 1: the token sequences. Rebuilds what the llama.cpp server saw for chosen E2E-2 tasks
of KAT-Coder-V2.5-Dev from the stored transcripts and renders it with the checkpoint's chat_template.jinja (jinja2
ImmutableSandboxedEnvironment; the template and tokenizer.json are data, read only).

    python3 -P q35_route_build.py RUN.json CAPTURE_BARE.jsonl MODEL_DIR OUT.json TASK[,TASK...] [SYSTEM_JOIN]

What the transcript stores and what it does not (research/n5/results/claude_backend/e2e1/e2e1.py turn_record):
  stored      per turn the model's text and tool calls (name + whole input), the tool results of the request (cut at
              300 characters, local paths scrubbed), the task prompt, the client flags, the server's token counts
  not stored  the system prompt (its sha256 only) and the tool schemas (names only)
The prefix is therefore rebuilt: system blocks and the three tool schemas from the repository's capture of the same
client version and flags (tests/fixtures/claude_code/capture_bare.jsonl), with the run's working directory, pinned
date and appended variant text. Its token count is checked against the server's own count of the first request.
A sequence = prefix (tools + system) + every turn of the task, ending with the last assistant message; the last
assistant message of each request carries the empty think block the server's generation prompt had
(enable_thinking false). Parts per token: 0 prefix, 1 conversation input (user, tool results, chat markers),
2 the model's own output (assistant content).
"""
import json
import sys
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[2] / "claude_backend" / "e2e1" / "e2e1.py"


def variant_text(variant: list[str]) -> str:
    """The harness's --append-system-prompt text for a variant (its constants, read from its source without running
    it: the names are looked up in the parsed module's top-level string assignments)."""
    import ast
    tree = ast.parse(HARNESS.read_text())
    consts: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                consts[node.targets[0].id] = eval(compile(ast.Expression(node.value), "<harness>", "eval"), {"__builtins__": {}}, dict(consts))  # noqa: S307 - literals of the repository's own harness
            except Exception:  # noqa: BLE001 - not a literal: not needed
                continue
    variants = consts["VARIANTS"]
    assert isinstance(variants, dict)
    return " ".join(v for v in (variants[n] for n in sorted(variant)) if isinstance(v, str))


def messages_of(task: dict, system: str) -> tuple[list[dict], list[int]]:
    """OpenAI-style messages of the whole task and, per turn, the number of messages its request held."""
    msgs: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": task["prompt"]}]
    sizes = []
    for turn in task["turns"]:
        for r in turn["request"]["tool_results"]:
            msgs.append({"role": "tool", "content": r["content"]})
        sizes.append(len(msgs))
        msgs.append({"role": "assistant", "content": turn.get("text") or "",
                     "tool_calls": [{"type": "function", "function": {"name": u["name"], "arguments": u["input"]}}
                                    for u in turn.get("tool_uses") or []]})
    return msgs, sizes


def main() -> int:
    run_path, capture, model_dir, out_path, names = sys.argv[1:6]
    join = sys.argv[6].encode().decode("unicode_escape") if len(sys.argv) > 6 else "\n"
    import tokenizers
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg: str) -> None:
        raise ValueError(msg)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
    tpl = env.from_string((Path(model_dir) / "chat_template.jinja").read_text())
    tok = tokenizers.Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))

    def encode(text: str) -> list[int]:
        return tok.encode(text, add_special_tokens=False).ids

    run = json.loads(Path(run_path).read_text())
    with open(capture) as f:
        body = json.loads(f.readline())["body"]
    tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                               "parameters": t["input_schema"]}} for t in body["tools"]]
    assert [t["name"] for t in body["tools"]] == run["tasks"][0]["turns"][0]["request"]["tools"]
    blocks = [b["text"] for b in body["system"]]
    assert blocks[2].startswith("CWD: ") and "nohdr" not in run["variant"] and "short" in run["variant"]
    blocks[2] = f"CWD: /tmp/w\nDate: {run['pinned_date']}"
    system = join.join(blocks + [variant_text(run["variant"])])
    kw = {"tools": tools, "enable_thinking": False}
    out = {"run": str(Path(run_path).name), "variant": run["variant"], "tokenizers": tokenizers.__version__,
           "rendering": "chat_template.jinja through jinja2 ImmutableSandboxedEnvironment (trim_blocks, lstrip_blocks, "
                        "tojson = json.dumps ensure_ascii False), tools as OpenAI function objects, tool results as "
                        "role tool messages, enable_thinking false",
           "system_join": join, "sequences": {}}
    for name in names.split(","):
        task = next(t for t in run["tasks"] if t["name"] == name)
        msgs, sizes = messages_of(task, system)
        text = tpl.render(messages=msgs, add_generation_prompt=False, **kw)
        # the parts, by rendering growing message lists: each rendering must be a prefix of the next
        cuts = [(tpl.render(messages=msgs[:1] + [{"role": "user", "content": "x"}], **kw).rsplit("<|im_start|>user\nx", 1)[0], 0)]
        for i in range(2, len(msgs) + 1):
            if msgs[i - 1]["role"] == "assistant":
                head = tpl.render(messages=msgs[:i - 1], add_generation_prompt=True, **kw)
                assert text.startswith(head), (name, i)
                cuts.append((head, 1))                             # up to and including the generation prompt: input
                full = tpl.render(messages=msgs[:i], **kw)
                assert text.startswith(full), (name, i)
                cuts.append((full[:-len("<|im_end|>\n")], 2))      # the assistant's content: the model's output
        cuts.append((text, 1))
        assert text.startswith(cuts[0][0]) and cuts[0][0].endswith("<|im_end|>\n")
        ids, part, at = [], [], 0
        for head, p in cuts:
            assert len(head) >= at
            piece = encode(head[at:])                              # cuts fall on special tokens or line ends
            ids += piece
            part += [p] * len(piece)
            at = len(head)
        whole = encode(text)
        assert ids == whole, f"{name}: tokenising by parts differs from the whole ({len(ids)} vs {len(whole)})"
        # the server's own count of each request: cache_read + input tokens, against the same request rendered here
        check = []
        for turn, n in zip(task["turns"], sizes, strict=True):
            u = turn.get("usage_start") or {}
            mine = len(encode(tpl.render(messages=msgs[:n], add_generation_prompt=True, **kw)))
            cut = sum("...(+" in r["content"] for t in task["turns"][:task["turns"].index(turn) + 1]
                      for r in t["request"]["tool_results"])
            check.append({"server_prompt_tokens": u.get("cache_read_input_tokens", 0) + u.get("input_tokens", 0),
                          "rendered_here": mine, "tool_results_cut_so_far": cut,
                          "server_output_tokens": turn.get("output_tokens")})
        out["sequences"][name] = {
            "tokens": len(ids), "prefix_tokens": part.count(0), "input_tokens": part.count(1),
            "output_tokens": part.count(2), "turns": len(task["turns"]), "success": task["success"],
            "tool_results": sum(len(t["request"]["tool_results"]) for t in task["turns"]),
            "tool_results_cut_at_300_chars": check[-1]["tool_results_cut_so_far"], "per_request_check": check,
            "ids": ids, "part": part, "text": text}
        print(name, {k: v for k, v in out["sequences"][name].items() if k not in ("ids", "part", "text", "per_request_check")})
        print("  ", [(c["server_prompt_tokens"], c["rendered_here"], c["tool_results_cut_so_far"]) for c in check])
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
