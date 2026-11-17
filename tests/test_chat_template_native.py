"""ROADMAP R1: native chat-template rendering (native/chat_template.h through build/chat_template) against transformers'
own jinja2 environment (trim_blocks, lstrip_blocks, its tojson / raise_exception / strftime_now), character for
character: the shipped models' templates over many conversations, and random templates over the supported subset."""
import json
import random
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build/chat_template"
ARCHIVE = Path("/models/carthage-archive/models")
MODELS = {"qwen3": ROOT / "models/hf/Qwen3-0.6B", "qwen2.5": ARCHIVE / "Qwen2.5-1.5B-Instruct",
          "llama3": ARCHIVE / "Llama-3.2-1B-Instruct", "olmo2": ARCHIVE / "OLMo-2-0425-1B-Instruct"}
ctu = pytest.importorskip("transformers.utils.chat_template_utils")
jinja2 = pytest.importorskip("jinja2")


@pytest.fixture(scope="module", autouse=True)
def built():
    subprocess.run(["make", "-s", "build/chat_template"], cwd=ROOT, check=True)


def native(cases):
    p = subprocess.run([str(BIN)], input=json.dumps(cases, ensure_ascii=False), capture_output=True, text=True,
                       timeout=600)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def reference(template, ctx):
    try:
        return {"text": ctu._compile_jinja_template(template).render(**ctx)}
    except Exception as e:  # noqa: BLE001 - any template failure must also fail natively
        return {"error": str(e)}


def agree(cases):
    got = native(cases)
    bad = []
    for c, g in zip(cases, got, strict=True):
        want = reference(c["template"], c["context"])
        if ("text" in want) != ("text" in g) or ("text" in want and want["text"] != g["text"]):
            bad.append((c, g, want))
    return bad


def conversations(rnd):
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather à Tunis",
                                               "parameters": {"type": "object", "properties": {
                                                   "city": {"type": "string"}, "days": {"type": "integer"}},
                                                   "required": ["city"]}}},
             {"type": "function", "function": {"name": "add", "parameters": {"a": 1, "b": 2.5, "c": [True, None]}}}]
    texts = ["Hello!", "What is 12 * 34?", "  padded  ", "line1\nline2\n", "café 中文 \U0001f600", "",
             "<tool_response>{\"t\": 21}</tool_response>", "<think>\nplan\n</think>\n\nanswer", "a</think>b",
             "\"quotes\" and \\backslash\\", "tab\there"]
    out = []
    for _ in range(400):
        msgs = []
        if rnd.random() < 0.5:
            msgs.append({"role": "system", "content": rnd.choice(texts)})
        for _ in range(rnd.randint(1, 5)):
            r = rnd.random()
            if r < 0.4:
                msgs.append({"role": "user", "content": rnd.choice(texts)})
            elif r < 0.65:
                m = {"role": "assistant", "content": rnd.choice(texts)}
                if rnd.random() < 0.3:
                    m["reasoning_content"] = rnd.choice(texts)
                msgs.append(m)
            elif r < 0.85:
                args = rnd.choice([{"city": "Tunis", "days": 3}, "{\"city\": \"Sfax\"}", {"x": [1, 2.0, "é"]}])
                msgs.append({"role": "assistant", "content": rnd.choice(["", "Calling."]),
                             "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": args}}]
                             * rnd.choice([1, 1, 2])})
            else:
                msgs.append({"role": "tool", "content": rnd.choice(texts)})
        ctx = {"messages": msgs, "add_generation_prompt": rnd.random() < 0.6}
        if rnd.random() < 0.3:
            ctx["tools"] = tools
        if rnd.random() < 0.5:
            ctx["enable_thinking"] = rnd.random() < 0.5
        out.append(ctx)
    return out


def params():
    return [pytest.param(k, marks=pytest.mark.skipif(not (v / "tokenizer_config.json").exists(), reason=f"{v} absent"))
            for k, v in MODELS.items()]


@pytest.mark.parametrize("name", params())
def test_model_templates_render_identically(name):
    cfg = json.loads((MODELS[name] / "tokenizer_config.json").read_text())
    tmpl = cfg["chat_template"]
    special = {k: (v["content"] if isinstance(v, dict) else v) for k, v in cfg.items()
               if k.endswith("_token") and isinstance(v, (str, dict))}
    cases = []
    for ctx in conversations(random.Random(hash(name) % 1000)):
        ctx = dict(ctx, **special)
        if name == "llama3":
            ctx["date_string"] = "26 Jul 2024"  # pinned: the template otherwise reads today's date
            if random.Random(len(cases)).random() < 0.3:
                ctx["tools_in_user_message"] = False
        cases.append({"template": tmpl, "context": ctx})
    bad = agree(cases)
    assert not bad, f"{name}: {len(bad)} / {len(cases)} differ; first {json.dumps(bad[0], ensure_ascii=False)[:3000]}"


# ---- random templates over the supported subset

EXPRS = ["x", "y", "n", "items", "d", "d.k", "d['k']", "items[0]", "items[-1]", "items[1:]", "items[::-1]", "s[1:3]",
         "s", "s.strip()", "s.lstrip('a ')", "s.rstrip('\\n')", "s.split(',')", "s.split(',')[0]", "s.startswith('a')",
         "s.endswith('b')", "s | trim", "s | length", "items | length", "d | tojson", "items | tojson",
         "d | tojson(indent=2)", "n + 1", "n - 2", "n * 3", "n // 2", "n % 3", "-n", "s ~ n", "s + 'z'",
         "x if n > 1 else y", "n == 2", "n != 2", "n < 3", "n >= 3", "'a' in s", "'k' in d", "2 in items",
         "x and y", "x or y", "not x", "u is defined", "s is string", "n is string", "d is mapping",
         "items is iterable", "z is none", "x is false", "u", "u | length", "d.get('k')", "d.get('q', 'dflt')",
         "items | join('-')", "items | first", "items | last", "[1, 'a', none]", "{'p': 1, 'q': [2]}", "s | upper",
         "f", "f * 2", "1.5", "(n + 1) * 2", "true", "None", "3 > 2 > 1", "n < 4 < 2", "1 < n != 3", "s | list",
         "d | list", "items | tojson(indent=0)", "items | tojson(indent=-1)", "big", "big | tojson"]
CTX = {"big": 2**53 + 1, "x": True, "y": False, "n": 3, "s": "a,b, c\n", "items": [1, 2, "three", None, 4.5], "d": {"k": "v", "m": [1]},
       "z": None, "f": 0.1}


def random_template(rnd, depth=0):
    parts = []
    for _ in range(rnd.randint(1, 5)):
        r = rnd.random()
        ws = rnd.choice(["", " ", "\n", "  \n", "\n  ", "\t", "\n\n", "x", " y\n"])
        mod_l, mod_r = rnd.choice(["", "", "-", "+"]), rnd.choice(["", "", "-"])
        if r < 0.35 or depth > 2:
            parts.append(ws + "{{" + mod_l.replace("+", "") + " " + rnd.choice(EXPRS) + " " + mod_r + "}}")
        elif r < 0.55:
            body = random_template(rnd, depth + 1)
            els = ("{%" + rnd.choice(["", "-"]) + " else %}" + random_template(rnd, depth + 1)) if rnd.random() < 0.5 else ""
            parts.append(f"{ws}{{%{mod_l} if {rnd.choice(EXPRS)} {mod_r}%}}{body}{els}{{% endif %}}")
        elif r < 0.75:
            it = rnd.choice(["items", "s", "d", "items[1:3]", "[]"])
            body = random_template(rnd, depth + 1) + rnd.choice(["{{ loop.index0 }}", "{{ loop.first }}", "{{ loop.last }}",
                                                                 "{{ v }}", "{% set w = v %}{{ w }}", "",
                                                                 "{% if v %}{% set v = 'r' %}{% endif %}{{ v }}",
                                                                 "{{ y }}{% set y = v %}{{ y }}"])
            parts.append(f"{ws}{{%{mod_l} for v in {it} {mod_r}%}}{body}{{%- endfor %}}")
        elif r < 0.9:
            parts.append(f"{ws}{{%{mod_l} set y = {rnd.choice(EXPRS)} {mod_r}%}}")
        else:
            parts.append(f"{ws}{{#{mod_l} comment {mod_r}#}}")
    return "".join(parts) + rnd.choice(["", "\n", " end"])


def test_random_templates_render_identically():
    rnd = random.Random(5)
    cases = [{"template": random_template(rnd), "context": CTX} for _ in range(4000)]
    cases.append({"template": "{% set ns = namespace(a=1) %}{% for i in items %}{% set ns.a = ns.a + 1 %}{% endfor %}"
                              "{{ ns.a }}{% set q = 1 %}{% for i in items %}{% set q = 9 %}{% endfor %}{{ q }}",
                  "context": CTX})
    cases.append({"template": "{{ raise_exception('boom') }}", "context": CTX})
    bad = agree(cases)
    assert not bad, f"{len(bad)} / {len(cases)} differ; first {json.dumps(bad[0], ensure_ascii=False)[:2000]}"


QWEN3_CODER = ROOT / "tests/fixtures/templates/qwen3-coder-30b-a3b-instruct.jinja"  # (fixtures/templates/README.md)


def test_qwen3_coder_template_renders_identically():
    """The MoE target's template (macros, two-target loops over |items, a loop filter, is mapping / sequence / string,
    tojson | safe): the same 400 random conversations as the shipped models, plus XML-family tool calls whose arguments
    are objects with nested values."""
    tmpl = QWEN3_CODER.read_text()
    cases = [{"template": tmpl, "context": ctx} for ctx in conversations(random.Random(30))]
    tools = [{"type": "function", "function": {"name": "Bash", "description": " Run a command \n",
                                               "parameters": {"type": "object", "properties": {
                                                   "command": {"type": "string", "description": "the command"},
                                                   "timeout": {"type": "integer", "minimum": 0},
                                                   "opts": {"type": "object", "enum": ["a", "b"], "items": {"x": 1}}},
                                                   "required": ["command"], "additionalProperties": False}}},
             {"name": "Read", "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}}}]
    for args in ({"command": "ls -la"}, {"command": "echo 'a<b>'", "timeout": 30, "opts": {"cwd": "/tmp", "n": [1, 2.5, None]}},
                 {"file_path": "é/中.txt", "flag": True}):
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"},
                {"role": "assistant", "content": "Calling.", "tool_calls": [{"type": "function", "function": {"name": "Bash", "arguments": args}}] * 2},
                {"role": "tool", "content": "out1"}, {"role": "tool", "content": "out2"}, {"role": "user", "content": "next"}]
        for gen in (True, False):
            cases.append({"template": tmpl, "context": {"messages": msgs, "tools": tools, "add_generation_prompt": gen}})
            cases.append({"template": tmpl, "context": {"messages": msgs[1:], "tools": tools, "add_generation_prompt": gen}})
    bad = agree(cases)
    assert not bad, f"{len(bad)} / {len(cases)} differ; first {json.dumps(bad[0], ensure_ascii=False)[:2000]}"


def test_macros_loop_filters_and_pair_targets_match_jinja2():
    """The constructs Qwen3-Coder's template brought (MoE step): each against jinja2, incl. the scoping rules (a macro
    sees the render context and its parameters, not the caller's sets; a loop filter counts loop.index over the kept
    items; a set inside a macro does not leak)."""
    ctx = {"d": {"a": 1, "b": [2, 3], "c": {"x": "y"}}, "items": [0, 1, 2, 3, 4], "s": "str", "g": "global"}
    temps = [
        "{% macro m(x, y) %}[{{ x }}|{{ y }}]{% endmacro %}{{ m(1, 'two') }}{{ m(d.a, s) }}",
        "{% macro m(x) %}{{ x }}{{ g }}{% endmacro %}{% set g = 'local' %}{{ m(1) }}",
        "{% macro m(x) %}{% set q = x %}{{ q }}{% endmacro %}{% set q = 'outer' %}{{ m(5) }}{{ q }}",
        "{% macro m(x, y) %}{{ x }}-{{ y is defined }}{% endmacro %}{{ m(1) }}",
        "{%- macro m(k) %}\n  <{{ k }}>\n{% endmacro %}\n{{- m('a') }}{{- m('b') -}}",
        "{% for k, v in d|items %}{{ k }}={{ v }};{% endfor %}",
        "{% for k, v in d.items() %}{{ loop.index }}{{ k }}{% endfor %}",
        "{% for v in items if v is odd %}{{ loop.index }}:{{ v }}{{ ',' if not loop.last }}{% endfor %}",
        "{% for k in d if k not in ['b'] %}{{ k }}{% endfor %}",
        "{% for k, v in d|items if v is mapping or (v is sequence and v is not string) %}<{{ k }}>{{ v | tojson | safe }}{% endfor %}",
        "{{ s | safe }}{{ d | tojson | safe }}{{ 123 | safe | length }}",
        "{% macro a() %}A{{ b() }}{% endmacro %}{% macro b() %}B{% endmacro %}{{ a() }}",
        "{% macro r(j, h) %}{% for k in j if k not in h %}{{ k }}{% endfor %}{% endmacro %}{{ r(d, ['a']) }}{{ r(d, []) }}",
        # literal parameter defaults (KAT-Coder-V2.5's render_content, N5 G435)
        "{% macro m(x, y=false, z='q') %}{{ x }}|{{ y }}|{{ z }}|{{ y is false }};{% endmacro %}{{ m(1) }}{{ m(1, true) }}{{ m(1, 2, 3) }}",
        "{% macro m(x=none, y=1.5, z=7) %}{{ x is none }}{{ y }}{{ z + 1 }}{{ x is defined }}{% endmacro %}{{ m() }}{{ m(s) }}{{ m(none, 0) }}",
        "{% macro m(x, y=true) %}{% set y = x %}{{ y }}{% endmacro %}{% set y = 'outer' %}{{ m(3) }}{{ y }}",
    ]
    bad = agree([{"template": t, "context": ctx} for t in temps])
    assert not bad, f"{len(bad)} differ; first {json.dumps(bad[0], ensure_ascii=False)[:1500]}"


def test_unsupported_constructs_are_refused():
    for t in ("{{ s.format(1) }}", "{{ s | wordcount }}", "{% filter upper %}x{% endfilter %}",
              "{% macro m(x=s) %}{% endmacro %}", "{% macro m(x=1, y) %}{% endmacro %}", "{% macro m(x=[1]) %}{% endmacro %}",
              "{% macro m(x=1) %}{% endmacro %}{{ m(x=2) }}", "{% macro m() %}{{ caller() }}{% endmacro %}",
              "{% for a, b, c in d|items %}{% endfor %}", "{% if 1 %}{% macro m() %}{% endmacro %}{% endif %}",
              "{{ m() }}{% macro m() %}ok{% endmacro %}"):  # called before its definition ran: undefined (jinja2)
        got = native([{"template": t, "context": CTX}])[0]
        assert "error" in got, t


def test_round1_regressions():
    """Codex round 1 (reports/redteam/2026-10-28.md): each case renders as transformers does, or is refused."""
    same = [("{{ 3 > 2 > 1 }}|{{ 1 < n < 2 }}", {"n": 3}), ("A{% if true +%}\nB{% endif %}C", {}),
            ("X\r\n{{ 1 }}\r\nY\r\n", {}), ("{{ x | tojson(indent=-1) }}{{ x | tojson(indent=0) }}", {"x": [1, {"a": 2}]}),
            ("{{ s | list }}{{ d | list }}", {"s": "ab", "d": {"k": 1, "j": 2}}), ("{{ x }}|{{ x | tojson }}", {"x": 2**53 + 1}),
            ("{{ x }}|{{ x | tojson }}", {"x": -(2**63)}), ("{{ m }}", {"m": "\U0001f600 \u00e9"})]
    bad = agree([{"template": t, "context": c} for t, c in same])
    assert not bad, bad
    # default json.dumps (ensure_ascii=True): \ud83d\ude00 surrogate pairs must decode to the one code point
    p = subprocess.run([str(BIN)], input=json.dumps([{"template": "{{ m }}", "context": {"m": "\U0001f600"}}]),
                       capture_output=True, text=True)
    assert p.returncode == 0 and json.loads(p.stdout)[0] == {"text": "\U0001f600"}, p.stdout + p.stderr
    refused = [("{{ n * n }}", {"n": 4000000000}), ("{{ 999999999999999999999999999999 }}", {}),
               ("{{ strftime_now('%f') }}", {}), ("{{ strftime_now('%z') }}", {}), ("{{ x }}", {"x": 2**70}),
               ("{{ s.title() }}", {"s": "a"})]
    got = native([{"template": t, "context": c} for t, c in refused])
    assert all("error" in g for g in got), list(zip(refused, got, strict=True))
    ok = native([{"template": "{{ strftime_now('%d %b %Y') }}", "context": {}}])[0]
    import datetime
    assert ok == {"text": datetime.datetime.now().strftime("%d %b %Y")}


def test_round2_regressions():
    same = [("{{ a == b }}|{{ a > b }}|{{ b < a }}", {"a": 2**53 + 1, "b": 2.0**53}), ("{{ [1] | tojson(indent=65) }}", {}),
            ("{{ '' * n }}|{{ 'ab' * 3 }}", {"n": 2**63 - 1})]
    bad = agree([{"template": t, "context": c} for t, c in same])
    assert not bad, bad
    refused = [("{% if true %}A{% endif garbage %}", {}), ("{{ [s] }}", {"s": "\u0085"}),
               ("{{ [1, 2] | join('-', 'x') }}", {}), ("{{ x | tojson(indent=1, indent=2) }}", {"x": 1}),
               ("{{ d['items'] is defined }}", {"d": {}}), ("{{ d.keys is defined }}", {"d": {}}),
               ("{{ s.upper is defined }}", {"s": "a"}), ("{{ 'a' * n }}", {"n": 2**62})]
    got = native([{"template": t, "context": c} for t, c in refused])
    assert all("error" in g for g in got), list(zip(refused, got, strict=True))
    p = subprocess.run([str(BIN)], input='[{"template": "x", "context": null}, {"template": "y", "context": {}}]',
                       capture_output=True, text=True)
    assert p.returncode == 0 and json.loads(p.stdout)[0].keys() == {"error"} and json.loads(p.stdout)[1] == {"text": "y"}


def test_g419_the_template_date_can_be_pinned():
    """N5 G419: strftime_now puts the local date in the prompt (Llama-3.2's template does); CARTHAGE_TEMPLATE_DATE
    (YYYY-MM-DD) pins it, as the E2E harness pins the client's own date line (G389). A bad value is refused."""
    import os
    case = [{"template": "{{ strftime_now('%d %b %Y') }}|{{ strftime_now('%Y-%m-%d %H') }}", "context": {}}]
    p = subprocess.run([str(BIN)], input=json.dumps(case), capture_output=True, text=True, timeout=60,
                       env=dict(os.environ, CARTHAGE_TEMPLATE_DATE="2026-11-14"))
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout)[0]["text"] == "14 Nov 2026|2026-11-14 00"
    for bad in ("14/11/2026", "2026-02-31", "2025-02-29"):
        p = subprocess.run([str(BIN)], input=json.dumps(case), capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, CARTHAGE_TEMPLATE_DATE=bad))
        assert "CARTHAGE_TEMPLATE_DATE" in p.stdout + p.stderr, bad
    p = subprocess.run([str(BIN)], input=json.dumps(case), capture_output=True, text=True, timeout=60,
                       env=dict(os.environ, CARTHAGE_TEMPLATE_DATE="2028-02-29"))  # a leap day is a date
    assert json.loads(p.stdout)[0]["text"].startswith("29 Feb 2028"), p.stdout
