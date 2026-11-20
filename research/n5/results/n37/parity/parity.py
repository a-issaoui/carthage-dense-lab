"""G675: Carthage's /v1/messages prompt against the model's own chat template (sandboxed jinja2) and llama.cpp's mapping.
Run:  nice -n 19 python3 -I parity.py RAW_TURNS_JSONL|constructed OUT_PREFIX
Read-only on the repo and the model directory; CPU only; tokenizer files only."""
import sys
sys.path.append('<user-site>')  # -I drops the user site; trusted libraries only
import collections, copy, difflib, json, subprocess
ROOT = '<repo-root>'
MODEL = '/models/carthage-archive/models/KAT-Coder-V2.5-Dev'
import transformers.utils.chat_template_utils as ctu
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer, AddedToken

TEMPLATE = open(MODEL + '/chat_template.jinja', encoding='utf-8').read()  # the file the server loads (capi_tokenizer.cpp)
COMPILED = ctu._compile_jinja_template(TEMPLATE)
assert isinstance(COMPILED.environment, ImmutableSandboxedEnvironment)

tok = Tokenizer.from_file(MODEL + '/tokenizer.json')
cfg = json.load(open(MODEL + '/tokenizer_config.json'))
have = set(tok.get_added_tokens_decoder())
for k, v in sorted(cfg['added_tokens_decoder'].items(), key=lambda kv: int(kv[0])):
    if int(k) not in have:
        t = AddedToken(v['content'], lstrip=v['lstrip'], rstrip=v['rstrip'], normalized=v['normalized'], single_word=v['single_word'], special=v['special'])
        tok.add_special_tokens([t]) if v['special'] else tok.add_tokens([t])
        assert tok.token_to_id(v['content']) == int(k), (k, v)
ADDED = [a.content for a in tok.get_added_tokens_decoder().values()]


def ids_of(text):
    return tok.encode(text, add_special_tokens=False).ids


def ref_render(ctx):
    return COMPILED.render(**ctx)


def ours(bodies):
    """build/anthropic_map 'render': map_request + native chat_template.h; thinking forced off as --thinking off does
    (server_main.cpp messages(): m.thinking = cfg.thinking)."""
    out = []
    for i in range(0, len(bodies), 40):
        cases = []
        for b in bodies[i:i + 40]:
            b = copy.deepcopy(b)
            b['thinking'] = {'type': 'disabled'}
            cases.append({'op': 'render', 'template': TEMPLATE, 'body': b})
        p = subprocess.run(['nice', '-n', '19', ROOT + '/build/anthropic_map'], input=json.dumps(cases, ensure_ascii=False),
                           capture_output=True, text=True, timeout=1200)
        assert p.returncode == 0, p.stderr[:2000]
        out += json.loads(p.stdout)
    return out


def native_ids(texts):
    p = subprocess.run(['nice', '-n', '19', ROOT + '/build/tokenize', MODEL + '/tokenizer.json', 'encode', '--no-special',
                        '--config=' + MODEL + '/tokenizer_config.json'], input=json.dumps(texts, ensure_ascii=False),
                       capture_output=True, text=True, timeout=1200)
    assert p.returncode == 0, p.stderr[:2000]
    return json.loads(p.stdout)


def llama_map(body, typed=True):
    """llama.cpp 5a4afd8: tools/server/server-chat.cpp server_chat_convert_anthropic_to_oai, then common/chat.cpp
    common_chat_msgs_parse_oaicompat -> to_json_oaicompat -> func_args_not_string. typed: the template's caps accept
    content-part lists (passed through); else text parts are joined with a newline (concat_content_parts)."""
    msgs = []
    s = body.get('system')
    if s is not None:
        text = s if isinstance(s, str) else ''.join(b.get('text', '') for b in s if b.get('type') == 'text')
        msgs.append({'role': 'system', 'content': text})  # the billing line stays (only its cch= value is normalised)
    for m in body['messages']:
        c = m['content']
        if isinstance(c, str):
            msgs.append({'role': m['role'], 'content': c})
            continue
        parts, calls, results, reasoning = [], [], [], ''
        for b in c:
            t = b.get('type')
            if t == 'text':
                parts.append({'type': 'text', 'text': b['text']})
            elif t == 'thinking':
                reasoning += b.get('thinking', '')
            elif t == 'tool_use':
                calls.append({'type': 'function', 'function': {'name': b['name'], 'arguments': b.get('input', {})}, 'id': b.get('id', '')})
            elif t == 'tool_result':
                rc = b.get('content')
                text = rc if isinstance(rc, str) else ''.join(x.get('text', '') for x in rc if x.get('type') == 'text') if isinstance(rc, list) else ''
                results.append({'role': 'tool', 'content': text, 'tool_call_id': b.get('tool_use_id', '')})  # is_error unread
        if parts or calls or reasoning:
            nm = {'role': m['role']}
            nm['content'] = (parts if typed else '\n'.join(p['text'] for p in parts)) if parts else ''
            if reasoning:
                nm['reasoning_content'] = reasoning
            if calls:
                nm['tool_calls'] = calls
            msgs.append(nm)
        msgs += results  # after the message's own text, whatever the block order
    ctx = {'messages': msgs, 'add_generation_prompt': True, 'enable_thinking': False, 'bos_token': '', 'eos_token': '<|im_end|>'}
    if isinstance(body.get('tools'), list) and body['tools']:
        ctx['tools'] = [{'type': 'function', 'function': {'name': t.get('name', ''), 'description': t.get('description', ''),
                                                           'parameters': t.get('input_schema', {})}} for t in body['tools']]
    return ctx


def section(text, pos):
    """which part of the prompt a character offset is in"""
    start = text.rfind('<|im_start|>', 0, pos + 1)
    if start < 0:
        return 'head'
    head = text[start + 12:start + 40].split('\n')[0]
    seg = text[start:pos]
    if head == 'system':
        return 'tools block' if text.startswith('<|im_start|>system\n# Tools', start) and '</IMPORTANT>' not in seg else 'system text'
    if head == 'user':
        return 'tool result' if '<tool_response>' in text[start:start + 30] or seg.rfind('<tool_response>') > seg.rfind('</tool_response>') else 'user text'
    if head == 'assistant':
        if text.find('<|im_end|>', start) < 0:
            return 'generation prompt'
        return 'assistant tool call' if '<tool_call>' in seg else 'assistant text'
    return head


def diffs(a_text, b_text):
    """token-level differences: (section in ours, ours excerpt, reference excerpt)"""
    a, b = ids_of(a_text), ids_of(b_text)
    if a == b:
        return a, b, []
    # offsets of ours tokens, for the section
    enc = tok.encode(a_text, add_special_tokens=False)
    offs = enc.offsets
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            continue
        pos = offs[min(i1, len(offs) - 1)][0] if offs else 0
        out.append((section(a_text, pos), tok.decode(a[max(0, i1 - 6):i1], skip_special_tokens=False), tok.decode(a[i1:i2], skip_special_tokens=False),
                    tok.decode(b[j1:j2], skip_special_tokens=False)))
    return a, b, out


def constructed():
    tools = [{'name': 'Bash', 'description': 'Run a command — café 中文 <b>&</b> \'q\'', 'input_schema': {
                 '$schema': 'https://json-schema.org/draft/2020-12/schema', 'type': 'object',
                 'properties': {'command': {'type': 'string', 'description': 'ligne é'}, 'timeout': {'type': 'number', 'maximum': 9007199254740991},
                                'opts': {'type': 'object'}}, 'required': ['command'], 'additionalProperties': False}},
             {'name': 'Read', 'input_schema': {'type': 'object', 'properties': {'file_path': {'type': 'string'}}}}]
    sysb = [{'type': 'text', 'text': 'x-anthropic-billing-header: cc_version=2.1.322.898; cc_entrypoint=sdk-cli;'},
            {'type': 'text', 'text': 'You are Claude Code.', 'cache_control': {'type': 'ephemeral'}},
            {'type': 'text', 'text': 'CWD: /tmp/w\nDate: 2026-11-14\n'}]
    base = {'model': 'carthage', 'max_tokens': 4096, 'stream': True, 'tools': tools, 'system': sysb}
    u1 = {'role': 'user', 'content': [{'type': 'text', 'text': '<system-reminder>ctx</system-reminder>'}, {'type': 'text', 'text': 'Fix the bug.'}]}
    a1 = {'role': 'assistant', 'content': [{'type': 'text', 'text': 'Looking.'},
          {'type': 'tool_use', 'id': 't1', 'name': 'Bash', 'input': {'command': 'echo "é" && ls', 'timeout': 5, 'opts': {'b': [1, 2.5, None, True], 'a': 'x'}}},
          {'type': 'tool_use', 'id': 't2', 'name': 'Read', 'input': {'file_path': '/tmp/w/a.py'}}]}
    r1 = {'role': 'user', 'content': [
          {'type': 'tool_result', 'tool_use_id': 't1', 'content': [{'type': 'text', 'text': 'part one'}, {'type': 'text', 'text': 'part two'}]},
          {'type': 'tool_result', 'tool_use_id': 't2', 'is_error': True, 'content': 'File does not exist.'},
          {'type': 'text', 'text': '<system-reminder>note</system-reminder>'}]}
    a2 = {'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': 'plan', 'signature': 'carthage'}, {'type': 'text', 'text': 'Done.\n'}]}
    a3 = {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 't3', 'name': 'Read', 'input': {}}]}
    r3 = {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 't3', 'content': '  padded \n'}]}
    r4 = {'role': 'user', 'content': [{'type': 'text', 'text': 'before'}, {'type': 'tool_result', 'tool_use_id': 't3'}, {'type': 'text', 'text': 'after'}]}
    return [('c1 two user text blocks, 3 system blocks, non-ASCII schema', dict(base, messages=[u1])),
            ('c2 text+2 parallel calls, list result, is_error, trailing text block', dict(base, messages=[u1, a1, r1])),
            ('c3 history with thinking block + new user turn', dict(base, messages=[u1, a1, r1, a2, {'role': 'user', 'content': 'next'}])),
            ('c4 empty-argument call, padded result', dict(base, messages=[u1, a3, r3])),
            ('c5 text / empty result / text in one user message', dict(base, messages=[u1, a3, r4])),
            ('c6 no tools, string system', {'model': 'carthage', 'max_tokens': 64, 'system': 'Be brief.', 'messages': [{'role': 'user', 'content': 'hi'}]})]


def main():
    src, out = sys.argv[1], sys.argv[2]
    if src == 'constructed':
        named = constructed()
    else:
        named = [(f"{i}:{r['task']}", r['request']) for i, r in enumerate(json.loads(ln) for ln in open(src, encoding='utf-8'))]
    bodies = [b for _, b in named]
    mine = ours(bodies)
    errs = [(n, m['error']) for (n, _), m in zip(named, mine) if 'error' in m]
    print('requests', len(bodies), 'refused by our mapping', len(errs), errs[:3])
    ok = [(n, b, m) for (n, b), m in zip(named, mine) if 'text' in m]
    nat = native_ids([m['text'] for _, _, m in ok])
    res = {'A': collections.Counter(), 'B': collections.Counter(), 'Bstr': collections.Counter()}
    same = collections.Counter()
    examples = {}
    guard = 0
    lens = []
    report = []
    for (name, body, m), nid in zip(ok, nat):
        ctx = m['context']
        refs = {'A': ref_render(ctx), 'B': ref_render(llama_map(body)), 'Bstr': ref_render(llama_map(body, typed=False))}
        hf = ids_of(m['text'])
        same['native tokenizer == tokenizers on our text'] += nid == hf
        g = [x for x in ctx['messages'] if x['role'] in ('user', 'tool') and isinstance(x['content'], str) and any(t in x['content'] for t in ADDED)]
        guard += bool(g)
        if g and 'guard' not in examples:
            c = g[0]['content']; t = next(t for t in ADDED if t in c)
            examples['guard'] = (name, t, c[max(0, c.find(t) - 60):c.find(t) + 60])
        row = {'name': name, 'tokens_ours': len(hf)}
        for k, rt in refs.items():
            a, b, d = diffs(m['text'], rt)
            same[k + ' text identical'] += m['text'] == rt
            same[k + ' tokens identical'] += a == b
            row[k] = {'tokens_ref': len(b), 'n_diffs': len(d)}
            for sec, before, o, r in d:
                key = (sec, o if len(o) < 80 else o[:40] + ' … ' + o[-30:], r if len(r) < 80 else r[:40] + ' … ' + r[-30:])
                cls = (sec, 'Error: prefix' if o == 'Error: ' and r == '' else 'billing line' if 'x-anthropic-billing-header' in r else 'other')
                res[k][cls] += 1
                examples.setdefault((k,) + cls, []).append((name, before, key[1], key[2]))
        lens.append((len(hf), row['B']['tokens_ref']))
        report.append(row)
        if src == 'constructed':
            open(f'{out}.{name.split()[0]}.ours.txt', 'w', encoding='utf-8').write(m['text'])
            open(f'{out}.{name.split()[0]}.llama.txt', 'w', encoding='utf-8').write(refs['B'])
    print('rendered', len(ok)); print(json.dumps(same, indent=1))
    print('requests where the server\'s control-text guard (G405) would fire:', guard, examples.get('guard'))
    print('tokens ours / llama-mapping: sum', sum(a for a, _ in lens), sum(b for _, b in lens))
    for k in res:
        print('==', k, {' / '.join(c): n for c, n in res[k].items()})
        for key, ex in examples.items():
            if key != 'guard' and key[0] == k:
                uniq = collections.Counter((e[2], e[3]) for e in ex)
                print('  class', key[1:], 'occurrences', len(ex), 'distinct', len(uniq))
                for (o, r), n in uniq.most_common(6):
                    print('     x%d ours=%r ref=%r' % (n, o, r))
                print('     first at', ex[0][0], 'after', repr(ex[0][1]))
    json.dump({'same': same, 'rows': report}, open(out + '.json', 'w'), indent=1)
    if ok and src != 'constructed':
        open(out + '.first.ours.txt', 'w', encoding='utf-8').write(ok[0][2]['text'])
        open(out + '.first.llama.txt', 'w', encoding='utf-8').write(ref_render(llama_map(ok[0][1])))
        open(out + '.last.ours.txt', 'w', encoding='utf-8').write(ok[-1][2]['text'])
        open(out + '.last.llama.txt', 'w', encoding='utf-8').write(ref_render(llama_map(ok[-1][1])))


main()
