"""Reads only the GGUF header's key/value metadata (never the tensors); prints the embedded chat template's comparison
with the checkpoint's chat_template.jinja. Run: nice -n 19 python3 -I gguf_template.py GGUF MODEL_DIR"""
import struct, sys, hashlib, difflib
f = open(sys.argv[1], 'rb')
LIMIT = 64 << 20  # refuse to read past 64 MiB of header
def rd(n):
    if f.tell() + n > LIMIT: raise SystemExit('header larger than the limit')
    b = f.read(n)
    if len(b) != n: raise SystemExit('truncated')
    return b
def u(fmt): return struct.unpack('<' + fmt, rd(struct.calcsize(fmt)))[0]
def s():
    n = u('Q')
    if n > (8 << 20): raise SystemExit('string too long')
    return rd(n)
SZ = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
def val(t, keep):
    if t in SZ: return u(SZ[t])
    if t == 8:
        b = s(); return b if keep else len(b)
    if t == 9:
        et, n = u('I'), u('Q')
        if n > 2_000_000: raise SystemExit('array too long')
        if et in SZ:
            rd(struct.calcsize(SZ[et]) * n); return f'[{n} x {et}]'
        for _ in range(n): val(et, False)
        return f'[{n} x {et}]'
    raise SystemExit(f'type {t}')
assert rd(4) == b'GGUF'
ver, nt, nkv = u('I'), u('Q'), u('Q')
print('version', ver, 'tensors', nt, 'kv', nkv)
tmpl = None
for _ in range(nkv):
    k = s().decode(); t = u('I')
    v = val(t, k.startswith('tokenizer.chat_template') or k in ('general.name', 'tokenizer.ggml.pre', 'tokenizer.ggml.model', 'general.quantized_by', 'general.base_model.0.name'))
    if k.startswith('tokenizer.chat_template'):
        print(k, len(v), hashlib.sha256(v).hexdigest()[:16])
        if k == 'tokenizer.chat_template': tmpl = v.decode()
    elif k.startswith('tokenizer.') or k.startswith('general.name') or 'bos' in k or 'eos' in k:
        print(k, v if not isinstance(v, bytes) else v.decode())
print('header bytes read', f.tell())
j = open(sys.argv[2] + '/chat_template.jinja', encoding='utf-8').read()
print('gguf template == chat_template.jinja:', tmpl == j, len(tmpl or ''), len(j))
if tmpl is not None and tmpl != j:
    for ln in list(difflib.unified_diff(j.splitlines(), tmpl.splitlines(), 'chat_template.jinja', 'gguf', lineterm='', n=1))[:60]: print(ln)
