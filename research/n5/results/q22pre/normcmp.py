import re, subprocess, sys
def norm(p):
    b = bytearray(open(p, "rb").read())
    for m in re.finditer(rb"tmpxft_[0-9a-f]{8}_", bytes(b)):
        b[m.start():m.end()] = b"tmpxft_XXXXXXXX_"
    out = subprocess.run(["readelf", "-n", "-W", p], capture_output=True, text=True).stdout
    bid = re.search(r"Build ID: ([0-9a-f]+)", out)
    if bid:
        raw = bytes.fromhex(bid.group(1)); i = bytes(b).find(raw); assert bytes(b).count(raw) == 1
        b[i:i+len(raw)] = bytes(len(raw))
    return bytes(b)
a, c = norm(sys.argv[1]), norm(sys.argv[2])
d = sum(x != y for x, y in zip(a, c)) + abs(len(a) - len(c))
print(sys.argv[2], "bytes differing after masking tmpxft names and the build id:", d)
