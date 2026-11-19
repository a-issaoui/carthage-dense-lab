"""Scrape carthage-server /metrics (loopback) every N s into a JSONL file, with the load average; exits when OUT/../stop exists or after max_s."""
import json, os, re, sys, time, urllib.request
out, every, max_s = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
KEY = sys.argv[4]
t0 = time.time()
def port():
    for pid in os.listdir("/proc"):
        if not pid.isdigit(): continue
        try: cmd = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
        except OSError: continue
        if cmd and cmd[0].endswith(b"carthage-server") and b"--port" in cmd:
            return int(cmd[cmd.index(b"--port") + 1])
    return None
pat = re.compile(r"^(carthage_[a-z_]+(?:\{[^}]*\})?)\s+([-0-9.e+]+)$")
while time.time() - t0 < max_s and not os.path.exists(out + ".stop"):
    p = port(); rec = {"t": round(time.time(), 1), "load": open("/proc/loadavg").read().split()[:3], "port": p}
    if p:
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{p}/metrics", headers={"authorization": f"Bearer {KEY}"})
            txt = urllib.request.urlopen(req, timeout=5).read().decode()
            rec["m"] = {m[1]: float(m[2]) for l in txt.splitlines() if (m := pat.match(l.strip())) and "_bucket" not in m[1]}
        except Exception as e: rec["err"] = str(e)[:100]
    with open(out, "a") as f: f.write(json.dumps(rec) + "\n")
    time.sleep(every)
