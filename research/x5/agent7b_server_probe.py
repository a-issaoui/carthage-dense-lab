"""X5: per-request client timing of the 7B server on a recorded agent run's requests (sent back to back, as the live
loop does): time to the first streamed token (queueing + prefill) and the rest (decode). Configurations differ only in
the env / flags given (copy drafts on / off; --warm on / off).
  python3 tools/measuring_lock.py run -- python3 research/x5/agent7b_server_probe.py RUN.jsonl OUT.json COPY WARM
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_run  # noqa: E402

run, out, copy, warm = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
reqs = [r for line in open(run) for r in json.loads(line)["requests"]]
flags = ["--bpts", "--reuse", "512"] + (["--warm"] if warm else [])
rows = []


def body(r):
    return json.dumps({"model": "m", "messages": r["messages"], "temperature": 0, "repetition_penalty": 1,
                       "max_tokens": 128, "stream": True}).encode()


def probe(url):
    for r in reqs:
        req = urllib.request.Request(url + "/v1/chat/completions", body(r), {"Content-Type": "application/json"})
        t0 = time.perf_counter()
        first, n = None, 0
        with urllib.request.urlopen(req, timeout=900) as resp:
            for raw in resp:
                line = raw.strip()
                if not line.startswith(b"data:") or line == b"data: [DONE]":
                    continue
                ch = json.loads(line[5:])["choices"]
                if ch and ch[0].get("delta", {}).get("content"):
                    first = first or time.perf_counter() - t0
                    n += 1
        tot = time.perf_counter() - t0
        rows.append({"ttft_s": round(first or tot, 3), "total_s": round(tot, 3), "chunks": n})
        print(json.dumps(rows[-1]), flush=True)




agent_run.agent_bench.live = lambda url, model, o: probe(url)
agent_run.carthage("7b", Path(out).with_suffix(".unused"), flags=flags, env={"CARTHAGE_COPY_DRAFT": copy})
tot = {k: round(sum(x[k] for x in rows), 3) for k in ("ttft_s", "total_s")}
print("TOTAL", json.dumps(tot))
Path(out).write_text(json.dumps({"copy": copy, "warm": warm, "total": tot, "rows": rows}, indent=1) + "\n")
