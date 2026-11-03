"""X5: the VRAM watchdog race (~/.local/bin/vram-watchdog.sh, outside this repo - a copy of the original and of the
fixed script are here). The watchdog read the total, then chose its target from a SECOND process listing: a culprit
that exited in between left a bystander as the "largest" (2026-11-02 19:18:59: it SIGTERMed a 56 MiB pytest). The fix
re-checks the total, the target's presence and its command line right before the kill.
  python3 run_case.py DIR SCRIPT CASE   (DIR holding bin/nvidia-smi = fake-nvidia-smi; CASE A_.. / B_.. / C_.. / D_..)
Replays scripted totals and process tables call by call (fake-nvidia-smi) with real `sleep` processes as the culprit
and the bystander, runs one watchdog iteration, and reports who was killed. Results: research/x5/PLAN.md."""
import json, os, subprocess, sys, time
S, script, case = sys.argv[1], sys.argv[2], sys.argv[3]
hog = subprocess.Popen(["sleep", "1000"]); bys = subprocess.Popen(["sleep", "1001"])
H, B = (hog.pid, 416, "/tmp/x/vram_hog"), (bys.pid, 56, "/usr/bin/python3")
cases = {  # tables: [log listing, target snapshot, re-check listing]
    "A_culprit_persists": {"used": [3720], "tables": [[H, B]]},
    "B_culprit_exits_between_samples": {"used": [3720, 3300], "tables": [[H, B], [B], [B]]},
    "C_target_exits_before_kill": {"used": [3720, 3720], "tables": [[H, B], [H, B], [B]]},
    "D_total_drops_before_kill": {"used": [3720, 3500], "tables": [[H, B], [H, B], [H, B]]},
}
scp = f"{S}/{case}.{os.path.basename(script)}.json"
json.dump(cases[case], open(scp, "w"))
if os.path.exists(scp + ".state"): os.remove(scp + ".state")
log = f"{S}/{case}.{os.path.basename(script)}.log"
if os.path.exists(log): os.remove(log)
env = dict(os.environ, PATH=f"{S}/bin:" + os.environ["PATH"], FAKE_SCENARIO=scp, VRAM_LOG=log, VRAM_INTERVAL="100")
w = subprocess.Popen(["bash", script], env=env)
time.sleep(5)
w.kill(); w.wait()
alive = {"hog": hog.poll() is None, "bystander": bys.poll() is None}
for p in (hog, bys):
    if p.poll() is None: p.kill()
print(f"{case:34s} {os.path.basename(script):24s} hog {'alive' if alive['hog'] else 'KILLED'}, bystander {'alive' if alive['bystander'] else 'KILLED'} | " + [l.strip() for l in open(log) if '!!!' in l or '---' in l][-1][20:140])
