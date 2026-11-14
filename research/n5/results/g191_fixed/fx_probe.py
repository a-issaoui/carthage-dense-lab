import os, subprocess, sys, hashlib
S = sys.argv[1]
SET = {"default": {}, "ks4": {"CARTHAGE_KTUNE_FORCE_KS": "4"}, "pf0": {"CARTHAGE_GEMV_PF": "0"},
       "pf3": {"CARTHAGE_GEMV_PF": "3", "CARTHAGE_GEMV_PF_FORCE": "1"}, "nc1off": {"CARTHAGE_GEMV_NC1": "0"},
       "nc4": {"CARTHAGE_GEMV": "4"}}
base = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
for exe in ("build/ref-fixed-native", "build/fixed-native"):
    outs = {}
    for name, env in SET.items():
        r = subprocess.run([exe, "tfscore", "models/cbin/qwen2.5-1.5b-m0.cbin", "64", "256"], env={**base, **env},
                           stdin=open(f"{S}/fx_items.txt"), capture_output=True, text=True, timeout=900)
        outs[name] = hashlib.sha256(r.stdout.encode()).hexdigest()[:12] if r.returncode == 0 else f"rc{r.returncode}"
    print(exe, outs, "ALL EQUAL" if len(set(outs.values())) == 1 else "DIFFER")
