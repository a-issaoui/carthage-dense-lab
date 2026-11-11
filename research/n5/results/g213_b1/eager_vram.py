import os, subprocess, sys, threading, time
sys.path.insert(0, "/home/anarchy/Dev/nvidia")
from runtime import native_bpts
peak = [0.0]; stop = [False]
def smi():
    while not stop[0]:
        v = float(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])
        peak[0] = max(peak[0], v); time.sleep(0.1)
t = threading.Thread(target=smi); t.start()
e = native_bpts.NativeBpts("/home/anarchy/Dev/nvidia/models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin", max_len=1024, lo_cache_mb=240)
after_load = peak[0]
out = []
e.stream([151644, 872, 198, 3838, 374, 264, 5175, 1965, 30, 151645, 198, 151644, 77091, 198], 32, K=3, on_token=lambda x: out.append(x) or True)
time.sleep(0.5); stop[0] = True; t.join(); e.close()
print(f"{os.environ.get('CUDA_MODULE_LOADING','(default)')}: after load {after_load:.0f} MiB, peak {peak[0]:.0f} MiB, tokens {len(out)}")
