"""F2 part (a) step 1: hooked layers.10 MLP linear inputs from an HF Qwen2.5-1.5B-Instruct fp32 forward (dense parent model,
not the W4 artifact) over the first 512 prompt tokens of the first set-A code_edit trace row. Only layers 0..10 are built
(num_hidden_layers=11): layer 10's inputs do not depend on later layers, and this halves RAM."""
import json, sys, numpy as np, torch
from transformers import AutoConfig, AutoModelForCausalLM
torch.set_num_threads(3)
out = sys.argv[1]
T = json.load(open("/home/anarchy/Dev/nvidia/research/x5/results/b1_traces_q15.json"))
row = [r for r in T["rows"] if r["cls"] == "code_edit"][0]
ids = torch.tensor([row["prompt"][:512]])
mp = "/models/carthage-archive/models/Qwen2.5-1.5B-Instruct"
cfg = AutoConfig.from_pretrained(mp); cfg.num_hidden_layers = 11
m = AutoModelForCausalLM.from_pretrained(mp, config=cfg, torch_dtype=torch.float32, low_cpu_mem_usage=True).eval()
cap = {}
mlp = m.model.layers[10].mlp
mlp.gate_proj.register_forward_hook(lambda mod, i, o: cap.__setitem__("gate_up_in", i[0][0].detach().numpy().copy()))
mlp.down_proj.register_forward_hook(lambda mod, i, o: cap.__setitem__("down_in", i[0][0].detach().numpy().copy()))
with torch.no_grad():
    m.model(input_ids=ids)
np.savez(out, row=row["name"], **cap)
print(row["name"], {k: v.shape for k, v in cap.items()})
