import importlib.util,sys
sp=importlib.util.spec_from_file_location("e2e2_tasks","research/n5/results/claude_backend/e2e1/e2e2_tasks.py"); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
for t in m.TASKS:
    if t['name'] in "getpath grep logstats paginate table version winner inventory undo wordfreq".split():
        with open(f"/var/tmp/carthage-think/stage_t0/defs/{t['name']}.txt","w") as f:
            f.write("PROMPT: "+t['prompt']+"\n")
            for k,v in t['files'].items(): f.write(f"\n===== FILE {k}\n{v}")
            for k,v in t['hidden'].items(): f.write(f"\n===== HIDDEN {k}\n{v}")
