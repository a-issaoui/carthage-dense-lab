import json,sys
row,task,k=sys.argv[1],sys.argv[2],int(sys.argv[3]); n=int(sys.argv[4]) if len(sys.argv)>4 else 3000
P={"g64s":"<repo-root>/research/n5/results/n37/gptq/g64s_w32.json","rec":"<repo-root>/research/n5/results/n37/t2_recovery/t2_rec.json","rec2":"<repo-root>/research/n5/results/n37/t2_recovery/t2_rec2.json"}
t=[x for x in json.load(open(P[row]))['tasks'] if x['name']==task][0]
i=0
for tu in t['turns']:
    for u in tu['tool_uses']:
        i+=1
        if i==k:
            for kk,v in u['input'].items(): print(f"--{kk}:\n{str(v)[:n]}")
