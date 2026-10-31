import json, random, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from hostile_ca_order import go, rows, cls, show
for s in range(3, 13):
    o = rows[:]; random.Random(s).shuffle(o)
    show(f"CA-m shared, shuffle {s}", go(o, "shared"))
