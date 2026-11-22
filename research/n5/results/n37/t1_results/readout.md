# Read-out 2026-11-22 03:22 [measured] (rs_a, rs_b; server e4ad99a4; both rc 0, no infra failure)
| | rs_a | rs_b | cy_a (baseline) | cy_b (baseline) | predicted |
|---|---|---|---|---|---|
| passed of 9 | 9 | 9 | 9 | 8 (extract) | 8 or 9 |
| turns ended by the breaker | 0 | 0 | 0 | 1 | 0 or 1 |
| answers spared for a changed result | 0 | 0 | not applicable | not applicable | 0 |
| requests | 70 | 62 | 61 | 65 | none written |
| generated tokens | 17,003 | 13,818 | 14,055 | 14,847 | none written |
| wall min | 13.5 | 11.3 | 11.5 | 12.1 | 11 to 13 |
| peak VRAM MiB | 3,586 | 3,586 | | | unchanged |

Rule: no task fails in both runs, so the flag enters the KAT launcher (`--model kat`); the server default stays
ignore. No gain is claimed: the breaker counted no repeated answer in either run, so the flag changed no byte the
model saw, and 9 against 8 on extract is the run-to-run difference already seen between cy_a and cy_b (G764).
rs_a's wall is 0.5 min over the predicted range: flatten took 15 turns and 200 s there, 5 turns and 56 s in the
three other runs; not read further here (one task-run, no breaker event in it).
Clock note: the prediction's stamp (02:58) is about 3 minutes ahead of the queue's start (02:55:45).
