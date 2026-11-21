# Read-out 2026-11-22 00:15 [measured]
| | cy_a | cy_b | predicted |
|---|---|---|---|
| passed of 9 | 9 | 8 (extract) | 8 or 9 |
| cycle notes (server_counters_end) | 0 | 0 | 0 to 2 |
| requests | 61 | 65 | none written |
| generated tokens | 14,055 | 14,847 | none written |

Rule: no task fails in both runs, so the flag is not cancelled; it stays a candidate and stays off by default.
With 0 notes the flag changed no prompt byte in either run: the T1 shows neither harm nor gain, and extract's
failure in cy_b is not the flag's (the two runs differ in what the client sends, G764 and the result order; in
cy_b the repeat rule ended one turn and 2 duplicate calls were dropped, none in cy_a).
At the final configuration the cycle did not occur in 18 task-runs; the 23 recorded firings are on the earlier model
file. A default would need a full row with the flag on, worth it only together with another candidate.
