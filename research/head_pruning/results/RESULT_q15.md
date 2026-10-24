# LH1 pruned-argmax study (qwen2.5-1.5b-gptq-had-v8-head4.cbin)

positions: 768 (WikiText-2 windows, 256 rows each); argmax of the decoded head == engine logits argmax on 3/3 dumps (last row)

winner z-score: median 6.71, p10 5.69, p90 8.65

Threshold A = the exact top logit (optimistic); B = the best lower bound from the prefix pass itself (max_i prefix_i - tail bound_i: what a one-pass kernel can know); C = the largest FULL logit of the 8 rows with the largest prefix dot (exact, implementable as a third small stage). Tail mass = ||h[m:]||^2 / ||h||^2.

| prefix f | tail mass (median) | A: rows out (median / p10) | A: bytes saved (median / p10) | B: rows out | B: bytes saved | C: rows out | C: bytes saved |
|---|---|---|---|---|---|---|---|
| 0.25 | 90.9% | 0.0% / 0.0% | -0.5% / -0.5% | 0.0% / 0.0% | -0.5% / -0.5% | 0.0% / 0.0% | -0.5% / -0.5% |
| 0.50 | 27.8% | 0.0% / 0.0% | -0.5% / -0.5% | 0.0% / 0.0% | -0.5% / -0.5% | 0.0% / 0.0% | -0.5% / -0.5% |
| 0.75 | 7.9% | 7.3% / 3.0% | -0.2% / -0.3% | 0.0% / 0.0% | -0.5% / -0.5% | 7.2% / 3.0% | -0.3% / -0.4% |
| 0.80 | 6.4% | 38.6% / 4.2% | 0.2% / -0.3% | 0.0% / 0.0% | -0.5% / -0.5% | 38.4% / 4.2% | 0.1% / -0.3% |
| 0.90 | 2.1% | 99.9% / 98.6% | 9.5% / 8.6% | 83.6% / 19.6% | 3.1% / -0.3% | 99.9% / 98.6% | 9.4% / 8.6% |
| 0.95 | 1.0% | 100.0% / 100.0% | 4.5% / 4.5% | 99.9% / 99.0% | 4.5% / 4.2% | 100.0% / 100.0% | 4.5% / 4.5% |

Kill rule on the best implementable threshold, B or C (some f <= 0.8 with median >= 50% rows out AND > 10% head bytes saved): KILL
