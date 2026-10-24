# LH1 pruned-argmax study (qwen3-0.6b-gptq-had-v8-head4.cbin)

positions: 768 (WikiText-2 windows, 256 rows each); argmax of the decoded head == engine logits argmax on 3/3 dumps (last row)

winner z-score: median 6.86, p10 5.57, p90 8.83

Threshold A = the exact top logit (optimistic); B = the best lower bound from the prefix pass itself (max_i prefix_i - tail bound_i: what a one-pass kernel can know); C = the largest FULL logit of the 8 rows with the largest prefix dot (exact, implementable as a third small stage). Tail mass = ||h[m:]||^2 / ||h||^2.

| prefix f | tail mass (median) | A: rows out (median / p10) | A: bytes saved (median / p10) | B: rows out | B: bytes saved | C: rows out | C: bytes saved |
|---|---|---|---|---|---|---|---|
| 0.25 | 37.1% | 2.1% / 0.3% | -0.5% / -0.6% | 0.0% / 0.0% | -0.7% / -0.7% | 1.9% / 0.2% | -0.6% / -0.6% |
| 0.50 | 16.0% | 4.0% / 3.0% | -0.3% / -0.4% | 0.0% / 0.0% | -0.7% / -0.7% | 3.9% / 2.9% | -0.3% / -0.4% |
| 0.75 | 7.6% | 92.5% / 59.2% | 14.3% / 1.4% | 2.5% / 0.0% | -0.6% / -0.7% | 92.5% / 59.0% | 14.3% / 1.3% |
| 0.80 | 6.2% | 98.9% / 87.3% | 17.7% / 8.1% | 9.3% / 2.4% | -0.5% / -0.6% | 98.9% / 87.3% | 17.7% / 8.1% |
| 0.90 | 2.9% | 100.0% / 99.8% | 9.3% / 9.2% | 99.1% / 89.0% | 8.6% / 4.2% | 100.0% / 99.8% | 9.3% / 9.1% |
| 0.95 | 1.5% | 100.0% / 100.0% | 4.3% / 4.3% | 100.0% / 99.8% | 4.3% / 4.2% | 100.0% / 100.0% | 4.3% / 4.3% |

Kill rule on the best implementable threshold, B or C (some f <= 0.8 with median >= 50% rows out AND > 10% head bytes saved): SURVIVES
