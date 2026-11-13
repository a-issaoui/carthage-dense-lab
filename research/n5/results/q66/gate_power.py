"""G333: how often G266's sequential gate fails for a given true effect, at queue 66's measured discordance.

Look 1 = 619 items, look 2 = 1,119 pooled; PASS iff the 97.06% lower bound >= -2.0; FAIL if undecided at look 2.
Normal-approximation interval on the paired differences (the gate itself bootstraps; this is the planning figure).
"""

import numpy as np

N1, N2 = 619, 1119
DISC = 39 / 1119  # pa2 vs fp16: 14 wins + 25 losses
Z = 2.178  # two-sided 97.06%
MARGIN = -2.0
rng = np.random.default_rng(0)


def fail_rate(effect_pts: float, runs: int = 200_000) -> tuple[float, float]:
    d = effect_pts / 100
    p_win, p_loss = (DISC + d) / 2, (DISC - d) / 2
    w1 = rng.binomial(N1, p_win, runs)
    l1 = rng.binomial(N1 - w1, p_loss / (1 - p_win))
    w2 = w1 + rng.binomial(N2 - N1, p_win, runs)
    l2 = l1 + rng.binomial(N2 - N1 - (w2 - w1), p_loss / (1 - p_win))

    def lower(w, l, n):
        mean = (w - l) / n
        var = ((w + l) / n - mean**2) / n
        return 100 * (mean - Z * np.sqrt(var))

    pass1 = lower(w1, l1, N1) >= MARGIN
    pass2 = lower(w2, l2, N2) >= MARGIN
    return float(np.mean(~pass1 & ~pass2)), float(np.mean(pass1))


for eff in (0.0, -0.5, -1.0, -1.5, -2.0):
    fail, p1 = fail_rate(eff)
    print(f"true effect {eff:+.1f} pts: FAIL {100 * fail:.1f}%, decided PASS at look 1 {100 * p1:.1f}%")
