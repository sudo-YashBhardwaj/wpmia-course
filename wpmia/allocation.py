"""Budget allocation over (condition, position) units for one target text.

The WPMIA score is S = (L_nm - gamma L_m) / L_0 with L_c = sum_i log(eps + p_ci). To first
order, the variance of S is

    Var(S) ~ sum_ci  (dS/dp_ci)^2 * sigma_ci^2 / n_ci,    dS/dp_ci = w_c / (eps + p_ci),

where sigma_ci^2 is the per-sample variance of the kernel value and
w = (-S, 1, -gamma) / L_0 for (none, nonmember, member). Minimising this under
sum n_ci = budget gives the Neyman allocation n_ci ∝ |w_c| sigma_ci / (eps + p_ci). That is
the "variability + influence" policy. The "variability" policy drops the influence
factor: n_ci ∝ sigma_ci. The common factor 1/L_0 cancels within a text.

Pilot statistics are shrunk toward the text's per-condition mean with strength
`kappa` (pseudo-samples), so a pilot of 2-5 draws cannot zero out a unit.
"""

import numpy as np

EPS = 1e-8


def allocate(weights, total, lo, hi):
    """Integers n with sum(n) == total, lo <= n <= hi, as close to proportional to `weights`
    as the bounds allow (water-filling, then largest remainders)."""
    w = np.asarray(weights, dtype=np.float64)
    lo = np.broadcast_to(np.asarray(lo, dtype=np.int64), w.shape).copy()
    hi = np.broadcast_to(np.asarray(hi, dtype=np.int64), w.shape).copy()
    if not lo.sum() <= total <= hi.sum():
        raise ValueError(f"budget {total} outside [{lo.sum()}, {hi.sum()}]")
    w = np.where(w > 0, w, 0.0)
    if w.sum() == 0:
        w = np.ones_like(w)
    x = lo.astype(np.float64)
    free = np.ones(w.shape, bool)
    left = total - lo.sum()
    while left > 1e-9 and free.any():
        ww = np.where(free, w, 0.0)
        if ww.sum() == 0:
            ww = free.astype(np.float64)
        add = left * ww / ww.sum()
        room = hi - x
        over = free & (add >= room)
        if over.any():
            left -= room[over].sum()
            x[over] = hi[over]
            free &= ~over
        else:
            x += add
            left = 0
    n = np.floor(x + 1e-9).astype(np.int64)
    rem = total - n.sum()
    if rem:
        frac = np.where(n < hi, x - n, -np.inf)
        n[np.argsort(-frac, kind="stable")[:rem]] += 1
    assert n.sum() == total and (n >= lo).all() and (n <= hi).all()
    return n


def pilot_stats(pilot, kappa):
    """Shrunken mean and std of the pilot values of each unit.

    `pilot` is [3, n_pos, m0] (none, nonmember, member). Each unit is shrunk toward its
    condition's mean over the text, with weight kappa."""
    m0 = pilot.shape[-1]
    mean = pilot.mean(-1)
    var = pilot.var(-1, ddof=1) if m0 > 1 else np.zeros_like(mean)
    cm, cv = mean.mean(-1, keepdims=True), var.mean(-1, keepdims=True)
    mean_s = (m0 * mean + kappa * cm) / (m0 + kappa)
    var_s = ((m0 - 1) * var + kappa * cv) / (m0 - 1 + kappa) if m0 + kappa > 1 else var
    return mean, mean_s, np.sqrt(np.maximum(var_s, 0.0))


def policy_weights(pilot, policy, kappa=2.0, gamma=1.0):
    """Allocation weights [3, n_pos] for 'variability' or 'influence' (variability + influence)."""
    mean, mean_s, sd_s = pilot_stats(pilot, kappa)
    if policy == "variability":
        return sd_s
    if policy == "influence":
        L = np.log(EPS + mean).sum(-1)  # plug-in L_c from the raw pilot means
        S = (L[1] - gamma * L[2]) / L[0]
        w = np.array([abs(S), 1.0, gamma])[:, None]
        return w * sd_s / (EPS + mean_s)
    raise ValueError(policy)
