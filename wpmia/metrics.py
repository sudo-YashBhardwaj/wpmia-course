"""AUROC, TPR@FPR as the author code computes it, and paired document-level bootstrap."""

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def auroc(score, label):
    if len(np.unique(label)) != 2:
        raise ValueError("AUROC needs both members and non-members")
    return float(roc_auc_score(label, score))


def tpr_at(score, label, fpr_max=0.05):
    """simmia.utils.eval: TPR at the last ROC point with FPR < fpr_max."""
    fpr, tpr, _ = roc_curve(label, score)
    return float(tpr[np.where(fpr < fpr_max)[0][-1]])


def bootstrap_index(groups, n_boot=2000, seed=0):
    """Resample whole groups (WikiMIA (non-member, member) pairs) with replacement."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        yield np.concatenate([members[g] for g in pick])


def paired_ci(scores, label, groups, metric=auroc, n_boot=2000, seed=0):
    """Point values and 95% CIs for each score and for differences vs. scores[0]
    (same resamples for all, so differences are paired)."""
    names = list(scores)
    point = {k: metric(scores[k], label) for k in names}
    boots = {k: [] for k in names}
    for idx in bootstrap_index(groups, n_boot, seed):
        for k in names:
            boots[k].append(metric(scores[k][idx], label[idx]))
    boots = {k: np.array(v) for k, v in boots.items()}
    out = {}
    for k in names:
        d = boots[k] - boots[names[0]]
        out[k] = {"value": point[k], "lo": float(np.percentile(boots[k], 2.5)), "hi": float(np.percentile(boots[k], 97.5)),
                  "delta": point[k] - point[names[0]], "delta_lo": float(np.percentile(d, 2.5)),
                  "delta_hi": float(np.percentile(d, 97.5))}
    return out
