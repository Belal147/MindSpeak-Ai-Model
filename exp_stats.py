"""Small statistics helpers shared by the December experiments (no pipeline code here).

* binom_p: one-sided exact binomial test of k correct out of n against chance 1/k_classes.
* p05_threshold: smallest accuracy (%) that is significant at p < 0.05 for n trials.
* mcnemar_p: exact two-sided McNemar test on paired per-trial correctness (same test trials).
* wilcoxon_p: two-sided Wilcoxon signed-rank across subjects (paired accuracies).
* holm: Holm-Bonferroni rejections for a list of p-values.
"""
from __future__ import annotations

import numpy as np


def binom_p(correct, n, chance):
    from scipy.stats import binom
    return float(binom.sf(int(correct) - 1, int(n), chance))


def p05_threshold(n, chance, alpha=0.05):
    from scipy.stats import binom
    return next(k for k in range(n + 1) if binom.sf(k - 1, n, chance) < alpha) / n * 100


def mcnemar_p(correct_a, correct_b):
    """Exact McNemar: binomial test on discordant pairs. Returns (p, a_only, b_only)."""
    from scipy.stats import binomtest
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    if a.shape != b.shape:
        raise ValueError("Paired arrays must have the same shape.")
    a_only, b_only = int(np.sum(a & ~b)), int(np.sum(~a & b))
    if a_only + b_only == 0:
        return 1.0, 0, 0
    return float(binomtest(a_only, a_only + b_only, 0.5).pvalue), a_only, b_only


def wilcoxon_p(a, b):
    from scipy.stats import wilcoxon
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) < 2 or np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def holm(pvalues, alpha=0.05):
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    reject = np.zeros(len(p), bool)
    for rank, i in enumerate(order):
        if p[i] <= alpha / (len(p) - rank):
            reject[i] = True
        else:
            break
    return reject


def subject_summary(correct, chance):
    """Accuracy %, n, one-sided binomial p against chance."""
    c = np.asarray(correct, bool)
    return {"accuracy_percent": float(c.mean() * 100), "n": int(c.size),
            "p_vs_chance": binom_p(int(c.sum()), int(c.size), chance)}


def group_summary(rows, key, chance):
    """rows: list of dicts with rows[i][key] = subject_summary(...). Mean, SD, significant counts."""
    acc = np.array([r[key]["accuracy_percent"] for r in rows])
    p = np.array([r[key]["p_vs_chance"] for r in rows])
    return {"mean_percent": float(acc.mean()), "sd_percent": float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
            "chance_percent": chance * 100, "significant_p05": int(np.sum(p < 0.05)),
            "significant_holm": int(holm(p).sum()), "subjects": len(acc)}
