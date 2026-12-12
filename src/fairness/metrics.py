"""Group fairness metrics with bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def group_rates(y, p, thr=0.5) -> dict:
    yhat = (p >= thr).astype(int)
    pos, neg = y == 1, y == 0
    return {
        "n": int(len(y)), "prevalence": float(y.mean()),
        "tpr": float(yhat[pos].mean()) if pos.any() else np.nan,
        "fpr": float(yhat[neg].mean()) if neg.any() else np.nan,
        "selection_rate": float(yhat.mean()),
        "accuracy": float((yhat == y).mean()),
        "auc": float(roc_auc_score(y, p)) if pos.any() and neg.any() else np.nan,
    }


def fairness_gaps(y, p, groups, thr=0.5) -> dict:
    """Max-min gaps across groups.
    * equal_opportunity_gap : TPR gap  (missed disease is the main clinical harm)
    * equalized_odds_gap    : max(TPR gap, FPR gap)
    * demographic_parity_gap: gap in share flagged high-risk
    * auc_gap               : ranking quality gap
    `thr` may be a scalar or a dict {group: threshold}.
    """
    rates = {}
    for g in pd.unique(groups):
        m = groups == g
        t = thr[g] if isinstance(thr, dict) else thr
        rates[g] = group_rates(y[m], p[m], t)
    R = pd.DataFrame(rates).T

    def gap(c):
        return float(R[c].max() - R[c].min())

    return {"equal_opportunity_gap": gap("tpr"),
            "equalized_odds_gap": max(gap("tpr"), gap("fpr")),
            "demographic_parity_gap": gap("selection_rate"),
            "auc_gap": gap("auc"), "per_group": rates}


def bootstrap_gaps(y, p, groups, thr=0.5, n_boot=1000, seed=0, ci=0.95) -> dict:
    """Percentile bootstrap over patients (resampled within each group to keep group sizes)."""
    rng = np.random.default_rng(seed)
    point = fairness_gaps(y, p, groups, thr)
    idx_by_g = {g: np.where(groups == g)[0] for g in pd.unique(groups)}
    keys = ["equal_opportunity_gap", "equalized_odds_gap", "demographic_parity_gap", "auc_gap"]
    draws = {k: [] for k in keys}
    per_group_draws = {g: {"tpr": [], "fpr": [], "auc": []} for g in idx_by_g}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in idx_by_g.values()])
        r = fairness_gaps(y[idx], p[idx], groups[idx], thr)
        for k in keys:
            draws[k].append(r[k])
        for g, v in r["per_group"].items():
            for m in per_group_draws[g]:
                per_group_draws[g][m].append(v[m])
    a = (1 - ci) / 2
    out = {k: {"point": point[k], "lo": float(np.nanquantile(draws[k], a)),
               "hi": float(np.nanquantile(draws[k], 1 - a))} for k in keys}
    out["per_group"] = {g: {**point["per_group"][g],
                            **{f"{m}_ci": [float(np.nanquantile(v, a)), float(np.nanquantile(v, 1 - a))]
                               for m, v in d.items()}}
                        for g, d in per_group_draws.items()}
    return out
