"""Population-change monitoring: PSI + Kolmogorov-Smirnov + missing-rate checks.

PSI rule of thumb (Siddiqi, 2006): < 0.10 stable, 0.10-0.25 moderate shift (warn), > 0.25 major shift (alert).
KS p-values are Bonferroni-corrected over numeric features. KS alone over-alerts on large
batches (tiny shifts become 'significant'), PSI alone ignores sample size - we require both
for an ALERT on numeric features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.data.load import CATEGORICAL, NUMERIC

EPS = 1e-4


def psi_numeric(ref, cur, bins=10) -> float:
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(cur) == 0 or len(ref) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, EPS, None), np.clip(q, EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def psi_categorical(ref, cur) -> float:
    ref, cur = pd.Series(ref).dropna(), pd.Series(cur).dropna()
    levels = sorted(set(ref.unique()) | set(cur.unique()))
    p = ref.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    q = cur.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    p, q = np.clip(p, EPS, None), np.clip(q, EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame, bins=10, warn=0.10, alert=0.25, alpha=0.01,
                features=None) -> pd.DataFrame:
    features = features or NUMERIC + CATEGORICAL
    n_num = sum(f in NUMERIC for f in features)
    rows = []
    for f in features:
        r = {"feature": f, "missing_ref": float(ref[f].isna().mean()), "missing_cur": float(cur[f].isna().mean())}
        if f in NUMERIC:
            r["psi"] = psi_numeric(ref[f], cur[f], bins)
            a, b = ref[f].dropna(), cur[f].dropna()
            if len(b) > 0:
                ks = stats.ks_2samp(a, b)
                r["ks_stat"], r["ks_p_bonf"] = float(ks.statistic), float(min(1.0, ks.pvalue * n_num))
            else:
                r["ks_stat"], r["ks_p_bonf"] = float("nan"), float("nan")
            ks_sig = r["ks_p_bonf"] < alpha
        else:
            r["psi"] = psi_categorical(ref[f], cur[f])
            r["ks_stat"], r["ks_p_bonf"] = float("nan"), float("nan")
            ks_sig = True  # categorical: PSI decides
        miss_jump = r["missing_cur"] - r["missing_ref"] > 0.2
        if miss_jump or (np.isnan(r["psi"]) and r["missing_cur"] > 0.5):
            r["status"] = "ALERT (missingness)"
        elif r["psi"] > alert and ks_sig:
            r["status"] = "ALERT"
        elif r["psi"] > warn:
            r["status"] = "WARN"
        else:
            r["status"] = "ok"
        rows.append(r)
    return pd.DataFrame(rows)


def summarize(table: pd.DataFrame) -> dict:
    return {"n_alert": int(table["status"].str.startswith("ALERT").sum()),
            "n_warn": int((table["status"] == "WARN").sum()),
            "max_psi": float(np.nanmax(table["psi"])) if table["psi"].notna().any() else float("nan"),
            "alerted_features": table.loc[table["status"].str.startswith("ALERT"), "feature"].tolist()}
