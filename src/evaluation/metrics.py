"""Fidelity, utility, mode-collapse and distance-based privacy metrics for synthetic tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors

from src.data.load import CATEGORICAL, NUMERIC, TARGET

OH_W = 1 / np.sqrt(2)


def distance_space(enc, df):
    """Encoded space used for all distance computations (one-hot down-weighted)."""
    X = enc.transform(df).copy()
    X[:, len(enc.numeric):] *= OH_W
    return X


# ----------------------------------------------------------------------------- fidelity
def marginal_fidelity(real: pd.DataFrame, syn: pd.DataFrame) -> dict:
    ks = {c: float(stats.ks_2samp(real[c].dropna(), syn[c].dropna()).statistic) for c in NUMERIC}
    tvd = {}
    for c in CATEGORICAL + [TARGET]:
        p = real[c].dropna().astype(int).value_counts(normalize=True)
        q = syn[c].dropna().astype(int).value_counts(normalize=True)
        idx = p.index.union(q.index)
        tvd[c] = float(0.5 * (p.reindex(idx, fill_value=0) - q.reindex(idx, fill_value=0)).abs().sum())
    return {"mean_ks": float(np.mean(list(ks.values()))), "mean_tvd": float(np.mean(list(tvd.values()))),
            "fidelity_score": float(1 - np.mean(list(ks.values()) + list(tvd.values()))),
            "ks": ks, "tvd": tvd}


def correlation_gap(real, syn) -> float:
    cols = NUMERIC + CATEGORICAL + [TARGET]
    a = real[cols].astype(float).corr("spearman").fillna(0).to_numpy()
    b = syn[cols].astype(float).corr("spearman").fillna(0).to_numpy()
    iu = np.triu_indices(len(cols), 1)
    return float(np.abs(a - b)[iu].mean())


def c2st_auc(X_real, X_syn, seed=0) -> float:
    """Classifier two-sample test: AUC of RF telling real from synthetic (0.5 = indistinguishable)."""
    rng = np.random.default_rng(seed)
    n = min(len(X_real), len(X_syn))
    A = X_real[rng.choice(len(X_real), n, replace=False)]
    B = X_syn[rng.choice(len(X_syn), n, replace=False)]
    X = np.vstack([A, B])
    y = np.r_[np.ones(n), np.zeros(n)]
    clf = RandomForestClassifier(200, min_samples_leaf=3, random_state=seed, n_jobs=-1)
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                          method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def prdc(X_real, X_syn, k=5) -> dict:
    """Precision / recall / coverage (Naeem et al., 2020). Low coverage/recall = mode dropping."""
    r_real = NearestNeighbors(n_neighbors=k + 1).fit(X_real).kneighbors(X_real)[0][:, -1]
    r_syn = NearestNeighbors(n_neighbors=k + 1).fit(X_syn).kneighbors(X_syn)[0][:, -1]
    d_sr = np.linalg.norm(X_syn[:, None] - X_real[None], axis=-1)  # syn x real
    precision = float((d_sr <= r_real[None]).any(1).mean())
    recall = float((d_sr.T <= r_syn[None]).any(1).mean())
    coverage = float((d_sr.min(0) <= r_real).mean())
    return {"precision": precision, "recall": recall, "coverage": coverage}


def mode_coverage(X_real, X_syn, k=6, seed=0) -> dict:
    """Concrete mode-collapse test: partition REAL data into k modes and check how
    synthetic mass is spread over them. Collapse => some modes get ~0 mass."""
    km = KMeans(k, n_init=10, random_state=seed).fit(X_real)
    p = np.bincount(km.labels_, minlength=k) / len(X_real)
    q = np.bincount(km.predict(X_syn), minlength=k) / len(X_syn)
    return {"real_share": p.round(3).tolist(), "syn_share": q.round(3).tolist(),
            "mode_tvd": float(0.5 * np.abs(p - q).sum()),
            "modes_missing": int((q < 0.25 * p).sum())}


# ----------------------------------------------------------------------------- utility
def make_clf(name, seed):
    if name == "logreg":
        return LogisticRegression(C=1.0, max_iter=2000)
    return RandomForestClassifier(300, min_samples_leaf=3, random_state=seed, n_jobs=-1)


def train_eval(enc_x, train_df, test_df, clf_name, seed) -> float:
    y = train_df[TARGET].to_numpy()
    if len(np.unique(y)) < 2:
        return 0.5
    clf = make_clf(clf_name, seed).fit(enc_x.transform(train_df), y)
    return float(roc_auc_score(test_df[TARGET], clf.predict_proba(enc_x.transform(test_df))[:, 1]))


# ----------------------------------------------------------------------------- privacy
def dcr(X_syn, X_members, X_nonmembers, seed=0) -> dict:
    """Distance to closest record. Holdout is size-matched to members.
    dcr_share = P(synthetic record is closer to a training record than to a holdout record);
    0.5 means the generator is no closer to its training data than to unseen patients."""
    rng = np.random.default_rng(seed)
    n = min(len(X_members), len(X_nonmembers))
    M = X_members[rng.choice(len(X_members), n, replace=False)]
    H = X_nonmembers[rng.choice(len(X_nonmembers), n, replace=False)]
    dm = NearestNeighbors(n_neighbors=1).fit(M).kneighbors(X_syn)[0][:, 0]
    dh = NearestNeighbors(n_neighbors=1).fit(H).kneighbors(X_syn)[0][:, 0]
    ties = np.isclose(dm, dh)
    share = float(((dm < dh) + 0.5 * ties).mean())
    return {"dcr_share": share, "median_dcr_train": float(np.median(dm)),
            "median_dcr_holdout": float(np.median(dh)), "exact_copy_frac": float((dm < 1e-6).mean())}


def tpr_at_fpr(y, s, fpr_target=0.1):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_target, fpr, tpr))


def mia_distance(X_syn, X_members, X_nonmembers, seed=0) -> dict:
    """Membership inference against a released synthetic dataset.

    Threat model: the attacker holds the synthetic table and a target patient's record,
    and guesses 'member' when the record has a very close synthetic neighbour.
    Score = - distance to nearest synthetic record. Members and non-members are size-matched,
    so random guessing gives AUC 0.5 and TPR@FPR10% = 0.10.
    """
    rng = np.random.default_rng(seed)
    n = min(len(X_members), len(X_nonmembers))
    M = X_members[rng.choice(len(X_members), n, replace=False)]
    H = X_nonmembers[rng.choice(len(X_nonmembers), n, replace=False)]
    nn = NearestNeighbors(n_neighbors=1).fit(X_syn)
    s = -np.r_[nn.kneighbors(M)[0][:, 0], nn.kneighbors(H)[0][:, 0]]
    s = s + rng.normal(0, 1e-9, len(s))  # break exact ties randomly
    y = np.r_[np.ones(n), np.zeros(n)]
    auc = roc_auc_score(y, s)
    return {"mia_auc": float(auc), "mia_advantage": float(2 * auc - 1),
            "mia_tpr_at_fpr10": tpr_at_fpr(y, s, 0.1)}
