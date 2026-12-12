"""Membership inference against a trained classifier (loss-threshold attack, Yeom et al., 2018).

Threat model: black-box access to the model's predicted probability for a known patient
record with its true label. The attacker flags 'member' when the model is unusually
confident on the true label (low loss). Members/non-members are size-matched, so
random guessing = AUC 0.5, TPR@FPR10% = 0.10.
The attack on the *synthetic dataset* itself (nearest-neighbour distance) is in
src/evaluation/metrics.py::mia_distance.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from src.evaluation.metrics import tpr_at_fpr


def loss_attack(p_members, y_members, p_non, y_non, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    n = min(len(p_members), len(p_non))
    im = rng.choice(len(p_members), n, replace=False)
    ih = rng.choice(len(p_non), n, replace=False)
    eps = 1e-6

    def neg_loss(p, y):
        p = np.clip(p, eps, 1 - eps)
        return y * np.log(p) + (1 - y) * np.log(1 - p)

    s = np.r_[neg_loss(p_members[im], y_members[im]), neg_loss(p_non[ih], y_non[ih])]
    s = s + rng.normal(0, 1e-9, len(s))
    y = np.r_[np.ones(n), np.zeros(n)]
    auc = roc_auc_score(y, s)
    return {"mia_auc": float(auc), "mia_advantage": float(2 * auc - 1), "mia_tpr_at_fpr10": tpr_at_fpr(y, s, 0.1)}
