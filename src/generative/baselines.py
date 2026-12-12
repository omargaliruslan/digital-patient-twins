"""Reference generators that bracket the privacy-utility space.

* copy        : release the training records themselves (max utility, zero privacy)
* noisy_copy  : training records + Gaussian noise (sigma in SD units) + random category flips
* marginals   : sample every column independently (keeps marginals, destroys all relations)
* collapsed   : resample only from ONE cluster of patients (a deliberately mode-collapsed
                generator, used to check that the mode-collapse test actually fires)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def copy_gen(train_df: pd.DataFrame, n, rng):
    return train_df.sample(n, replace=True, random_state=int(rng.integers(1e9))).reset_index(drop=True)


def marginals_gen(train_df: pd.DataFrame, n, rng):
    return pd.DataFrame({c: rng.choice(train_df[c].to_numpy(), n) for c in train_df.columns})


def noisy_copy_encoded(X_enc, blocks, n, sigma, rng):
    """Operate in encoded space; categorical level is resampled uniformly w.p. min(sigma/2, 0.9)."""
    idx = rng.integers(0, len(X_enc), n)
    X = X_enc[idx].copy()
    for _, s, e, k in blocks:
        if k == "num":
            X[:, s] += rng.normal(0, sigma, n)
        else:
            flip = rng.random(n) < min(sigma / 2, 0.9)
            new = rng.integers(0, e - s, flip.sum())
            X[flip, s:e] = 0
            X[np.where(flip)[0], s + new] = 1
    return X


def collapsed_gen(train_df: pd.DataFrame, labels, n, rng):
    biggest = pd.Series(labels).value_counts().idxmax()
    pool = train_df[np.asarray(labels) == biggest]
    return pool.sample(n, replace=True, random_state=int(rng.integers(1e9))).reset_index(drop=True)
