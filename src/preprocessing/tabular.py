"""Mixed-type tabular encoder used by clustering, classifiers and generators.

Fitted on TRAIN data only. Numeric columns: median imputation + standardisation.
Categorical columns: mode imputation + one-hot over a FIXED category list taken
from the codebook (so synthetic data can never invent a category).
`decode` maps generator output back to valid records: argmax per one-hot block,
inverse scaling, clipping to the training range and rounding to recorded precision.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data.load import CATEGORICAL, CODEBOOK, NUMERIC, TARGET

TARGET_CATS = [0, 1]
INT_COLS = ["age", "trestbps", "chol", "thalach"]


@dataclass
class TabularEncoder:
    include_target: bool = False
    numeric: list = field(default_factory=lambda: list(NUMERIC))
    categorical: list = field(default_factory=lambda: list(CATEGORICAL))

    def _cats(self):
        cats = {c: sorted(CODEBOOK[c].keys()) for c in self.categorical}
        if self.include_target:
            cats[TARGET] = TARGET_CATS
        return cats

    def fit(self, df: pd.DataFrame) -> "TabularEncoder":
        num = df[self.numeric].astype(float)
        med = num.median()
        filled = num.fillna(med)
        # stored as plain floats so the pickled encoder has no pandas/pyarrow dependency
        self.medians_ = {c: float(v) for c, v in med.items()}
        self.mean_ = {c: float(v) for c, v in filled.mean().items()}
        self.std_ = {c: float(v) if v > 0 else 1.0 for c, v in filled.std(ddof=0).items()}
        self.min_ = {c: float(v) for c, v in filled.min().items()}
        self.max_ = {c: float(v) for c, v in filled.max().items()}
        self.cats_ = {c: [int(v) for v in lv] for c, lv in self._cats().items()}
        self.modes_ = {c: int(df[c].mode(dropna=True).iloc[0]) for c in self.cats_}
        # block layout for generators: list of (name, start, end, kind)
        blocks, pos = [], 0
        for c in self.numeric:
            blocks.append((c, pos, pos + 1, "num"))
            pos += 1
        for c, levels in self.cats_.items():
            blocks.append((c, pos, pos + len(levels), "cat"))
            pos += len(levels)
        self.blocks_ = blocks
        self.dim_ = pos
        self.feature_names_ = [str(c) for c in self.numeric] + [f"{c}={v}" for c, lv in self.cats_.items() for v in lv]
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        num = df[self.numeric].astype(float).fillna(self.medians_)
        parts = [((num - pd.Series(self.mean_)) / pd.Series(self.std_)).to_numpy()]
        for c, levels in self.cats_.items():
            col = df[c].astype("float").fillna(self.modes_[c]).to_numpy()
            oh = (col[:, None] == np.asarray(levels, dtype=float)[None, :]).astype(float)
            # unseen level -> mode (keeps rows valid instead of all-zero)
            bad = oh.sum(1) == 0
            if bad.any():
                oh[bad, levels.index(self.modes_[c])] = 1.0
            parts.append(oh)
        return np.hstack(parts).astype(np.float32)

    def fit_transform(self, df):
        return self.fit(df).transform(df)

    def decode(self, X: np.ndarray, rng: np.random.Generator | None = None) -> pd.DataFrame:
        """Generator output -> valid patient records.

        If `rng` is given, categorical blocks are sampled from softmax probabilities,
        otherwise argmax is used.
        """
        out = {}
        for name, s, e, kind in self.blocks_:
            block = X[:, s:e]
            if kind == "num":
                v = block[:, 0] * self.std_[name] + self.mean_[name]
                v = np.clip(v, self.min_[name], self.max_[name])
                v = np.round(v) if name in INT_COLS else np.round(v, 1)
                out[name] = v
            else:
                levels = self.cats_[name]
                if rng is None:
                    idx = block.argmax(1)
                else:
                    p = np.exp(block - block.max(1, keepdims=True))
                    p /= p.sum(1, keepdims=True)
                    idx = np.array([rng.choice(len(levels), p=pi) for pi in p])
                out[name] = np.asarray(levels)[idx]
        df = pd.DataFrame(out)
        for c in self.cats_:
            df[c] = df[c].astype(int)
        return df


def validate_records(df: pd.DataFrame, enc: TabularEncoder) -> dict:
    """Constraint checks for generated data. Returns fraction of valid rows per rule."""
    from src.data.load import BOUNDS

    res = {}
    for c, (lo, hi) in BOUNDS.items():
        res[f"{c}_in_bounds"] = float(df[c].between(lo, hi).mean())
    for c, levels in enc.cats_.items():
        res[f"{c}_valid_level"] = float(df[c].isin(levels).mean())
    res["no_nan"] = float((~df.isna().any(axis=1)).mean())
    res["all_rules"] = float(min(res.values()))
    return res
