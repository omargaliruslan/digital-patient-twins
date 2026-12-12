"""Download, verify and load the UCI Heart Disease data (4 sites, 920 patients).

Source  : UCI Machine Learning Repository, dataset id 45, DOI 10.24432/C52P4X
Creators: A. Janosi, W. Steinbrunn, M. Pfisterer, R. Detrano (1988)
License : CC BY 4.0  -> redistribution with attribution is allowed, so the four
          small "processed.*.data" files are committed under data/raw/.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import ROOT

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]
SITES = ["cleveland", "hungarian", "switzerland", "va"]

# SHA-256 of the canonical UCI files (verified against the official archive layout;
# the same bytes appear in ~70-95 independent public copies on GitHub).
SHA256 = {
    "cleveland": "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8",
    "hungarian": "d1ad108f785768cd3d7e82dc522e6f5a61eea93cccfb3a46ee8076f73fc3d796",
    "switzerland": "834a405ccf5b66ab4056bb77794adc8df0b7125186454c0a1d002d33c6c3b314",
    "va": "e7c93d8d0d2acdadfa4c5e8de768e2191e7f618b952e29623f1f0d5949ff6b8f",
}
UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.{site}.data"

NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope"]
TARGET = "disease"

# Human-readable codebook (from heart-disease.names)
CODEBOOK = {
    "sex": {0: "female", 1: "male"},
    "cp": {1: "typical angina", 2: "atypical angina", 3: "non-anginal pain", 4: "asymptomatic"},
    "fbs": {0: "fasting sugar <=120", 1: "fasting sugar >120"},
    "restecg": {0: "normal ECG", 1: "ST-T abnormality", 2: "LV hypertrophy"},
    "exang": {0: "no exercise angina", 1: "exercise angina"},
    "slope": {0: "slope unknown", 1: "upsloping", 2: "flat", 3: "downsloping"},
}

# Physiologically plausible bounds used for validation of synthetic data and API input
BOUNDS = {
    "age": (18, 100), "trestbps": (70, 250), "chol": (80, 650),
    "thalach": (50, 230), "oldpeak": (-3.0, 7.0),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(raw_dir: Path | None = None, force: bool = False) -> None:
    """Fetch the four files from UCI if they are missing; verify checksums."""
    raw_dir = Path(raw_dir or ROOT / "data" / "raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    for site in SITES:
        p = raw_dir / f"processed.{site}.data"
        if force or not p.exists():
            urllib.request.urlretrieve(UCI_URL.format(site=site), p)
        got = sha256(p)
        if got != SHA256[site]:
            raise ValueError(f"Checksum mismatch for {p}: {got}")


def load_raw(sites=None, raw_dir: Path | None = None) -> pd.DataFrame:
    raw_dir = Path(raw_dir or ROOT / "data" / "raw")
    sites = sites or SITES
    frames = []
    for site in sites:
        d = pd.read_csv(raw_dir / f"processed.{site}.data", header=None, names=COLUMNS, na_values="?")
        d["site"] = site
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Domain cleaning. Returns modelling columns + target + site.

    * A recorded cholesterol or blood pressure of 0 is physiologically impossible:
      it is a missing-value code (all Swiss cholesterol values are 0).
    * `ca` and `thal` are dropped: >50% missing outside Cleveland.
    * Missing `slope` becomes its own category 0 ('unknown').
    * Target: angiographic narrowing >50% in any vessel (num > 0).
    """
    d = df.copy()
    d.loc[d["chol"] == 0, "chol"] = np.nan
    d.loc[d["trestbps"] == 0, "trestbps"] = np.nan
    d["slope"] = d["slope"].fillna(0)
    d[TARGET] = (d["num"] > 0).astype(int)
    keep = NUMERIC + CATEGORICAL + [TARGET, "site"]
    d = d[keep]
    for c in CATEGORICAL:
        d[c] = d[c].astype("Int64")
    return d


def load_cohorts(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Development cohort (Cleveland+Hungary) and external cohort (Switzerland+VA)."""
    dev = clean(load_raw(cfg["data"]["dev_sites"]))
    ext = clean(load_raw(cfg["data"]["external_sites"]))
    # exact duplicate rows: keep first (1 in Hungary)
    dev = dev.drop_duplicates().reset_index(drop=True)
    ext = ext.drop_duplicates().reset_index(drop=True)
    return dev, ext
