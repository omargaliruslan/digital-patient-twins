"""Unit tests for data loading, encoding, drift and privacy metrics (no torch needed)."""
import numpy as np
import pandas as pd
import pytest

from src.data.load import SHA256, SITES, clean, load_raw, sha256
from src.evaluation.metrics import dcr, mia_distance
from src.fairness.metrics import fairness_gaps
from src.monitoring.drift import drift_table, psi_categorical, psi_numeric
from src.preprocessing.tabular import TabularEncoder, validate_records
from src.utils import ROOT


@pytest.fixture(scope="module")
def dev():
    return clean(load_raw(["cleveland", "hungarian"]))


def test_raw_files_match_uci_checksums():
    for s in SITES:
        assert sha256(ROOT / "data" / "raw" / f"processed.{s}.data") == SHA256[s]


def test_cohort_shapes(dev):
    assert len(clean(load_raw())) == 920
    assert len(dev) == 597 and set(dev["disease"].unique()) == {0, 1}
    assert dev["chol"].min() > 0  # zero coded as missing


def test_encode_decode_roundtrip_is_valid(dev):
    enc = TabularEncoder(include_target=True).fit(dev)
    X = enc.transform(dev)
    assert X.shape == (len(dev), enc.dim_) and not np.isnan(X).any()
    back = enc.decode(X)
    assert validate_records(back, enc)["all_rules"] == 1.0
    assert (back["sex"] == dev["sex"].fillna(1).astype(int)).all()
    assert np.allclose(back["age"], dev["age"])


def test_decode_random_noise_still_valid(dev):
    enc = TabularEncoder(include_target=True).fit(dev)
    noise = np.random.default_rng(0).normal(0, 5, (200, enc.dim_)).astype(np.float32)
    assert validate_records(enc.decode(noise), enc)["all_rules"] == 1.0


def test_psi_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)
    assert psi_numeric(a, b) < 0.02
    assert psi_numeric(a, b + 1.0) > 0.25
    assert psi_categorical([0] * 50 + [1] * 50, [0] * 90 + [1] * 10) > 0.25


def test_drift_table_flags_shifted_feature(dev):
    cur = dev.copy()
    cur["age"] = cur["age"] + 10
    t = drift_table(dev, cur).set_index("feature")
    assert t.loc["age", "status"] == "ALERT"
    assert t.loc["sex", "status"] == "ok"


def test_privacy_metrics_detect_copying():
    rng = np.random.default_rng(0)
    members, holdout = rng.normal(size=(200, 5)), rng.normal(size=(200, 5))
    assert dcr(members.copy(), members, holdout)["exact_copy_frac"] == 1.0
    assert mia_distance(members.copy(), members, holdout)["mia_auc"] > 0.95
    fresh = rng.normal(size=(200, 5))
    assert abs(mia_distance(fresh, members, holdout)["mia_auc"] - 0.5) < 0.1


def test_fairness_gaps_simple_case():
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    p = np.array([0.9, 0.9, 0.1, 0.1, 0.9, 0.1, 0.1, 0.1])
    g = np.array(["a"] * 4 + ["b"] * 4)
    r = fairness_gaps(y, p, g)
    assert r["equal_opportunity_gap"] == pytest.approx(0.5)
    assert r["demographic_parity_gap"] == pytest.approx(0.25)


def test_encoder_maps_unseen_level_to_mode(dev):
    enc = TabularEncoder().fit(dev)
    row = dev.iloc[:1].copy()
    row["cp"] = pd.array([9], dtype="Int64")
    X = enc.transform(row)
    s, e = next((s, e) for n, s, e, _ in enc.blocks_ if n == "cp")
    assert X[0, s:e].sum() == 1.0
