"""Train and package the risk-scoring model served by the API.

Model   : logistic regression on the 11 encoded features (interpretable, calibrated, small).
Data    : full development cohort (Cleveland + Hungary, n=596).
Checks  : repeated 5-fold CV AUC (5 seeds) + external validation on Switzerland + VA.
Output  : models/risk_model.joblib, models/model_meta.json, MLflow run.
Run     : python -m scripts.train_model
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data.load import BOUNDS, TARGET, load_cohorts
from src.monitoring.tracking import log_run
from src.preprocessing.tabular import TabularEncoder
from src.utils import MODEL_DIR, get_logger, load_config, mean_std, save_json

log = get_logger("train")
VERSION = "1.0.0"


def main():
    cfg = load_config()
    dev, ext = load_cohorts(cfg)
    y = dev[TARGET].to_numpy()

    # internal validation: encoder refitted inside every fold (no leakage), 5 seeds x 5 folds
    aucs, briers = [], []
    for s in cfg["seeds"]:
        p = np.zeros(len(dev))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(dev, y):
            e = TabularEncoder().fit(dev.iloc[tr])
            m = LogisticRegression(max_iter=2000).fit(e.transform(dev.iloc[tr]), y[tr])
            p[te] = m.predict_proba(e.transform(dev.iloc[te]))[:, 1]
        aucs.append(roc_auc_score(y, p))
        briers.append(brier_score_loss(y, p))

    enc = TabularEncoder().fit(dev)
    clf = LogisticRegression(max_iter=2000).fit(enc.transform(dev), y)
    pe = clf.predict_proba(enc.transform(ext))[:, 1]
    ye = ext[TARGET].to_numpy()
    external = {"auc": float(roc_auc_score(ye, pe)), "brier": float(brier_score_loss(ye, pe)),
                "observed_prevalence": float(ye.mean()), "mean_predicted_risk": float(pe.mean()),
                "by_site": {s: {"n": int((ext.site == s).sum()),
                                "auc": float(roc_auc_score(ye[ext.site == s], pe[ext.site == s])),
                                "observed_prevalence": float(ye[ext.site == s].mean()),
                                "mean_predicted_risk": float(pe[ext.site == s].mean())}
                            for s in ext.site.unique()}}

    meta = {
        "model_version": VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algorithm": "LogisticRegression(C=1.0)",
        "training_data": "UCI Heart Disease, Cleveland + Hungarian sites (n=%d)" % len(dev),
        "features": enc.feature_names_,
        "coefficients": dict(zip(enc.feature_names_, np.round(clf.coef_[0], 4).tolist())),
        "intercept": float(clf.intercept_[0]),
        "internal_cv_auc": mean_std(aucs), "internal_cv_brier": mean_std(briers),
        "external_validation": external,
        "training_ranges": {c: [float(enc.min_[c]), float(enc.max_[c])] for c in enc.numeric},
        "plausible_bounds": BOUNDS,
        "training_female_share": float((dev["sex"] == 0).mean()),
        "risk_bands": {"low": [0.0, 0.3], "moderate": [0.3, 0.6], "high": [0.6, 1.0]},
    }
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"encoder": enc, "model": clf, "meta": meta}, MODEL_DIR / "risk_model.joblib")
    # reference sample for drift monitoring (the training population)
    dev.drop(columns=["site"]).to_csv(MODEL_DIR / "reference_population.csv", index=False)
    with open(MODEL_DIR / "model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    save_json({"internal_cv_auc": meta["internal_cv_auc"], "internal_cv_brier": meta["internal_cv_brier"],
               "external_validation": external, "coefficients": meta["coefficients"]}, "model_training.json")
    log_run("stage4-risk-model", f"logreg-v{VERSION}", {"C": 1.0, "n_train": len(dev), "version": VERSION},
            {"cv_auc_mean": meta["internal_cv_auc"]["mean"], "cv_auc_std": meta["internal_cv_auc"]["std"],
             "external_auc": external["auc"], "external_brier": external["brier"]},
            artifacts=[MODEL_DIR / "risk_model.joblib", MODEL_DIR / "model_meta.json"])
    log.info("CV AUC %s | external AUC %.3f", meta["internal_cv_auc"], external["auc"])


if __name__ == "__main__":
    main()
