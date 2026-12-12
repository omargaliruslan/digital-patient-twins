"""Stage 4 - drift simulation with PSI and KS, written to reports/drift_report.md.

Reference population = the development cohort the deployed model was trained on.
Scenarios
  0 control            : unseen dev patients (no drift) -> false-alarm check, 5 seeds
  1 new hospital (real): Switzerland and VA Long Beach (older, ~95% male, different coding of missing values)
  2 ageing population  : +8 years on every patient
  3 unit error         : 30% of cholesterol values sent in mmol/L instead of mg/dl
  4 gradual change     : 12 monthly batches drifting from Cleveland/Hungary towards VA
Run:  python -m scripts.run_stage4  (needs models/risk_model.joblib)
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.data.load import TARGET, load_cohorts
from src.monitoring.drift import drift_table, summarize
from src.plotting import PALETTE, plt, save
from src.utils import MODEL_DIR, ROOT, get_logger, load_config, save_json

log = get_logger("stage4")


def _perf(bundle, df):
    p = bundle["model"].predict_proba(bundle["encoder"].transform(df))[:, 1]
    y = df[TARGET].to_numpy()
    return {"auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
            "observed_prevalence": float(y.mean()), "mean_predicted": float(p.mean())}


def run(cfg=None):
    cfg = cfg or load_config()
    mc = cfg["monitoring"]
    kw = dict(bins=mc["psi_bins"], warn=mc["psi_warn"], alert=mc["psi_alert"], alpha=mc["ks_alpha"])
    dev, ext = load_cohorts(cfg)
    bundle = joblib.load(MODEL_DIR / "risk_model.joblib")
    res, tables = {}, {}

    # 0 control: reference = train split, current = held-out split (5 seeds)
    ctrl = []
    for s in cfg["seeds"]:
        a, b = train_test_split(dev, test_size=cfg["test_size"], stratify=dev[TARGET], random_state=s)
        ctrl.append(summarize(drift_table(a, b, **kw)))
    res["control"] = {"false_alerts_per_run": [c["n_alert"] for c in ctrl],
                      "warns_per_run": [c["n_warn"] for c in ctrl], "max_psi": [c["max_psi"] for c in ctrl]}

    # 1 new hospitals
    for site in ["switzerland", "va"]:
        cur = ext[ext["site"] == site]
        t = drift_table(dev, cur, **kw)
        tables[f"new hospital: {site}"] = t
        res[f"new hospital: {site}"] = {**summarize(t), "performance": _perf(bundle, cur)}
    res["development (reference)"] = {"performance_in_sample": _perf(bundle, dev)}

    # 2 ageing, 3 unit error (on unseen dev patients of seed 0)
    _, held = train_test_split(dev, test_size=cfg["test_size"], stratify=dev[TARGET], random_state=cfg["seeds"][0])
    aged = held.copy()
    aged["age"] = aged["age"] + 8
    t = drift_table(dev, aged, **kw)
    tables["ageing +8 years"] = t
    res["ageing +8 years"] = summarize(t)

    unit = held.copy()
    rng = np.random.default_rng(0)
    m = rng.random(len(unit)) < 0.3
    unit.loc[m, "chol"] = (unit.loc[m, "chol"] / 38.67).round(1)
    t = drift_table(dev, unit, **kw)
    tables["cholesterol in mmol/L (30%)"] = t
    res["cholesterol in mmol/L (30%)"] = {**summarize(t), "rows_rejected_by_api_validation_frac":
                                          float((unit["chol"] < 80).mean())}

    # 4 gradual drift towards VA
    va = ext[ext["site"] == "va"]
    months = []
    for mth in range(12):
        w = mth / 11
        n_va = int(round(60 * w))
        batch = pd.concat([dev.sample(60 - n_va, random_state=100 + mth),
                           va.sample(n_va, random_state=200 + mth, replace=n_va > len(va))])
        t = drift_table(dev, batch, **kw)
        su = summarize(t)
        months.append({"month": mth + 1, "va_share": w, **{k: su[k] for k in ["n_alert", "n_warn", "max_psi"]},
                       "psi_age": float(t.set_index("feature").loc["age", "psi"]),
                       "psi_sex": float(t.set_index("feature").loc["sex", "psi"]),
                       **_perf(bundle, batch)})
    res["gradual"] = months
    first_alert = next((r["month"] for r in months if r["n_alert"] > 0), None)
    res["gradual_first_alert_month"] = first_alert

    _figures(tables, months)
    _write_report(res, tables, cfg)
    save_json(res, "stage4_drift.json")
    log.info("Stage 4 drift done; first alert month %s", first_alert)
    return res


def _figures(tables, months):
    names = list(tables)
    feats = tables[names[0]]["feature"].tolist()
    M = np.array([[tables[n].set_index("feature").loc[f, "psi"] for f in feats] for n in names])
    fig, ax = plt.subplots(figsize=(9, 2.8))
    im = ax.imshow(np.nan_to_num(np.minimum(M, 2), nan=2), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(feats)), feats, rotation=30)
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(feats)):
            st = tables[names[i]].set_index("feature").loc[feats[j], "status"]
            v = M[i, j]
            txt = "miss" if (np.isnan(v) or "missing" in st) else f"{v:.2f}"
            ax.text(j, i, txt + ("*" if st.startswith("ALERT") else ""), ha="center", va="center", fontsize=7,
                    color="white" if (np.isnan(v) or v > 0.6) else "#191919")
    fig.colorbar(im, ax=ax, shrink=0.8, label="PSI (capped at 1)")
    ax.set_title("PSI per feature and scenario (* = ALERT: PSI>0.25 and KS significant, or missingness jump)")
    save(fig, "s4_psi_heatmap.png")

    d = pd.DataFrame(months)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    axes[0].plot(d["month"], d["max_psi"], marker="o", ms=5, color=PALETTE[0], label="max PSI over features")
    axes[0].axhline(0.25, color=PALETTE[7], ls="--", lw=1.2, label="alert 0.25")
    axes[0].axhline(0.10, color=PALETTE[3], ls=":", lw=1.2, label="warn 0.10")
    axes[0].set_xlabel("month (share of VA-like patients rises 0% -> 100%)")
    axes[0].set_title("Gradual population change: input drift")
    axes[0].legend(fontsize=7)
    axes[1].plot(d["month"], d["auc"], marker="o", ms=5, color=PALETTE[1], label="AUC (needs labels)")
    axes[1].plot(d["month"], d["observed_prevalence"], marker="s", ms=4, color=PALETTE[2], label="observed prevalence")
    axes[1].plot(d["month"], d["mean_predicted"], marker="^", ms=4, color=PALETTE[6], label="mean predicted risk")
    axes[1].set_xlabel("month")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("What the model does meanwhile")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "s4_gradual_drift.png")


def _write_report(res, tables, cfg):
    mc = cfg["monitoring"]
    L = ["# Drift monitoring report", "",
         "_Generated by `python -m scripts.run_stage4` - every number below comes from `results/stage4_drift.json`._", "",
         f"Rules: PSI < {mc['psi_warn']} ok, {mc['psi_warn']}-{mc['psi_alert']} WARN, > {mc['psi_alert']} ALERT "
         f"(numeric features additionally need a Bonferroni-corrected KS p < {mc['ks_alpha']}); a jump of more than "
         "20 percentage points in missing values is an ALERT on its own.", "",
         "## 0. Control (no drift)", "",
         f"Unseen patients from the same hospitals, 5 seeds: ALERTs per run = {res['control']['false_alerts_per_run']}, "
         f"WARNs per run = {res['control']['warns_per_run']}, max PSI = "
         f"{', '.join(f'{v:.3f}' for v in res['control']['max_psi'])}.", ""]
    for name, t in tables.items():
        L += [f"## {name}", ""]
        r = res[name]
        if "performance" in r:
            p = r["performance"]
            L += [f"Model on this population: AUC **{p['auc']:.3f}**, observed prevalence {p['observed_prevalence']:.2f}, "
                  f"mean predicted risk {p['mean_predicted']:.2f}.", ""]
        if "rows_rejected_by_api_validation_frac" in r:
            L += [f"The API's input validation (cholesterol >= 80 mg/dl) would reject "
                  f"{100 * r['rows_rejected_by_api_validation_frac']:.0f}% of these requests outright - validation is "
                  "the first monitoring layer.", ""]
        tt = t.copy()
        L += ["| feature | PSI | KS stat | KS p (Bonf.) | missing ref -> cur | status |", "|---|---|---|---|---|---|"]
        for _, x in tt.iterrows():
            L.append(f"| {x.feature} | {x.psi:.3f} | {'' if np.isnan(x.ks_stat) else f'{x.ks_stat:.3f}'} | "
                     f"{'' if np.isnan(x.ks_p_bonf) else f'{x.ks_p_bonf:.2g}'} | {100*x.missing_ref:.0f}% -> "
                     f"{100*x.missing_cur:.0f}% | {x.status} |")
        L.append("")
    L += ["## 4. Gradual change towards a VA-like population", "",
          "| month | VA share | ALERTs | max PSI | AUC | observed prev. | mean predicted |", "|---|---|---|---|---|---|---|"]
    for r in res["gradual"]:
        L.append(f"| {r['month']} | {r['va_share']:.2f} | {r['n_alert']} | {r['max_psi']:.3f} | {r['auc']:.3f} | "
                 f"{r['observed_prevalence']:.2f} | {r['mean_predicted']:.2f} |")
    L += ["", f"First month with an ALERT: **{res['gradual_first_alert_month']}**.", "",
          "## Interpretation", "",
          "* PSI/KS detect **data (covariate) drift** without labels. They cannot tell whether the relation between "
          "features and disease changed (**concept drift**); that needs outcome labels, e.g. later angiography results.",
          "* The VA cohort shows both: inputs shift (age, sex, missing values) *and* prevalence jumps, so the model's "
          "mean predicted risk under-estimates the observed rate - a calibration failure that an input monitor alone "
          "would not quantify.",
          "* Action on ALERT follows the rollback plan in `docs/rollback_plan.md`: check data pipeline first "
          "(units, missing-value codes), then label a sample, then decide between recalibration, retraining or rollback.",
          ""]
    (ROOT / "reports" / "drift_report.md").write_text("\n".join(L), encoding="utf-8")
