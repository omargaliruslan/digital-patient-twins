"""Stage 3 - fairness by sex / age band / sex x age, proxy features, mitigation, and privacy attacks.

All fairness numbers use out-of-fold (5-fold CV) predictions on the full development
cohort (n=596), repeated for 5 seeds. 95% CIs: 1000-sample percentile bootstrap (seed 0).
Run:  python -m scripts.run_stage3   (needs results/stage2_runs.csv for the privacy-utility frontier)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src.data.load import CATEGORICAL, NUMERIC, TARGET, load_cohorts
from src.fairness.metrics import bootstrap_gaps, fairness_gaps
from src.generative.vae import train_vae
from src.monitoring.tracking import log_run
from src.plotting import PALETTE, plt, save
from src.preprocessing.tabular import TabularEncoder
from src.privacy.mia import loss_attack
from src.utils import RES_DIR, get_logger, load_config, mean_std, save_json, set_seed

log = get_logger("stage3")
torch.set_num_threads(2)


def add_groups(df, age_thr):
    d = df.copy()
    d["g_sex"] = np.where(d["sex"] == 1, "male", "female")
    d["g_age"] = np.where(d["age"] >= age_thr, f">={age_thr}", f"<{age_thr}")
    d["g_sex_age"] = d["g_sex"] + " " + d["g_age"]
    return d


def _vae_synthetic(tr, seed, s2):
    enc = TabularEncoder(include_target=True).fit(tr)
    fit, val = train_test_split(tr, test_size=0.15, stratify=tr[TARGET], random_state=seed)
    vae, _ = train_vae(enc.transform(fit), enc.transform(val), enc.blocks_, beta=s2["default_beta"],
                       latent=s2["latent_dim"], hidden=s2["hidden"], epochs=s2["vae_epochs"], lr=s2["vae_lr"],
                       batch_size=s2["batch_size"], seed=seed)
    g = torch.Generator().manual_seed(seed)
    return enc.decode(vae.sample(len(tr), g).numpy(), rng=np.random.default_rng(seed))


def oof(dev, seed, train_on="real", drop_sex=False, reweigh=False, s2=None):
    """Out-of-fold probabilities for every development patient."""
    p = np.zeros(len(dev))
    for k, (tr_i, te_i) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(dev, dev[TARGET])):
        tr, te = dev.iloc[tr_i], dev.iloc[te_i]
        if train_on == "vae":
            tr = _vae_synthetic(tr, seed * 10 + k, s2)
        cats = [c for c in CATEGORICAL if not (drop_sex and c == "sex")]
        enc = TabularEncoder(categorical=cats).fit(tr)
        w = None
        if reweigh:  # Kamiran & Calders (2012): make sex and outcome independent in the training data
            gs, ys = tr["sex"].to_numpy(), tr[TARGET].to_numpy()
            w = np.array([(gs == g).mean() * (ys == y).mean() / ((gs == g) & (ys == y)).mean()
                          for g, y in zip(gs, ys)])
        clf = LogisticRegression(max_iter=2000).fit(enc.transform(tr), tr[TARGET], sample_weight=w)
        p[te_i] = clf.predict_proba(enc.transform(te))[:, 1]
    return p


# ----------------------------------------------------------------------------- mitigation
def threshold_tradeoff(y, p, g, seed, alphas):
    """Group-specific thresholds, cross-fitted on two halves (thresholds never chosen on the
    patients they are evaluated on). alpha=0 -> single threshold 0.5; alpha=1 -> thresholds
    that equalise TPR across sexes at the overall TPR."""
    rng = np.random.default_rng(seed)
    half = rng.random(len(y)) < 0.5
    out = []
    for a in alphas:
        accs, eos, dps = [], [], []
        for A, Bm in [(half, ~half), (~half, half)]:
            target = (p[A & (y == 1)] >= 0.5).mean()
            thr = {}
            for grp in np.unique(g):
                pos = np.sort(p[A & (y == 1) & (g == grp)])
                t_star = np.quantile(pos, 1 - target) if len(pos) else 0.5
                thr[grp] = 0.5 + a * (t_star - 0.5)
            r = fairness_gaps(y[Bm], p[Bm], g[Bm], thr)
            yhat = np.array([p_ >= thr[g_] for p_, g_ in zip(p[Bm], g[Bm])])
            accs.append((yhat == y[Bm]).mean())
            eos.append(r["equal_opportunity_gap"])
            dps.append(r["demographic_parity_gap"])
        out.append({"alpha": a, "accuracy": np.mean(accs), "eo_gap": np.mean(eos), "dp_gap": np.mean(dps)})
    return out


# ----------------------------------------------------------------------------- proxies
def proxy_analysis(dev, seed):
    res = {}
    for attr, label in [("sex", (dev["sex"] == 1).astype(int)), ("age_band", (dev["age"] >= 55).astype(int))]:
        drop_num = ["age"] if attr == "age_band" else []
        cats = [c for c in CATEGORICAL if c != "sex"] if attr == "sex" else CATEGORICAL
        nums = [c for c in NUMERIC if c not in drop_num]
        enc = TabularEncoder(numeric=nums, categorical=cats).fit(dev)
        X = enc.transform(dev)
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        aucs = {}
        for name, clf in [("logreg", LogisticRegression(max_iter=2000)),
                          ("rf", RandomForestClassifier(300, min_samples_leaf=3, random_state=seed, n_jobs=-1))]:
            pp = cross_val_predict(clf, X, label, cv=cv, method="predict_proba")[:, 1]
            aucs[name] = float(roc_auc_score(label, pp))
        # single-feature strength: univariate AUC (direction-free) of each original column
        uni = {}
        for c in nums + cats:
            v = dev[c].astype(float).fillna(dev[c].astype(float).median())
            a = roc_auc_score(label, v)
            uni[c] = float(max(a, 1 - a))
        res[attr] = {"cv_auc": aucs, "univariate_auc": dict(sorted(uni.items(), key=lambda kv: -kv[1]))}
    return res


# ----------------------------------------------------------------------------- main
def run(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    s3, s2 = cfg["stage3"], cfg["stage2"]
    dev, _ = load_cohorts(cfg)
    dev = add_groups(dev, s3["age_threshold"])
    y = dev[TARGET].to_numpy()
    groupings = ["g_sex", "g_age", "g_sex_age"]
    res = {"group_sizes": {g: dev[g].value_counts().to_dict() for g in groupings},
           "prevalence_by_group": {g: dev.groupby(g)[TARGET].mean().round(3).to_dict() for g in groupings}}

    variants = {"real": {}, "vae_synthetic": {"train_on": "vae"}, "unaware (no sex)": {"drop_sex": True},
                "reweighing": {"reweigh": True}}
    preds = {v: [] for v in variants}
    for seed in cfg["seeds"]:
        set_seed(seed)
        for v, kw in variants.items():
            preds[v].append(oof(dev, seed, s2=s2, **kw))
        log.info("seed %d OOF done", seed)
    np.savez(RES_DIR / "stage3_oof.npz", **{v.replace(" ", "_"): np.array(p) for v, p in preds.items()})

    # per-seed point estimates (mean ± SD) and bootstrap CIs on seed 0
    res["fairness"] = {}
    for v in variants:
        res["fairness"][v] = {"overall_auc": mean_std([roc_auc_score(y, p) for p in preds[v]]),
                              "overall_accuracy": mean_std([((p >= 0.5) == y).mean() for p in preds[v]])}
        for gcol in groupings:
            g = dev[gcol].to_numpy()
            per_seed = [fairness_gaps(y, p, g) for p in preds[v]]
            entry = {k: mean_std([r[k] for r in per_seed]) for k in
                     ["equal_opportunity_gap", "equalized_odds_gap", "demographic_parity_gap", "auc_gap"]}
            entry["bootstrap_seed0"] = bootstrap_gaps(y, preds[v][0], g, n_boot=s3["n_bootstrap"], seed=0,
                                                      ci=s3["ci"])
            res["fairness"][v][gcol] = entry

    # proxies
    res["proxy"] = proxy_analysis(dev, cfg["seeds"][0])

    # mitigation trade-off (sex), 5 seeds
    alphas = np.linspace(0, 1, 11)
    curves = [threshold_tradeoff(y, preds["real"][i], dev["g_sex"].to_numpy(), s, alphas)
              for i, s in enumerate(cfg["seeds"])]
    C = pd.DataFrame([dict(r, seed=s) for s, c in zip(cfg["seeds"], curves) for r in c])
    C.to_csv(RES_DIR / "stage3_tradeoff.csv", index=False)
    res["tradeoff"] = C.groupby("alpha")[["accuracy", "eo_gap", "dp_gap"]].agg(["mean", "std"]).round(4).reset_index() \
        .to_dict(orient="records")
    res["tradeoff"] = [{"alpha": float(r[("alpha", "")]),
                        **{f"{m}_{s}": float(r[(m, s)]) for m in ["accuracy", "eo_gap", "dp_gap"] for s in ["mean", "std"]}}
                       for r in res["tradeoff"]]

    # ---------------- privacy: membership inference on classifiers
    mia_rows = []
    for seed in cfg["seeds"]:
        tr, te = train_test_split(dev, test_size=cfg["test_size"], stratify=dev[TARGET], random_state=seed)
        enc = TabularEncoder().fit(tr)
        Xtr, Xte = enc.transform(tr), enc.transform(te)
        syn = _vae_synthetic(tr, seed, s2)
        models = {
            "logistic regression (real)": (LogisticRegression(max_iter=2000), Xtr, tr[TARGET]),
            "random forest, leaf=1 (real)": (RandomForestClassifier(300, random_state=seed, n_jobs=-1), Xtr, tr[TARGET]),
            "random forest, leaf=3 (real)": (RandomForestClassifier(300, min_samples_leaf=3, random_state=seed,
                                                                    n_jobs=-1), Xtr, tr[TARGET]),
            "random forest, leaf=1 (VAE synthetic)": (RandomForestClassifier(300, random_state=seed, n_jobs=-1),
                                                      enc.transform(syn), syn[TARGET]),
        }
        for name, (clf, X, yy) in models.items():
            clf.fit(X, yy)
            pm, pn = clf.predict_proba(Xtr)[:, 1], clf.predict_proba(Xte)[:, 1]
            r = loss_attack(pm, tr[TARGET].to_numpy(), pn, te[TARGET].to_numpy(), seed)
            r.update({"model": name, "seed": seed, "test_auc": float(roc_auc_score(te[TARGET], pn)),
                      "train_auc": float(roc_auc_score(tr[TARGET], pm))})
            mia_rows.append(r)
    mia = pd.DataFrame(mia_rows)
    mia.to_csv(RES_DIR / "stage3_mia_classifier.csv", index=False)
    res["mia_classifier"] = {m: {k: mean_std(g[k]) for k in ["mia_auc", "mia_tpr_at_fpr10", "test_auc", "train_auc"]}
                             for m, g in mia.groupby("model", sort=False)}

    # ---------------- privacy-utility frontier from Stage 2
    s2runs = pd.read_csv(RES_DIR / "stage2_runs.csv")
    fr = s2runs.groupby("generator", sort=False)[["mia_auc", "tstr_auc_logreg", "dcr_share", "mia_tpr_at_fpr10"]] \
        .agg(["mean", "std"])
    fr.columns = [f"{a}_{b}" for a, b in fr.columns]
    res["frontier"] = fr.round(4).reset_index().to_dict(orient="records")

    _figures(dev, y, preds, res, C, mia, fr)
    log_run("stage3-fairness-privacy", "summary", {"n_bootstrap": s3["n_bootstrap"], "age_threshold": s3["age_threshold"]},
            {"eo_gap_sex_real": res["fairness"]["real"]["g_sex"]["equal_opportunity_gap"]["mean"],
             "eo_gap_sex_vae": res["fairness"]["vae_synthetic"]["g_sex"]["equal_opportunity_gap"]["mean"],
             "proxy_sex_auc_rf": res["proxy"]["sex"]["cv_auc"]["rf"]})
    save_json(res, "stage3.json")
    log.info("Stage 3 done")
    return res


def _figures(dev, y, preds, res, C, mia, fr):
    # per-group TPR / FPR with CIs, real vs VAE-trained
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    groups = sorted(dev["g_sex_age"].unique())
    for ax, metric in zip(axes, ["tpr", "fpr"]):
        for j, v in enumerate(["real", "vae_synthetic"]):
            pg = res["fairness"][v]["g_sex_age"]["bootstrap_seed0"]["per_group"]
            vals = [pg[g][metric] for g in groups]
            lo = [pg[g][metric] - pg[g][f"{metric}_ci"][0] for g in groups]
            hi = [pg[g][f"{metric}_ci"][1] - pg[g][metric] for g in groups]
            ax.bar(np.arange(len(groups)) + (j - 0.5) * 0.36, vals, 0.34, yerr=[lo, hi], capsize=3,
                   color=PALETTE[j], label="trained on real" if j == 0 else "trained on VAE synthetic")
        ns = res["group_sizes"]["g_sex_age"]
        ax.set_xticks(range(len(groups)), [f"{g}\n(n={ns[g]})" for g in groups], fontsize=7.5)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{metric.upper()} by sex x age band (95% bootstrap CI, seed 0)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "s3_group_rates.png")

    # trade-off curve (error bars only at alpha = 0, 0.5, 1 for readability)
    g = C.groupby("alpha")[["accuracy", "eo_gap"]].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(g[("eo_gap", "mean")], g[("accuracy", "mean")], marker="o", ms=5, color=PALETTE[0],
            label="sex-specific thresholds, alpha 0 -> 1")
    for a in [0.0, 0.5, 1.0]:
        r = g.loc[np.isclose(g.index, a)].iloc[0]
        ax.errorbar(r[("eo_gap", "mean")], r[("accuracy", "mean")], xerr=r[("eo_gap", "std")],
                    yerr=r[("accuracy", "std")], color=PALETTE[0], capsize=3, lw=1)
        ax.annotate(f"alpha={a}", (r[("eo_gap", "mean")], r[("accuracy", "mean")]), textcoords="offset points",
                    xytext=(6, 6), fontsize=7)
    for j, v in enumerate(["unaware (no sex)", "reweighing"]):
        eo = res["fairness"][v]["g_sex"]["equal_opportunity_gap"]
        acc = res["fairness"][v]["overall_accuracy"]
        ax.errorbar(eo["mean"], acc["mean"], xerr=eo["std"], yerr=acc["std"], marker="s", ms=6,
                    color=PALETTE[j + 1], capsize=2, ls="none", label=v)
    ax.set_xlabel("equal-opportunity gap |TPR men - TPR women|")
    ax.set_ylabel("accuracy (out-of-fold)")
    ax.set_title("Accuracy vs fairness (sex), mean ± SD over 5 seeds", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    save(fig, "s3_tradeoff.png")

    # proxies
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    for ax, attr in zip(axes, ["sex", "age_band"]):
        u = res["proxy"][attr]["univariate_auc"]
        ax.barh(list(u.keys())[::-1], list(u.values())[::-1], color=PALETTE[0], height=0.6)
        ax.axvline(0.5, color="#666666", ls=":", lw=1)
        ax.set_xlim(0.45, 1)
        cv = res["proxy"][attr]["cv_auc"]
        ax.set_title(f"Predicting {attr} from other features\nall features: AUC {cv['logreg']:.2f} (LR), {cv['rf']:.2f} (RF)",
                     fontsize=8.5)
        ax.set_xlabel("single-feature AUC")
    fig.tight_layout()
    save(fig, "s3_proxies.png")

    # classifier MIA
    st = mia.groupby("model", sort=False)[["mia_auc", "test_auc"]].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    ax.barh(st.index[::-1], st[("mia_auc", "mean")][::-1], xerr=st[("mia_auc", "std")][::-1], color=PALETTE[1],
            height=0.55, capsize=3)
    ax.axvline(0.5, color="#666666", ls=":", lw=1.2, label="random guess")
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("membership-inference AUC (loss attack)")
    ax.legend(fontsize=7)
    ax.set_title("Can an attacker tell training patients from new ones? (5 seeds)")
    save(fig, "s3_mia_classifier.png")

    # privacy-utility frontier
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.axvspan(0.45, 0.55, color="#e6e6e6", alpha=0.6, lw=0)
    real_u = fr.loc["real (TRTR)", "tstr_auc_logreg_mean"]
    ax.axhline(real_u, color="#666666", ls="--", lw=1.2, label=f"trained on real data ({real_u:.3f})")
    fams = [("VAE", "VAE (beta sweep)", PALETTE[0]), ("WGAN", "WGAN-GP", PALETTE[2]),
            ("noisy", "noisy copy (sigma sweep)", PALETTE[6]), ("copy", "copy of train", PALETTE[7]),
            ("independent", "independent marginals", PALETTE[3]), ("collapsed", "collapsed (control)", PALETTE[4])]
    short = {"VAE b=0.1": "β=0.1", "VAE b=0.5": "β=0.5", "VAE b=1.0": "β=1", "VAE b=2.0": "β=2", "VAE b=4.0": "β=4",
             "noisy copy s=0.1": "σ=0.1", "noisy copy s=0.3": "σ=0.3", "noisy copy s=1.0": "σ=1", "noisy copy s=2.0": "σ=2"}
    offs = {"VAE b=1.0": (-22, 5), "VAE b=2.0": (6, -12), "VAE b=0.1": (-4, 8), "VAE b=0.5": (6, -3),
            "noisy copy s=1.0": (4, -11), "noisy copy s=0.3": (-10, 8), "noisy copy s=0.1": (-6, -13),
            "noisy copy s=2.0": (7, 0), "VAE b=4.0": (7, 0)}
    for key, lab, col in fams:
        sub = fr[[i.startswith(key) for i in fr.index]]
        ax.errorbar(sub["mia_auc_mean"], sub["tstr_auc_logreg_mean"], xerr=sub["mia_auc_std"],
                    yerr=sub["tstr_auc_logreg_std"], marker="o", ms=6, color=col, capsize=2, ls="none", lw=1,
                    label=lab)
        if key in ("VAE", "noisy"):
            ax.plot(sub["mia_auc_mean"], sub["tstr_auc_logreg_mean"], color=col, lw=1, alpha=0.5)
        for name, r in sub.iterrows():
            if name in short:
                ax.annotate(short[name], (r["mia_auc_mean"], r["tstr_auc_logreg_mean"]), textcoords="offset points",
                            xytext=offs.get(name, (5, 3)), fontsize=7)
    ax.set_xlabel("privacy risk: membership-inference AUC on the synthetic table (0.5 = chance)")
    ax.set_ylabel("utility: TSTR AUC on real test patients")
    ax.set_title("Privacy-utility map (mean ± SD, 5 seeds); grey band = attacker near chance", fontsize=9)
    ax.legend(fontsize=6.8, loc="lower right", ncol=2)
    save(fig, "s3_privacy_utility.png")


def replot(cfg=None):
    """Redraw Stage 3 figures from saved results (no retraining)."""
    import json

    cfg = cfg or load_config()
    dev, _ = load_cohorts(cfg)
    dev = add_groups(dev, cfg["stage3"]["age_threshold"])
    with open(RES_DIR / "stage3.json") as f:
        res = json.load(f)
    C = pd.read_csv(RES_DIR / "stage3_tradeoff.csv")
    mia = pd.read_csv(RES_DIR / "stage3_mia_classifier.csv")
    s2runs = pd.read_csv(RES_DIR / "stage2_runs.csv")
    fr = s2runs.groupby("generator", sort=False)[["mia_auc", "tstr_auc_logreg", "dcr_share", "mia_tpr_at_fpr10"]] \
        .agg(["mean", "std"])
    fr.columns = [f"{a}_{b}" for a, b in fr.columns]
    _figures(dev, dev[TARGET].to_numpy(), None, res, C, mia, fr)
