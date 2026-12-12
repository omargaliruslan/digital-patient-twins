"""Stage 2 - VAE (beta sweep) and WGAN-GP vs reference generators, 5 seeds.

For every seed:
  dev cohort -> stratified train (70%) / test (30%); train -> fit (85%) / val (15%)
  * generators and encoders are fitted on `fit` ONLY (members);
  * `val` monitors generator training; `test` is never seen by any generator
    and serves as the real evaluation set (TSTR) and as non-members (privacy).
Run:  python -m scripts.run_stage2
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from src.data.load import CATEGORICAL, CODEBOOK, NUMERIC, TARGET, load_cohorts
from src.evaluation import metrics as M
from src.generative import baselines as B
from src.generative.gan import gan_sample, train_wgan_gp
from src.generative.vae import kl_per_dim, train_vae
from src.monitoring.tracking import log_run
from src.plotting import PALETTE, plt, save
from src.preprocessing.tabular import TabularEncoder, validate_records
from src.utils import RES_DIR, get_logger, load_config, mean_std, save_json, set_seed

log = get_logger("stage2")
torch.set_num_threads(2)
COLS = NUMERIC + CATEGORICAL + [TARGET]


def split(dev, cfg, seed):
    train, test = train_test_split(dev, test_size=cfg["test_size"], stratify=dev[TARGET], random_state=seed)
    fit, val = train_test_split(train, test_size=cfg["val_size"], stratify=train[TARGET], random_state=seed)
    return fit.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def evaluate(name, syn, fit, test, enc_gen, enc_x, seed, extra=None) -> dict:
    syn = syn[COLS].reset_index(drop=True)
    Xr, Xs = M.distance_space(enc_gen, fit), M.distance_space(enc_gen, syn)
    Xt = M.distance_space(enc_gen, test)
    fid = M.marginal_fidelity(fit, syn)
    row = {
        "generator": name, "seed": seed,
        "fidelity_score": fid["fidelity_score"], "mean_ks": fid["mean_ks"], "mean_tvd": fid["mean_tvd"],
        "corr_gap": M.correlation_gap(fit, syn),
        "c2st_auc": M.c2st_auc(Xr, Xs, seed),
        **M.prdc(Xr, Xs), **{k: v for k, v in M.mode_coverage(Xr, Xs, 6, seed).items() if k in ("mode_tvd", "modes_missing")},
        "unique_row_frac": float(len(syn.drop_duplicates()) / len(syn)),
        "tstr_auc_logreg": M.train_eval(enc_x, syn, test, "logreg", seed),
        "tstr_auc_rf": M.train_eval(enc_x, syn, test, "rf", seed),
        **M.dcr(Xs, Xr, Xt, seed), **M.mia_distance(Xs, Xr, Xt, seed),
        "validity": validate_records(syn, enc_gen)["all_rules"],
        "prevalence": float(syn[TARGET].mean()),
    }
    row.update(extra or {})
    return row


def run(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    s2 = cfg["stage2"]
    dev, _ = load_cohorts(cfg)
    rows, gan_hists, vae_hists = [], {}, {}
    figs_seed = cfg["seeds"][0]

    for seed in cfg["seeds"]:
        set_seed(seed)
        rng = np.random.default_rng(seed)
        fit, val, test = split(dev, cfg, seed)
        enc_gen = TabularEncoder(include_target=True).fit(fit)
        enc_x = TabularEncoder(include_target=False).fit(fit)
        Xfit, Xval = enc_gen.transform(fit), enc_gen.transform(val)
        n = len(fit)
        log.info("seed %d: fit=%d val=%d test=%d", seed, len(fit), len(val), len(test))

        # real-data reference (TRTR)
        rows.append(evaluate("real (TRTR)", fit, fit, test, enc_gen, enc_x, seed))

        # ---------------- VAE beta sweep
        for beta in s2["betas"]:
            vae, hist = train_vae(Xfit, Xval, enc_gen.blocks_, beta=beta, latent=s2["latent_dim"],
                                  hidden=s2["hidden"], epochs=s2["vae_epochs"], lr=s2["vae_lr"],
                                  batch_size=s2["batch_size"], seed=seed)
            g = torch.Generator().manual_seed(seed)
            syn = enc_gen.decode(vae.sample(n, g).numpy(), rng=rng)
            kld = kl_per_dim(vae, Xfit)
            extra = {"beta": beta, "val_recon": hist["val_recon"][-1], "val_kl": hist["val_kl"][-1],
                     "active_units": int((kld > 0.01).sum())}
            rows.append(evaluate(f"VAE b={beta}", syn, fit, test, enc_gen, enc_x, seed, extra))
            if seed == figs_seed:
                vae_hists[beta] = hist
                if beta == s2["default_beta"]:
                    vae_default, syn_vae0 = vae, syn
                    syn.to_csv(RES_DIR / "synthetic_vae_seed0.csv", index=False)

        # ---------------- WGAN-GP
        Xval_d = M.distance_space(enc_gen, val)

        def monitor(G, _seed=seed):
            sv = enc_gen.decode(gan_sample(G, len(val) * 3, _seed))
            Xs_ = M.distance_space(enc_gen, sv)
            return {"fidelity": M.marginal_fidelity(val, sv)["fidelity_score"],
                    "coverage_val": M.prdc(Xval_d, Xs_)["coverage"]}

        G, ghist = train_wgan_gp(Xfit, enc_gen.blocks_, noise_dim=s2["gan_noise_dim"], epochs=s2["gan_epochs"],
                                 lr=s2["gan_lr"], n_critic=s2["gan_n_critic"], gp_lambda=s2["gan_gp_lambda"],
                                 batch_size=s2["batch_size"], seed=seed, monitor=monitor)
        syn_gan = enc_gen.decode(gan_sample(G, n, seed))
        rows.append(evaluate("WGAN-GP", syn_gan, fit, test, enc_gen, enc_x, seed))
        gan_hists[seed] = ghist
        if seed == figs_seed:
            syn_gan0 = syn_gan
            syn_gan.to_csv(RES_DIR / "synthetic_gan_seed0.csv", index=False)

        # ---------------- reference generators
        rows.append(evaluate("copy of train", B.copy_gen(fit[COLS], n, rng), fit, test, enc_gen, enc_x, seed))
        rows.append(evaluate("independent marginals", B.marginals_gen(fit[COLS], n, rng), fit, test,
                             enc_gen, enc_x, seed))
        for sigma in [0.1, 0.3, 1.0, 2.0]:
            Xn = B.noisy_copy_encoded(Xfit, enc_gen.blocks_, n, sigma, rng)
            rows.append(evaluate(f"noisy copy s={sigma}", enc_gen.decode(Xn), fit, test, enc_gen, enc_x, seed,
                                 {"sigma": sigma}))
        from sklearn.cluster import KMeans

        lab = KMeans(2, n_init=10, random_state=seed).fit_predict(M.distance_space(enc_gen, fit))
        rows.append(evaluate("collapsed (control)", B.collapsed_gen(fit[COLS], lab, n, rng), fit, test,
                             enc_gen, enc_x, seed))

        if seed == figs_seed:
            _figures_seed0(fit, val, test, enc_gen, vae_default, syn_vae0, syn_gan0, vae_hists, ghist, s2)

    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / "stage2_runs.csv", index=False)
    num_cols = [c for c in df.columns if c not in ("generator", "seed") and df[c].dtype != object]
    agg = df.groupby("generator", sort=False)[num_cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.to_csv(RES_DIR / "stage2_summary.csv")
    _figures_aggregate(df, gan_hists)

    for gname, g in df.groupby("generator", sort=False):
        log_run("stage2-generative", gname, {"n_seeds": len(g), **{k: v for k, v in s2.items() if k != "betas"}},
                {f"{k}_mean": g[k].mean() for k in ["tstr_auc_logreg", "tstr_auc_rf", "fidelity_score", "c2st_auc",
                                                   "coverage", "mia_auc", "dcr_share"]})
    res = {"summary": {g: {k: mean_std(gg[k]) for k in num_cols if gg[k].notna().all()}
                       for g, gg in df.groupby("generator", sort=False)}}
    save_json(res, "stage2.json")
    log.info("Stage 2 done")
    return res


# ----------------------------------------------------------------------------- figures
def _figures_seed0(fit, val, test, enc, vae, syn_vae, syn_gan, vae_hists, ghist, s2):
    # VAE learning curves per beta
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for i, (b, h) in enumerate(vae_hists.items()):
        ep = np.arange(len(h["val_recon"])) * 10
        axes[0].plot(ep, h["val_recon"], color=PALETTE[i], label=f"beta={b}")
        axes[1].plot(ep, h["val_kl"], color=PALETTE[i])
    axes[0].set_title("VAE validation reconstruction NLL")
    axes[1].set_title("VAE validation KL (nats)")
    for a in axes:
        a.set_xlabel("epoch")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "s2_vae_curves.png")

    # latent space (beta = default): PCA of posterior means
    with torch.no_grad():
        mu, _ = vae.encode(torch.tensor(enc.transform(fit)))
    mu = mu.numpy()
    Z = PCA(2).fit_transform(mu)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, (col, names) in zip(axes, [(TARGET, ["no disease", "disease"]), ("sex", ["female", "male"]),
                                       ("cp", None)]):
        vals = fit[col].to_numpy()
        for j, v in enumerate(sorted(np.unique(vals))):
            m = vals == v
            lab = names[j] if names else CODEBOOK["cp"][int(v)]
            ax.scatter(Z[m, 0], Z[m, 1], s=10, color=PALETTE[j], alpha=0.75, label=lab, edgecolors="white",
                       linewidths=0.3)
        ax.set_title(f"VAE latent (beta={s2['default_beta']}), colour = {col}", fontsize=8.5)
        ax.legend(fontsize=6.5)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    save(fig, "s2_vae_latent.png")

    # latent interpolation between a low-risk and a high-risk real patient
    a_idx = fit.index[(fit[TARGET] == 0) & (fit["cp"] != 4) & (fit["exang"] == 0)][0]
    b_idx = fit.index[(fit[TARGET] == 1) & (fit["cp"] == 4) & (fit["exang"] == 1)][0]
    za, zb = torch.tensor(mu[a_idx]), torch.tensor(mu[b_idx])
    ts = np.linspace(0, 1, 7)
    Zi = torch.stack([(1 - t) * za + t * zb for t in ts]).float()
    dec = enc.decode(vae.decode_sample(Zi, stochastic=False).numpy())
    dec.insert(0, "t", ts.round(2))
    dec.to_csv(RES_DIR / "stage2_interpolation.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for i, c in enumerate(["age", "thalach", "oldpeak"]):
        v = dec[c].to_numpy(float)
        axes[0].plot(ts, (v - v.min()) / (np.ptp(v) + 1e-9), marker="o", ms=5, color=PALETTE[i], label=c)
    axes[0].set_title("Interpolated numeric features (min-max scaled)")
    axes[0].set_xlabel("interpolation t  (0 = low-risk patient, 1 = high-risk patient)")
    axes[0].legend(fontsize=7)
    for i, c in enumerate(["cp", "exang", TARGET]):
        axes[1].step(ts, dec[c].to_numpy() + 0.05 * i, where="mid", color=PALETTE[i], label=c)
    axes[1].set_title("Interpolated categorical features (decoded)")
    axes[1].set_xlabel("t")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "s2_interpolation.png")

    # GAN diagnostics
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    ep = ghist["epoch"]
    axes[0].plot(ep, ghist["w_distance"], color=PALETTE[0], lw=1.2, label="critic W-estimate")
    axes[0].plot(ep, ghist["g_loss"], color=PALETTE[1], lw=1.2, label="generator loss")
    axes[0].set_title("WGAN-GP losses")
    axes[0].legend(fontsize=7)
    axes[1].plot(ep, ghist["gp"], color=PALETTE[2], lw=1.2)
    axes[1].set_title("gradient penalty")
    mon = pd.DataFrame(ghist["monitor"])
    axes[2].plot(mon["epoch"], mon["fidelity"], marker="o", ms=4, color=PALETTE[0], label="marginal fidelity")
    axes[2].plot(mon["epoch"], mon["coverage_val"], marker="o", ms=4, color=PALETTE[6], label="coverage of val")
    axes[2].set_title("Quality on validation patients")
    axes[2].set_ylim(0, 1)
    axes[2].legend(fontsize=7)
    for a in axes:
        a.set_xlabel("epoch")
    fig.tight_layout()
    save(fig, "s2_gan_diagnostics.png")

    # marginals real vs synthetic
    fig, axes = plt.subplots(2, 6, figsize=(14, 4.6))
    for ax, c in zip(axes[0], NUMERIC + [None]):
        if c is None:
            ax.axis("off")
            continue
        bins = np.histogram_bin_edges(fit[c].dropna(), 15)
        for d, lab, col in [(fit, "real", PALETTE[0]), (syn_vae, "VAE", PALETTE[1]), (syn_gan, "WGAN-GP", PALETTE[2])]:
            ax.hist(d[c].dropna(), bins=bins, histtype="step", lw=1.8, color=col, density=True, label=lab)
        ax.set_title(c)
    axes[0, 0].legend(fontsize=7)
    for ax, c in zip(axes[1], CATEGORICAL):
        levels = sorted(CODEBOOK[c])
        w = 0.27
        for j, (d, col) in enumerate([(fit, PALETTE[0]), (syn_vae, PALETTE[1]), (syn_gan, PALETTE[2])]):
            share = d[c].value_counts(normalize=True).reindex(levels, fill_value=0)
            ax.bar(np.arange(len(levels)) + (j - 1) * w, share.values, width=w, color=col)
        ax.set_xticks(range(len(levels)), [str(v) for v in levels])
        ax.set_title(c)
    fig.suptitle("Real (train) vs synthetic marginals, seed 0", y=1.01)
    fig.tight_layout()
    save(fig, "s2_marginals.png")

    # correlation structure
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (d, t) in zip(axes, [(fit, "real"), (syn_vae, "VAE"), (syn_gan, "WGAN-GP")]):
        C = d[COLS].astype(float).corr("spearman").fillna(0)
        ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(COLS)), COLS, rotation=70, fontsize=6.5)
        ax.set_yticks(range(len(COLS)), COLS, fontsize=6.5)
        ax.grid(False)
        ax.set_title(f"Spearman correlation - {t}")
    fig.tight_layout()
    save(fig, "s2_correlations.png")


def _figures_aggregate(df, gan_hists):
    vae = df[df["generator"].str.startswith("VAE")]
    g = vae.groupby("beta")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3))
    for ax, (col, title) in zip(axes, [("val_recon", "val reconstruction NLL"), ("active_units", "active latent units"),
                                       ("tstr_auc_logreg", "TSTR AUC (logreg)"), ("mia_auc", "MIA AUC (distance)")]):
        m, s = g[col].mean(), g[col].std()
        ax.errorbar(m.index, m.values, yerr=s.values, marker="o", ms=5, capsize=3, color=PALETTE[0])
        ax.set_xscale("log")
        ax.set_xlabel("beta")
        ax.set_title(title)
    real = df[df["generator"] == "real (TRTR)"]["tstr_auc_logreg"].mean()
    axes[2].axhline(real, color=PALETTE[1], ls="--", lw=1.5, label="trained on real")
    axes[2].legend(fontsize=7)
    axes[3].axhline(0.5, color="#666666", ls=":", lw=1.5, label="random guess")
    axes[3].legend(fontsize=7)
    fig.suptitle("VAE beta sweep (mean ± SD over 5 seeds)", y=1.03)
    fig.tight_layout()
    save(fig, "s2_beta_sweep.png")

    # utility comparison
    order = ["real (TRTR)", "copy of train", "VAE b=1.0", "WGAN-GP", "noisy copy s=0.3", "noisy copy s=1.0",
             "independent marginals", "collapsed (control)"]
    sub = df[df["generator"].isin(order)]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for j, (col, lab) in enumerate([("tstr_auc_logreg", "logistic regression"), ("tstr_auc_rf", "random forest")]):
        st = sub.groupby("generator")[col].agg(["mean", "std"]).reindex(order)
        ax.bar(np.arange(len(order)) + (j - 0.5) * 0.36, st["mean"], 0.34, yerr=st["std"], capsize=3,
               color=PALETTE[j], label=lab)
    ax.set_xticks(range(len(order)), order, rotation=20, ha="right")
    ax.set_ylim(0.4, 1)
    ax.axhline(0.5, color="#666666", ls=":", lw=1)
    ax.set_ylabel("AUC on REAL test patients")
    ax.set_title("Train on synthetic, test on real (mean ± SD, 5 seeds)")
    ax.legend(fontsize=7)
    save(fig, "s2_tstr.png")
