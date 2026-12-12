"""Stage 1 - EDA, clustering, dimensionality reduction, stability and the null-model trap.

Run:  python -m scripts.run_stage1   (writes results/stage1.json + reports/figures/s1_*.png)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors

from src.data.load import CATEGORICAL, CODEBOOK, NUMERIC, TARGET, load_cohorts
from src.plotting import PALETTE, plt, save
from src.preprocessing.tabular import TabularEncoder
from src.utils import get_logger, load_config, mean_std, save_json

log = get_logger("stage1")
OH_WEIGHT = 1 / np.sqrt(2)  # a category mismatch then costs as much as 1 SD on a numeric feature


# ----------------------------------------------------------------------------- features
def clustering_matrix(df: pd.DataFrame) -> tuple[np.ndarray, TabularEncoder]:
    enc = TabularEncoder(include_target=False).fit(df)
    X = enc.transform(df)
    X[:, len(enc.numeric):] *= OH_WEIGHT
    return X, enc


# ----------------------------------------------------------------------------- EDA
def eda(df: pd.DataFrame) -> dict:
    raw_missing = df[NUMERIC + CATEGORICAL].isna().sum().to_dict()
    out = {
        "n_rows": len(df),
        "by_site": df["site"].value_counts().to_dict(),
        "prevalence": float(df[TARGET].mean()),
        "male_share": float(df["sex"].mean()),
        "missing": {k: int(v) for k, v in raw_missing.items() if v},
        "slope_unknown": int((df["slope"] == 0).sum()),
        "numeric_summary": df[NUMERIC].describe().round(2).to_dict(),
    }
    # distributions by outcome
    fig, axes = plt.subplots(2, 5, figsize=(12, 4.6))
    for ax, c in zip(axes[0], NUMERIC):
        for t, col in [(0, PALETTE[0]), (1, PALETTE[1])]:
            ax.hist(df.loc[df[TARGET] == t, c].dropna(), bins=20, alpha=0.6, color=col,
                    label=["no disease", "disease"][t])
        ax.set_title(c)
    axes[0, 0].legend(fontsize=7)
    for ax, c in zip(axes[1], ["sex", "cp", "exang", "slope", "restecg"]):
        tab = pd.crosstab(df[c], df[TARGET], normalize="index")[1]
        ax.bar([CODEBOOK[c][int(i)][:14] for i in tab.index], tab.values, color=PALETTE[1], width=0.6)
        ax.set_title(f"P(disease | {c})")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=35, labelsize=6.5)
    fig.suptitle("Development cohort (Cleveland + Hungary): feature distributions", y=1.02)
    fig.tight_layout()
    save(fig, "s1_distributions.png")

    # Spearman correlation incl. target
    corr = df[NUMERIC + CATEGORICAL + [TARGET]].astype(float).corr(method="spearman")
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60)
    ax.set_yticks(range(len(corr)), corr.columns)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.1f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Spearman correlation")
    save(fig, "s1_correlation.png")
    out["corr_with_target"] = corr[TARGET].drop(TARGET).round(3).sort_values().to_dict()
    return out


# ----------------------------------------------------------------------------- clustering
def fit_labels(X, k, method, seed):
    if method == "kmeans":
        return KMeans(k, n_init=10, random_state=seed).fit_predict(X)
    if method == "ward":
        return AgglomerativeClustering(k, linkage="ward").fit_predict(X)
    raise ValueError(method)


def _assign_nearest(X_fit, lab_fit, X_all):
    cents = np.vstack([X_fit[lab_fit == c].mean(0) for c in np.unique(lab_fit)])
    return ((X_all[:, None, :] - cents[None]) ** 2).sum(-1).argmin(1)


def bootstrap_ari(X, k, method, n_boot, seed=0):
    """Fit on a bootstrap sample, label ALL points (nearest centroid), compare with full fit."""
    rng = np.random.default_rng(seed)
    ref = fit_labels(X, k, method, seed)
    aris = []
    for b in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        lab_b = fit_labels(X[idx], k, method, seed + b + 1)
        aris.append(adjusted_rand_score(ref, _assign_nearest(X[idx], lab_b, X)))
    return np.array(aris)


def choose_k(X, k_range, n_boot, seeds):
    rows = []
    for method in ["kmeans", "ward"]:
        for k in k_range:
            sil, db, ch, inert = [], [], [], []
            for s in seeds:  # 5 seeds (ward is deterministic -> std 0)
                lab = fit_labels(X, k, method, s)
                sil.append(silhouette_score(X, lab))
                db.append(davies_bouldin_score(X, lab))
                ch.append(calinski_harabasz_score(X, lab))
                inert.append(sum(((X[lab == c] - X[lab == c].mean(0)) ** 2).sum() for c in range(k)))
            ari = bootstrap_ari(X, k, method, n_boot)
            rows.append({"method": method, "k": k,
                         "silhouette": np.mean(sil), "silhouette_sd": np.std(sil, ddof=1),
                         "davies_bouldin": np.mean(db), "calinski_harabasz": np.mean(ch),
                         "inertia": np.mean(inert),
                         "boot_ari_mean": ari.mean(), "boot_ari_sd": ari.std(ddof=1)})
    return pd.DataFrame(rows)


def vote_k(table: pd.DataFrame) -> dict:
    """Each criterion votes for its best k; ties broken by smaller k."""
    votes = {}
    for m, g in table.groupby("method"):
        g = g.set_index("k")
        v = {
            "silhouette": int(g["silhouette"].idxmax()),
            "davies_bouldin": int(g["davies_bouldin"].idxmin()),
            "calinski_harabasz": int(g["calinski_harabasz"].idxmax()),
            "bootstrap_ari": int(g["boot_ari_mean"].idxmax()),
        }
        counts = pd.Series(list(v.values())).value_counts()
        best = int(sorted(counts[counts == counts.max()].index)[0])
        votes[m] = {"votes": v, "chosen_k": best}
    return votes


def plot_k_criteria(table):
    fig, axes = plt.subplots(1, 5, figsize=(14, 2.8))
    for (col, title, ax) in zip(
        ["silhouette", "davies_bouldin", "calinski_harabasz", "inertia", "boot_ari_mean"],
        ["Silhouette (higher better)", "Davies-Bouldin (lower better)", "Calinski-Harabasz (higher better)",
         "Inertia (elbow)", "Bootstrap ARI, 20 resamples"], axes):
        for i, (m, g) in enumerate(table.groupby("method")):
            ax.plot(g["k"], g[col], marker="o", ms=5, color=PALETTE[i], label=m)
            if col == "boot_ari_mean":
                ax.fill_between(g["k"], g[col] - g["boot_ari_sd"], g[col] + g["boot_ari_sd"],
                                color=PALETTE[i], alpha=0.15)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("k")
    axes[0].legend()
    fig.tight_layout()
    save(fig, "s1_k_selection.png")


# ----------------------------------------------------------------------------- profiles
def profile_clusters(df, labels) -> tuple[pd.DataFrame, list[str]]:
    d = df.copy()
    d["cluster"] = labels
    rows, texts = [], []
    overall_prev = d[TARGET].mean()
    for c, g in d.groupby("cluster"):
        n, pos = len(g), int(g[TARGET].sum())
        lo, hi = stats.beta.ppf([0.025, 0.975], pos + 0.5, n - pos + 0.5)  # Jeffreys interval
        r = {
            "cluster": int(c), "n": n, "disease_rate": pos / n, "disease_ci": [float(lo), float(hi)],
            "age": g["age"].mean(), "male_%": 100 * g["sex"].mean(),
            "asymptomatic_cp_%": 100 * (g["cp"] == 4).mean(),
            "exercise_angina_%": 100 * (g["exang"] == 1).mean(),
            "oldpeak": g["oldpeak"].mean(), "thalach": g["thalach"].mean(),
            "chol": g["chol"].mean(), "trestbps": g["trestbps"].mean(),
            "slope_unknown_%": 100 * (g["slope"] == 0).mean(),
            "hungary_%": 100 * (g["site"] == "hungarian").mean(),
        }
        rows.append(r)
        # plain-language description generated from the numbers
        bits = [f"{n} patients, mean age {r['age']:.0f}, {r['male_%']:.0f}% men"]
        bits.append(f"{r['asymptomatic_cp_%']:.0f}% report 'asymptomatic' chest pain (the type most tied to disease here)")
        bits.append(f"{r['exercise_angina_%']:.0f}% get chest pain on exercise")
        bits.append(f"average max heart rate {r['thalach']:.0f} bpm, ST depression {r['oldpeak']:.1f} mm")
        rel = "higher" if r["disease_rate"] > overall_prev else "lower"
        bits.append(f"angiographic disease in {100*r['disease_rate']:.0f}% "
                    f"(95% CI {100*lo:.0f}-{100*hi:.0f}%), {rel} than the cohort average of {100*overall_prev:.0f}%")
        texts.append(f"Cluster {c}: " + "; ".join(bits) + ".")
    return pd.DataFrame(rows), texts


# ----------------------------------------------------------------------------- null models
def permutation_null(df, rng):
    """Shuffle every column independently: same marginals, no joint structure."""
    d = df.copy()
    for c in NUMERIC + CATEGORICAL:
        d[c] = rng.permutation(d[c].to_numpy())
    return d


def gaussian_null(X, rng):
    """One multivariate Gaussian with the real mean/covariance: by construction ONE blob."""
    return rng.multivariate_normal(X.mean(0), np.cov(X, rowvar=False), size=len(X))


def null_experiment(df, X_real, k, n_null, seed=0):
    rng = np.random.default_rng(seed)
    out = {"permutation": [], "gaussian": []}
    examples = {}
    for i in range(n_null):
        Xp, _ = clustering_matrix(permutation_null(df, rng))
        Xg = gaussian_null(X_real, rng)
        for name, Xn in [("permutation", Xp), ("gaussian", Xg)]:
            lab = fit_labels(Xn, k, "kmeans", seed + i)
            # outcome association is meaningless by construction for the permutation null
            out[name].append({
                "silhouette": silhouette_score(Xn, lab),
                "boot_ari": bootstrap_ari(Xn, k, "kmeans", 5, seed + i).mean(),
                "disease_chi2_p": float(stats.chi2_contingency(pd.crosstab(lab, df[TARGET]))[1]),
            })
            if i == 0:
                examples[name] = (Xn, lab)
    summ = {name: {m: mean_std([r[m] for r in rs]) for m in rs[0]} for name, rs in out.items()}
    return summ, out, examples


# ----------------------------------------------------------------------------- main
def run(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    seeds, s1 = cfg["seeds"], cfg["stage1"]
    dev, _ = load_cohorts(cfg)
    res = {"eda": eda(dev)}

    X, enc = clustering_matrix(dev)
    res["n_features_encoded"] = X.shape[1]

    table = choose_k(X, s1["k_range"], s1["n_bootstrap"], seeds)
    plot_k_criteria(table)
    res["k_table"] = table.round(4).to_dict(orient="records")
    res["k_votes"] = vote_k(table)
    k = res["k_votes"]["kmeans"]["chosen_k"]
    res["chosen_k"] = k
    log.info("k votes: %s", res["k_votes"])

    km = fit_labels(X, k, "kmeans", seeds[0])
    wd = fit_labels(X, k, "ward", seeds[0])
    res["kmeans_vs_ward_ari"] = float(adjusted_rand_score(km, wd))
    ari_km = bootstrap_ari(X, k, "kmeans", s1["n_bootstrap"])
    ari_wd = bootstrap_ari(X, k, "ward", s1["n_bootstrap"])
    res["bootstrap_ari"] = {"kmeans": mean_std(ari_km), "ward": mean_std(ari_wd),
                            "kmeans_values": ari_km.round(4).tolist()}
    # also stability of a larger k, to show that finer splits are unstable
    k_big = max(s1["k_range"][:4])
    res["bootstrap_ari_k_big"] = {"k": k_big, "kmeans": mean_std(bootstrap_ari(X, k_big, "kmeans", s1["n_bootstrap"]))}

    # DBSCAN: density-based alternative (why we did not choose it)
    nn = NearestNeighbors(n_neighbors=10).fit(X)
    kd = np.sort(nn.kneighbors(X)[0][:, -1])
    db_res = []
    for q in [0.5, 0.75, 0.9, 0.95]:
        eps = float(np.quantile(kd, q))
        lab = DBSCAN(eps=eps, min_samples=10).fit_predict(X)
        db_res.append({"eps_quantile": q, "eps": eps, "n_clusters": int(len(set(lab)) - (-1 in lab)),
                       "noise_frac": float((lab == -1).mean())})
    res["dbscan"] = db_res

    # clinical plausibility: outcome & site were NOT used for clustering
    prof, texts = profile_clusters(dev, km)
    res["profiles"] = prof.round(3).to_dict(orient="records")
    res["profile_text"] = texts
    ct = pd.crosstab(km, dev[TARGET])
    chi2, p, *_ = stats.chi2_contingency(ct)
    res["cluster_vs_disease"] = {"chi2": float(chi2), "p": float(p),
                                 "cramers_v": float(np.sqrt(chi2 / (len(dev) * (min(ct.shape) - 1))))}
    ct_site = pd.crosstab(km, dev["site"])
    chi2s, ps, *_ = stats.chi2_contingency(ct_site)
    res["cluster_vs_site"] = {"chi2": float(chi2s), "p": float(ps),
                              "cramers_v": float(np.sqrt(chi2s / (len(dev) * (min(ct_site.shape) - 1))))}
    # robustness: same analysis without slope (whose 'unknown' level marks Hungary)
    keep = [i for i, n in enumerate(enc.feature_names_) if not n.startswith("slope")]
    km_ns = fit_labels(X[:, keep], k, "kmeans", seeds[0])
    res["without_slope"] = {"ari_vs_full": float(adjusted_rand_score(km, km_ns)),
                            "disease_rate_by_cluster": dev.groupby(km_ns)[TARGET].mean().round(3).to_dict()}

    # dimensionality reduction
    pca = PCA(n_components=min(10, X.shape[1]), random_state=seeds[0]).fit(X)
    Zp = pca.transform(X)[:, :2]
    res["pca_explained_variance"] = pca.explained_variance_ratio_.round(4).tolist()
    Zt = TSNE(2, perplexity=s1["tsne_perplexity"], random_state=seeds[0], init="pca").fit_transform(X)
    import umap  # local import: slow to load

    Zu = umap.UMAP(n_neighbors=s1["umap_neighbors"], random_state=seeds[0]).fit_transform(X)
    # trustworthiness: how well local neighbourhoods are preserved (1 = perfect)
    from sklearn.manifold import trustworthiness

    res["trustworthiness"] = {n: float(trustworthiness(X, Z, n_neighbors=10))
                              for n, Z in [("pca", Zp), ("tsne", Zt), ("umap", Zu)]}
    # global distance preservation (Spearman of pairwise distances)
    from scipy.spatial.distance import pdist

    dX = pdist(X)
    res["distance_spearman"] = {n: float(stats.spearmanr(dX, pdist(Z))[0])
                                for n, Z in [("pca", Zp), ("tsne", Zt), ("umap", Zu)]}

    fig, axes = plt.subplots(3, 3, figsize=(11, 10))
    colorings = [("k-means cluster", km, [PALETTE[i] for i in range(k)]),
                 ("disease (not used)", dev[TARGET].to_numpy(), [PALETTE[0], PALETTE[1]]),
                 ("site (not used)", (dev["site"] == "hungarian").astype(int).to_numpy(), [PALETTE[2], PALETTE[6]])]
    leg = {1: ["no disease", "disease"], 2: ["Cleveland", "Hungary"]}
    for r, (nm, Z) in enumerate([("PCA", Zp), ("t-SNE", Zt), ("UMAP", Zu)]):
        for cidx, (title, lab, cols) in enumerate(colorings):
            ax = axes[r, cidx]
            for v in np.unique(lab):
                m = lab == v
                name = f"cluster {v}" if cidx == 0 else leg[cidx][int(v)]
                ax.scatter(Z[m, 0], Z[m, 1], s=9, color=cols[int(v)], alpha=0.75, label=name,
                           edgecolors="white", linewidths=0.3)
            ax.set_title(f"{nm} - colour = {title}", fontsize=8.5)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.legend(fontsize=7, markerscale=1.5)
    fig.tight_layout()
    save(fig, "s1_embeddings.png")

    # t-SNE perplexity sensitivity (distances / cluster sizes in t-SNE are not meaningful)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, perp in zip(axes, [5, 30, 100]):
        Z = TSNE(2, perplexity=perp, random_state=seeds[0], init="pca").fit_transform(X)
        for v in range(k):
            ax.scatter(Z[km == v, 0], Z[km == v, 1], s=7, color=PALETTE[v], alpha=0.7)
        ax.set_title(f"t-SNE perplexity={perp}")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    save(fig, "s1_tsne_perplexity.png")

    # cluster profile heatmap (z-scores of key features)
    feats = ["age", "male_%", "asymptomatic_cp_%", "exercise_angina_%", "oldpeak", "thalach", "chol",
             "trestbps", "slope_unknown_%", "hungary_%", "disease_rate"]
    P = prof.set_index("cluster")[feats]
    Zs = (P - P.mean()) / (P.std(ddof=0) + 1e-9)
    fig, ax = plt.subplots(figsize=(8, 0.6 + 0.55 * k))
    ax.imshow(Zs, cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
    ax.set_xticks(range(len(feats)), feats, rotation=40, ha="right")
    ax.set_yticks(range(k), [f"cluster {c}" for c in P.index])
    ax.grid(False)
    for i in range(k):
        for j, f in enumerate(feats):
            v = P.iloc[i, j]
            ax.text(j, i, f"{v:.2f}" if f == "disease_rate" else f"{v:.0f}" if abs(v) >= 10 else f"{v:.1f}",
                    ha="center", va="center", fontsize=7)
    ax.set_title("Cluster profiles (cell = value, colour = relative level)")
    save(fig, "s1_profiles.png")

    # null-model trap
    null_summ, null_raw, examples = null_experiment(dev, X, k, s1["n_null"], seeds[0])
    real_sil = mean_std([silhouette_score(X, fit_labels(X, k, "kmeans", s)) for s in seeds])
    res["null_model"] = {"real": {"silhouette": real_sil, "boot_ari": res["bootstrap_ari"]["kmeans"],
                                  "disease_chi2_p": float(p)},
                         **null_summ}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, (nm, (Xn, lab)) in zip(axes[:2], examples.items()):
        Z = TSNE(2, perplexity=30, random_state=seeds[0], init="pca").fit_transform(Xn)
        for v in range(k):
            ax.scatter(Z[lab == v, 0], Z[lab == v, 1], s=7, color=PALETTE[v], alpha=0.7)
        ax.set_title(f"t-SNE of {nm} NULL data\n(no real structure, k-means k={k})", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = axes[2]
    vals = [[r["silhouette"] for r in null_raw["permutation"]], [r["silhouette"] for r in null_raw["gaussian"]]]
    ax.boxplot(vals, tick_labels=["permutation\nnull", "Gaussian\nnull"], widths=0.5)
    ax.axhline(real_sil["mean"], color=PALETTE[1], lw=2, label=f"real data ({real_sil['mean']:.3f})")
    ax.set_ylabel("silhouette")
    ax.set_ylim(min(min(v) for v in vals) - 0.01, real_sil["mean"] + 0.015)
    ax.set_title(f"Silhouette: real vs {s1['n_null']} null datasets", fontsize=8.5)
    ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "s1_null_model.png")

    np.save(__import__("src.utils", fromlist=["RES_DIR"]).RES_DIR / "stage1_kmeans_labels.npy", km)
    save_json(res, "stage1.json")
    log.info("Stage 1 done: k=%d, boot ARI kmeans=%s", k, res["bootstrap_ari"]["kmeans"])
    return res
