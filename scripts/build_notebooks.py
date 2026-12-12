"""Create the four notebooks (thin wrappers around src/ so notebook == pipeline).
Execute them with:  make notebooks   (jupyter nbconvert --execute --inplace)
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SETUP = """import os, sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import pandas as pd
from IPython.display import Image, Markdown, display
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
FIG = ROOT / "reports" / "figures"
"""


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    return n


NB1 = [
    ("md", "# 01 - EDA and clustering (Stage 1)\n\nDevelopment cohort = Cleveland + Hungarian sites of the UCI Heart "
           "Disease data (n=596 after removing one exact duplicate). Outcome and hospital are **never** used for "
           "clustering, only to check plausibility afterwards."),
    ("code", SETUP),
    ("code", "from src.clustering.stage1 import run\nres = run()   # ~40 s; deterministic (seeds in configs/config.yaml)"),
    ("md", "## EDA"),
    ("code", "e = res['eda']\nprint('rows', e['n_rows'], '| by site', e['by_site'], '| prevalence %.3f' % e['prevalence'])\n"
             "print('missing values per column:', e['missing'], '| slope unknown:', e['slope_unknown'])\n"
             "pd.DataFrame(e['numeric_summary'])"),
    ("code", "display(Image(FIG/'s1_distributions.png')); display(Image(FIG/'s1_correlation.png'))\n"
             "pd.Series(e['corr_with_target'], name='Spearman rho with disease')"),
    ("md", "## Choosing k with four criteria (silhouette, Davies-Bouldin, Calinski-Harabasz, bootstrap ARI)"),
    ("code", "display(Image(FIG/'s1_k_selection.png'))\nprint(json.dumps(res['k_votes'], indent=1))\n"
             "pd.DataFrame(res['k_table']).round(3)"),
    ("md", "## Stability (20 bootstrap resamples, ARI vs full-data solution) and DBSCAN"),
    ("code", "print('k-means k=2:', res['bootstrap_ari']['kmeans'])\nprint('Ward k=2   :', res['bootstrap_ari']['ward'])\n"
             "print('k-means k=5:', res['bootstrap_ari_k_big'])\nprint('k-means vs Ward agreement (ARI):', "
             "round(res['kmeans_vs_ward_ari'], 3))\npd.DataFrame(res['dbscan'])"),
    ("md", "## Dimensionality reduction: PCA, t-SNE, UMAP"),
    ("code", "display(Image(FIG/'s1_embeddings.png'))\nprint('trustworthiness (local):', res['trustworthiness'])\n"
             "print('Spearman of pairwise distances (global):', res['distance_spearman'])\n"
             "display(Image(FIG/'s1_tsne_perplexity.png'))"),
    ("md", "## Cluster profiles and clinical plausibility"),
    ("code", "display(Image(FIG/'s1_profiles.png'))\nfor t in res['profile_text']: print(t, '\\n')\n"
             "print('cluster vs disease:', res['cluster_vs_disease'])\nprint('cluster vs site   :', res['cluster_vs_site'])\n"
             "print('without slope     :', res['without_slope'])"),
    ("md", "## The trap: null models"),
    ("code", "display(Image(FIG/'s1_null_model.png'))\nprint(json.dumps(res['null_model'], indent=1))"),
    ("md", "**Reading.** A single Gaussian blob gives almost the same silhouette and the same bootstrap stability as the "
           "real data: k-means always cuts a blob reproducibly. The only thing separating real from null clusters is the "
           "*external* check - the real split is strongly associated with angiographic disease (Cramer's V ~0.48), "
           "null splits are not."),
]

NB2 = [
    ("md", "# 02 - VAE and WGAN-GP (Stage 2)\n\nFor each of 5 seeds: train 70% / test 30% (stratified); train is "
           "split into fit 85% / validation 15%. Generators and encoders see **only** `fit`. `test` is used for "
           "train-on-synthetic-test-on-real (TSTR) and as non-members for privacy."),
    ("code", SETUP),
    ("code", "from src.generative.stage2 import run\nres = run()   # ~7 min on 2 CPU cores"),
    ("code", "runs = pd.read_csv('results/stage2_runs.csv')\ncols = ['fidelity_score','c2st_auc','coverage','modes_missing',"
             "'tstr_auc_logreg','tstr_auc_rf','dcr_share','mia_auc','mia_tpr_at_fpr10','validity']\n"
             "summary = runs.groupby('generator', sort=False)[cols].agg(['mean','std']).round(3)\nsummary"),
    ("md", "## VAE: learning curves, beta sweep, latent space, interpolation"),
    ("code", "for f in ['s2_vae_curves.png','s2_beta_sweep.png','s2_vae_latent.png','s2_interpolation.png']:\n"
             "    display(Image(FIG/f))\npd.read_csv('results/stage2_interpolation.csv')"),
    ("code", "runs[runs.generator.str.startswith('VAE')].groupby('beta')[['val_recon','val_kl','active_units',"
             "'tstr_auc_logreg','mia_auc']].agg(['mean','std']).round(3)"),
    ("md", "## WGAN-GP diagnostics and the mode-collapse test\n\nThe test partitions the *real* training patients "
           "into 6 k-means modes and counts modes receiving < 25% of their expected synthetic mass. A deliberately "
           "collapsed control generator (resampling one cluster only) must fail it - it does."),
    ("code", "display(Image(FIG/'s2_gan_diagnostics.png'))\nruns.groupby('generator', sort=False)[['coverage','recall',"
             "'mode_tvd','modes_missing','unique_row_frac']].mean().round(3)"),
    ("md", "## Fidelity and utility"),
    ("code", "for f in ['s2_marginals.png','s2_correlations.png','s2_tstr.png']:\n    display(Image(FIG/f))"),
]

NB3 = [
    ("md", "# 03 - Fairness and privacy (Stage 3)\n\nOut-of-fold predictions for all 596 development patients "
           "(5-fold CV x 5 seeds). 95% CIs: 1000 bootstrap resamples within groups."),
    ("code", SETUP),
    ("code", "from src.fairness.stage3 import run\nres = run()   # ~5 min"),
    ("code", "print(res['group_sizes']); print(res['prevalence_by_group'])\nrows = []\n"
             "for v, d in res['fairness'].items():\n    for g in ['g_sex','g_age','g_sex_age']:\n"
             "        for m in ['equal_opportunity_gap','equalized_odds_gap','demographic_parity_gap','auc_gap']:\n"
             "            b = d[g]['bootstrap_seed0'][m]\n"
             "            rows.append(dict(model=v, grouping=g, metric=m, mean=d[g][m]['mean'], sd=d[g][m]['std'],"
             " ci_lo=b['lo'], ci_hi=b['hi']))\npd.DataFrame(rows).round(3)"),
    ("code", "display(Image(FIG/'s3_group_rates.png'))\n"
             "pd.DataFrame(res['fairness']['real']['g_sex_age']['bootstrap_seed0']['per_group']).T.round(3)"),
    ("md", "## Proxy features"),
    ("code", "display(Image(FIG/'s3_proxies.png'))\nprint(json.dumps(res['proxy'], indent=1))"),
    ("md", "## Mitigation: sex-specific thresholds (cross-fitted), reweighing, unawareness"),
    ("code", "display(Image(FIG/'s3_tradeoff.png'))\npd.DataFrame(res['tradeoff']).round(4)"),
    ("md", "## Membership inference\n\nThreat model: the attacker holds a target patient's record (and label) and either "
           "(a) the released synthetic table - attack = distance to the nearest synthetic record, or (b) black-box "
           "access to a classifier - attack = loss threshold. Members and non-members are size-matched: chance = AUC 0.5."),
    ("code", "display(Image(FIG/'s3_mia_classifier.png'))\npd.DataFrame({m: {k: f\"{v['mean']:.3f} ± {v['std']:.3f}\" "
             "for k, v in d.items()} for m, d in res['mia_classifier'].items()}).T"),
    ("code", "display(Image(FIG/'s3_privacy_utility.png'))\npd.DataFrame(res['frontier']).round(3)"),
]

NB4 = [
    ("md", "# 04 - Evaluation, API and monitoring (Stage 4) + thesis verdict"),
    ("code", SETUP),
    ("code", "import subprocess\nprint(subprocess.run([sys.executable, '-m', 'scripts.train_model'], capture_output=True, "
             "text=True).stderr[-300:])\nprint(json.dumps(json.load(open('results/model_training.json')), indent=1)[:1500])"),
    ("md", "## API demo (in-process FastAPI TestClient)"),
    ("code", "from fastapi.testclient import TestClient\nfrom src.api.main import app\n"
             "with TestClient(app) as c:\n    print(c.get('/health').json())\n"
             "    req = json.load(open('docs/sample_request.json'))\n"
             "    print(json.dumps(c.post('/predict', json=req).json(), indent=1))\n"
             "    bad = dict(req, cholesterol=5.4)  # mmol/L by mistake\n"
             "    print(json.dumps(c.post('/predict', json=bad).json(), indent=1))"),
    ("md", "## Drift simulation (PSI + KS)"),
    ("code", "from src.monitoring.stage4 import run as drift_run\nd = drift_run()\n"
             "display(Image(FIG/'s4_psi_heatmap.png')); display(Image(FIG/'s4_gradual_drift.png'))\n"
             "print('control false alerts per run:', d['control']['false_alerts_per_run'])\n"
             "print('first alert month (gradual):', d['gradual_first_alert_month'])"),
    ("code", "display(Markdown(open('reports/drift_report.md').read()[:4000]))"),
    ("md", "## Tests"),
    ("code", "r = subprocess.run([sys.executable, '-m', 'pytest', '-q', '--color=no', 'tests'], capture_output=True, text=True,"
             " env={**os.environ, 'DPT_MLFLOW': '0'})\nprint(r.stdout[-600:])"),
    ("md", "## Thesis: *Synthetic patients are private only if they are useless*"),
    ("code", "s2 = pd.read_csv('results/stage2_runs.csv').groupby('generator', sort=False)\n"
             "t = s2[['tstr_auc_logreg','mia_auc','mia_tpr_at_fpr10','dcr_share']].agg(['mean','std']).round(3)\n"
             "t.loc[['real (TRTR)','VAE b=0.1','VAE b=0.5','VAE b=1.0','VAE b=2.0','VAE b=4.0','WGAN-GP','noisy copy s=0.3',"
             "'noisy copy s=1.0','independent marginals']]"),
    ("md", "See `reports/final_report.pdf`, section 9, for the verdict and its limits."),
]


def main():
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    for name, cells in [("01_eda_and_clustering", NB1), ("02_vae_and_gan", NB2),
                        ("03_fairness_and_privacy", NB3), ("04_evaluation", NB4)]:
        nbf.write(nb(cells), out / f"{name}.ipynb")
        print("wrote", name)


if __name__ == "__main__":
    main()
