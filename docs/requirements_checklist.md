# Requirement checklist (assignment PDF → evidence)

Status: ✅ done and evidenced · ⚠️ done with a stated caveat · ❌ not done (author action needed)

## General rules (Section 1 & 5)
| Requirement | Implementation / location | Evidence | Status |
|---|---|---|---|
| Public, anonymised data only | UCI Heart Disease, CC BY 4.0 (`data/DATA_CARD.md`) | checksum test `tests/test_core.py` | ✅ |
| Fixed seeds | `configs/config.yaml` seeds 0-4; `src/utils.set_seed` (numpy, random, torch deterministic) | identical outputs in repeated runs | ✅ |
| ≥5 runs, mean ± SD for random results | stage 1 (silhouette over 5 seeds, 20 bootstraps), stage 2 (5 seeds × all generators), stage 3 (5 seeds OOF, 5 seeds MIA), model CV (5 seeds) | `results/*.json`, Tables 1-3 of the report | ✅ |
| Every number reproducible from repository | `scripts/build_reports.py` reads all report numbers from `results/` | `make all` | ✅ |
| AI use stated | `AI_DISCLOSURE.md`, report §9 | - | ✅ |
| Individual contribution in Git history | repository initialised locally with one commit | author must push and add own commits | ⚠️ |

## Stage 1 - Unsupervised (25 pts)
| Requirement | Location | Evidence | Status |
|---|---|---|---|
| EDA (missing, duplicates, distributions, correlation) | `src/clustering/stage1.py::eda`, `src/data/load.py::clean` | `s1_distributions.png`, `s1_correlation.png`, `stage1.json["eda"]` | ✅ |
| ≥2 clustering methods | k-means, Ward (+ DBSCAN tested) | `stage1.json["k_table"]`, `["dbscan"]` | ✅ |
| ≥2 dimensionality-reduction methods | PCA, t-SNE, UMAP (+ perplexity sweep) | `s1_embeddings.png`, `s1_tsne_perplexity.png`, trustworthiness | ✅ |
| k chosen by ≥3 criteria | silhouette, Davies-Bouldin, Calinski-Harabasz, bootstrap ARI (+ elbow) | `s1_k_selection.png`, `stage1.json["k_votes"]` | ✅ |
| Stability, 20 bootstrap samples, ARI | `bootstrap_ari(..., n_boot=20)` | `stage1.json["bootstrap_ari"]` | ✅ |
| Plain-language profile of each cluster | `profile_clusters` | `stage1.json["profile_text"]`, `s1_profiles.png`, report §3 | ✅ |
| Clinical plausibility | association with disease (unused), site check, no-slope robustness | `cluster_vs_disease`, `cluster_vs_site`, `without_slope` | ✅ |
| Null-model trap | permutation and single-Gaussian nulls, 20 each | `s1_null_model.png`, `stage1.json["null_model"]` | ✅ |

## Stage 2 - Generative models (25 pts)
| Requirement | Location | Evidence | Status |
|---|---|---|---|
| VAE | `src/generative/vae.py` (mixed-type likelihood) | `s2_vae_curves.png` | ✅ |
| GAN (WGAN-GP) | `src/generative/gan.py` (Gumbel-softmax heads, GP) | `s2_gan_diagnostics.png` | ✅ |
| Latent-space plot + interpolation | `stage2._figures_seed0` | `s2_vae_latent.png`, `s2_interpolation.png`, `stage2_interpolation.csv` | ✅ |
| β sweep | β ∈ {0.1, 0.5, 1, 2, 4} × 5 seeds | `s2_beta_sweep.png` | ✅ |
| Concrete mode-collapse test | `metrics.mode_coverage` + coverage, validated on a collapsed control | `modes_missing` column, report §4 | ✅ |
| ≥1 quantitative quality metric | fidelity (KS/TVD), C2ST AUC, correlation gap, precision/recall/coverage | `stage2_runs.csv` | ✅ |
| Train on synthetic, test on real (vs real) | `metrics.train_eval` (LR, RF) | `s2_tstr.png`, Table 1 | ✅ |
| Nearest-neighbour privacy check | DCR share, exact-copy fraction, distance MIA | Table 1/3 | ✅ |
| No test data in generators / preprocessors | `stage2.split`: generators and encoders fitted on `fit` only | code | ✅ |
| Valid records / constraints | `TabularEncoder.decode` + `validate_records` | `validity` = 1.000 for all generators | ✅ |

## Stage 3 - Ethics and bias (20 pts)
| Requirement | Location | Evidence | Status |
|---|---|---|---|
| ≥2 fairness metrics with 95% bootstrap CI | EO, equalized odds, DP, AUC gap; 1000 bootstraps | `stage3.json["fairness"]`, Table 2 | ✅ |
| Intersectional subgroup | sex × age band (4 groups) | `s3_group_rates.png` | ✅ |
| Proxy feature | `proxy_analysis`: ST slope for age/site; chest pain, exang for sex | `s3_proxies.png` | ✅ |
| Mitigation + accuracy-vs-fairness curve | cross-fitted group thresholds (α sweep), reweighing, unawareness | `s3_tradeoff.png`, `stage3_tradeoff.csv` | ✅ |
| One-page Model Card | `reports/model_card.pdf` | 1 page | ✅ |
| Performance by sex and age band (variant-specific) | per-group AUC/TPR/FPR with CI | Model Card table | ✅ |
| Membership inference attack (variant-specific) | distance MIA on synthetic data; loss MIA on classifiers; threat model | Table 3, `s3_mia_classifier.png`, `s3_privacy_utility.png` | ✅ |

## Stage 4 - MLOps (20 pts)
| Requirement | Location | Evidence | Status |
|---|---|---|---|
| FastAPI /predict, /health, Pydantic validation | `src/api/main.py` | `tests/test_api.py` (16 tests incl. parametrised) | ✅ |
| Clear disclaimer (variant-specific) | `DISCLAIMER` in every response and in 422 errors | test asserts it | ✅ |
| Dockerfile | `Dockerfile` (slim, non-root, healthcheck) | built in CI; container file set verified locally in a clean venv | ⚠️ not built locally (Docker Hub blocked) |
| ≥5 pytest tests | `tests/` - 24 tests | `pytest -q` → 24 passed | ✅ |
| GitHub Actions (lint, test, build) | `.github/workflows/ci.yml` | runs after push | ⚠️ not yet run on GitHub (repository not pushed) |
| MLflow or DVC | `src/monitoring/tracking.py` (MLflow, sqlite) | `mlflow.db` runs for stages 2-4 | ✅ |
| Drift simulation with PSI and KS | `src/monitoring/drift.py`, `stage4.py` | `reports/drift_report.md`, `s4_*.png` | ✅ |
| Monitoring for population change (variant-specific) | real external hospitals + gradual drift | drift report | ✅ |
| Rollback plan in README | README "Rollback plan" + `docs/rollback_plan.md` | - | ✅ |

## Stage 5 - Capstone (10 pts)
| Requirement | Location | Status |
|---|---|---|
| Real case study (1 page) tied to results: Epic Sepsis Model | `docs/case_study.md`, report Appendix A | ✅ |
| Essay "My project in 2030" (foundation models, regulation, edge AI, explainability) | `docs/future_2030.md`, report Appendix B | ✅ |

## Deliverables (Section 3)
| Deliverable | Status |
|---|---|
| GitHub repository (notebooks, code, Dockerfile, requirements, tests, CI, README with run and rollback) | ⚠️ prepared locally; the author must push it |
| Report PDF 6-8 pages | ✅ `reports/final_report.pdf` (8 pages) |
| Model Card | ✅ |
| Demo (live or ≤2-min video) | ⚠️ live-demo commands in the README; the video must be recorded by the author |
| Bonus: public deployment (HF Spaces / Streamlit) | ❌ optional, not done |
