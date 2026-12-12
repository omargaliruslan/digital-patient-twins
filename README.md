# Digital Patient Twins: can synthetic patients replace real ones?

**Machine Learning II (SFT6540) - RK2 final project - Variant 4**
Student: **Omarğali Ruslan Erkinuly** · Instructor: Kaussylkhanova A.T.

> **Thesis to defend:** *"Synthetic patients are private only if they are useless."*
> **Short answer from this repository's experiments:** *not in its strict form.* A moderately regularised β-VAE kept
> most of the utility (train-on-synthetic AUC 0.885 ± 0.035 vs 0.898 ± 0.033 on real data) while a nearest-neighbour
> membership-inference attack stayed near chance (AUC 0.524 ± 0.022). The trade-off *is* real for naive release
> methods and at the extremes of β, and it is paid by the smallest subgroups. See `reports/final_report.pdf`, §9.

> ⚠️ **Not a medical device.** The risk-scoring API is a research prototype trained on 1980s data from two hospitals.
> It must not be used for any decision about a real person.

## Deliverables

| Deliverable | Where |
|---|---|
| Report (PDF, 8 pages, includes Stage 5 case study and 2030 essay) | `reports/final_report.pdf` |
| Model Card (1 page) | `reports/model_card.pdf` |
| Notebooks (executed, outputs from real runs) | `notebooks/01_…` to `04_…` |
| Defence notebook for Google Colab (results + live VAE re-run + API demo, ~3 min) | `notebooks/colab_defense.ipynb` |
| Source code | `src/` (data, preprocessing, clustering, generative, fairness, privacy, monitoring, api, evaluation) |
| API + Dockerfile + tests + CI | `src/api/`, `Dockerfile`, `tests/`, `.github/workflows/ci.yml` |
| Drift monitoring report | `reports/drift_report.md` |
| Case study / essay / rollback plan | `docs/case_study.md`, `docs/future_2030.md`, `docs/rollback_plan.md` |
| Requirement-by-requirement checklist | `docs/requirements_checklist.md` |
| Defence preparation (EN + RU) | `docs/defense_guide_en.md`, `docs/defense_guide_ru.md` |
| AI-assistance disclosure | `AI_DISCLOSURE.md` |
| Demo | `bash scripts/demo.sh` (live demo: tests, API, validation, drift); record a ≤2-minute screen capture of it |

## Data

UCI Heart Disease (Janosi, Steinbrunn, Pfisterer, Detrano, 1988), UCI ML Repository id 45, doi:10.24432/C52P4X,
**CC BY 4.0**. These are public, anonymised records of 920 patients from four sites. The four `processed.*.data` files are committed in
`data/raw/` with SHA-256 checksums (`src/data/load.py`). To re-download from UCI: `python -c "from src.data.load import download; download(force=True)"`.
Details, cleaning decisions and limitations: `data/DATA_CARD.md`.

* Development cohort ("our hospital"): Cleveland + Hungarian, n = 596
* External cohort ("a new hospital"): Switzerland + VA Long Beach, n = 322

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # CPU-only torch: see the note inside the file
make all          # = stage1 stage2 stage3 model stage4 reports  (~20 min on 2 CPU cores)
make test         # 24 pytest tests
make notebooks    # re-execute the 4 notebooks in place
```

Without `make`, run the stages one by one:

```bash
python -m scripts.run_stage1      # EDA, clustering, null models           -> results/stage1.json
python -m scripts.run_stage2      # VAE beta sweep, WGAN-GP, baselines       -> results/stage2_runs.csv
python -m scripts.run_stage3      # fairness, proxies, mitigation, MIA       -> results/stage3.json
python -m scripts.train_model     # served model + external validation      -> models/risk_model.joblib
python -m scripts.run_stage4      # PSI/KS drift simulation                  -> reports/drift_report.md
python -m scripts.build_reports   # final_report.pdf + model_card.pdf from results/*
```

Seeds `[0, 1, 2, 3, 4]` and every hyper-parameter live in `configs/config.yaml`. Every number in the report is read from
`results/` by `scripts/build_reports.py`, so the report cannot disagree with the code.

## API

```bash
uvicorn src.api.main:app --port 8000
# or
docker build -t digital-patient-twins-api . && docker run -p 8000:8000 digital-patient-twins-api
```

```bash
curl localhost:8000/health
# {"status":"ok","model_loaded":true,"model_version":"1.0.0"}

curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d @docs/sample_request.json
```

Sample request: `docs/sample_request.json`. Response (`docs/sample_response.json`):

```json
{
  "risk_probability": 0.9674,
  "risk_band": "high",
  "warnings": [],
  "model_version": "1.0.0",
  "disclaimer": "RESEARCH PROTOTYPE - NOT FOR CLINICAL USE. ...",
  "timestamp": "2026-12-12T06:24:38+00:00"
}
```

A record with cholesterol entered in mmol/L (5.4) is rejected with a 422 error and a field-level message
(`docs/sample_error_response.json`). Interactive docs: `http://localhost:8000/docs`.
Set `DPT_PREDICTION_LOG=logs/predictions.jsonl` to log scored requests for drift monitoring.

## MLOps

* **CI** (`.github/workflows/ci.yml`): `ruff check` → retrain the model from raw data + `pytest` → `docker build` and a
  container smoke test (`/health` + `/predict` must return the disclaimer).
* **MLflow**: every generator run, the fairness summary and the served model are logged to `mlflow.db`
  (`mlflow ui --backend-store-uri sqlite:///mlflow.db`). Disable with `DPT_MLFLOW=0`.
* **Drift**: PSI (10 quantile bins) + Bonferroni-corrected KS + missing-rate jumps, in `src/monitoring/drift.py`.
  Scenarios: control, two real new hospitals, ageing, a unit error and gradual drift. Report: `reports/drift_report.md`.

## Rollback plan

Full version: `docs/rollback_plan.md`. Summary:

1. **Versioning.** Each model bundle carries `model_version` and is logged in MLflow. Images are tagged `<model-version>-<git-sha>`, and the previous two are kept.
2. **Immediate rollback** if `/health` is degraded or the 5xx rate is above 1% for 5 minutes: redeploy the previous image
   (`docker pull …:<previous-tag> && docker compose up -d`, or `kubectl rollout undo deployment/dpt-api`). Then check it with
   `docs/sample_request.json` against `docs/sample_response.json`.
3. **PSI alerts.** First check the data pipeline (units, missing-value codes). Then label an audit sample, stratified by sex and age.
   If AUC is stable but calibration is off, **recalibrate**. If AUC drops, **retrain** and validate on a new-site hold-out. If any subgroup's TPR CI falls below 0.6, **roll back**.
4. **Promotion** only after CI is green, the subgroup table has been regenerated and the Model Card has been signed by a second person.
5. Never: silent online learning, "fixing" drift with synthetic data, or removing the disclaimer.

## Reproducibility notes

* Python 3.13, exact package versions in `requirements*.txt`. Seeds are fixed, and torch runs in deterministic mode on CPU.
  Two full runs produced identical `results/stage1.json` and `results/stage2_runs.csv`.
* No test patient is ever used to fit a generator, an encoder, a scaler or a fairness threshold (thresholds are cross-fitted).
* The Docker image is built and smoke-tested by GitHub Actions (all CI jobs green). It could not be built in the environment
  where the project was produced, because Docker Hub was blocked by the network policy. Instead, the exact file set the Dockerfile copies was run in a clean virtualenv with
  only `requirements-api.txt`, and `/health` and `/predict` returned the expected responses.

## Repository layout

```
configs/        config.yaml (seeds, hyper-parameters)
data/raw/       UCI files (CC BY 4.0) + DATA_CARD.md
src/            data · preprocessing · clustering · generative · evaluation · fairness · privacy · monitoring · api
scripts/        run_stage1..4, train_model, build_reports, build_notebooks
notebooks/      01_eda_and_clustering · 02_vae_and_gan · 03_fairness_and_privacy · 04_evaluation
tests/          test_api.py · test_core.py
results/        JSON/CSV outputs of every experiment, synthetic samples (seed 0)
reports/        final_report.pdf · model_card.pdf · drift_report.md · figures/
docs/           case study · 2030 essay · rollback plan · checklist · defence guides · sample requests
models/         risk_model.joblib · model_meta.json · reference_population.csv
```

## License

Code: MIT (`LICENSE`). Data: CC BY 4.0, © the original creators (see `data/DATA_CARD.md`). Fonts in `assets/fonts`: DejaVu license.
