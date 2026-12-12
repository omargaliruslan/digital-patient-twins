# Rollback and incident plan - risk-scoring API

The service is a research prototype. These rules describe how it would be operated safely, and they are part of the Stage 4 deliverable.

## Versioning
* Every served model is an immutable bundle `models/risk_model.joblib` + `models/model_meta.json` that carries `model_version`. Each bundle is logged as an MLflow run in experiment `stage4-risk-model` (artifact + metrics + params).
* Docker images are tagged with the model version and git SHA: `digital-patient-twins-api:1.0.0-<sha>`. The previous **two** images are always kept in the registry.
* `/health` and every `/predict` response report `model_version`, so logs show which model produced each score.

## Triggers
| Signal | Source | Action |
|---|---|---|
| `/health` reports `degraded` or 5xx rate > 1% for 5 min | container healthcheck | **immediate rollback** to the previous image |
| Input validation rejects > 5% of requests in a day | API 422 logs | check the upstream data feed (units, codes); no model change |
| PSI ALERT on 1-2 features | `scripts/run_stage4` / monitoring job | investigate within 1 working day |
| PSI ALERT on ≥ 3 features, or a missingness ALERT | monitoring job | freeze retraining; label an audit sample |
| Labelled audit: AUC drops > 0.05 or calibration-in-the-large off by > 0.10, or any subgroup TPR CI falls entirely below 0.6 | audit | **rollback or recalibrate** (see below) |

## Procedure
1. **Stop the harm first.** Redeploy the last good image:
   `docker pull <registry>/digital-patient-twins-api:<previous-tag> && docker compose up -d` (or `kubectl rollout undo deployment/dpt-api`). Check `/health`, then send `docs/sample_request.json` and compare the response with `docs/sample_response.json`.
2. **Find out whether it is the data or the model.** For a PSI ALERT, first check the pipeline: units (cholesterol in mmol/L instead of mg/dl), new missing-value codes (0 used for "unknown", as in the Swiss data), changed category codes. A pipeline bug is fixed upstream, and the model stays.
3. **Decide whether it is data drift or concept drift.** Label a random audit sample (n ≥ 100, stratified by sex and age band). If discrimination (AUC) holds but calibration is off, **recalibrate** the intercept (Platt or isotonic) on the audit sample. If discrimination drops, it is concept drift: **retrain**, but only with validation on a held-out *new-site* sample and a refreshed Model Card.
4. **Promote a new version only after** CI passes (lint, tests, Docker smoke test), the subgroup table has been regenerated, and a second person signs the Model Card.
5. **Write a post-incident note** in `reports/incidents/` (date, trigger, decision, evidence).

## What is never done
* Silent online learning on unlabeled production traffic.
* Retraining on synthetic data alone to "fix" drift: synthetic data copies the old population, not the new one.
* Removing the disclaimer or the subgroup warnings from responses.
