PY ?= python

.PHONY: all stage1 stage2 stage3 model stage4 reports test lint notebooks api clean

all: stage1 stage2 stage3 model stage4 reports

stage1: ; $(PY) -m scripts.run_stage1
stage2: ; $(PY) -m scripts.run_stage2
stage3: ; $(PY) -m scripts.run_stage3
model:  ; $(PY) -m scripts.train_model
stage4: ; $(PY) -m scripts.run_stage4
reports: ; $(PY) -m scripts.build_reports

test: ; DPT_MLFLOW=0 $(PY) -m pytest -q
lint: ; ruff check .

notebooks:
	$(PY) scripts/build_notebooks.py
	for n in 01_eda_and_clustering 02_vae_and_gan 03_fairness_and_privacy 04_evaluation; do \
	  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/$$n.ipynb; done

api: ; uvicorn src.api.main:app --port 8000

clean: ; rm -rf mlruns mlflow.db .pytest_cache .ruff_cache
