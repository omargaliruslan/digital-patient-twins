# Risk-scoring API image (research prototype, not a medical device)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DPT_MLFLOW=0
WORKDIR /app

COPY requirements-api.txt .
# generous timeout/retries: slow or busy networks (e.g. Codespaces during setup)
RUN pip install --no-cache-dir --default-timeout=120 --retries 10 -r requirements-api.txt

# only what the service needs: code, config and the trained model bundle
COPY src/__init__.py src/utils.py src/
COPY src/api src/api
COPY src/data src/data
COPY src/preprocessing src/preprocessing
COPY configs configs
COPY models/risk_model.joblib models/model_meta.json models/

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
