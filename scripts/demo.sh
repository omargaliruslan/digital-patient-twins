#!/usr/bin/env bash
# 2-minute live demo (record your screen while running this).
# Usage: bash scripts/demo.sh
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== 1. Tests (24)"; DPT_MLFLOW=0 python -m pytest -q --color=no | tail -1

echo "== 2. Start the API"
uvicorn src.api.main:app --port 8000 > /tmp/dpt_api.log 2>&1 &
API_PID=$!; trap 'kill $API_PID' EXIT
for i in $(seq 1 20); do curl -sf localhost:8000/health >/dev/null && break; sleep 0.5; done
curl -s localhost:8000/health; echo

echo "== 3. High-risk example patient"
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d @docs/sample_request.json | python -m json.tool

echo "== 4. Unit error: cholesterol in mmol/L is rejected"
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"age":45,"sex":"female","chest_pain_type":"atypical_angina","resting_bp":120,"cholesterol":5.4,"fasting_blood_sugar_gt_120":false,"resting_ecg":"normal","max_heart_rate":170,"exercise_angina":false,"st_depression":0}' \
  | python -m json.tool

echo "== 5. Drift monitor on two unseen hospitals"
python -m scripts.run_stage4 2>/dev/null
grep -A3 "new hospital: va" reports/drift_report.md | head -4
