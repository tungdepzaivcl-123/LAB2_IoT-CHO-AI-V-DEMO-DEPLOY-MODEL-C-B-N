import os

required = [
    "data/telemetry_clean.csv",
    "data/feature_dataset.csv",
    "models/occupancy_baseline.joblib",
    "models/scaler.joblib",
    "models/feature_cols.json",
    "outputs/metrics.json",
    "outputs/decision_log.csv"
]

missing = []
for f in required:
    if not os.path.exists(f):
        missing.append(f)

if missing:
    print("❌ MISSING FILES:")
    for m in missing:
        print(f"   - {m}")
    print("PROJECT CHECK FAILED")
else:
    print("✅ PROJECT CHECK PASSED: Notebook outputs and model artifacts are complete.")