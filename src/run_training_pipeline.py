import pandas as pd
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from data_utils import *

def main():
    # 1. Load data (ưu tiên raw nếu có, không thì fallback)
    if os.path.exists("data/raw_telemetry.csv"):
        df = load_data("data/raw_telemetry.csv")
        print("Loaded raw_telemetry.csv")
    else:
        df = load_data("data/occupancy_fallback_same_schema.csv")
        print("Loaded fallback dataset")
    
    # 2. Clean
    df_clean = clean_telemetry(df)
    os.makedirs("data", exist_ok=True)
    df_clean.to_csv("data/telemetry_clean.csv", index=False)
    print("Saved telemetry_clean.csv")
    
    # 3. Feature engineering
    df_feat = create_features(df_clean)
    df_feat.to_csv("data/feature_dataset.csv", index=False)
    print("Saved feature_dataset.csv")
    
    # 4. Split time-series
    train, test = split_by_time(df_feat, test_ratio=0.25)
    feature_cols = ['Temperature', 'Humidity', 'Light', 'CO2', 'HumidityRatio', 'hour', 'dayofweek', 'Temp_roll3', 'CO2_roll3']
    
    # 5. Train model
    model, scaler = train_model(train, feature_cols)
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/occupancy_baseline.joblib")
    joblib.dump(scaler, "models/scaler.joblib")
    # Save feature columns for API
    with open("models/feature_cols.json", "w") as f:
        json.dump(feature_cols, f)
    print("Saved model artifacts")
    
    # 6. Predict on test
    X_test = test[feature_cols]
    X_test_scaled = scaler.transform(X_test)
    prob = model.predict_proba(X_test_scaled)[:, 1]
    pred = (prob >= 0.5).astype(int)
    test['occupancy_probability'] = prob
    test['predicted_occupancy'] = pred
    
    # 7. Anomaly scores
    anomaly_score, is_anomaly = compute_anomaly_score(train, test, feature_cols)
    test['anomaly_score'] = anomaly_score
    test['is_anomaly'] = is_anomaly
    
    # 8. Decision log
    decisions = []
    for idx, row in test.iterrows():
        dec, cmd, safe = make_decision(row)
        decisions.append({'decision': dec, 'command_hint': cmd, 'safety_note': safe})
    decision_df = pd.DataFrame(decisions)
    test_reset = test.reset_index(drop=True)
    decision_log = pd.concat([test_reset[['date', 'occupancy_probability', 'anomaly_score', 'is_anomaly', 'CO2', 'Light']], decision_df], axis=1)
    os.makedirs("outputs", exist_ok=True)
    decision_log.to_csv("outputs/decision_log.csv", index=False)
    print("Saved decision_log.csv")
    
    # 9. Metrics
    acc = accuracy_score(test['Occupancy'], pred)
    prec = precision_score(test['Occupancy'], pred)
    rec = recall_score(test['Occupancy'], pred)
    f1 = f1_score(test['Occupancy'], pred)
    metrics = {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}
    with open("outputs/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Metrics:", metrics)
    
    # 10. Figures
    os.makedirs("outputs/figures", exist_ok=True)
    # Time series CO2
    plt.figure(figsize=(10,4))
    plt.plot(df_clean['date'], df_clean['CO2'], label='CO2')
    plt.title('CO2 over Time')
    plt.xlabel('Time')
    plt.ylabel('CO2 (ppm)')
    plt.legend()
    plt.savefig("outputs/figures/01_co2_time_series.png")
    plt.close()
    
    # Confusion matrix
    cm = confusion_matrix(test['Occupancy'], pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig("outputs/figures/02_confusion_matrix.png")
    plt.close()
    
    # Occupancy probability distribution
    plt.figure(figsize=(8,4))
    plt.hist(test['occupancy_probability'], bins=20, alpha=0.7)
    plt.title('Occupancy Probability Distribution')
    plt.xlabel('Probability')
    plt.ylabel('Count')
    plt.savefig("outputs/figures/03_occupancy_probability.png")
    plt.close()
    
    print("All figures saved in outputs/figures/")
    print("Pipeline completed successfully.")

if __name__ == "__main__":
    main()