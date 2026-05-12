import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib
import os

def load_data(path):
    df = pd.read_csv(path, parse_dates=['date'])
    return df

def clean_telemetry(df):
    df = df.drop_duplicates(subset=['date'])
    df = df.sort_values('date').reset_index(drop=True)
    # numeric columns
    num_cols = ['Temperature', 'Humidity', 'Light', 'CO2', 'HumidityRatio']
    df[num_cols] = df[num_cols].interpolate(method='linear', limit_direction='both')
    # remove outliers (1% and 99% quantile)
    for col in num_cols:
        q1 = df[col].quantile(0.01)
        q99 = df[col].quantile(0.99)
        df[col] = df[col].clip(q1, q99)
    return df

def create_features(df):
    df = df.copy()
    df['hour'] = df['date'].dt.hour
    df['dayofweek'] = df['date'].dt.dayofweek
    df['Temp_roll3'] = df['Temperature'].rolling(3, min_periods=1).mean()
    df['CO2_roll3'] = df['CO2'].rolling(3, min_periods=1).mean()
    return df

def split_by_time(df, test_ratio=0.25):
    n = len(df)
    split_idx = int(n * (1 - test_ratio))
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    return train, test

def train_model(train_df, feature_cols):
    X_train = train_df[feature_cols]
    y_train = train_df['Occupancy']
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    model = LogisticRegression(random_state=42)
    model.fit(X_train_scaled, y_train)
    return model, scaler

def compute_anomaly_score(train_df, test_df, feature_cols):
    means = train_df[feature_cols].mean()
    stds = train_df[feature_cols].std()
    z_scores = (test_df[feature_cols] - means) / (stds + 1e-6)
    anomaly_score = np.abs(z_scores).mean(axis=1)
    is_anomaly = anomaly_score > 2.0
    return anomaly_score, is_anomaly

def make_decision(row):
    prob = row['occupancy_probability']
    is_anomaly = row['is_anomaly']
    co2 = row['CO2']
    light = row['Light']
    
    if is_anomaly:
        decision = "Nghi ngờ dữ liệu - không điều khiển"
        command_hint = "none"
        safety_note = "Anomaly detected, override auto control"
    elif prob > 0.7:
        decision = "Phòng đang có người, bật điều hòa/bật đèn"
        command_hint = "AC_ON,LIGHT_ON"
        safety_note = "Occupancy high confidence"
    elif prob < 0.3:
        decision = "Phòng trống, giảm năng lượng"
        command_hint = "AC_OFF,LIGHT_OFF"
        safety_note = "Occupancy low confidence"
    else:
        decision = "Cần kiểm tra thêm, giữ nguyên trạng thái"
        command_hint = "NO_ACTION"
        safety_note = "Ambiguous occupancy"
    
    # Rule CO2 cao
    if co2 > 1000 and 'AC_OFF' in command_hint:
        command_hint = command_hint.replace("AC_OFF", "AC_VENT")
        decision += " (CO2 high, enable ventilation)"
    return decision, command_hint, safety_note