import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("🔥 Starting Machine Learning (Random Forest) Training on 24 Engineered Features...")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "iith", "final_dataset1.csv")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "hack", "rf_model.pkl")
SCALER_SAVE_PATH = os.path.join(BASE_DIR, "hack", "rf_scaler.pkl")

# 1. Load Data
df = pd.read_csv(CSV_PATH)

# Features: 24 engineered mathematically derived values
feature_cols = [
    "mean", "std", "min", "max",
    "contrast", "energy", "homogeneity", "correlation",
    "h_mean", "s_mean", "v_mean", "s_std", "h_std", "v_brightness_diff",
    "b_entropy", "b_skewness", "g_entropy", "g_skewness", "r_entropy", "r_skewness",
    "fft_energy", "fft_entropy", "spectral_centroid", "fft_energy_concentration"
]
labels_cols = ["building", "road", "vegetation", "water", "soil", "background"]

X = df[feature_cols].values
y = df[labels_cols].values

# 2. Normalize Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Split
X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.15, random_state=42)

# 4. Train Random Forest (Much more powerful than simple Dense MLP for Tabular Data)
print(f"🌲 Training Random Forest Classifier on {len(X_train)} samples...")
rf = RandomForestClassifier(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1, class_weight='balanced')
rf.fit(X_train, y_train)

# Validate
y_pred = rf.predict(X_val)
val_acc = accuracy_score(y_val, y_pred)
print(f"✅ Validation Exact Match Accuracy: {val_acc:.4f}")

# 5. Save Model and Scaler
joblib.dump(rf, MODEL_SAVE_PATH)
joblib.dump(scaler, SCALER_SAVE_PATH)
print("🎯 Random Forest Model and Scaler saved successfully!")
