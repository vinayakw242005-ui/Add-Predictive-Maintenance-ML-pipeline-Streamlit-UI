import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

print("[INFO] Generating synthetic IoT industrial sensor telemetry data...")
np.random.seed(42)
n_samples = 3000

data = {
    "Equipment_ID": [f"EQ-{1000 + i}" for i in range(n_samples)],
    "Operating_Hours": np.random.randint(100, 10000, size=n_samples),
    "Temperature_C": np.round(np.random.normal(75, 12, size=n_samples), 1),
    "Vibration_MM_S": np.round(
        np.random.exponential(scale=2.5, size=n_samples), 2
    ),
    "Pressure_PSI": np.round(np.random.normal(120, 15, size=n_samples), 1),
    "RPM": np.random.randint(1200, 3600, size=n_samples),
    "Days_Since_Last_Service": np.random.randint(1, 365, size=n_samples),
    "Error_Code_Logs_30D": np.random.poisson(lam=1.2, size=n_samples),
    "Equipment_Type": np.random.choice(
        ["CNC Router", "Hydraulic Press", "Conveyor Belt", "Turbine"],
        size=n_samples,
    ),
}

df = pd.DataFrame(data)

# Failure probability simulation
failure_prob = (
    0.35 * (df["Vibration_MM_S"] > 5.5).astype(int)
    + 0.30 * (df["Temperature_C"] > 92).astype(int)
    + 0.25 * (df["Error_Code_Logs_30D"] >= 3).astype(int)
    + 0.20 * (df["Days_Since_Last_Service"] > 180).astype(int)
    + 0.15 * (df["Operating_Hours"] > 7000).astype(int)
    + np.random.normal(0, 0.05, n_samples)
)

df["Failure_Risk"] = (failure_prob > 0.28).astype(int)
df.to_csv("maintenance_data.csv", index=False)
print("[INFO] Saved dataset to 'maintenance_data.csv'")

# Feature Engineering
features = df.copy()
features["Thermal_Stress_Index"] = features["Temperature_C"] * (
    features["Operating_Hours"] / 1000
)
features["Vibration_Severity"] = features["Vibration_MM_S"] / (
    features["RPM"] / 1000
)
features["Overdue_Maintenance_Flag"] = (
    features["Days_Since_Last_Service"] > 180
).astype(int)

# One-hot encoding
features = pd.get_dummies(
    features, columns=["Equipment_Type"], drop_first=False
)

feature_cols = [
    c for c in features.columns if c not in ["Equipment_ID", "Failure_Risk"]
]

X = features[feature_cols]
y = features["Failure_Risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Model Training
print("[INFO] Training Gradient Boosting Classifier...")
model = GradientBoostingClassifier(
    n_estimators=120, max_depth=5, random_state=42
)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\n=================== MODEL PERFORMANCE ===================")
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f}")
print(classification_report(y_test, y_pred))

# Save Artifacts
model_payload = {"model": model, "feature_columns": feature_cols}
joblib.dump(model_payload, "maintenance_model.pkl")
print(
    "[SUCCESS] Model artifact exported successfully as 'maintenance_model.pkl'!"
)