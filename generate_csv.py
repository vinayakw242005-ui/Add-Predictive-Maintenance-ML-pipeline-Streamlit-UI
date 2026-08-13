import numpy as np
import pandas as pd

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

# Risk logic rules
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
print("Successfully generated 'maintenance_data.csv' with 3,000 records!")