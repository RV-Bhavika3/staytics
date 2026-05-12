"""
Staytics – generate_sample_data.py
===================================
Generates a realistic synthetic customer churn dataset that mirrors the
structure of the Telco Customer Churn dataset.

Run this if you cannot access Kaggle:
    python data/generate_sample_data.py

Output: data/customer_churn.csv  (~1 000 rows by default)
"""

import os
import random
import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

N = 1500   # number of synthetic customers

def generate_dataset(n: int) -> pd.DataFrame:
    genders        = np.random.choice(["Male", "Female"], n)
    senior         = np.random.choice([0, 1], n, p=[0.84, 0.16])
    partner        = np.random.choice(["Yes", "No"], n, p=[0.48, 0.52])
    dependents     = np.random.choice(["Yes", "No"], n, p=[0.30, 0.70])
    tenure         = np.random.randint(0, 73, n)
    phone_service  = np.random.choice(["Yes", "No"], n, p=[0.90, 0.10])
    multi_lines    = np.where(
        phone_service == "No", "No phone service",
        np.random.choice(["Yes", "No"], n)
    )
    internet       = np.random.choice(["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22])

    def internet_addon(internet_arr):
        return np.where(
            internet_arr == "No", "No internet service",
            np.random.choice(["Yes", "No"], n)
        )

    online_security   = internet_addon(internet)
    online_backup     = internet_addon(internet)
    device_protection = internet_addon(internet)
    tech_support      = internet_addon(internet)
    streaming_tv      = internet_addon(internet)
    streaming_movies  = internet_addon(internet)

    contract       = np.random.choice(
        ["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20]
    )
    paperless      = np.random.choice(["Yes", "No"], n, p=[0.60, 0.40])
    payment        = np.random.choice(
        ["Electronic check", "Mailed check",
         "Bank transfer (automatic)", "Credit card (automatic)"], n
    )

    monthly_charges = np.round(np.random.uniform(18, 120, n), 2)
    total_charges   = np.round(monthly_charges * tenure + np.random.uniform(0, 50, n), 2)

    # Churn probability – rule-based to create realistic signal
    churn_prob = (
        0.05
        + 0.30 * (contract == "Month-to-month").astype(float)
        + 0.10 * (tenure < 6).astype(float)
        + 0.08 * (payment == "Electronic check").astype(float)
        + 0.07 * (internet == "Fiber optic").astype(float)
        + 0.06 * (senior == 1).astype(float)
        + 0.04 * (monthly_charges > 85).astype(float)
        - 0.10 * (contract == "Two year").astype(float)
        - 0.05 * (tech_support == "Yes").astype(float)
        - 0.05 * (online_security == "Yes").astype(float)
        + np.random.normal(0, 0.08, n)
    )
    churn_prob = np.clip(churn_prob, 0.02, 0.97)
    churn      = (np.random.uniform(0, 1, n) < churn_prob).astype(int)

    df = pd.DataFrame({
        "customerID"        : [f"STAY-{str(i).zfill(5)}" for i in range(n)],
        "gender"            : genders,
        "SeniorCitizen"     : senior,
        "Partner"           : partner,
        "Dependents"        : dependents,
        "tenure"            : tenure,
        "PhoneService"      : phone_service,
        "MultipleLines"     : multi_lines,
        "InternetService"   : internet,
        "OnlineSecurity"    : online_security,
        "OnlineBackup"      : online_backup,
        "DeviceProtection"  : device_protection,
        "TechSupport"       : tech_support,
        "StreamingTV"       : streaming_tv,
        "StreamingMovies"   : streaming_movies,
        "Contract"          : contract,
        "PaperlessBilling"  : paperless,
        "PaymentMethod"     : payment,
        "MonthlyCharges"    : monthly_charges,
        "TotalCharges"      : total_charges,
        "Churn"             : np.where(churn == 1, "Yes", "No"),
    })
    return df


if __name__ == "__main__":
    out_path = os.path.join(os.path.dirname(__file__), "customer_churn.csv")
    print(f"[Staytics] Generating {N} synthetic customer records …")
    df = generate_dataset(N)
    df.to_csv(out_path, index=False)
    print(f"[Staytics] Dataset saved → {out_path}")
    print(f"  Churn rate: {(df['Churn'] == 'Yes').mean():.1%}")
    print(f"  Rows: {len(df)}")