"""
Staytics – AI Customer Churn Prediction and Retention Strategy Platform
=======================================================================
train_model.py

This script trains a Random Forest classifier on the Telco Customer Churn
dataset, builds a preprocessing pipeline, and saves both the model and
preprocessor to disk using joblib so the FastAPI backend can reload them
without re-training on every request.

Author  : Staytics ML Team
Tagline : Predict. Understand. Retain.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    accuracy_score,
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "customer_churn.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
PREPROCESSOR_PATH = os.path.join(BASE_DIR, "preprocessor.pkl")
FEATURE_NAMES_PATH = os.path.join(BASE_DIR, "feature_names.pkl")


# ─────────────────────────────────────────────
# Step 1 – Load and inspect the dataset
# ─────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    """Load CSV, print a quick summary, and return the DataFrame."""
    print(f"\n[Staytics] Loading data from: {path}")
    df = pd.read_csv(path)
    print(f"  Rows: {len(df):,}  |  Columns: {df.shape[1]}")
    print(f"  Churn distribution:\n{df['Churn'].value_counts()}\n")
    return df


# ─────────────────────────────────────────────
# Step 2 – Clean and prepare the dataset
# ─────────────────────────────────────────────
def preprocess_raw(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw Telco CSV:
    - Drop customerID (not predictive)
    - Fix TotalCharges (sometimes stored as a string with spaces)
    - Convert Churn to 0/1
    - Fill missing values
    """
    df = df.copy()

    # Drop ID column if present
    if "customerID" in df.columns:
        df.drop(columns=["customerID"], inplace=True)

    # TotalCharges is sometimes ' ' (space) for new customers – replace with 0
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"].fillna(0.0, inplace=True)

    # Encode target: Yes → 1, No → 0
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    df.dropna(subset=["Churn"], inplace=True)
    df["Churn"] = df["Churn"].astype(int)

    # Fill remaining nulls
    for col in df.select_dtypes(include="object").columns:
        df[col].fillna("Unknown", inplace=True)
    for col in df.select_dtypes(include="number").columns:
        df[col].fillna(df[col].median(), inplace=True)

    return df


# ─────────────────────────────────────────────
# Step 3 – Define feature sets
# ─────────────────────────────────────────────
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

NUMERICAL_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]


def get_available_features(df: pd.DataFrame):
    """Filter feature lists to only columns that actually exist in df."""
    cat = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    num = [c for c in NUMERICAL_FEATURES if c in df.columns]
    return cat, num


# ─────────────────────────────────────────────
# Step 4 – Build the preprocessing pipeline
# ─────────────────────────────────────────────
def build_preprocessor(cat_features: list, num_features: list) -> ColumnTransformer:
    """
    Returns a ColumnTransformer that:
    - OneHotEncodes categorical columns
    - StandardScales numerical columns
    """
    categorical_pipeline = Pipeline(
        steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    numerical_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, num_features),
            ("cat", categorical_pipeline, cat_features),
        ],
        remainder="drop",
    )
    return preprocessor


# ─────────────────────────────────────────────
# Step 5 – Train the model
# ─────────────────────────────────────────────
def train(df: pd.DataFrame):
    """
    Full training pipeline:
    1. Preprocess raw data
    2. Build feature matrix X and target y
    3. Fit preprocessor + classifier
    4. Evaluate on held-out test set
    5. Save artifacts to disk
    """
    print("[Staytics] Cleaning raw data …")
    df = preprocess_raw(df)

    cat_features, num_features = get_available_features(df)
    all_features = num_features + cat_features

    X = df[all_features]
    y = df["Churn"]

    print(f"[Staytics] Features used: {all_features}")
    print(f"[Staytics] Class balance – Churn=1: {y.mean():.2%}")

    # Train / test split (stratified to preserve class ratio)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Build preprocessor
    preprocessor = build_preprocessor(cat_features, num_features)

    # Random Forest classifier – well-balanced performance + probability support
    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",  # handles class imbalance automatically
        random_state=42,
        n_jobs=-1,
    )

    # Full pipeline
    full_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    print("[Staytics] Training Random Forest …")
    full_pipeline.fit(X_train, y_train)

    # ── Evaluation ──────────────────────────────
    y_pred = full_pipeline.predict(X_test)
    y_prob = full_pipeline.predict_proba(X_test)[:, 1]

    print("\n[Staytics] ── Model Evaluation ──────────────────────")
    print(f"  Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  ROC-AUC  : {roc_auc_score(y_test, y_prob):.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
    print("──────────────────────────────────────────────────────\n")

    # ── Save artifacts ───────────────────────────
    # We save the pipeline (which includes the preprocessor) AND the
    # standalone preprocessor so the backend can introspect feature names.
    joblib.dump(full_pipeline, MODEL_PATH)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    joblib.dump(all_features, FEATURE_NAMES_PATH)

    print(f"[Staytics] Model saved       → {MODEL_PATH}")
    print(f"[Staytics] Preprocessor saved → {PREPROCESSOR_PATH}")
    print(f"[Staytics] Feature names saved → {FEATURE_NAMES_PATH}")
    print("\n[Staytics] Training complete. Ready to serve predictions!\n")

    return full_pipeline


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    if not os.path.exists(DATA_PATH):
        print(f"[ERROR] Dataset not found at: {DATA_PATH}")
        print("  Please place 'customer_churn.csv' in the data/ directory.")
        print("  You can download it from:")
        print("  https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
        sys.exit(1)

    df = load_data(DATA_PATH)
    train(df)