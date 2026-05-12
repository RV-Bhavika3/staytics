"""
Staytics – AI Customer Churn Prediction and Retention Strategy Platform
=======================================================================
prediction.py

Contains all ML inference logic:
- Loading the trained pipeline from disk (once, at startup)
- Converting CustomerInput → pandas DataFrame
- Running inference and extracting churn probability
- Generating human-readable reasons and retention recommendations

Author  : Staytics ML Team
Tagline : Predict. Understand. Retain.
"""

import os
import logging
from typing import Tuple, List

import joblib
import numpy as np
import pandas as pd

from backend.schemas import CustomerInput, PredictionResponse

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
logger = logging.getLogger("staytics.prediction")

# ─────────────────────────────────────────────
# Model paths (relative to this file's location)
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "model")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.pkl")
FEATURE_NAMES_PATH = os.path.join(MODEL_DIR, "feature_names.pkl")

# ─────────────────────────────────────────────
# Module-level singletons – loaded once
# ─────────────────────────────────────────────
_pipeline = None
_feature_names: List[str] = []


def load_model():
    """
    Load the trained sklearn Pipeline from disk.
    Called once at FastAPI startup – keeps latency low for subsequent requests.
    Raises FileNotFoundError with a helpful message if the model is missing.
    """
    global _pipeline, _feature_names

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"[Staytics] Model file not found at: {MODEL_PATH}\n"
            "  Please run: python model/train_model.py"
        )

    logger.info(f"Loading model from {MODEL_PATH} …")
    _pipeline = joblib.load(MODEL_PATH)

    if os.path.exists(FEATURE_NAMES_PATH):
        _feature_names = joblib.load(FEATURE_NAMES_PATH)
        logger.info(f"Feature names loaded: {_feature_names}")

    logger.info("Model loaded successfully.")


def is_model_loaded() -> bool:
    return _pipeline is not None


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def _customer_to_dataframe(customer: CustomerInput) -> pd.DataFrame:
    """Convert a CustomerInput Pydantic model to a single-row DataFrame."""
    data = customer.model_dump()
    return pd.DataFrame([data])


def _map_risk_level(probability: float) -> str:
    """Map a raw probability to a descriptive risk tier."""
    if probability >= 0.75:
        return "Critical"
    elif probability >= 0.55:
        return "High"
    elif probability >= 0.35:
        return "Medium"
    else:
        return "Low"


def _generate_reasons(customer: CustomerInput, probability: float) -> List[str]:
    """
    Rule-based reason generator that produces human-friendly explanations.
    These are derived from known churn signals in the Telco dataset and
    are calibrated to the actual customer data passed in.
    """
    reasons = []

    # ── Contract type ────────────────────────────────────────────────
    if customer.Contract == "Month-to-month":
        reasons.append(
            "Month-to-month contract — no long-term commitment reduces switching cost"
        )
    elif customer.Contract == "One year":
        reasons.append("One-year contract — moderate retention risk")

    # ── Tenure ───────────────────────────────────────────────────────
    if customer.tenure <= 3:
        reasons.append(
            f"Very short tenure ({customer.tenure} months) — early-stage customers churn most"
        )
    elif customer.tenure <= 12:
        reasons.append(
            f"Short tenure ({customer.tenure} months) — still in the high-risk onboarding window"
        )

    # ── Monthly charges ───────────────────────────────────────────────
    if customer.MonthlyCharges > 80:
        reasons.append(
            f"High monthly charges (${customer.MonthlyCharges:.2f}) — price sensitivity is elevated"
        )
    elif customer.MonthlyCharges > 60:
        reasons.append(
            f"Above-average monthly charges (${customer.MonthlyCharges:.2f})"
        )

    # ── Internet service & add-ons ────────────────────────────────────
    if customer.InternetService == "Fiber optic":
        missing_addons = []
        if customer.OnlineSecurity == "No":
            missing_addons.append("Online Security")
        if customer.TechSupport == "No":
            missing_addons.append("Tech Support")
        if customer.OnlineBackup == "No":
            missing_addons.append("Online Backup")
        if missing_addons:
            reasons.append(
                f"Fiber optic without {', '.join(missing_addons)} — low product stickiness"
            )

    # ── Payment method ────────────────────────────────────────────────
    if customer.PaymentMethod == "Electronic check":
        reasons.append(
            "Electronic check payment — historically linked to higher churn rates"
        )

    # ── Paperless billing ─────────────────────────────────────────────
    if customer.PaperlessBilling == "Yes" and customer.tenure < 12:
        reasons.append(
            "Paperless billing with short tenure — less engaged with service relationship"
        )

    # ── Senior citizen ────────────────────────────────────────────────
    if customer.SeniorCitizen == 1:
        reasons.append(
            "Senior citizen — may benefit from simplified or discounted plan"
        )

    # ── No dependents / partner ───────────────────────────────────────
    if customer.Dependents == "No" and customer.Partner == "No":
        reasons.append(
            "No dependents or partner — single-user accounts are easier to cancel"
        )

    # Ensure we always return at least one reason
    if not reasons:
        if probability > 0.5:
            reasons.append(
                "Combination of account attributes indicates above-average churn risk"
            )
        else:
            reasons.append(
                "Customer profile is stable — low churn signals across all dimensions"
            )

    # Cap at 5 most relevant reasons
    return reasons[:5]


def _generate_recommendation(
    customer: CustomerInput,
    risk_level: str,
    probability: float,
) -> str:
    """
    Produce a personalised, action-oriented retention recommendation
    tailored to the customer's risk level and specific attributes.
    """
    actions = []

    if risk_level in ("Critical", "High"):
        # Immediate intervention
        actions.append(
            "🚨 Immediate action required: assign a dedicated customer success manager."
        )

        if customer.Contract == "Month-to-month":
            actions.append(
                "Offer a 20–25% discount to upgrade to an annual or two-year plan, "
                "locking in revenue and reducing churn risk significantly."
            )

        if customer.MonthlyCharges > 75:
            actions.append(
                f"Current monthly charge is ${customer.MonthlyCharges:.2f}. "
                "Consider offering a loyalty pricing package or bundled discount."
            )

        if customer.TechSupport == "No":
            actions.append(
                "Complimentary 3-month Tech Support trial can improve stickiness — "
                "customers with support are 30% less likely to churn."
            )

        if customer.OnlineSecurity == "No" and customer.InternetService != "No":
            actions.append(
                "Add Online Security for one month at no charge to demonstrate value."
            )

    elif risk_level == "Medium":
        actions.append(
            "📞 Schedule a proactive check-in call within the next 7 days to "
            "assess satisfaction and address any unresolved service issues."
        )

        if customer.tenure <= 12:
            actions.append(
                "Send a personalised 'Thank You' loyalty email with an exclusive "
                "upgrade offer to deepen the customer relationship."
            )

        if customer.Contract == "Month-to-month":
            actions.append(
                "Highlight the cost savings of an annual plan in the next billing cycle."
            )

    else:  # Low risk
        actions.append(
            "✅ Customer appears stable. Continue standard engagement cadence."
        )
        actions.append(
            "Consider enrolling in a proactive loyalty rewards programme to "
            "maintain satisfaction and encourage referrals."
        )

    return " ".join(actions)


# ─────────────────────────────────────────────
# Main inference function
# ─────────────────────────────────────────────
def predict_churn(customer: CustomerInput) -> PredictionResponse:
    """
    End-to-end inference:
    1. Convert input to DataFrame
    2. Reorder columns to match training order
    3. Run prediction pipeline
    4. Extract probability and generate enriched response
    """
    if _pipeline is None:
        raise RuntimeError(
            "Model is not loaded. Call load_model() before predict_churn()."
        )

    # ── Build DataFrame ──────────────────────────────────────────────
    df = _customer_to_dataframe(customer)

    # Reorder to match training feature order (if we have the names)
    if _feature_names:
        # Only keep columns that exist in both the input and training set
        available = [f for f in _feature_names if f in df.columns]
        df = df[available]

    # ── Inference ────────────────────────────────────────────────────
    try:
        probability = float(_pipeline.predict_proba(df)[0][1])
    except Exception as exc:
        logger.error(f"Inference failed: {exc}")
        raise ValueError(f"Prediction failed: {exc}") from exc

    # Round to 4 decimal places for clean output
    probability = round(probability, 4)

    # ── Enrich response ───────────────────────────────────────────────
    risk_level = _map_risk_level(probability)
    churn_label = "Likely to Churn" if probability >= 0.5 else "Likely to Stay"
    reasons = _generate_reasons(customer, probability)
    recommendation = _generate_recommendation(customer, risk_level, probability)

    logger.info(
        f"Prediction: {churn_label} | Probability: {probability:.2%} | Risk: {risk_level}"
    )

    return PredictionResponse(
        churn_prediction=churn_label,
        churn_probability=probability,
        risk_level=risk_level,
        reasons=reasons,
        recommendation=recommendation,
    )