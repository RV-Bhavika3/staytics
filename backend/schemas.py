"""
Staytics – AI Customer Churn Prediction and Retention Strategy Platform
=======================================================================
schemas.py

Pydantic models for request validation and response serialization.
FastAPI uses these to auto-validate incoming JSON and generate OpenAPI docs.

Author  : Staytics ML Team
Tagline : Predict. Understand. Retain.
"""

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


# ─────────────────────────────────────────────
# Request schema – Customer input data
# ─────────────────────────────────────────────
class CustomerInput(BaseModel):
    """
    All fields a customer record can contain.
    Mirrors the Telco Customer Churn dataset columns.
    Default values are set to the most common / neutral values so the
    endpoint works even when some fields are omitted.
    """

    # Demographics
    gender: str = Field(default="Male", description="Customer gender: Male or Female")
    SeniorCitizen: int = Field(
        default=0,
        ge=0,
        le=1,
        description="Is the customer a senior citizen? 1 = Yes, 0 = No",
    )
    Partner: str = Field(
        default="No", description="Does the customer have a partner? Yes or No"
    )
    Dependents: str = Field(
        default="No", description="Does the customer have dependents? Yes or No"
    )

    # Account info
    tenure: int = Field(
        default=12,
        ge=0,
        description="Number of months the customer has stayed with the company",
    )
    Contract: str = Field(
        default="Month-to-month",
        description="Contract type: Month-to-month, One year, Two year",
    )
    PaperlessBilling: str = Field(
        default="Yes", description="Is billing paperless? Yes or No"
    )
    PaymentMethod: str = Field(
        default="Electronic check",
        description="Payment method used by the customer",
    )
    MonthlyCharges: float = Field(
        default=65.0, ge=0.0, description="Monthly charge amount in USD"
    )
    TotalCharges: float = Field(
        default=780.0, ge=0.0, description="Total charges over the customer lifetime"
    )

    # Phone services
    PhoneService: str = Field(
        default="Yes", description="Does the customer have phone service? Yes or No"
    )
    MultipleLines: str = Field(
        default="No",
        description="Does the customer have multiple lines? Yes, No, or No phone service",
    )

    # Internet services
    InternetService: str = Field(
        default="Fiber optic",
        description="Internet service provider: DSL, Fiber optic, or No",
    )
    OnlineSecurity: str = Field(
        default="No",
        description="Does the customer have online security? Yes, No, or No internet service",
    )
    OnlineBackup: str = Field(
        default="No",
        description="Does the customer have online backup? Yes, No, or No internet service",
    )
    DeviceProtection: str = Field(
        default="No",
        description="Does the customer have device protection? Yes, No, or No internet service",
    )
    TechSupport: str = Field(
        default="No",
        description="Does the customer have tech support? Yes, No, or No internet service",
    )
    StreamingTV: str = Field(
        default="No",
        description="Does the customer stream TV? Yes, No, or No internet service",
    )
    StreamingMovies: str = Field(
        default="No",
        description="Does the customer stream movies? Yes, No, or No internet service",
    )

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, v):
        allowed = {"Male", "Female"}
        if v not in allowed:
            raise ValueError(f"gender must be one of {allowed}")
        return v

    @field_validator("Contract")
    @classmethod
    def validate_contract(cls, v):
        allowed = {"Month-to-month", "One year", "Two year"}
        if v not in allowed:
            raise ValueError(f"Contract must be one of {allowed}")
        return v

    @field_validator("InternetService")
    @classmethod
    def validate_internet(cls, v):
        allowed = {"DSL", "Fiber optic", "No"}
        if v not in allowed:
            raise ValueError(f"InternetService must be one of {allowed}")
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 3,
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 95.75,
                "TotalCharges": 287.25,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
            }
        }


# ─────────────────────────────────────────────
# Response schema – Prediction output
# ─────────────────────────────────────────────
class PredictionResponse(BaseModel):
    """
    Structured response returned by the /predict endpoint.
    Contains the prediction, confidence, risk level, human-readable
    reasons, and a tailored retention recommendation.
    """

    churn_prediction: str = Field(
        description="Human-friendly label: 'Likely to Churn' or 'Likely to Stay'"
    )
    churn_probability: float = Field(
        description="Probability of churn between 0 and 1"
    )
    risk_level: str = Field(
        description="Risk tier: Low, Medium, High, or Critical"
    )
    reasons: List[str] = Field(
        description="Top factors driving the churn prediction"
    )
    recommendation: str = Field(
        description="Personalised retention action the business should take"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "churn_prediction": "Likely to Churn",
                "churn_probability": 0.82,
                "risk_level": "High",
                "reasons": [
                    "High monthly charges ($95.75)",
                    "Very short tenure (3 months)",
                    "Month-to-month contract",
                    "Fiber optic internet without security add-ons",
                ],
                "recommendation": (
                    "Immediately offer a loyalty discount of 15–20% on the monthly plan. "
                    "Schedule a proactive support call to address any service concerns. "
                    "Propose an annual contract with a free upgrade to retain long-term."
                ),
            }
        }


# ─────────────────────────────────────────────
# Health check response
# ─────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str
    message: str