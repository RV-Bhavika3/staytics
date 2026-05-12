"""
Staytics – AI Customer Churn Prediction and Retention Strategy Platform
=======================================================================
main.py  –  FastAPI Backend

Exposes two endpoints:
  GET  /health   – liveness probe, returns API + model status
  POST /predict  – accepts CustomerInput JSON, returns PredictionResponse

Designed to be:
  - Deployed on Render (or any ASGI host)
  - Docker-friendly
  - 12-Factor app compliant (config via env vars)

Author  : Staytics ML Team
Tagline : Predict. Understand. Retain.
"""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.schemas import CustomerInput, PredictionResponse, HealthResponse
from backend.prediction import load_model, predict_churn, is_model_loaded

# ─────────────────────────────────────────────
# Logging configuration
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(name)s – %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("staytics.api")

# ─────────────────────────────────────────────
# Application lifecycle – load model at startup
# ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML model once when the server starts, release on shutdown."""
    logger.info("─" * 55)
    logger.info("  Staytics API – Starting up …")
    logger.info("  Predict. Understand. Retain.")
    logger.info("─" * 55)
    try:
        load_model()
        logger.info("  Model loaded and ready for inference.")
    except FileNotFoundError as exc:
        logger.warning(str(exc))
        logger.warning("  API will start but /predict will return 503 until model is loaded.")
    yield
    logger.info("Staytics API – Shutting down. Goodbye!")


# ─────────────────────────────────────────────
# FastAPI app instance
# ─────────────────────────────────────────────
app = FastAPI(
    title="Staytics API",
    description=(
        "**Staytics** – AI-Powered Customer Churn & Retention Platform.\n\n"
        "Predict. Understand. Retain.\n\n"
        "Submit a customer record to `/predict` and receive:\n"
        "- Churn probability (0–1)\n"
        "- Risk level tier (Low / Medium / High / Critical)\n"
        "- Human-readable churn reasons\n"
        "- Personalised retention recommendations"
    ),
    version="1.0.0",
    contact={
        "name": "Staytics Team",
        "email": "team@staytics.ai",
    },
    lifespan=lifespan,
)

# ─────────────────────────────────────────────
# CORS – allow Streamlit frontend and local dev
# ─────────────────────────────────────────────
ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:8501,http://127.0.0.1:8501,https://*.streamlit.app",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Tighten in production to ALLOWED_ORIGINS
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# Global exception handler
# ─────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception on {request.url}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc),
            "hint": "Please check the server logs or contact the Staytics team.",
        },
    )


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.get(
    "/",
    summary="Root",
    tags=["General"],
    include_in_schema=False,
)
async def root():
    """Friendly root response – handy for browser checks."""
    return {
        "service": "Staytics API",
        "tagline": "Predict. Understand. Retain.",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    tags=["System"],
)
async def health_check():
    """
    Liveness probe.
    Returns the API status and whether the ML model is loaded.
    Render and Docker health checks hit this endpoint.
    """
    model_ready = is_model_loaded()
    return HealthResponse(
        status="ok" if model_ready else "degraded",
        model_loaded=model_ready,
        version="1.0.0",
        message=(
            "Staytics API is running and the model is ready for predictions."
            if model_ready
            else "API is running but the model is not loaded yet. "
                 "Run `python model/train_model.py` to generate model files."
        ),
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict Customer Churn",
    tags=["Prediction"],
    responses={
        200: {"description": "Successful churn prediction with risk analysis"},
        422: {"description": "Validation error – check your input fields"},
        503: {"description": "Model not loaded – run train_model.py first"},
        500: {"description": "Internal server error during inference"},
    },
)
async def predict(customer: CustomerInput):
    """
    **Core endpoint** – Submit a customer profile and receive a full churn analysis.

    ### Input
    A JSON object with customer demographic, account, and service fields.
    All fields have sensible defaults so you can test with minimal input.

    ### Output
    ```json
    {
      "churn_prediction": "Likely to Churn",
      "churn_probability": 0.82,
      "risk_level": "High",
      "reasons": ["High monthly charges", "Short tenure", "Month-to-month contract"],
      "recommendation": "Offer a loyalty discount and schedule a customer success call."
    }
    ```
    """
    if not is_model_loaded():
        raise HTTPException(
            status_code=503,
            detail=(
                "The prediction model is not loaded. "
                "Please run `python model/train_model.py` to train and save the model, "
                "then restart the API server."
            ),
        )

    try:
        result = predict_churn(customer)
        return result
    except ValueError as exc:
        logger.warning(f"Prediction value error: {exc}")
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.error(f"Unexpected prediction error: {exc}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed due to an internal error: {exc}",
        )


# ─────────────────────────────────────────────
# Dev entry point (local run without uvicorn CLI)
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8000))
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=port,
        reload=True,          # hot-reload for development
        log_level="info",
    )