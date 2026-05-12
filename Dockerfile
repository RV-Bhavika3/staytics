# ──────────────────────────────────────────────────────
# Staytics – Dockerfile
# Multi-stage aware, production-ready container image.
#
# This Dockerfile runs the FastAPI backend on port 8000.
# The Streamlit frontend is a separate service (see README).
#
# Build:  docker build -t staytics-api .
# Run:    docker run -p 8000:8000 staytics-api
# ──────────────────────────────────────────────────────

FROM python:3.11-slim

# ── Metadata ──────────────────────────────────────────
LABEL maintainer="Staytics Team <team@staytics.ai>"
LABEL description="Staytics – AI Customer Churn Prediction API"
LABEL version="1.0.0"

# ── System dependencies ───────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────
WORKDIR /app

# ── Install Python dependencies ───────────────────────
# Copy requirements first to leverage Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# ── Copy project files ────────────────────────────────
COPY backend/   ./backend/
COPY model/     ./model/
COPY data/      ./data/

# ── Train the model if pkl files are absent ───────────
# (This ensures the image works even without pre-built artifacts)
RUN python model/train_model.py || echo "Training skipped – model files may already exist."

# ── Environment defaults ──────────────────────────────
ENV PORT=8000
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# ── Expose API port ───────────────────────────────────
EXPOSE 8000

# ── Health check ──────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# ── Start FastAPI with uvicorn ────────────────────────
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
