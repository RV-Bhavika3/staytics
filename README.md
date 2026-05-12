# Staytics — AI Customer Churn Prediction & Retention Platform

> **Predict. Understand. Retain.**

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B?logo=streamlit)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-F7931E?logo=scikit-learn)](https://scikit-learn.org)
[![Render](https://img.shields.io/badge/Deploy-Render-46E3B7?logo=render)](https://render.com)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker)](https://docker.com)

---

## 📌 Project Overview

**Staytics** is a production-grade, end-to-end machine learning web application that helps subscription businesses identify customers who are at risk of churning — before they leave.

Unlike a basic ML demo, Staytics delivers:
- A **churn probability score** (0–100%)
- A human-readable **risk tier** (Low / Medium / High / Critical)
- **Specific reasons** explaining why a customer is likely to churn
- **Personalised retention recommendations** for the customer success team
- **Bulk CSV analysis** for scoring thousands of customers at once

---

## 🎯 Problem Statement

Customer churn is one of the most expensive problems in subscription businesses. Acquiring a new customer costs 5–7× more than retaining an existing one. Most companies only find out a customer has churned *after* they've cancelled.

**Staytics solves this by:**
1. Predicting churn *before* it happens using historical customer behaviour
2. Explaining *why* a customer is at risk in plain language
3. Recommending *what to do* to retain that specific customer

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔮 Single prediction | Enter one customer's details and get a full churn analysis |
| 📂 Bulk CSV upload | Score an entire customer base and download a churn report |
| 📊 Dashboard metrics | Live session stats: total scored, high-risk count, average probability |
| 💡 Retention recommendations | Personalised, actionable guidance per customer |
| 🔎 Churn signals | Human-readable reasons for each prediction |
| ⚡ FastAPI backend | Clean REST API with auto-generated Swagger docs |
| 🐳 Docker support | Single-command containerised deployment |
| 🚀 Render-ready | Zero-config deployment on Render |

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────┐
│                  User (Browser)                   │
└──────────────────┬───────────────────────────────┘
                   │  HTTP
┌──────────────────▼───────────────────────────────┐
│           Streamlit Frontend (port 8501)          │
│  • Customer input form                            │
│  • Result cards, risk gauge, recommendations      │
│  • Bulk CSV upload & report download              │
└──────────────────┬───────────────────────────────┘
                   │  POST /predict (JSON)
┌──────────────────▼───────────────────────────────┐
│            FastAPI Backend (port 8000)            │
│  • GET  /health  → liveness probe                 │
│  • POST /predict → churn inference                │
│  • Pydantic input validation                      │
│  • Graceful error handling                        │
└──────────────────┬───────────────────────────────┘
                   │  joblib.load()
┌──────────────────▼───────────────────────────────┐
│             ML Prediction Engine                  │
│  • sklearn Pipeline (preprocessor + classifier)  │
│  • Random Forest (300 estimators, balanced)       │
│  • Feature engineering + probability output       │
└──────────────────┬───────────────────────────────┘
                   │  trained on
┌──────────────────▼───────────────────────────────┐
│         Telco Customer Churn Dataset              │
│         (7,043 rows × 21 columns)                 │
└──────────────────────────────────────────────────┘
```

---

## 📁 Folder Structure

```
staytics/
│
├── backend/
│   ├── main.py          ← FastAPI app: routes, CORS, error handling
│   ├── schemas.py       ← Pydantic models: CustomerInput, PredictionResponse
│   └── prediction.py   ← ML inference: load model, generate reasons & recommendations
│
├── frontend/
│   └── app.py           ← Streamlit UI: forms, result cards, bulk upload, CSS
│
├── model/
│   ├── train_model.py   ← Training script: preprocess → fit → save .pkl files
│   ├── model.pkl        ← Trained sklearn Pipeline (generated, not tracked in git)
│   ├── preprocessor.pkl ← Fitted ColumnTransformer (generated)
│   └── feature_names.pkl ← Ordered feature list (generated)
│
├── data/
│   ├── customer_churn.csv      ← Dataset (download from Kaggle or generate)
│   └── generate_sample_data.py ← Synthetic data generator (no Kaggle needed)
│
├── requirements.txt     ← All Python dependencies pinned
├── Dockerfile           ← Production Docker image for the FastAPI backend
├── .gitignore           ← Excludes .pkl files, venvs, secrets
└── README.md            ← This file
```

---

## 🚀 Quick Start – Local Development

### Prerequisites
- Python 3.10 or 3.11
- pip

### 1 – Clone the repository

```bash
git clone https://github.com/your-username/staytics.git
cd staytics
```

### 2 – Create a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3 – Install dependencies

```bash
pip install -r requirements.txt
```

### 4 – Get the dataset

**Option A – Download from Kaggle (recommended):**
```
https://www.kaggle.com/datasets/blastchar/telco-customer-churn
```
Save the file as `data/customer_churn.csv`.

**Option B – Generate synthetic data:**
```bash
python data/generate_sample_data.py
```
This creates a realistic 1,500-row synthetic dataset in `data/customer_churn.csv`.

### 5 – Train the model

```bash
python model/train_model.py
```

Expected output:
```
[Staytics] Loading data from: data/customer_churn.csv
  Rows: 7,043  |  Columns: 21
[Staytics] Training Random Forest …
[Staytics] ── Model Evaluation ──────────────────────
  Accuracy : 0.8134
  ROC-AUC  : 0.8562
[Staytics] Model saved       → model/model.pkl
[Staytics] Training complete. Ready to serve predictions!
```

### 6 – Start the FastAPI backend

```bash
# from the project root
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`  
Swagger docs: `http://localhost:8000/docs`

### 7 – Start the Streamlit frontend

Open a **new terminal tab** (keep the backend running):

```bash
# Set the API URL (defaults to localhost:8000)
export API_BASE_URL=http://localhost:8000   # Linux/macOS
set API_BASE_URL=http://localhost:8000       # Windows

streamlit run frontend/app.py
```

The app opens at `http://localhost:8501`

---

## 🌐 API Reference

### `GET /health`

Returns API liveness status and model load state.

**Response 200:**
```json
{
  "status": "ok",
  "model_loaded": true,
  "version": "1.0.0",
  "message": "Staytics API is running and the model is ready for predictions."
}
```

---

### `POST /predict`

Submit a customer profile and receive a full churn analysis.

**Request body (all fields optional, defaults provided):**
```json
{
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
  "StreamingMovies": "Yes"
}
```

**Response 200:**
```json
{
  "churn_prediction": "Likely to Churn",
  "churn_probability": 0.82,
  "risk_level": "High",
  "reasons": [
    "Month-to-month contract — no long-term commitment reduces switching cost",
    "Very short tenure (3 months) — early-stage customers churn most",
    "High monthly charges ($95.75) — price sensitivity is elevated",
    "Fiber optic without Online Security, Tech Support, Online Backup",
    "Electronic check payment — historically linked to higher churn rates"
  ],
  "recommendation": "🚨 Immediate action required: assign a dedicated customer success manager. Offer a 20–25% discount to upgrade to an annual plan. Add Online Security for one month at no charge to demonstrate value."
}
```

**Error responses:**
| Status | Meaning |
|---|---|
| `422` | Validation error – invalid field values |
| `503` | Model not loaded – run `train_model.py` |
| `500` | Internal server error |

---

## 🧪 Testing with Postman

### Setup

1. Open Postman
2. Create a new Collection: **"Staytics API Tests"**

### Test 1 – Health check

| Field | Value |
|---|---|
| Method | `GET` |
| URL | `http://localhost:8000/health` |

Click **Send** → expect `"status": "ok"`.

### Test 2 – High-risk customer (should churn)

| Field | Value |
|---|---|
| Method | `POST` |
| URL | `http://localhost:8000/predict` |
| Body type | `raw → JSON` |

```json
{
  "gender": "Female",
  "SeniorCitizen": 1,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 2,
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 105.50,
  "TotalCharges": 211.00,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes"
}
```

Expected: `risk_level` = `"Critical"` or `"High"`, `churn_probability` > 0.70.

### Test 3 – Low-risk loyal customer

```json
{
  "gender": "Male",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "Yes",
  "tenure": 60,
  "Contract": "Two year",
  "PaperlessBilling": "No",
  "PaymentMethod": "Bank transfer (automatic)",
  "MonthlyCharges": 45.00,
  "TotalCharges": 2700.00,
  "PhoneService": "Yes",
  "MultipleLines": "Yes",
  "InternetService": "DSL",
  "OnlineSecurity": "Yes",
  "OnlineBackup": "Yes",
  "DeviceProtection": "Yes",
  "TechSupport": "Yes",
  "StreamingTV": "No",
  "StreamingMovies": "No"
}
```

Expected: `risk_level` = `"Low"`, `churn_probability` < 0.30.

### Test 4 – Validation error

Send `Contract: "Weekly"` → expect `422 Unprocessable Entity`.

---

## 🐳 Docker Deployment

### Build the image

```bash
docker build -t staytics-api .
```

### Run the container

```bash
docker run -d \
  --name staytics-api \
  -p 8000:8000 \
  staytics-api
```

### Test it

```bash
curl http://localhost:8000/health
```

---

## ☁️ Deploying on Render

### Deploy the FastAPI Backend

1. Push your repository to GitHub
2. Go to [render.com](https://render.com) → **New** → **Web Service**
3. Connect your GitHub repo
4. Configure:

| Setting | Value |
|---|---|
| **Name** | `staytics-api` |
| **Runtime** | Python 3 |
| **Build Command** | `pip install -r requirements.txt && python data/generate_sample_data.py && python model/train_model.py` |
| **Start Command** | `uvicorn backend.main:app --host 0.0.0.0 --port $PORT` |
| **Plan** | Free (or Starter for always-on) |

5. Click **Create Web Service**
6. Copy the Render URL, e.g. `https://staytics-api.onrender.com`

### Deploy the Streamlit Frontend

1. Go to [render.com](https://render.com) → **New** → **Web Service**
2. Configure:

| Setting | Value |
|---|---|
| **Name** | `staytics-frontend` |
| **Runtime** | Python 3 |
| **Build Command** | `pip install -r requirements.txt` |
| **Start Command** | `streamlit run frontend/app.py --server.port $PORT --server.address 0.0.0.0` |
| **Environment Variable** | `API_BASE_URL` = `https://staytics-api.onrender.com` |

3. Click **Create Web Service**

⚠️ **Note:** On the free Render plan, services spin down after 15 minutes of inactivity and take ~30 seconds to wake up. Upgrade to a paid plan for always-on production use.

---

## 🎬 Demo Video Guidance

When recording your demo video, follow this sequence:

1. **Intro (30 sec)** — Show the project title, describe the problem and your solution in 2 sentences.
2. **Architecture (45 sec)** — Briefly show the folder structure in VS Code. Mention FastAPI, Streamlit, sklearn.
3. **Model training (60 sec)** — Run `python model/train_model.py` live. Point out accuracy and ROC-AUC.
4. **Backend API (90 sec)**
   - Start uvicorn, open `/docs` in browser
   - Show the `GET /health` response
   - POST the high-risk customer payload, walk through the JSON response
5. **Postman testing (60 sec)** — Run the three test cases, highlight that invalid input returns 422.
6. **Streamlit frontend (2 min)**
   - Open the app, fill in a high-risk customer, click Predict
   - Walk through the result card: probability bar, risk badge, reasons, recommendation
   - Switch to Bulk Analysis, upload a CSV, show the dashboard metrics and download the report
7. **Deployment (30 sec)** — Show the live Render URLs for both services.
8. **Wrap-up (30 sec)** — Summarise key learnings and future improvements.

Total suggested length: **6–8 minutes**

---

## 🔮 Future Improvements

- **SHAP explainability** — Use SHAP values for model-native (not rule-based) reasons
- **User authentication** — Protect the API with JWT tokens
- **Database integration** — Store prediction history in PostgreSQL
- **Email alerts** — Automatically notify CSMs when a customer hits Critical risk
- **A/B testing dashboard** — Track which retention strategies actually work
- **Retraining pipeline** — Scheduled monthly retraining when new customer data arrives
- **LLM-enhanced recommendations** — Use Claude API to generate dynamic, context-rich retention copy

---

## 👤 Author

**Staytics Team**  
Built as a capstone internship project demonstrating end-to-end ML deployment.

> *Predict. Understand. Retain.*
