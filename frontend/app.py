"""
Staytics – Customer Retention Command Center
=============================================
frontend/app.py  •  Streamlit UI  •  v3

A premium SaaS-grade retention intelligence platform.
Connects to the FastAPI backend at /predict and /health.

Author  : Staytics ML Team
Tagline : Predict. Understand. Retain.
"""

import io
import os
import time
import math
import requests
import pandas as pd
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Staytics – Retention Command Center",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Backend URL ───────────────────────────────────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

# ─────────────────────────────────────────────────────────────────────
# DESIGN SYSTEM CSS
# Aesthetic: Clean editorial SaaS — off-white canvas, ink-dark type,
# amber/gold accent, structured grid, generous whitespace.
# Fonts: Playfair Display (headings) + DM Sans (body)
# Safe CSS only — no floating div blocks injected into content flow.
# ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

/* ── Root tokens ─────────────────────────────────── */
:root {
  --canvas:   #F7F5F0;
  --surface:  #FFFFFF;
  --ink:      #1A1714;
  --ink-2:    #3D3936;
  --ink-3:    #6B6762;
  --accent:   #C8963E;
  --accent-2: #E8B45A;
  --danger:   #C0392B;
  --warning:  #D68910;
  --ok:       #1E8449;
  --border:   #E2DDD6;
  --radius:   10px;
}

/* ── Global ──────────────────────────────────────── */
html, body, [class*="css"] {
  font-family: 'DM Sans', sans-serif;
  background-color: var(--canvas) !important;
  color: var(--ink) !important;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container {
  padding: 0 2.5rem 4rem !important;
  max-width: 1200px !important;
}

/* ── Sidebar ─────────────────────────────────────── */
[data-testid="stSidebar"] {
  background: var(--ink) !important;
  border-right: none !important;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] div { color: #C8C4BE !important; }
[data-testid="stSidebar"] .stRadio label { color: #E8E4DE !important; font-size: 0.9rem; }
[data-testid="stSidebar"] hr { border-color: #2E2B28 !important; }

/* ── Metric cards ────────────────────────────────── */
[data-testid="metric-container"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
  padding: 1.1rem 1.3rem !important;
  box-shadow: 0 1px 4px rgba(0,0,0,0.05) !important;
}
[data-testid="stMetricLabel"] > div {
  color: var(--ink-3) !important;
  font-size: 0.75rem !important;
  font-weight: 600 !important;
  text-transform: uppercase !important;
  letter-spacing: 0.07em !important;
}
[data-testid="stMetricValue"] {
  color: var(--ink) !important;
  font-family: 'Playfair Display', serif !important;
  font-size: 1.8rem !important;
}
[data-testid="stMetricDelta"] { font-size: 0.8rem !important; }

/* ── Tabs ────────────────────────────────────────── */
[data-testid="stTabs"] [role="tablist"] {
  border-bottom: 2px solid var(--border) !important;
  gap: 0 !important;
}
[data-testid="stTabs"] [role="tab"] {
  font-family: 'DM Sans', sans-serif !important;
  font-weight: 600 !important;
  font-size: 0.85rem !important;
  color: var(--ink-3) !important;
  padding: 0.6rem 1.2rem !important;
  border-radius: 0 !important;
  border-bottom: 2px solid transparent !important;
  margin-bottom: -2px !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
  color: var(--accent) !important;
  border-bottom-color: var(--accent) !important;
  background: transparent !important;
}

/* ── Buttons ─────────────────────────────────────── */
.stButton > button {
  background: var(--ink) !important;
  color: #F7F5F0 !important;
  font-family: 'DM Sans', sans-serif !important;
  font-weight: 600 !important;
  font-size: 0.9rem !important;
  border: none !important;
  border-radius: var(--radius) !important;
  padding: 0.6rem 1.8rem !important;
  letter-spacing: 0.03em !important;
  transition: background 0.15s !important;
}
.stButton > button:hover { background: #2E2B28 !important; }

/* Primary submit button accent */
div[data-testid="stForm"] button[kind="primaryFormSubmit"] {
  background: var(--accent) !important;
  color: white !important;
  font-size: 1rem !important;
  padding: 0.65rem !important;
}
div[data-testid="stForm"] button[kind="primaryFormSubmit"]:hover {
  background: #A67A2E !important;
}

/* ── Form inputs ─────────────────────────────────── */
.stSelectbox > div > div,
.stNumberInput > div > div > input,
.stTextInput > div > div > input,
.stSlider { color: var(--ink) !important; }
.stSelectbox label, .stNumberInput label,
.stTextInput label, .stSlider label {
  color: var(--ink-2) !important;
  font-weight: 500 !important;
  font-size: 0.83rem !important;
}

/* ── Progress bar ────────────────────────────────── */
[data-testid="stProgressBar"] > div > div {
  border-radius: 99px !important;
}

/* ── Expander ────────────────────────────────────── */
[data-testid="stExpander"] {
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
  background: var(--surface) !important;
}

/* ── Info / success / error banners ─────────────── */
[data-testid="stAlert"] {
  border-radius: var(--radius) !important;
  font-size: 0.9rem !important;
}

/* ── Dataframe ───────────────────────────────────── */
[data-testid="stDataFrame"] { border-radius: var(--radius) !important; }

/* ── Download button ─────────────────────────────── */
[data-testid="stDownloadButton"] button {
  background: transparent !important;
  color: var(--accent) !important;
  border: 1.5px solid var(--accent) !important;
  font-weight: 600 !important;
  border-radius: var(--radius) !important;
}
[data-testid="stDownloadButton"] button:hover {
  background: var(--accent) !important;
  color: white !important;
}

/* ── Divider ─────────────────────────────────────── */
hr { border-color: var(--border) !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────────────
defaults = {
    "total_scored":    0,
    "high_risk_count": 0,
    "prob_total":      0.0,
    "bulk_results":    None,
    "last_result":     None,
    "last_payload":    None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ─────────────────────────────────────────────────────────────────────
# API HELPERS
# ─────────────────────────────────────────────────────────────────────
def call_predict_api(payload: dict) -> dict | None:
    try:
        r = requests.post(f"{API_BASE_URL}/predict", json=payload, timeout=30)
        if r.status_code == 200:
            return r.json()
        st.error(f"API error {r.status_code}: {r.text}")
        return None
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot reach backend at **{API_BASE_URL}**. Is the FastAPI server running?")
        return None
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        return None

def check_health() -> bool:
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return r.status_code == 200 and r.json().get("model_loaded", False)
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────────────
# PURE-PYTHON HELPERS  
# ─────────────────────────────────────────────────────────────────────
def risk_color(risk: str) -> str:
    return {"Critical": "#C0392B", "High": "#D68910", "Medium": "#1F618D", "Low": "#1E8449"}.get(risk, "#6B6762")

def risk_icon(risk: str) -> str:
    return {"Critical": "🔴", "High": "🟠", "Medium": "🔵", "Low": "🟢"}.get(risk, "⚪")

def priority_score(prob: float, monthly: float) -> int:
    """
    Customer Priority Score (0–100):
    Combines churn probability and monthly revenue at risk.
    Higher = needs more urgent attention.
    """
    revenue_factor = min(monthly / 120.0, 1.0)   # normalise to $120 cap
    raw = (prob * 0.65) + (revenue_factor * 0.35)
    return min(int(raw * 100), 100)

def priority_label(score: int) -> str:
    if score >= 75: return "P1 — Escalate Now"
    if score >= 50: return "P2 — Act This Week"
    if score >= 30: return "P3 — Monitor"
    return "P4 — Healthy"

def revenue_at_risk(prob: float, monthly: float) -> float:
    """Expected annual revenue loss if customer churns."""
    return round(prob * monthly * 12, 2)

def sim_risk(base_prob: float, contract_change: bool, charge_reduction_pct: float) -> float:
    """
    Simple frontend-only simulation:
    Estimate improved churn probability after retention levers are applied.
    """
    p = base_prob
    if contract_change:
        p = p * 0.55          # long-term contract cuts risk ~45%
    p = p * (1 - charge_reduction_pct * 0.004)   # each % discount ~ 0.4% risk drop
    return max(round(p, 4), 0.02)

def retention_plan(risk: str, prob: float, monthly: float) -> dict:
    """Generate a structured retention action plan."""
    if risk == "Critical":
        return {
            "immediate":    "Assign dedicated Customer Success Manager within 24 hours.",
            "offer":        f"Offer 25–30% loyalty discount on current plan (${monthly:.0f}/mo → ~${monthly*0.73:.0f}/mo).",
            "followup":     "Follow-up call within 48 hours. Escalate to Director of CS if no response.",
            "team_note":    "Flag in CRM as Priority 1. Block auto-renewal cancellation for 7 days.",
        }
    elif risk == "High":
        return {
            "immediate":    "Reach out via email and phone within 48 hours.",
            "offer":        f"Propose annual plan upgrade with 20% savings (~${monthly*0.80:.0f}/mo).",
            "followup":     "Schedule check-in call within 5 business days.",
            "team_note":    "Add to weekly high-risk review dashboard. Log all contact attempts.",
        }
    elif risk == "Medium":
        return {
            "immediate":    "Send a personalised satisfaction survey and loyalty email.",
            "offer":        "Highlight value-add features they haven't enabled yet (Tech Support, Security).",
            "followup":     "Automated 14-day re-engagement flow. Manual review if no engagement.",
            "team_note":    "Add to monthly at-risk segment report. No immediate escalation needed.",
        }
    else:
        return {
            "immediate":    "Continue standard engagement. Enrol in loyalty rewards programme.",
            "offer":        "Offer referral incentive — low-risk customers make great advocates.",
            "followup":     "Quarterly business review. Standard renewal reminder 60 days out.",
            "team_note":    "Healthy customer. Consider for case study or testimonial request.",
        }


# ─────────────────────────────────────────────────────────────────────
# ── SIDEBAR
# ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    # Logo / branding block (safe inline style on a single element)
    st.markdown("""
    <div style="padding: 1.5rem 0 0.5rem;">
      <div style="font-family:'Playfair Display',serif; font-size:1.6rem;
                  font-weight:900; color:#F7F5F0; letter-spacing:-0.02em;">
        Stay<span style="color:#C8963E;">tics</span>
      </div>
      <div style="font-size:0.7rem; color:#6B6762; text-transform:uppercase;
                  letter-spacing:0.14em; margin-top:2px;">
        Retention Command Center
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    nav = st.radio(
        "Navigate",
        ["◈  Analyze Customer", "⬡  Portfolio Analysis", "○  About"],
        label_visibility="collapsed",
    )

    st.divider()

    # API status
    api_ok = check_health()
    status_dot = "🟢" if api_ok else "🔴"
    status_txt = "Model Ready" if api_ok else "API Offline"
    st.markdown(f"**{status_dot} {status_txt}**")
    if not api_ok:
        st.caption(f"Expecting backend at `{API_BASE_URL}`")

    st.divider()

    # Session KPIs
    st.markdown("""<div style="font-size:0.7rem; color:#6B6762;
        text-transform:uppercase; letter-spacing:0.1em;
        margin-bottom:0.8rem;">Session Overview</div>""",
        unsafe_allow_html=True)

    st.metric("Customers Analysed", st.session_state.total_scored)
    st.metric("High / Critical Risk", st.session_state.high_risk_count)
    if st.session_state.total_scored > 0:
        avg = st.session_state.prob_total / st.session_state.total_scored
        st.metric("Avg Churn Probability", f"{avg:.1%}")

    st.divider()
    st.caption("Staytics v3.0  •  Predict. Understand. Retain.")


# ─────────────────────────────────────────────────────────────────────
# PAGE HEADER  (safe — one styling block, no content divs)
# ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding: 2.5rem 0 1rem; border-bottom: 2px solid #C8963E; margin-bottom: 2rem;">
  <div style="font-size:0.72rem; font-weight:600; letter-spacing:0.16em;
              text-transform:uppercase; color:#C8963E; margin-bottom:0.4rem;">
    Customer Retention Intelligence
  </div>
  <div style="font-family:'Playfair Display',serif; font-size:2.4rem;
              font-weight:900; color:#1A1714; line-height:1.1;">
    Retention Command Center
  </div>
  <div style="color:#6B6762; font-size:0.95rem; margin-top:0.5rem; font-weight:300;">
    Identify at-risk customers · Understand the why · Execute the right retention play
  </div>
</div>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
# PAGE 1 — ANALYZE CUSTOMER
# ═════════════════════════════════════════════════════════════════════
if "Analyze" in nav:

    st.markdown("### Customer Intelligence Form")
    st.markdown(
        "Complete the three sections below to generate a full churn risk assessment, "
        "retention action plan, and what-if simulation for this customer.",
        help="All fields have defaults — fill in what you know and click Analyse."
    )
    st.markdown("")

    with st.form("analyze_form"):

        # ── SECTION 1: Customer Profile ───────────────────────────────
        st.markdown("""<div style="font-family:'Playfair Display',serif;
            font-size:1.15rem; font-weight:700; color:#1A1714;
            border-left:3px solid #C8963E; padding-left:0.75rem;
            margin-bottom:1rem;">① Customer Profile</div>""",
            unsafe_allow_html=True)

        p1, p2, p3, p4 = st.columns(4)
        gender      = p1.selectbox("Gender", ["Male", "Female"])
        senior      = p2.selectbox("Senior Citizen", ["No", "Yes"],
                        help="Is the customer 65 or older?")
        partner     = p3.selectbox("Has a Partner", ["No", "Yes"])
        dependents  = p4.selectbox("Has Dependents", ["No", "Yes"],
                        help="Children or family dependants at home")

        st.markdown("")

        # ── SECTION 2: Billing & Contract ────────────────────────────
        st.markdown("""<div style="font-family:'Playfair Display',serif;
            font-size:1.15rem; font-weight:700; color:#1A1714;
            border-left:3px solid #C8963E; padding-left:0.75rem;
            margin-bottom:1rem; margin-top:0.5rem;">② Billing &amp; Contract</div>""",
            unsafe_allow_html=True)

        b1, b2, b3 = st.columns(3)
        tenure   = b1.number_input("Tenure (months)", 0, 120, 12,
                     help="How long has this customer been with you?")
        contract = b2.selectbox("Contract Type",
                     ["Month-to-month", "One year", "Two year"],
                     help="Month-to-month customers are highest churn risk")
        payment  = b3.selectbox("Payment Method",
                     ["Electronic check", "Mailed check",
                      "Bank transfer (automatic)", "Credit card (automatic)"])

        b4, b5, b6 = st.columns(3)
        monthly_charges = b4.number_input("Monthly Charges ($)", 0.0, 500.0, 65.0, 0.5)
        total_charges   = b5.number_input("Total Charges ($)",   0.0, 100_000.0, 780.0, 1.0)
        paperless       = b6.selectbox("Paperless Billing", ["Yes", "No"])

        st.markdown("")

        # ── SECTION 3: Services Subscribed ───────────────────────────
        st.markdown("""<div style="font-family:'Playfair Display',serif;
            font-size:1.15rem; font-weight:700; color:#1A1714;
            border-left:3px solid #C8963E; padding-left:0.75rem;
            margin-bottom:1rem; margin-top:0.5rem;">③ Services Subscribed</div>""",
            unsafe_allow_html=True)

        s1, s2 = st.columns(2)
        phone_service = s1.selectbox("Phone Service", ["Yes", "No"])
        multi_lines   = s2.selectbox("Multiple Lines",
                          ["No", "Yes", "No phone service"])

        i1, i2, i3, i4 = st.columns(4)
        internet = i1.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        security = i2.selectbox("Online Security",
                     ["No", "Yes", "No internet service"])
        backup   = i3.selectbox("Online Backup",
                     ["No", "Yes", "No internet service"])
        device   = i4.selectbox("Device Protection",
                     ["No", "Yes", "No internet service"])

        i5, i6, i7, _ = st.columns(4)
        tech_support     = i5.selectbox("Tech Support",
                             ["No", "Yes", "No internet service"])
        streaming_tv     = i6.selectbox("Streaming TV",
                             ["No", "Yes", "No internet service"])
        streaming_movies = i7.selectbox("Streaming Movies",
                             ["No", "Yes", "No internet service"])

        st.markdown("")
        submitted = st.form_submit_button(
            "◈  Run Full Retention Analysis", use_container_width=True
        )

    # ── API call on submit ────────────────────────────────────────────
    if submitted:
        payload = {
            "gender":           gender,
            "SeniorCitizen":    1 if senior == "Yes" else 0,
            "Partner":          partner,
            "Dependents":       dependents,
            "tenure":           int(tenure),
            "Contract":         contract,
            "PaperlessBilling": paperless,
            "PaymentMethod":    payment,
            "MonthlyCharges":   float(monthly_charges),
            "TotalCharges":     float(total_charges),
            "PhoneService":     phone_service,
            "MultipleLines":    multi_lines,
            "InternetService":  internet,
            "OnlineSecurity":   security,
            "OnlineBackup":     backup,
            "DeviceProtection": device,
            "TechSupport":      tech_support,
            "StreamingTV":      streaming_tv,
            "StreamingMovies":  streaming_movies,
        }

        with st.spinner("Running retention analysis …"):
            time.sleep(0.4)
            result = call_predict_api(payload)

        if result:
            st.session_state.last_result  = result
            st.session_state.last_payload = payload
            st.session_state.total_scored += 1
            st.session_state.prob_total   += result["churn_probability"]
            if result["risk_level"] in ("High", "Critical"):
                st.session_state.high_risk_count += 1

    # ── Results panel — shown if we have a result in session ─────────
    result  = st.session_state.last_result
    payload = st.session_state.last_payload

    if result and payload:
        prob     = result["churn_probability"]
        risk     = result["risk_level"]
        monthly  = payload["MonthlyCharges"]
        is_churn = result["churn_prediction"] == "Likely to Churn"
        pscore   = priority_score(prob, monthly)
        rar      = revenue_at_risk(prob, monthly)
        plan     = retention_plan(risk, prob, monthly)

        st.markdown("---")

        # ──────────────────────────────────────────────────────────────
        # TABS: Executive Summary / Churn Signals / Action Plan / Simulator
        # ──────────────────────────────────────────────────────────────
        tab1, tab2, tab3, tab4 = st.tabs([
            "📋  Executive Summary",
            "🔎  Churn Signals",
            "🎯  Retention Action Plan",
            "⚙️  What-If Simulator",
        ])

        # ── TAB 1: Executive Summary ──────────────────────────────────
        with tab1:
            st.markdown("")

            # Five KPI cards
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Prediction",
                      "Will Churn" if is_churn else "Will Stay",
                      delta="⚠️ At Risk" if is_churn else "✓ Stable",
                      delta_color="inverse" if is_churn else "normal")
            k2.metric("Churn Probability", f"{prob*100:.1f}%")
            k3.metric("Risk Level",        f"{risk_icon(risk)} {risk}")
            k4.metric("Priority Score",    f"{pscore} / 100",
                      help="Combines churn probability and monthly revenue at stake")
            k5.metric("Annual Revenue at Risk", f"${rar:,.0f}")

            st.markdown("")

            # Probability gauge
            bar_color = {"Critical": "🟥", "High": "🟧", "Medium": "🟦", "Low": "🟩"}.get(risk, "⬜")
            st.markdown(f"**Churn Probability  —  {prob*100:.1f}%**")
            st.progress(min(int(prob * 100), 100))
            st.caption(f"{bar_color} {risk} Risk  ·  Priority: {priority_label(pscore)}")

            st.markdown("")

            # Verdict banner
            if is_churn:
                st.error(
                    f"**⚠️ {result['churn_prediction']}**  —  This customer has a "
                    f"**{prob*100:.1f}%** probability of churning. With ${monthly:.0f}/month "
                    f"in recurring revenue, inaction could cost **${rar:,.0f}/year**. "
                    f"Escalation priority: **{priority_label(pscore)}**."
                )
            else:
                st.success(
                    f"**✅ {result['churn_prediction']}**  —  Churn probability is low at "
                    f"**{prob*100:.1f}%**. This customer is stable. Continue standard "
                    f"engagement and consider enrolling in a loyalty programme."
                )

            st.markdown("")

            # Business impact box
            st.markdown("**Business Impact Summary**")
            impact_col1, impact_col2 = st.columns(2)
            with impact_col1:
                st.markdown(f"""
| Metric | Value |
|---|---|
| Monthly Recurring Revenue | ${monthly:,.2f} |
| Annual Revenue at Risk | ${rar:,.2f} |
| Customer Tenure | {payload['tenure']} months |
| Contract Type | {payload['Contract']} |
""")
            with impact_col2:
                st.markdown(f"""
| Metric | Value |
|---|---|
| Churn Probability | {prob*100:.1f}% |
| Risk Tier | {risk} |
| Priority Score | {pscore} / 100 |
| Recommended Action | {priority_label(pscore)} |
""")

        # ── TAB 2: Churn Signals ──────────────────────────────────────
        with tab2:
            st.markdown("")
            st.markdown("**Factors driving this customer's churn risk:**")
            st.markdown("Our model identified the following signals from this customer's profile.")
            st.markdown("")

            reasons = result.get("reasons", [])
            if reasons:
                for i, reason in enumerate(reasons, 1):
                    # Use expander for each signal — clean, readable, no raw divs
                    with st.expander(f"Signal {i} — {reason[:55]}{'…' if len(reason)>55 else ''}",
                                     expanded=(i <= 2)):
                        st.markdown(f"**{reason}**")
                        st.caption(
                            "This factor was identified as a statistically significant "
                            "contributor to churn risk based on historical customer patterns."
                        )
            else:
                st.info("No specific signals returned from the model.")

            st.markdown("")
            st.markdown("**Model Recommendation from Backend**")
            st.info(result.get("recommendation", "No recommendation available."))

        # ── TAB 3: Retention Action Plan ──────────────────────────────
        with tab3:
            st.markdown("")
            st.markdown(
                f"**{risk_icon(risk)} {risk}-Risk Action Plan** — "
                f"Priority: `{priority_label(pscore)}`"
            )
            st.markdown(
                "A structured four-step retention playbook generated for this customer's "
                "specific risk profile and revenue tier."
            )
            st.markdown("")

            ap1, ap2 = st.columns(2)
            with ap1:
                st.markdown("**⚡ Immediate Action**")
                st.warning(plan["immediate"])

                st.markdown("**🎁 Suggested Offer**")
                st.info(plan["offer"])

            with ap2:
                st.markdown("**📅 Follow-Up Timing**")
                st.info(plan["followup"])

                st.markdown("**📝 Success Team Note**")
                st.success(plan["team_note"])

            st.markdown("")
            st.markdown("**Escalation Ladder**")
            lc1, lc2, lc3, lc4 = st.columns(4)
            lc1.metric("Step 1", "Email Outreach",   delta="Day 1")
            lc2.metric("Step 2", "Phone Call",       delta="Day 2–3")
            lc3.metric("Step 3", "Manager Review",   delta="Day 5")
            lc4.metric("Step 4", "Director Escalate",delta="Day 7")

        # ── TAB 4: What-If Simulator ──────────────────────────────────
        with tab4:
            st.markdown("")
            st.markdown("**What-If Retention Simulator**")
            st.markdown(
                "Adjust the levers below to estimate how different retention actions "
                "would change this customer's churn risk. "
                "_Simulation runs entirely in the frontend — no API call needed._"
            )
            st.markdown("")

            sim_col, result_col = st.columns([1, 1], gap="large")

            with sim_col:
                st.markdown("**Retention Levers**")
                upgrade_contract = st.checkbox(
                    "Upgrade to long-term contract (One year / Two year)",
                    value=False,
                    help="Long-term contracts dramatically reduce churn risk"
                )
                charge_reduction = st.slider(
                    "Monthly charge reduction (%)", 0, 40, 0, 5,
                    help="Simulate offering a loyalty discount on the monthly plan"
                )
                add_tech_support = st.checkbox(
                    "Add Tech Support & Online Security",
                    value=False,
                    help="Add-on services increase product stickiness"
                )

            with result_col:
                st.markdown("**Simulated Outcome**")

                # Adjust for add-on services bonus
                support_bonus = 0.08 if add_tech_support else 0.0
                sim_prob = sim_risk(prob, upgrade_contract, charge_reduction) - support_bonus
                sim_prob = max(round(sim_prob, 4), 0.02)
                sim_risk_label = (
                    "Critical" if sim_prob >= 0.75 else
                    "High"     if sim_prob >= 0.55 else
                    "Medium"   if sim_prob >= 0.35 else "Low"
                )
                reduction_pct = round((prob - sim_prob) / prob * 100, 1) if prob > 0 else 0
                sim_rar = revenue_at_risk(sim_prob, monthly * (1 - charge_reduction / 100))

                s1, s2 = st.columns(2)
                s1.metric("Original Probability", f"{prob*100:.1f}%")
                s2.metric("Simulated Probability", f"{sim_prob*100:.1f}%",
                          delta=f"−{reduction_pct:.1f}% risk reduction",
                          delta_color="inverse")

                s3, s4 = st.columns(2)
                s3.metric("Original Risk",   f"{risk_icon(risk)} {risk}")
                s4.metric("Simulated Risk",  f"{risk_icon(sim_risk_label)} {sim_risk_label}")

                st.markdown("")
                st.markdown("**Simulated Probability Gauge**")
                st.progress(min(int(sim_prob * 100), 100))
                st.caption(
                    f"Applying these levers could reduce churn risk by **{reduction_pct:.1f}%** "
                    f"and save an estimated **${(rar - sim_rar):,.0f}/year** in lost revenue."
                )

                if reduction_pct >= 30:
                    st.success(f"✅ High-impact combination. Strongly recommended.")
                elif reduction_pct >= 10:
                    st.info(f"This combination shows meaningful improvement.")
                else:
                    st.warning("Minimal impact. Try combining multiple levers.")


# ═════════════════════════════════════════════════════════════════════
# PAGE 2 — PORTFOLIO ANALYSIS  (Bulk CSV)
# ═════════════════════════════════════════════════════════════════════
elif "Portfolio" in nav:

    st.markdown("### Customer Portfolio Analysis")
    st.markdown(
        "Upload your customer base as a CSV to get a full churn risk assessment across "
        "your entire portfolio. Results are sorted by risk — highest priority first."
    )

    with st.expander("📋  Required CSV columns"):
        st.code(
            "gender, SeniorCitizen, Partner, Dependents, tenure, Contract, "
            "PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges, "
            "PhoneService, MultipleLines, InternetService, OnlineSecurity, "
            "OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies",
            language=None
        )
        st.caption(
            "Column names are case-sensitive. Missing columns will use safe defaults. "
            "Download the Telco Churn dataset from Kaggle to test immediately."
        )

    st.markdown("")
    uploaded = st.file_uploader("Upload customer portfolio CSV", type=["csv"])

    if uploaded:
        try:
            df_raw = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Could not parse file: {e}")
            df_raw = None

        if df_raw is not None:
            st.success(f"Loaded **{len(df_raw):,}** customer records.")
            st.markdown("**Preview — first 5 rows**")
            st.dataframe(df_raw.head(5), use_container_width=True)

            if st.button("◈  Analyse Full Portfolio", use_container_width=True):
                results_list = []
                bar = st.progress(0, text="Initialising …")

                for idx, row in df_raw.iterrows():
                    payload = {
                        "gender":           str(row.get("gender", "Male")),
                        "SeniorCitizen":    int(row.get("SeniorCitizen", 0)),
                        "Partner":          str(row.get("Partner", "No")),
                        "Dependents":       str(row.get("Dependents", "No")),
                        "tenure":           int(row.get("tenure", 12)),
                        "Contract":         str(row.get("Contract", "Month-to-month")),
                        "PaperlessBilling": str(row.get("PaperlessBilling", "Yes")),
                        "PaymentMethod":    str(row.get("PaymentMethod", "Electronic check")),
                        "MonthlyCharges":   float(row.get("MonthlyCharges", 65.0)),
                        "TotalCharges":     float(row.get("TotalCharges", 780.0)),
                        "PhoneService":     str(row.get("PhoneService", "Yes")),
                        "MultipleLines":    str(row.get("MultipleLines", "No")),
                        "InternetService":  str(row.get("InternetService", "Fiber optic")),
                        "OnlineSecurity":   str(row.get("OnlineSecurity", "No")),
                        "OnlineBackup":     str(row.get("OnlineBackup", "No")),
                        "DeviceProtection": str(row.get("DeviceProtection", "No")),
                        "TechSupport":      str(row.get("TechSupport", "No")),
                        "StreamingTV":      str(row.get("StreamingTV", "No")),
                        "StreamingMovies":  str(row.get("StreamingMovies", "No")),
                    }
                    res = call_predict_api(payload)
                    results_list.append(res or {
                        "churn_prediction":  "Error",
                        "churn_probability": 0.0,
                        "risk_level":        "Unknown",
                        "reasons":           [],
                        "recommendation":    "",
                    })
                    done = idx + 1
                    bar.progress(
                        min(int(done / len(df_raw) * 100), 100),
                        text=f"Scoring customer {done} of {len(df_raw)} …"
                    )

                bar.empty()

                res_df = pd.DataFrame(results_list)
                res_df["reasons"] = res_df["reasons"].apply(
                    lambda r: " | ".join(r) if isinstance(r, list) else str(r)
                )

                out = df_raw.copy().reset_index(drop=True)
                out["churn_prediction"]  = res_df["churn_prediction"].values
                out["churn_probability"] = res_df["churn_probability"].values
                out["risk_level"]        = res_df["risk_level"].values
                out["priority_score"]    = out.apply(
                    lambda r: priority_score(r["churn_probability"], r.get("MonthlyCharges", 65)), axis=1
                )
                out["annual_revenue_at_risk"] = out.apply(
                    lambda r: revenue_at_risk(r["churn_probability"], r.get("MonthlyCharges", 65)), axis=1
                )
                out["reasons"]          = res_df["reasons"].values
                out["recommendation"]   = res_df["recommendation"].values

                # Sort by priority score DESC (highest risk first)
                out = out.sort_values("priority_score", ascending=False).reset_index(drop=True)
                st.session_state.bulk_results = out

                # ── Portfolio Dashboard ───────────────────────────────
                st.markdown("---")
                st.markdown("### Portfolio Risk Dashboard")

                total      = len(out)
                n_critical = (out["risk_level"] == "Critical").sum()
                n_high     = (out["risk_level"] == "High").sum()
                n_churn    = (out["churn_prediction"] == "Likely to Churn").sum()
                avg_prob   = out["churn_probability"].mean()
                total_rar  = out["annual_revenue_at_risk"].sum()

                d1, d2, d3, d4, d5, d6 = st.columns(6)
                d1.metric("Total Customers",    total)
                d2.metric("Likely to Churn",    int(n_churn))
                d3.metric("Critical Risk",      int(n_critical))
                d4.metric("High Risk",          int(n_high))
                d5.metric("Avg Churn Prob",     f"{avg_prob:.1%}")
                d6.metric("Total Revenue at Risk", f"${total_rar:,.0f}")

                st.markdown("")
                st.markdown(
                    "**High-Priority Customers — Sorted by Priority Score (P1 first)**"
                )

                display_cols = [
                    "churn_prediction", "churn_probability", "risk_level",
                    "priority_score", "annual_revenue_at_risk",
                    "tenure", "MonthlyCharges", "Contract", "reasons",
                ]
                display_cols = [c for c in display_cols if c in out.columns]

                st.dataframe(
                    out[display_cols].head(50)
                      .style.format({
                          "churn_probability": "{:.1%}",
                          "annual_revenue_at_risk": "${:,.0f}",
                          "MonthlyCharges": "${:.2f}",
                      }),
                    use_container_width=True,
                    height=400,
                )

                st.markdown("")
                buf = io.StringIO()
                out.to_csv(buf, index=False)
                st.download_button(
                    "⬇️  Download Full Portfolio Report (CSV)",
                    data=buf.getvalue(),
                    file_name="staytics_portfolio_report.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    elif st.session_state.bulk_results is not None:
        out = st.session_state.bulk_results
        st.info(
            f"Showing results from your last portfolio run ({len(out):,} customers). "
            "Upload a new file to refresh."
        )
        st.dataframe(out.head(50), use_container_width=True, height=400)
        buf = io.StringIO()
        out.to_csv(buf, index=False)
        st.download_button(
            "⬇️  Download Report (CSV)",
            data=buf.getvalue(),
            file_name="staytics_portfolio_report.csv",
            mime="text/csv",
        )


# ═════════════════════════════════════════════════════════════════════
# PAGE 3 — ABOUT
# ═════════════════════════════════════════════════════════════════════
elif "About" in nav:

    st.markdown("### About Staytics")
    st.markdown(
        "**Staytics** is a customer retention intelligence platform built for "
        "subscription businesses. It combines a production-grade Random Forest model "
        "with an interpretable decision interface — helping customer success teams "
        "act on the right customer at the right time."
    )

    st.markdown("")

    col_l, col_r = st.columns(2, gap="large")

    with col_l:
        st.markdown("#### System Architecture")
        st.markdown("""
```
User → Streamlit Frontend
           ↓  POST /predict (JSON)
       FastAPI Backend
           ↓  joblib.load()
       sklearn Pipeline
           ↓  trained on
       Telco Churn Dataset
```
""")
        st.markdown("#### Tech Stack")
        st.markdown("""
| Layer | Technology |
|---|---|
| ML Model | Random Forest (sklearn) |
| Backend API | FastAPI + Pydantic |
| Frontend | Streamlit |
| Persistence | Joblib |
| Deployment | Render · Docker |
""")

    with col_r:
        st.markdown("#### Risk Tier Definitions")
        st.markdown("""
| Tier | Probability | Priority | Action |
|---|---|---|---|
| 🟢 Low | < 35% | P4 | Loyalty programme |
| 🔵 Medium | 35–54% | P3 | Check-in call |
| 🟠 High | 55–74% | P2 | Discount offer |
| 🔴 Critical | ≥ 75% | P1 | Immediate escalation |
""")
        st.markdown("#### API Endpoints")
        st.markdown("""
| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Model liveness check |
| `/predict` | POST | Full churn analysis |
| `/docs` | GET | Swagger UI |
""")
        st.markdown("#### Priority Score Formula")
        st.info(
            "**Priority Score = (Churn Probability × 0.65) + (Monthly Revenue Factor × 0.35)**\n\n"
            "Scores 0–100. Combines urgency (churn risk) with business impact (revenue at stake). "
            "P1 ≥ 75 · P2 ≥ 50 · P3 ≥ 30 · P4 < 30"
        )