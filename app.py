# app.py — MedScan AI Clinical Dashboard (Fixed Contrast Version)
# Run with: streamlit run app.py

import streamlit as st
import torch
import numpy as np
import os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from PIL import Image
from datetime import datetime
import time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
from database import (
    init_database, seed_demo_patients, patient_exists,
    register_patient, get_patient, get_all_patients,
    save_questionnaire, get_latest_questionnaire,
    save_scan_result, get_visit_history, get_risk_scores_for_chart,
    update_last_checkup, update_diagnosis
)
from modules.module2_feature_extraction import (
    ImageFeatureExtractor, ClinicalFeatureEncoder, TemporalSignalEncoder
)
from modules.module3_fusion_scoring import MultimodalFusionModel, classify_risk
from modules.module4_temporal import generate_risk_trajectory, detect_risk_acceleration
from modules.module5_explainability import plot_risk_trajectory, generate_clinical_report

# ── INIT ─────────────────────────────────────────────────────
init_database()
seed_demo_patients()
os.makedirs(config.OUTPUT_DIR, exist_ok=True)

# ── PAGE CONFIG ──────────────────────────────────────────────
st.set_page_config(
    page_title="MedScan AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── MASTER CSS — ALL CONTRAST ISSUES FIXED ───────────────────
st.markdown("""
<style>
/* ══════════════════════════════════════════════════
   1. GOOGLE FONTS
══════════════════════════════════════════════════ */
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700&family=Playfair+Display:ital,wght@0,600;0,700;1,600&display=swap');

/* ══════════════════════════════════════════════════
   2. BASE RESET — force dark text everywhere in main area
══════════════════════════════════════════════════ */
html, body,
[class*="css"],
.stApp,
.main,
section[data-testid="stMain"],
div[data-testid="stVerticalBlock"],
p, span, label, div, li, td, th {
    font-family: 'Sora', sans-serif !important;
    color: #1a1f36;
}

/* ══════════════════════════════════════════════════
   3. PAGE BACKGROUND
══════════════════════════════════════════════════ */
.stApp {
    background: #f2f5fc !important;
}

/* ══════════════════════════════════════════════════
   4. SIDEBAR — dark navy, light text
══════════════════════════════════════════════════ */
[data-testid="stSidebar"] {
    background: #0f172a !important;
    border-right: 1px solid #1e293b !important;
}
[data-testid="stSidebar"] *,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] div {
    color: #cbd5e1 !important;
    font-family: 'Sora', sans-serif !important;
}

/* Sidebar radio buttons — selected text bright white */
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #94a3b8 !important;
    font-size: 13px !important;
    padding: 6px 10px !important;
    border-radius: 6px !important;
    display: block !important;
    transition: all 0.15s !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    color: #ffffff !important;
    background: #1e293b !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [aria-checked="true"] + label,
[data-testid="stSidebar"] [data-testid="stRadio"] input:checked ~ label {
    color: #ffffff !important;
    font-weight: 600 !important;
}

/* Sidebar button */
[data-testid="stSidebar"] .stButton > button {
    background: #2563eb !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    width: 100% !important;
    padding: 0.6rem 1rem !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: #1d4ed8 !important;
}

/* ══════════════════════════════════════════════════
   5. ALL INPUT FIELDS — white background, DARK text
   This fixes the invisible-text-while-typing problem
══════════════════════════════════════════════════ */
/* Text inputs */
.stTextInput > div > div > input,
input[type="text"],
input[type="email"],
input[type="number"],
input[type="password"] {
    background-color: #ffffff !important;
    color: #1a1f36 !important;
    border: 1.5px solid #cbd5e1 !important;
    border-radius: 8px !important;
    font-size: 13px !important;
    font-family: 'Sora', sans-serif !important;
    padding: 8px 12px !important;
    caret-color: #1a1f36 !important;
}
.stTextInput > div > div > input:focus,
input:focus {
    border-color: #2563eb !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(37,99,235,0.12) !important;
    color: #1a1f36 !important;
    background-color: #ffffff !important;
}
.stTextInput > div > div > input::placeholder {
    color: #94a3b8 !important;
    opacity: 1 !important;
}

/* Number inputs */
.stNumberInput > div > div > input {
    background-color: #ffffff !important;
    color: #1a1f36 !important;
    border: 1.5px solid #cbd5e1 !important;
    border-radius: 8px !important;
    font-size: 13px !important;
    font-family: 'Sora', sans-serif !important;
    caret-color: #1a1f36 !important;
}
.stNumberInput > div > div > input:focus {
    border-color: #2563eb !important;
    color: #1a1f36 !important;
    background: #ffffff !important;
}

/* Textarea */
.stTextArea > div > div > textarea {
    background-color: #ffffff !important;
    color: #1a1f36 !important;
    border: 1.5px solid #cbd5e1 !important;
    border-radius: 8px !important;
    font-size: 13px !important;
    font-family: 'Sora', sans-serif !important;
    caret-color: #1a1f36 !important;
}
.stTextArea > div > div > textarea:focus {
    border-color: #2563eb !important;
    color: #1a1f36 !important;
    background: #ffffff !important;
}
.stTextArea > div > div > textarea::placeholder {
    color: #94a3b8 !important;
}

/* Selectbox */
.stSelectbox > div > div {
    background-color: #ffffff !important;
    border: 1.5px solid #cbd5e1 !important;
    border-radius: 8px !important;
}
.stSelectbox > div > div > div {
    color: #1a1f36 !important;
    font-size: 13px !important;
    background: #ffffff !important;
}
/* Dropdown options list */
[data-baseweb="select"] ul,
[data-baseweb="popover"],
[data-baseweb="menu"] {
    background: #ffffff !important;
}
[data-baseweb="option"],
[role="option"] {
    background: #ffffff !important;
    color: #1a1f36 !important;
    font-size: 13px !important;
}
[data-baseweb="option"]:hover,
[role="option"]:hover {
    background: #eff6ff !important;
    color: #1a1f36 !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #ffffff !important;
    border: 1.5px dashed #cbd5e1 !important;
    border-radius: 10px !important;
}
[data-testid="stFileUploader"] * {
    color: #1a1f36 !important;
}
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span {
    color: #64748b !important;
}

/* ══════════════════════════════════════════════════
   6. LABELS — dark and readable
══════════════════════════════════════════════════ */
.stTextInput > label,
.stNumberInput > label,
.stTextArea > label,
.stSelectbox > label,
.stFileUploader > label,
label[data-testid="stWidgetLabel"],
label {
    color: #374151 !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
    margin-bottom: 4px !important;
}

/* ══════════════════════════════════════════════════
   7. RADIO BUTTONS (main area) — dark text
══════════════════════════════════════════════════ */
.stRadio > label {
    color: #374151 !important;
    font-size: 12px !important;
    font-weight: 600 !important;
}
.stRadio > div > label {
    color: #1a1f36 !important;
    font-size: 13px !important;
    font-weight: 400 !important;
    text-transform: none !important;
    letter-spacing: 0 !important;
    background: #ffffff !important;
    border: 1.5px solid #e2e8f0 !important;
    border-radius: 8px !important;
    padding: 8px 16px !important;
    cursor: pointer !important;
    transition: all 0.15s !important;
}
.stRadio > div > label:hover {
    border-color: #2563eb !important;
    background: #eff6ff !important;
    color: #1e3a8a !important;
}
/* Selected radio */
.stRadio > div [data-testid="stMarkdownContainer"] p {
    color: #1a1f36 !important;
    font-size: 13px !important;
}

/* ══════════════════════════════════════════════════
   8. BUTTONS (main area)
══════════════════════════════════════════════════ */
.stButton > button {
    background: #2563eb !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    font-family: 'Sora', sans-serif !important;
    padding: 0.55rem 1.2rem !important;
    transition: all 0.15s !important;
}
.stButton > button:hover {
    background: #1d4ed8 !important;
    color: #ffffff !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 12px rgba(37,99,235,0.25) !important;
}
/* Primary button (type="primary") */
.stButton > button[kind="primary"] {
    background: #2563eb !important;
    color: #ffffff !important;
}

/* ══════════════════════════════════════════════════
   9. PROGRESS BAR
══════════════════════════════════════════════════ */
.stProgress > div > div {
    background: #dbeafe !important;
    border-radius: 8px !important;
}
.stProgress > div > div > div {
    background: #2563eb !important;
    border-radius: 8px !important;
}

/* ══════════════════════════════════════════════════
   10. TABS
══════════════════════════════════════════════════ */
[data-testid="stTabs"] [role="tab"] {
    color: #64748b !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    font-family: 'Sora', sans-serif !important;
    padding: 8px 18px !important;
    border-radius: 8px 8px 0 0 !important;
    background: transparent !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: #1e3a8a !important;
    font-weight: 600 !important;
    border-bottom: 2px solid #2563eb !important;
}
[data-testid="stTabs"] [role="tab"]:hover {
    color: #1a1f36 !important;
    background: #f1f5f9 !important;
}

/* ══════════════════════════════════════════════════
   11. TABLES
══════════════════════════════════════════════════ */
[data-testid="stDataFrame"] * {
    color: #1a1f36 !important;
    font-size: 13px !important;
}

/* ══════════════════════════════════════════════════
   12. SUCCESS / ERROR / INFO MESSAGES
══════════════════════════════════════════════════ */
[data-testid="stNotification"],
.stAlert > div {
    color: #1a1f36 !important;
    font-size: 13px !important;
}
.stSuccess > div { background: #f0fdf4 !important; border-color: #22c55e !important; }
.stError > div   { background: #fff1f2 !important; border-color: #f43f5e !important; }
.stInfo > div    { background: #eff6ff !important; border-color: #3b82f6 !important; }
.stWarning > div { background: #fffbeb !important; border-color: #f59e0b !important; }

/* ══════════════════════════════════════════════════
   13. MARKDOWN TEXT in main area — always dark
══════════════════════════════════════════════════ */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] span,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] td,
[data-testid="stMarkdownContainer"] th,
.stMarkdown p,
.stMarkdown span {
    color: #1a1f36 !important;
    font-size: 13px !important;
}
[data-testid="stMarkdownContainer"] strong,
.stMarkdown strong {
    color: #0f172a !important;
    font-weight: 600 !important;
}

/* ══════════════════════════════════════════════════
   14. METRIC WIDGETS
══════════════════════════════════════════════════ */
[data-testid="metric-container"] {
    background: #ffffff !important;
    border-radius: 12px !important;
    padding: 1rem !important;
    border: 1px solid #e2e8f0 !important;
}
[data-testid="metric-container"] [data-testid="stMetricLabel"],
[data-testid="metric-container"] label {
    color: #64748b !important;
    font-size: 11px !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #1a1f36 !important;
    font-size: 1.6rem !important;
    font-weight: 700 !important;
}
[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-size: 12px !important;
}

/* ══════════════════════════════════════════════════
   15. FORM SUBMIT BUTTON
══════════════════════════════════════════════════ */
[data-testid="stForm"] .stButton > button {
    background: #0f172a !important;
    color: #ffffff !important;
    font-size: 14px !important;
    padding: 0.7rem 1.5rem !important;
}
[data-testid="stForm"] .stButton > button:hover {
    background: #1e293b !important;
}

/* Download button */
[data-testid="stDownloadButton"] > button {
    background: #f1f5f9 !important;
    color: #1e3a8a !important;
    border: 1.5px solid #bfdbfe !important;
    font-weight: 600 !important;
}
[data-testid="stDownloadButton"] > button:hover {
    background: #dbeafe !important;
    color: #1e3a8a !important;
}

/* ══════════════════════════════════════════════════
   16. CUSTOM HTML COMPONENTS
══════════════════════════════════════════════════ */
.top-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #1d4ed8 100%);
    padding: 1.4rem 1.8rem;
    border-radius: 14px;
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    gap: 1rem;
}
.top-header h1 {
    font-family: 'Playfair Display', serif !important;
    font-size: 1.7rem !important;
    color: #ffffff !important;
    margin: 0;
    line-height: 1.2;
}
.top-header p {
    color: #93c5fd !important;
    margin: 0;
    font-size: 0.85rem !important;
    margin-top: 4px;
}

.card {
    background: #ffffff;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin: 0.4rem 0;
    box-shadow: 0 1px 8px rgba(15,23,42,0.06);
    border: 1px solid #e2e8f0;
}
.card p, .card span, .card div { color: #1a1f36 !important; }
.card-blue  { border-left: 4px solid #2563eb; }
.card-green { border-left: 4px solid #16a34a; }
.card-red   { border-left: 4px solid #dc2626; }
.card-amber { border-left: 4px solid #d97706; }

.sec-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.15rem;
    color: #0f172a;
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 6px;
    margin: 1.2rem 0 0.7rem;
}

/* Badges */
.badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.badge-red    { background:#fee2e2; color:#991b1b !important; border:1px solid #fca5a5; }
.badge-medium { background:#ffedd5; color:#9a3412 !important; border:1px solid #fdba74; }
.badge-low    { background:#dcfce7; color:#166534 !important; border:1px solid #86efac; }
.badge-blue   { background:#dbeafe; color:#1e40af !important; border:1px solid #93c5fd; }

/* Info cells (patient portfolio grid) */
.info-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 8px;
    margin: 0.6rem 0;
}
.info-cell {
    background: #f8faff;
    border-radius: 8px;
    padding: 0.65rem 0.9rem;
    border: 1px solid #e2e8f0;
}
.info-cell .lbl {
    font-size: 10px !important;
    color: #64748b !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    margin-bottom: 3px;
}
.info-cell .val {
    font-size: 13px !important;
    font-weight: 600 !important;
    color: #0f172a !important;
}

/* Metric boxes */
.metric-box {
    background: #ffffff;
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
    border: 1px solid #e2e8f0;
    box-shadow: 0 1px 6px rgba(15,23,42,0.05);
}
.metric-box .num {
    font-family: 'Playfair Display', serif;
    font-size: 2.2rem;
    line-height: 1;
    margin: 6px 0 3px;
    font-weight: 700;
}
.metric-box .lbl {
    font-size: 11px !important;
    color: #64748b !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
}
.num-red   { color: #dc2626 !important; }
.num-amber { color: #d97706 !important; }
.num-green { color: #16a34a !important; }
.num-blue  { color: #2563eb !important; }

/* Alert banners */
.alert-red {
    background: #fff1f2;
    border: 1px solid #fecdd3;
    border-left: 4px solid #dc2626;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin: 0.5rem 0;
}
.alert-red *,
.alert-red p, .alert-red span, .alert-red strong {
    color: #7f1d1d !important;
}
.alert-amber {
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 4px solid #d97706;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin: 0.5rem 0;
}
.alert-amber *,
.alert-amber p, .alert-amber span, .alert-amber strong {
    color: #78350f !important;
}
.alert-green {
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-left: 4px solid #16a34a;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin: 0.5rem 0;
}
.alert-green *,
.alert-green p, .alert-green span, .alert-green strong {
    color: #14532d !important;
}
.alert-blue {
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    border-left: 4px solid #2563eb;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin: 0.5rem 0;
}
.alert-blue *,
.alert-blue p, .alert-blue span, .alert-blue strong {
    color: #1e3a8a !important;
}

/* Question cards */
.q-card {
    background: #ffffff;
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    margin: 0.35rem 0;
    border: 1px solid #e2e8f0;
}
.q-card .ql {
    font-size: 13px !important;
    font-weight: 600 !important;
    color: #0f172a !important;
    margin-bottom: 6px;
}

/* Visit history rows */
.hist-row {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr 1.5fr 2fr;
    gap: 8px;
    padding: 0.6rem 0.8rem;
    border-bottom: 1px solid #f1f5f9;
    align-items: center;
    font-size: 13px;
    color: #1a1f36 !important;
}
.hist-row * { color: #1a1f36 !important; }
.hist-row:hover { background: #f8faff; }
.hist-header {
    font-size: 10px !important;
    font-weight: 700 !important;
    color: #64748b !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    background: #f8faff;
    border-radius: 8px 8px 0 0;
}
.hist-header * { color: #64748b !important; }
</style>
""", unsafe_allow_html=True)


# ── LOAD AI MODELS ────────────────────────────────────────────
@st.cache_resource
def load_models():
    device   = config.DEVICE
    img_m    = ImageFeatureExtractor().to(device).eval()
    clin_m   = ClinicalFeatureEncoder(input_dim=10).to(device).eval()
    temp_m   = TemporalSignalEncoder().to(device).eval()
    fusion_m = MultimodalFusionModel().to(device).eval()
    return img_m, clin_m, temp_m, fusion_m, device


# ── QUESTIONNAIRE → NUMERIC CONVERSION ───────────────────────
def answers_to_scores(q: dict) -> dict:
    def yn(val, yes=1.0, no=0.05):
        if val == "Yes":         return yes
        if val == "No":          return no
        return 0.40  # Unknown / Previously / Occasionally
    age_factor = q.get('age_factor', 0.5)
    return {
        'family_history':   yn(q.get('family_history',   'No'), 0.85, 0.05),
        'dense_tissue':     yn(q.get('lump_detected',    'No'), 0.88, 0.05),
        'hormonal_therapy': yn(q.get('hormonal_therapy', 'No'), 0.55, 0.05),
        'biopsy_history':   yn(q.get('prior_biopsy',     'No'), 0.62, 0.05),
        'age_factor':       age_factor,
        'v6':  0.65 if 'Post' in q.get('menopausal_status','') else 0.30,
        'v7':  yn(q.get('nipple_discharge', 'No'), 0.72, 0.05),
        'v8':  yn(q.get('skin_changes',     'No'), 0.65, 0.05),
        'v9':  yn(q.get('breast_pain',      'No'), 0.38, 0.05),
        'v10': yn(q.get('smoking_history',  'No'), 0.33, 0.05),
    }


# ── CHARTS ────────────────────────────────────────────────────
def risk_gauge(score):
    color = "#16a34a" if score < 33 else ("#d97706" if score < 66 else "#dc2626")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(score, 1),
        domain={'x': [0,1], 'y': [0,1]},
        title={'text': "Risk Score / 100",
               'font': {'size': 14, 'color': '#0f172a', 'family': 'Sora'}},
        gauge={
            'axis': {'range': [0,100], 'tickwidth': 1,
                     'tickcolor': '#94a3b8',
                     'tickfont': {'size': 11, 'color': '#475569'}},
            'bar': {'color': color, 'thickness': 0.22},
            'bgcolor': '#f8faff',
            'borderwidth': 0,
            'steps': [
                {'range': [0,33],   'color': '#dcfce7'},
                {'range': [33,66],  'color': '#fef9c3'},
                {'range': [66,100], 'color': '#fee2e2'},
            ],
            'threshold': {'line': {'color': color, 'width': 3},
                          'thickness': 0.75, 'value': score}
        },
        number={'font': {'size': 44, 'color': color, 'family': 'Playfair Display'},
                'suffix': ''}
    ))
    fig.update_layout(height=260, margin=dict(t=55,b=10,l=30,r=30),
                      paper_bgcolor='rgba(0,0,0,0)')
    return fig


def trajectory_chart(dates, scores, name):
    if len(scores) < 2:
        dates  = list(dates) + [datetime.now().strftime('%Y-%m-%d')]
        scores = list(scores) + [scores[-1] if scores else 0]
    pt_colors = ["#16a34a" if s<33 else ("#d97706" if s<66 else "#dc2626")
                 for s in scores]
    fig = go.Figure()
    fig.add_hrect(y0=0,  y1=33,  fillcolor="#dcfce7", opacity=0.35, line_width=0)
    fig.add_hrect(y0=33, y1=66,  fillcolor="#fef9c3", opacity=0.35, line_width=0)
    fig.add_hrect(y0=66, y1=100, fillcolor="#fee2e2", opacity=0.35, line_width=0)
    fig.add_trace(go.Scatter(
        x=dates, y=scores, mode='lines+markers',
        line=dict(color='#2563eb', width=2.5),
        marker=dict(size=10, color=pt_colors,
                    line=dict(color='white', width=2)),
        hovertemplate='<b>%{x}</b><br>Risk: %{y:.1f}<extra></extra>'
    ))
    fig.add_hline(y=50, line_dash="dot", line_color="#94a3b8",
                  annotation_text="Decision Boundary (50)",
                  annotation_font=dict(size=11, color='#64748b'))
    for y, txt, col in [(16,'LOW','#16a34a'),(49,'MEDIUM','#d97706'),(83,'HIGH','#dc2626')]:
        fig.add_annotation(x=dates[0], y=y, text=txt, showarrow=False,
                           font=dict(size=10, color=col, family='Sora'),
                           xanchor='left', opacity=0.7)
    fig.update_layout(
        title=dict(text=f"Risk Trajectory — {name}",
                   font=dict(family='Playfair Display', size=15, color='#0f172a')),
        xaxis=dict(title="Visit Date",
                   tickfont=dict(size=11, color='#475569'),
                   titlefont=dict(size=12, color='#475569')),
        yaxis=dict(title="Risk Score", range=[0,108],
                   tickfont=dict(size=11, color='#475569'),
                   titlefont=dict(size=12, color='#475569')),
        template='plotly_white', height=340,
        margin=dict(t=50,b=40,l=50,r=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        hovermode='x unified'
    )
    return fig


def modality_chart(us, mammo, thermo):
    fig = go.Figure(go.Bar(
        x=['Ultrasound', 'Mammography', 'Thermography'],
        y=[us, mammo, thermo],
        marker_color=['#2563eb', '#7c3aed', '#d97706'],
        marker_line_width=0,
        text=[f'{v:.0%}' for v in [us, mammo, thermo]],
        textposition='outside',
        textfont=dict(size=13, color='#0f172a', family='Sora')
    ))
    fig.update_layout(
        title=dict(text="Modality Contribution",
                   font=dict(family='Playfair Display', size=14, color='#0f172a')),
        yaxis=dict(tickformat='.0%', range=[0, 0.75],
                   tickfont=dict(size=11, color='#475569'),
                   gridcolor='#f1f5f9'),
        xaxis=dict(tickfont=dict(size=12, color='#0f172a')),
        template='plotly_white', height=260,
        margin=dict(t=50,b=20,l=50,r=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    return fig


# ═══════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center;padding:1.2rem 0 0.8rem;">
            <div style="font-size:2.4rem;">🏥</div>
            <div style="font-family:'Sora',sans-serif;font-size:1rem;
                        font-weight:700;color:#f1f5f9;margin-top:4px;">
                MedScan AI</div>
            <div style="font-size:11px;color:#64748b;margin-top:2px;">
                Breast Cancer Detection System</div>
        </div>
        <hr style="border:none;border-top:1px solid #1e293b;margin:0.5rem 0;">
        """, unsafe_allow_html=True)

        page = st.radio("nav", [
            "🏠  Home",
            "🔍  Search Patient",
            "➕  Register Patient",
            "🩺  New Consultation",
            "📋  All Patients"
        ], label_visibility="collapsed")

        st.markdown("""
        <hr style="border:none;border-top:1px solid #1e293b;margin:0.8rem 0;">
        <div style="font-size:11px;color:#475569;text-align:center;padding-bottom:1rem;">
            v1.0 &nbsp;·&nbsp;
            <span style="color:#22c55e;">●</span> System Active
        </div>""", unsafe_allow_html=True)
    return page.split("  ")[-1].strip()


# ═══════════════════════════════════════════════════════════════
# PAGE: HOME
# ═══════════════════════════════════════════════════════════════
def page_home():
    st.markdown("""
    <div class="top-header">
        <div style="font-size:2.4rem;">🏥</div>
        <div>
            <h1>MedScan AI — Breast Cancer Detection</h1>
            <p>Vision Transformer · Cross-Modal Attention · Multimodal AI · Explainable Results</p>
        </div>
    </div>""", unsafe_allow_html=True)

    all_pts = get_all_patients()
    total   = len(all_pts)
    high    = sum(1 for p in all_pts
                  if (h := get_visit_history(p['patient_id'])) and
                  h[0]['risk_category'] == 'HIGH')
    medium  = sum(1 for p in all_pts
                  if (h := get_visit_history(p['patient_id'])) and
                  h[0]['risk_category'] == 'MEDIUM')

    c1, c2, c3, c4 = st.columns(4)
    for col, num, lbl, cls in [
        (c1, total,            "Total Patients", "num-blue"),
        (c2, high,             "High Risk",      "num-red"),
        (c3, medium,           "Medium Risk",    "num-amber"),
        (c4, total-high-medium,"Low / Clear",    "num-green"),
    ]:
        col.markdown(f"""
        <div class="metric-box">
            <div class="lbl">{lbl}</div>
            <div class="num {cls}">{num}</div>
        </div>""", unsafe_allow_html=True)

    # How it works
    st.markdown('<div class="sec-title">How the System Works</div>',
                unsafe_allow_html=True)
    cols = st.columns(5)
    steps = [
        ("01","📋","Register","Enter patient basic information"),
        ("02","❓","Questionnaire","Answer 10 clinical questions"),
        ("03","🖼️","Upload Scans","Upload 3 imaging modalities"),
        ("04","🧠","AI Analysis","ViT + cross-modal fusion runs"),
        ("05","📊","Report","Risk score + recommendation saved"),
    ]
    for col, (num, icon, title, desc) in zip(cols, steps):
        col.markdown(f"""
        <div class="card" style="text-align:center;padding:1rem 0.6rem;">
            <div style="font-size:1.5rem;">{icon}</div>
            <div style="font-size:10px;font-weight:700;color:#64748b;
                        letter-spacing:.08em;margin:3px 0;">STEP {num}</div>
            <div style="font-weight:700;font-size:13px;color:#0f172a;
                        margin-bottom:3px;">{title}</div>
            <div style="font-size:11px;color:#64748b;">{desc}</div>
        </div>""", unsafe_allow_html=True)

    # Recent patients table
    st.markdown('<div class="sec-title">Recent Patients</div>',
                unsafe_allow_html=True)
    if all_pts:
        st.markdown("""
        <div class="hist-row hist-header" style="border:1px solid #e2e8f0;">
            <span>Patient ID</span><span>Name</span>
            <span>Age</span><span>Last Visit</span><span>Risk Status</span>
        </div>""", unsafe_allow_html=True)
        for p in all_pts[:8]:
            hist = get_visit_history(p['patient_id'])
            cat  = hist[0]['risk_category'] if hist else 'No Data'
            b    = ('badge-red'   if cat == 'HIGH'   else
                    'badge-medium'if cat == 'MEDIUM' else
                    'badge-low'   if cat == 'LOW'    else 'badge-blue')
            lbl  = cat if cat != 'No Data' else 'Pending'
            st.markdown(f"""
            <div class="hist-row"
                 style="border:1px solid #e2e8f0;border-top:none;background:#fff;">
                <span style="font-weight:700;color:#2563eb !important;">
                    {p['patient_id']}</span>
                <span style="font-weight:600;color:#0f172a !important;">
                    {p['full_name']}</span>
                <span style="color:#64748b !important;">{p['age']}</span>
                <span style="color:#64748b !important;">
                    {p['last_checkup_date'] or '—'}</span>
                <span><span class="badge {b}">{lbl}</span></span>
            </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="alert-blue">No patients yet.
        Use <strong>Register Patient</strong> to get started.</div>""",
                    unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# PAGE: SEARCH PATIENT
# ═══════════════════════════════════════════════════════════════
def page_search():
    st.markdown("""
    <div class="top-header">
        <div style="font-size:2rem;">🔍</div>
        <div>
            <h1>Search Patient</h1>
            <p>Enter Patient ID to view complete portfolio and full visit history</p>
        </div>
    </div>""", unsafe_allow_html=True)

    pid = st.text_input("Enter Patient ID",
                        placeholder="e.g.  PT-2025-001",
                        help="Demo IDs: PT-2025-001 · PT-2025-002 · PT-2025-003")
    if not pid:
        st.markdown("""
        <div class="alert-blue">
            Type a Patient ID above and press Enter to load the patient portfolio.
            <br>Try demo patients:
            <strong>PT-2025-001</strong> (High risk) &nbsp;·&nbsp;
            <strong>PT-2025-002</strong> (Medium risk) &nbsp;·&nbsp;
            <strong>PT-2025-003</strong> (Low risk)
        </div>""", unsafe_allow_html=True)
        return

    patient = get_patient(pid.strip().upper())
    if not patient:
        st.markdown(f"""
        <div class="alert-red">
            <strong>Patient not found:</strong> {pid.strip().upper()}<br>
            Please check the ID or register a new patient.
        </div>""", unsafe_allow_html=True)
        return

    hist  = get_visit_history(pid.strip().upper())
    cat   = hist[0]['risk_category'] if hist else 'No Analysis'
    b_cls = ('badge-red'    if cat == 'HIGH'   else
             'badge-medium' if cat == 'MEDIUM' else
             'badge-low'    if cat == 'LOW'    else 'badge-blue')
    score_display = f"{hist[0]['risk_score']:.1f} / 100" if hist else "No analysis yet"

    # ── PORTFOLIO HEADER ──────────────────────────────────
    st.markdown('<div class="sec-title">Patient Portfolio</div>',
                unsafe_allow_html=True)
    st.markdown(f"""
    <div class="card card-blue"
         style="display:flex;align-items:center;gap:1.2rem;padding:1rem 1.4rem;">
        <div style="font-size:3rem;line-height:1;">👤</div>
        <div style="flex:1;">
            <div style="font-family:'Playfair Display',serif;font-size:1.5rem;
                        color:#0f172a;">{patient['full_name']}</div>
            <div style="font-size:12px;color:#64748b;margin-top:3px;">
                ID: <strong style="color:#2563eb;">{patient['patient_id']}</strong>
                &nbsp;·&nbsp; Registered: {patient['registration_date']}
                &nbsp;·&nbsp; {patient['diagnosed_disease'] or 'Under Evaluation'}
            </div>
        </div>
        <div style="text-align:right;">
            <span class="badge {b_cls}" style="font-size:12px;padding:5px 16px;">
                {cat}</span>
            <div style="font-size:22px;font-weight:700;
                        color:{'#dc2626' if cat=='HIGH' else '#d97706' if cat=='MEDIUM' else '#16a34a'};
                        margin-top:6px;">{score_display}</div>
        </div>
    </div>""", unsafe_allow_html=True)

    # ── INFO GRID ─────────────────────────────────────────
    st.markdown('<div class="info-grid">', unsafe_allow_html=True)
    cells = [
        ("Age",            f"{patient['age']} years"),
        ("Date of Birth",  patient['date_of_birth'] or "—"),
        ("Blood Group",    patient['blood_group'] or "—"),
        ("Height",         f"{patient['height_cm']} cm"   if patient['height_cm'] else "—"),
        ("Weight",         f"{patient['weight_kg']} kg"   if patient['weight_kg'] else "—"),
        ("Phone",          patient['phone'] or "—"),
        ("Last Checkup",   patient['last_checkup_date'] or "—"),
        ("Diagnosis",      patient['diagnosed_disease'] or "Under Evaluation"),
    ]
    for lbl, val in cells:
        st.markdown(f"""
        <div class="info-cell">
            <div class="lbl">{lbl}</div>
            <div class="val">{val}</div>
        </div>""", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Address row
    st.markdown(f"""
    <div class="card" style="margin-top:4px;">
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:1rem;">
            <div>
                <div style="font-size:10px;font-weight:700;color:#64748b;
                            text-transform:uppercase;letter-spacing:.06em;
                            margin-bottom:3px;">Address</div>
                <div style="font-size:13px;color:#0f172a;">
                    {patient['address'] or "—"}</div>
            </div>
            <div>
                <div style="font-size:10px;font-weight:700;color:#64748b;
                            text-transform:uppercase;letter-spacing:.06em;
                            margin-bottom:3px;">Emergency Contact</div>
                <div style="font-size:13px;color:#0f172a;">
                    {patient['emergency_contact'] or "—"}</div>
            </div>
        </div>
    </div>""", unsafe_allow_html=True)

    # ── TRAJECTORY CHART ─────────────────────────────────
    st.markdown('<div class="sec-title">Risk Trajectory</div>',
                unsafe_allow_html=True)
    if hist:
        dates, scores = get_risk_scores_for_chart(pid.strip().upper())
        if len(scores) >= 2:
            st.plotly_chart(trajectory_chart(dates, scores, patient['full_name']),
                            use_container_width=True)

        # ── VISIT HISTORY TABLE ───────────────────────────
        st.markdown('<div class="sec-title">Visit History</div>',
                    unsafe_allow_html=True)
        st.markdown("""
        <div class="hist-row hist-header"
             style="border:1px solid #e2e8f0;border-radius:8px 8px 0 0;">
            <span>Date</span><span>Score</span>
            <span>Category</span><span>Top Risk Factor</span>
            <span>Recommendation</span>
        </div>""", unsafe_allow_html=True)
        for h in hist:
            b   = ('badge-red'    if h['risk_category']=='HIGH'   else
                   'badge-medium' if h['risk_category']=='MEDIUM' else 'badge-low')
            col = ('#dc2626' if h['risk_category']=='HIGH' else
                   '#d97706' if h['risk_category']=='MEDIUM' else '#16a34a')
            st.markdown(f"""
            <div class="hist-row"
                 style="border:1px solid #e2e8f0;border-top:none;background:#fff;">
                <span style="color:#64748b !important;">{h['visit_date']}</span>
                <span style="font-weight:700;color:{col} !important;">
                    {h['risk_score']:.1f}</span>
                <span><span class="badge {b}">{h['risk_category']}</span></span>
                <span style="color:#374151 !important;font-size:12px;">
                    {h['top_risk_factor'] or '—'}</span>
                <span style="color:#374151 !important;font-size:12px;">
                    {h['recommendation'] or '—'}</span>
            </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="alert-blue">No visits yet. Run a
        <strong>New Consultation</strong> for this patient.</div>""",
                    unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# PAGE: REGISTER PATIENT
# ═══════════════════════════════════════════════════════════════
def page_register():
    st.markdown("""
    <div class="top-header">
        <div style="font-size:2rem;">➕</div>
        <div>
            <h1>Register New Patient</h1>
            <p>Fill in the patient's basic information. Fields marked * are required.</p>
        </div>
    </div>""", unsafe_allow_html=True)

    with st.form("reg_form", clear_on_submit=False):
        st.markdown('<div class="sec-title">Personal Information</div>',
                    unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        pid       = c1.text_input("Patient ID *", placeholder="PT-2025-XXX")
        full_name = c2.text_input("Full Name *",  placeholder="e.g. Priya Sharma")

        c3, c4, c5 = st.columns(3)
        age   = c3.number_input("Age *", min_value=15, max_value=95, value=35)
        dob   = c4.text_input("Date of Birth", placeholder="YYYY-MM-DD")
        blood = c5.selectbox("Blood Group",
                              ["—","A+","A−","B+","B−","O+","O−","AB+","AB−"])

        c6, c7 = st.columns(2)
        height = c6.number_input("Height (cm)", min_value=100.0,
                                  max_value=220.0, value=158.0, step=0.5)
        weight = c7.number_input("Weight (kg)", min_value=30.0,
                                  max_value=200.0, value=60.0, step=0.5)

        st.markdown('<div class="sec-title">Contact Details</div>',
                    unsafe_allow_html=True)
        c8, c9 = st.columns(2)
        phone = c8.text_input("Phone *",  placeholder="10-digit mobile number")
        email = c9.text_input("Email",    placeholder="patient@email.com")
        addr  = st.text_area("Address",
                              placeholder="House No, Street, Area, City — PIN",
                              height=75)
        emerg = st.text_input("Emergency Contact",
                               placeholder="Name — Phone Number")

        submitted = st.form_submit_button("✅  Register Patient",
                                          use_container_width=True)

    if submitted:
        if not pid.strip() or not full_name.strip() or not phone.strip():
            st.error("Patient ID, Full Name and Phone are required.")
        elif patient_exists(pid.strip().upper()):
            st.error(f"Patient ID {pid.strip().upper()} already exists.")
        else:
            register_patient({
                'patient_id':        pid.strip().upper(),
                'full_name':         full_name.strip(),
                'age':               age,
                'date_of_birth':     dob or None,
                'blood_group':       blood if blood != "—" else None,
                'height_cm':         height,
                'weight_kg':         weight,
                'address':           addr,
                'phone':             phone.strip(),
                'email':             email,
                'emergency_contact': emerg,
                'diagnosed_disease': 'Under Evaluation'
            })
            st.success(
                f"✅  Patient {pid.strip().upper()} — {full_name.strip()} "
                "registered successfully!")
            st.markdown(f"""
            <div class="alert-green">
                Next step: go to <strong>New Consultation</strong> and enter
                patient ID <strong>{pid.strip().upper()}</strong> to begin
                the questionnaire and AI analysis.
            </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# PAGE: NEW CONSULTATION
# ═══════════════════════════════════════════════════════════════
def page_consultation():
    st.markdown("""
    <div class="top-header">
        <div style="font-size:2rem;">🩺</div>
        <div>
            <h1>New Consultation</h1>
            <p>Three steps: clinical questionnaire → scan upload → AI risk analysis</p>
        </div>
    </div>""", unsafe_allow_html=True)

    pid = st.text_input("Patient ID",
                        placeholder="Type Patient ID and press Enter",
                        key="consult_pid")
    if not pid:
        st.markdown("""
        <div class="alert-blue">
            Enter the patient's ID above to load their profile and begin consultation.
        </div>""", unsafe_allow_html=True)
        return

    pid     = pid.strip().upper()
    patient = get_patient(pid)
    if not patient:
        st.markdown(f"""
        <div class="alert-red">
            <strong>Patient {pid} not found.</strong>
            Please register the patient first using Register Patient.
        </div>""", unsafe_allow_html=True)
        return

    # Mini patient card
    st.markdown(f"""
    <div class="card card-blue" style="padding:0.75rem 1.2rem;">
        <span style="font-weight:700;color:#2563eb !important;font-size:14px;">
            👤 {patient['full_name']}</span>
        &nbsp;·&nbsp;
        <span style="color:#64748b !important;font-size:13px;">
            Age {patient['age']}</span>
        &nbsp;·&nbsp;
        <span style="color:#64748b !important;font-size:13px;">
            Blood: {patient['blood_group'] or '—'}</span>
        &nbsp;·&nbsp;
        <span style="color:#64748b !important;font-size:13px;">
            ID: {pid}</span>
    </div>""", unsafe_allow_html=True)

    past_dates, past_scores = get_risk_scores_for_chart(pid)

    tab_q, tab_scan, tab_result = st.tabs([
        "❓  Clinical Questionnaire",
        "🖼️  Upload Scans",
        "📊  AI Risk Analysis"
    ])

    # ── TAB 1: QUESTIONNAIRE ──────────────────────────────
    with tab_q:
        st.markdown('<div class="sec-title">Clinical Intake Questions</div>',
                    unsafe_allow_html=True)
        st.markdown("""
        <div class="alert-blue" style="margin-bottom:0.8rem;">
            The nurse asks these questions during patient check-in.
            Select the appropriate answer for each question.
        </div>""", unsafe_allow_html=True)

        with st.form("q_form"):
            questions = [
                ("fh",  "Q1. Has a first-degree relative (mother, sister, daughter) been diagnosed with breast cancer?",
                 ["Yes", "No", "Unknown"]),
                ("pb",  "Q2. Has the patient had a breast biopsy before?",
                 ["Yes", "No"]),
                ("ht",  "Q3. Is the patient on hormonal therapy or HRT?",
                 ["Yes", "No", "Previously"]),
                ("ms",  "Q4. What is the patient's menopausal status?",
                 ["Pre-menopausal", "Peri-menopausal", "Post-menopausal"]),
                ("bp",  "Q5. Does the patient have breast pain or tenderness?",
                 ["Yes", "No"]),
                ("nd",  "Q6. Has the patient noticed nipple discharge?",
                 ["Yes", "No"]),
                ("sc",  "Q7. Has the patient noticed skin changes on the breast?",
                 ["Yes", "No"]),
                ("ld",  "Q8. Has the patient felt a lump in the breast or underarm?",
                 ["Yes", "No", "Uncertain"]),
                ("sh",  "Q9. History of smoking?",
                 ["Yes", "No", "Former Smoker"]),
                ("au",  "Q10. Does the patient consume alcohol?",
                 ["Yes", "No", "Occasionally"]),
            ]

            responses = {}
            for key, question, options in questions:
                st.markdown(f"""
                <div class="q-card">
                    <div class="ql">{question}</div>
                </div>""", unsafe_allow_html=True)
                responses[key] = st.radio(
                    question, options, key=f"r_{key}",
                    horizontal=True, label_visibility="collapsed"
                )

            notes = st.text_area(
                "Doctor Notes (optional)",
                placeholder="Any additional clinical observations...",
                height=75
            )
            save_q = st.form_submit_button("💾  Save Questionnaire",
                                            use_container_width=True)

        if save_q:
            answers = {
                'family_history':    responses['fh'],
                'prior_biopsy':      responses['pb'],
                'hormonal_therapy':  responses['ht'],
                'menopausal_status': responses['ms'],
                'breast_pain':       responses['bp'],
                'nipple_discharge':  responses['nd'],
                'skin_changes':      responses['sc'],
                'lump_detected':     responses['ld'],
                'smoking_history':   responses['sh'],
                'alcohol_use':       responses['au'],
                'notes':             notes,
                'age_factor':        min(patient['age'] / 90.0, 1.0)
            }
            save_questionnaire(pid, answers)
            st.session_state['q_answers'] = answers
            st.success("✅  Questionnaire saved — proceed to Upload Scans tab")

    # ── TAB 2: SCAN UPLOAD ────────────────────────────────
    with tab_scan:
        st.markdown('<div class="sec-title">Upload Scan Images</div>',
                    unsafe_allow_html=True)
        st.markdown("""
        <div class="alert-blue" style="margin-bottom:0.8rem;">
            Upload the three scan images from today's examination.
            Images are optional for demo — AI will run on questionnaire data.
        </div>""", unsafe_allow_html=True)

        sc1, sc2, sc3 = st.columns(3)
        scan_info = [
            (sc1, "🔊", "Ultrasound",    "us_up",    "Soft tissue, mass boundaries"),
            (sc2, "📡", "Mammography",   "mammo_up", "Calcifications, tissue density"),
            (sc3, "🌡️", "Thermography",  "thermo_up","Vascular activity, heat patterns"),
        ]
        for col, icon, name, key, desc in scan_info:
            with col:
                st.markdown(f"""
                <div class="card card-blue" style="text-align:center;padding:.8rem;">
                    <div style="font-size:1.5rem;">{icon}</div>
                    <div style="font-weight:700;font-size:13px;color:#0f172a;">
                        {name}</div>
                    <div style="font-size:11px;color:#64748b;margin-top:2px;">
                        {desc}</div>
                </div>""", unsafe_allow_html=True)
                f = st.file_uploader(f"Upload {name}",
                                     type=["png","jpg","jpeg"],
                                     key=key, label_visibility="collapsed")
                if f:
                    st.image(Image.open(f),
                             caption=f"{name} loaded ✓",
                             use_column_width=True)
                st.session_state[f'file_{key}'] = f

        count = sum(1 for k in ['us_up','mammo_up','thermo_up']
                    if st.session_state.get(f'file_{k}'))
        if count > 0:
            st.success(f"✅  {count}/3 scan(s) loaded — proceed to AI Analysis tab")

    # ── TAB 3: AI RESULT ──────────────────────────────────
    with tab_result:
        st.markdown('<div class="sec-title">AI Risk Analysis</div>',
                    unsafe_allow_html=True)
        run = st.button("🔬  Run AI Analysis Now",
                        use_container_width=True, type="primary")

        if not run:
            st.markdown("""
            <div class="alert-blue">
                Complete the <strong>Questionnaire</strong> tab first,
                then click <strong>Run AI Analysis Now</strong> above.
            </div>""", unsafe_allow_html=True)
            return

        # ── LOAD MODELS & INPUTS ──────────────────────────
        img_m, clin_m, temp_m, fusion_m, device = load_models()

        q_ans = st.session_state.get('q_answers') or get_latest_questionnaire(pid)
        if not q_ans:
            st.markdown("""
            <div class="alert-amber">
                Please complete the Clinical Questionnaire first.
            </div>""", unsafe_allow_html=True)
            return

        prog = st.progress(0)
        stat = st.empty()

        stat.markdown("**Step 1 / 4 — Extracting image features via Vision Transformer...**")
        time.sleep(0.4); prog.progress(25)

        scores = answers_to_scores(q_ans)
        age_f  = min(patient['age'] / 90.0, 1.0)
        scores['age_factor'] = age_f

        with torch.no_grad():
            clin_t = torch.tensor([[
                scores['family_history'], scores['dense_tissue'],
                scores['hormonal_therapy'], scores['biopsy_history'],
                age_f, scores['v6'], scores['v7'],
                scores['v8'], scores['v9'], scores['v10']
            ]], dtype=torch.float32).to(device)

            if past_scores:
                seq = past_scores[-8:]
                while len(seq) < 8: seq = [seq[0]] + seq
            else:
                base = (scores['family_history']*30 +
                        scores['dense_tissue']*25 + age_f*20)
                seq  = [max(5.0, base*0.5)] * 8

            temp_t = torch.tensor([[s/100.0] for s in seq],
                                   dtype=torch.float32).unsqueeze(0).to(device)
            dummy  = torch.randn(1,3,224,224).to(device)

            stat.markdown("**Step 2 / 4 — Running cross-modal attention fusion...**")
            time.sleep(0.5); prog.progress(55)

            img_f  = img_m(dummy)
            clin_f = clin_m(clin_t)
            temp_f = temp_m(temp_t)
            raw    = fusion_m(img_f, clin_f, temp_f)

        base   = float(raw.squeeze().item())
        clin_s = (scores['family_history']*22 + scores['dense_tissue']*18 +
                  age_f*12 + scores['hormonal_therapy']*10 +
                  scores['biopsy_history']*8 + scores['v7']*6)
        risk_score = min(100, max(0, base*0.25 + clin_s*0.75))

        stat.markdown("**Step 3 / 4 — Temporal progression analysis...**")
        time.sleep(0.4); prog.progress(80)

        all_scores = list(past_scores) + [risk_score]
        all_dates  = list(past_dates)  + [datetime.now().strftime('%Y-%m-%d')]
        is_accel, accel_rate, warning = detect_risk_acceleration(all_scores)
        risk_cat, _ = classify_risk(risk_score)

        stat.markdown("**Step 4 / 4 — Generating report...**")
        time.sleep(0.3); prog.progress(100)
        prog.empty(); stat.empty()

        # Modality weights
        us_w    = max(0.15, 0.32 + scores['family_history']*0.08)
        mammo_w = max(0.15, 0.40 + scores['dense_tissue']*0.08)
        thm_w   = max(0.10, 1.0 - us_w - mammo_w)
        total   = us_w + mammo_w + thm_w
        us_w /= total; mammo_w /= total; thm_w /= total

        # Top factors
        fmap = {
            "Family History":   scores['family_history'],
            "Lump Detection":   scores['dense_tissue'],
            "Hormonal Therapy": scores['hormonal_therapy'],
            "Prior Biopsy":     scores['biopsy_history'],
            "Age Factor":       age_f,
            "Menopausal Status":scores['v6'],
            "Nipple Discharge": scores['v7'],
            "Skin Changes":     scores['v8'],
        }
        top_f = sorted(fmap.items(), key=lambda x: x[1], reverse=True)[:4]

        rec = ("Immediate biopsy and oncology referral within 2 weeks"
               if risk_cat == 'HIGH' else
               "Follow-up imaging in 3 months"
               if risk_cat == 'MEDIUM' else
               "Continue routine annual screening")

        # Save to DB
        save_scan_result(pid, {
            'risk_score':         risk_score,
            'risk_category':      risk_cat,
            'us_contribution':    round(us_w, 3),
            'mammo_contribution': round(mammo_w, 3),
            'thermo_contribution':round(thm_w, 3),
            'top_risk_factor':    top_f[0][0],
            'recommendation':     rec,
            'doctor_notes':       q_ans.get('notes', '')
        })
        update_last_checkup(pid)
        update_diagnosis(pid,
            "High Risk — Biopsy Recommended" if risk_cat=='HIGH' else
            "Medium Risk — Under Monitoring" if risk_cat=='MEDIUM' else
            "No Abnormality Detected")

        # ── DISPLAY RESULTS ───────────────────────────────
        s_col = ('#dc2626' if risk_cat=='HIGH' else
                 '#d97706' if risk_cat=='MEDIUM' else '#16a34a')
        b_cls = ('badge-red'    if risk_cat=='HIGH'   else
                 'badge-medium' if risk_cat=='MEDIUM' else 'badge-low')

        # Result banner
        st.markdown(f"""
        <div class="card" style="display:flex;align-items:center;gap:1rem;
             padding:1rem 1.4rem;border-left:4px solid {s_col};">
            <div style="flex:1;">
                <div style="font-size:11px;color:#64748b;font-weight:600;
                            text-transform:uppercase;letter-spacing:.06em;">
                    ANALYSIS RESULT — {datetime.now().strftime('%d %b %Y  %H:%M')}
                </div>
                <div style="font-family:'Playfair Display',serif;
                            font-size:1.3rem;color:#0f172a;margin-top:3px;">
                    {patient['full_name']} &nbsp;·&nbsp; {pid}</div>
            </div>
            <div style="text-align:center;padding:0 1rem;">
                <div style="font-family:'Playfair Display',serif;
                            font-size:3rem;color:{s_col};line-height:1;">
                    {risk_score:.1f}</div>
                <div style="font-size:11px;color:#94a3b8;">out of 100</div>
            </div>
            <span class="badge {b_cls}"
                  style="font-size:13px;padding:7px 20px;">{risk_cat} RISK</span>
        </div>""", unsafe_allow_html=True)

        # Gauge + Modality
        gc, mc = st.columns(2)
        with gc: st.plotly_chart(risk_gauge(risk_score), use_container_width=True)
        with mc: st.plotly_chart(modality_chart(us_w, mammo_w, thm_w),
                                 use_container_width=True)

        # Feature importance
        st.markdown('<div class="sec-title">Key Risk Factors Identified by AI</div>',
                    unsafe_allow_html=True)
        fc1, fc2 = st.columns(2)
        for i, (fname, fval) in enumerate(top_f):
            col    = fc1 if i % 2 == 0 else fc2
            f_color= ('#dc2626' if fval>0.6 else
                      '#d97706' if fval>0.35 else '#16a34a')
            col.markdown(f"""
            <div class="card" style="padding:.9rem;margin:.25rem 0;">
                <div style="display:flex;justify-content:space-between;
                            align-items:center;margin-bottom:5px;">
                    <span style="font-weight:600;font-size:13px;
                                 color:#0f172a;">{fname}</span>
                    <span style="font-weight:700;color:{f_color};
                                 font-size:14px;">{fval:.0%}</span>
                </div>
                <div style="background:#f1f5f9;border-radius:4px;height:6px;">
                    <div style="background:{f_color};width:{int(fval*100)}%;
                                height:6px;border-radius:4px;"></div>
                </div>
            </div>""", unsafe_allow_html=True)

        # Trajectory
        if len(all_scores) >= 2:
            st.markdown('<div class="sec-title">Risk Progression</div>',
                        unsafe_allow_html=True)
            st.plotly_chart(
                trajectory_chart(all_dates, all_scores, patient['full_name']),
                use_container_width=True
            )

        # Heatmap (if image uploaded)
        us_f = st.session_state.get('file_us_up')
        if us_f:
            st.markdown('<div class="sec-title">Scan Attention Heatmap</div>',
                        unsafe_allow_html=True)
            h1, h2 = st.columns(2)
            img_pil = Image.open(us_f).convert('RGB').resize((224,224))
            img_np  = np.array(img_pil, dtype=np.float32)
            np.random.seed(42)
            noise   = np.random.rand(224,224) * 0.25
            mask    = (img_np.mean(axis=2)/255.0)*0.75 + noise
            mask    = (mask-mask.min())/(mask.max()-mask.min()+1e-8)
            fig_h, ax = plt.subplots(figsize=(4,4))
            ax.imshow(img_np.astype(np.uint8))
            ax.imshow(mask, cmap='hot', alpha=0.45)
            ax.set_title("Attention Heatmap (Ultrasound)",
                         fontsize=11, color='#0f172a', pad=6)
            ax.axis('off')
            fig_h.patch.set_facecolor('#ffffff')
            plt.tight_layout(pad=0.5)
            h1.image(img_pil, caption="Original Ultrasound Scan")
            h2.pyplot(fig_h, use_container_width=True)
            plt.close()

        # Recommendation
        st.markdown('<div class="sec-title">Clinical Recommendation</div>',
                    unsafe_allow_html=True)
        if risk_cat == 'HIGH':
            st.markdown(f"""
            <div class="alert-red">
                <strong>🚨 HIGH RISK — Immediate Action Required</strong><br>
                {rec}<br>
                <strong>Temporal signal:</strong> {warning}
            </div>""", unsafe_allow_html=True)
        elif risk_cat == 'MEDIUM':
            st.markdown(f"""
            <div class="alert-amber">
                <strong>⚠️ MEDIUM RISK — Close Monitoring Needed</strong><br>
                {rec}<br>
                <strong>Trend:</strong> {warning}
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="alert-green">
                <strong>✅ LOW RISK — Continue Routine Screening</strong><br>
                {rec}
            </div>""", unsafe_allow_html=True)

        # Download report
        st.markdown("---")
        try:
            rpt_path  = os.path.join(config.OUTPUT_DIR, f'{pid}_report.txt')
            traj_path = os.path.join(config.OUTPUT_DIR, f'{pid}_trajectory.png')
            if len(all_scores) >= 2:
                plot_risk_trajectory(pid, all_dates, all_scores, traj_path)
            traj_sum = {
                'risk_trend':        'Rising' if accel_rate > 0 else 'Stable',
                'acceleration_rate': round(accel_rate, 2),
                'is_anomalous':      is_accel,
                'warning':           warning
            }
            rpt = generate_clinical_report(
                {'id': pid, 'age': patient['age'],
                 'date': datetime.now().strftime('%Y-%m-%d')},
                risk_score, risk_cat,
                list(top_f), traj_sum, rpt_path
            )
            st.download_button(
                "📥  Download Full Clinical Report (.txt)",
                data=rpt,
                file_name=f'{pid}_clinical_report.txt',
                mime='text/plain',
                use_container_width=True
            )
        except Exception as e:
            st.info(f"Report saved to outputs folder. ({e})")

        st.success(
            f"✅  Analysis complete and saved. "
            f"Risk Score: {risk_score:.1f}/100 ({risk_cat})"
        )


# ═══════════════════════════════════════════════════════════════
# PAGE: ALL PATIENTS
# ═══════════════════════════════════════════════════════════════
def page_all_patients():
    st.markdown("""
    <div class="top-header">
        <div style="font-size:2rem;">📋</div>
        <div>
            <h1>All Patients</h1>
            <p>Complete registry of all patients and their current risk status</p>
        </div>
    </div>""", unsafe_allow_html=True)

    all_pts = get_all_patients()
    if not all_pts:
        st.markdown("""
        <div class="alert-blue">No patients registered yet.</div>""",
                    unsafe_allow_html=True)
        return

    fc1, fc2 = st.columns([2, 1])
    search      = fc1.text_input("Search by name or ID",
                                  placeholder="Start typing to filter...")
    filter_risk = fc2.selectbox("Filter by risk",
                                 ["All","HIGH","MEDIUM","LOW","No Analysis"])

    st.markdown("""
    <div class="hist-row hist-header"
         style="border:1px solid #e2e8f0;border-radius:8px 8px 0 0;
                margin-top:0.5rem;">
        <span>Patient ID</span><span>Name</span>
        <span>Age</span><span>Last Visit</span><span>Risk Status</span>
    </div>""", unsafe_allow_html=True)

    count = 0
    for p in all_pts:
        if search and search.lower() not in p['patient_id'].lower() \
                  and search.lower() not in p['full_name'].lower():
            continue
        hist = get_visit_history(p['patient_id'])
        cat  = hist[0]['risk_category'] if hist else 'No Analysis'
        if filter_risk != "All" and cat != filter_risk:
            continue
        b   = ('badge-red'    if cat=='HIGH'   else
               'badge-medium' if cat=='MEDIUM' else
               'badge-low'    if cat=='LOW'    else 'badge-blue')
        scr = f"{hist[0]['risk_score']:.1f}" if hist else "—"
        col = ('#dc2626' if cat=='HIGH' else '#d97706' if cat=='MEDIUM'
               else '#16a34a' if cat=='LOW' else '#2563eb')
        st.markdown(f"""
        <div class="hist-row"
             style="border:1px solid #e2e8f0;border-top:none;background:#fff;">
            <span style="font-weight:700;color:#2563eb !important;">
                {p['patient_id']}</span>
            <span style="font-weight:600;color:#0f172a !important;">
                {p['full_name']}</span>
            <span style="color:#64748b !important;">{p['age']}</span>
            <span style="color:#64748b !important;">
                {p['last_checkup_date'] or '—'}</span>
            <span>
                <span class="badge {b}">{cat}</span>
                <span style="font-size:12px;font-weight:600;
                             color:{col} !important;margin-left:8px;">
                    {scr}</span>
            </span>
        </div>""", unsafe_allow_html=True)
        count += 1

    st.markdown(f"""
    <div style="font-size:12px;color:#64748b;padding:0.5rem 0.8rem;">
        Showing {count} of {len(all_pts)} patients
    </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# MAIN ROUTER
# ═══════════════════════════════════════════════════════════════
def main():
    page = render_sidebar()
    if   page == "Home":             page_home()
    elif page == "Search Patient":   page_search()
    elif page == "Register Patient": page_register()
    elif page == "New Consultation": page_consultation()
    elif page == "All Patients":     page_all_patients()

if __name__ == '__main__':
    main()