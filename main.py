"""
DigitVision - Handwritten Digit Recognition System
==================================================
Streamlit application that reuses the trained ANN (ann_model.keras) for:

    1. Single digit recognition   (uploaded image)
    2. Sequence recognition       (uploaded image with several digits)
    3. Draw & Recognize           (drawing canvas)

Run with:   streamlit run main.py
"""

import hashlib
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_drawable_canvas import st_canvas

from utils.prediction import load_model, predict_digit, predict_digits
from utils.preprocessing import (
    canvas_to_gray,
    load_image,
    mask_to_model_input,
    preprocess_gray,
    to_gray,
)
from utils.segmentation import segment_digits

st.set_page_config(page_title="DigitVision", page_icon="🔢", layout="wide")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PAGES = [
    ("Dashboard", "dashboard"),
    ("Single Digit Recognition", "image"),
    ("Sequence Recognition", "view_column"),
    ("Draw & Recognize", "draw"),
    ("Prediction History", "history"),
    ("About Project", "info"),
]

TYPE_SINGLE = "Single Digit"
TYPE_SEQUENCE = "Sequence"
TYPE_DRAWING = "Drawing"

LOW_CONFIDENCE = 60.0    # below this a warning is shown
HIGH_CONFIDENCE = 90.0

# Simple line icons (inline SVG)
ICONS = {
    "image": '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/>'
             '<polyline points="21 15 16 10 5 21"/>',
    "columns": '<path d="M12 3h7a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-7m0-18H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h7m0-18v18"/>',
    "pen": '<path d="M17 3a2.828 2.828 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5L17 3z"/>',
}

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* ---------- Base ---------- */
.stApp :not([data-testid="stIconMaterial"]) { font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }
.stApp { background: #F4F5F9; }
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility: hidden; }
.block-container { padding: 2.2rem 2.6rem 3rem 2.6rem; max-width: 1240px; }
h1, h2, h3, h4 { color: #111827; letter-spacing: -0.01em; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] { background: #0F1428; border-right: 1px solid #1B2140; }
[data-testid="stSidebar"][aria-expanded="true"] { min-width: 272px; max-width: 272px; }
[data-testid="stSidebar"] > div:first-child { padding-top: 0.6rem; }
[data-testid="stSidebarUserContent"] { padding: 1.2rem 1rem; }
.brand { display: flex; align-items: center; gap: 12px; padding: 4px 8px 22px 8px; }
.brand-logo { width: 38px; height: 38px; border-radius: 10px; background: #6D5BD0; color: #fff;
              display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 15px; }
.brand-name { color: #FFFFFF; font-weight: 700; font-size: 18px; line-height: 1.1; }
.brand-tag { color: #8A91B4; font-size: 11.5px; margin-top: 3px; }
.nav-label { color: #5F678F; font-size: 11px; font-weight: 600; letter-spacing: 0.12em; padding: 6px 10px 8px 10px; }
[data-testid="stSidebar"] .stButton { margin-bottom: -6px; }
[data-testid="stSidebar"] .stButton > button {
    background: transparent; border: none; color: #B6BCD8; border-radius: 10px;
    justify-content: flex-start; padding: 0.62rem 0.85rem; font-weight: 500; box-shadow: none;
}
[data-testid="stSidebar"] .stButton > button p { color: inherit; font-size: 14.5px; text-align: left; }
[data-testid="stSidebar"] .stButton > button:hover { background: #1A2142; color: #FFFFFF; }
[data-testid="stSidebar"] .stButton > button[kind="primary"],
[data-testid="stSidebar"] .stButton > button[data-testid="baseButton-primary"] {
    background: #232B57; color: #FFFFFF; box-shadow: inset 3px 0 0 #8B7CF6;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover,
[data-testid="stSidebar"] .stButton > button[kind="primary"]:focus:not(:active) { background: #2A3366; color: #FFFFFF; border: none; }
[data-testid="stSidebar"] .stButton > button:focus:not(:active) { border: none; color: #FFFFFF; }
.side-note { margin-top: 28px; padding: 14px 14px; border-radius: 12px; background: #151B36; border: 1px solid #222A4D;
             color: #9AA1C4; font-size: 12.5px; line-height: 1.7; }
.side-note b { color: #E5E7F5; font-weight: 600; }
.side-dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: #34D399; margin-right: 7px; }

/* ---------- Cards ---------- */
/* The styling sits on the outer wrapper so Streamlit measures the real inner width for charts and images */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="element-container"] .dv-card-marker) {
    background: #FFFFFF; border: 1px solid #E6E8F0; border-radius: 16px; padding: 22px 24px;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04); box-sizing: border-box;
}
[data-testid="element-container"]:has(.dv-card-marker) { display: none; }
.card-title { font-size: 15px; font-weight: 600; color: #111827; margin: 0 0 2px 0; }
.card-title-solo { margin-bottom: 12px; }
.card-sub { font-size: 13px; color: #6B7280; margin: 0 0 12px 0; }
.muted { color: #6B7280; font-size: 13px; }

/* ---------- Page header ---------- */
.page-title { font-size: 28px; font-weight: 700; color: #111827; margin: 0; letter-spacing: -0.02em; }
.page-sub { font-size: 14.5px; color: #6B7280; margin: 4px 0 22px 0; }

/* ---------- Dashboard ---------- */
.hero { background: #141A38; border-radius: 18px; padding: 34px 38px; margin-bottom: 20px; }
.hero-eyebrow { color: #A79BF5; font-size: 12px; font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase; }
.hero-title { color: #FFFFFF; font-size: 30px; font-weight: 700; margin: 8px 0 10px 0; letter-spacing: -0.02em; }
.hero-text { color: #B4BAD6; font-size: 14.5px; line-height: 1.7; max-width: 720px; margin: 0 0 18px 0; }
.chip { display: inline-block; padding: 5px 12px; margin: 0 8px 0 0; border-radius: 999px; font-size: 12px; font-weight: 500;
        color: #D7D3FA; background: #232B57; border: 1px solid #323B6D; }
.stat { background: #FFFFFF; border: 1px solid #E6E8F0; border-radius: 16px; padding: 18px 20px; }
.stat-label { color: #6B7280; font-size: 12.5px; font-weight: 500; }
.stat-value { color: #111827; font-size: 30px; font-weight: 700; margin: 4px 0 2px 0; letter-spacing: -0.02em; }
.stat-sub { color: #9CA3AF; font-size: 12px; }
.stat-bar { height: 3px; width: 28px; border-radius: 2px; margin-bottom: 12px; }
.feature-icon { width: 42px; height: 42px; border-radius: 11px; background: #EEEBFB; display: flex; align-items: center;
                justify-content: center; margin-bottom: 14px; }
.feature-icon svg { width: 21px; height: 21px; stroke: #6D5BD0; fill: none; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
.feature-title { font-size: 16px; font-weight: 600; color: #111827; margin-bottom: 6px; }
.feature-text { font-size: 13.5px; color: #6B7280; line-height: 1.6; margin-bottom: 14px; min-height: 64px; }
.section-heading { font-size: 17px; font-weight: 600; color: #111827; margin: 26px 0 12px 0; }
.activity-row { display: flex; align-items: center; gap: 14px; padding: 12px 0; border-bottom: 1px solid #F0F1F6; }
.activity-row:last-child { border-bottom: none; }
.activity-result { flex: 1; font-weight: 600; color: #111827; font-size: 15px; font-variant-numeric: tabular-nums; letter-spacing: 0.04em; }
.activity-meta { color: #6B7280; font-size: 12.5px; text-align: right; }
.pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 600; min-width: 92px; text-align: center; }
.pill-single { background: #EAF1FE; color: #2F6BDB; }
.pill-sequence { background: #EEEBFB; color: #5B49C2; }
.pill-drawing { background: #E7F6F1; color: #1B7F63; }
.step { display: flex; gap: 14px; padding: 9px 0; }
.step-num { flex: 0 0 28px; height: 28px; border-radius: 50%; background: #EEEBFB; color: #5B49C2; font-weight: 600; font-size: 13px;
            display: flex; align-items: center; justify-content: center; }
.step-title { font-weight: 600; color: #111827; font-size: 14px; }
.step-text { color: #6B7280; font-size: 12.8px; line-height: 1.5; }
.empty { text-align: center; color: #9CA3AF; font-size: 14px; padding: 34px 10px; }

/* ---------- Result card ---------- */
.result-label { color: #6B7280; font-size: 12.5px; font-weight: 500; text-transform: uppercase; letter-spacing: 0.08em; }
.result-digit { color: #5B49C2; font-size: 108px; font-weight: 700; line-height: 1.05; margin: 6px 0 4px 0; }
.result-seq { color: #5B49C2; font-size: 52px; font-weight: 700; line-height: 1.2; margin: 6px 0 8px 0;
              letter-spacing: 0.14em; word-break: break-all; font-variant-numeric: tabular-nums; }
.conf-row { display: flex; justify-content: space-between; color: #374151; font-size: 14px; margin: 10px 0 7px 0; }
.conf-row b { color: #111827; }
.conf-track { height: 8px; background: #ECEEF5; border-radius: 6px; overflow: hidden; }
.conf-fill { height: 100%; background: #6D5BD0; border-radius: 6px; }
.badge { display: inline-block; margin-top: 14px; padding: 4px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; }
.badge-ok { background: #E7F6F1; color: #1B7F63; }
.badge-mid { background: #FEF3E2; color: #B26A00; }
.badge-low { background: #FDEBEC; color: #C0392B; }
.mini-stat { display: inline-block; margin-right: 34px; margin-bottom: 16px; vertical-align: top; }
.mini-stat .v { font-size: 20px; font-weight: 700; color: #111827; }
.mini-stat .l { font-size: 12px; color: #6B7280; }
.digit-box { text-align: center; margin-top: 6px; }
.digit-box .n { color: #9CA3AF; font-size: 11.5px; }
.digit-box .d { color: #5B49C2; font-size: 30px; font-weight: 700; line-height: 1.2; }
.digit-box .c { color: #374151; font-size: 12.5px; }

/* ---------- Widgets ---------- */
.stButton > button { border-radius: 10px; font-weight: 600; padding: 0.55rem 1.1rem; border: 1px solid #D9DCE8; }
.stButton > button[kind="primary"], .stButton > button[data-testid="baseButton-primary"] {
    background: #6D5BD0; border-color: #6D5BD0; color: #FFFFFF;
}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="baseButton-primary"]:hover { background: #5B49C2; border-color: #5B49C2; }
.stDownloadButton > button { border-radius: 10px; font-weight: 600; border: 1px solid #D9DCE8; }
[data-testid="stFileUploaderDropzone"] { background: #F8F7FF; border: 1.5px dashed #C4BDF5; border-radius: 12px; }
[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stImage"] img { border-radius: 8px; }
[data-testid="stDataFrame"] { border: 1px solid #E6E8F0; border-radius: 12px; overflow: hidden; }
iframe[title="streamlit_drawable_canvas.st_canvas"] { display: block; margin: 0 auto; width: 322px !important; max-width: 100%; border: 1px solid #D9DCE8; border-radius: 12px; }
[data-testid="stExpander"] { background: #FFFFFF; border: 1px solid #E6E8F0; border-radius: 12px; }
</style>
"""


def html(text):
    """Render HTML. Lines are joined so Markdown never treats indented HTML as code."""
    st.markdown(" ".join(line.strip() for line in text.splitlines()), unsafe_allow_html=True)


def card():
    """A white rounded card. Use it as:  with card(): ..."""
    box = st.container()
    with box:
        st.markdown('<span class="dv-card-marker"></span>', unsafe_allow_html=True)
    return box


def page_header(title, subtitle):
    html(f'<div class="page-title">{title}</div><div class="page-sub">{subtitle}</div>')


def card_title(title, subtitle=""):
    if subtitle:
        html(f'<div class="card-title">{title}</div><div class="card-sub">{subtitle}</div>')
    else:
        html(f'<div class="card-title card-title-solo">{title}</div>')


def empty_state(message):
    html(f'<div class="empty">{message}</div>')


# ---------------------------------------------------------------------------
# Session state and history
# ---------------------------------------------------------------------------
def init_state():
    st.session_state.setdefault("page", "Dashboard")
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("canvas_n", 0)
    st.session_state.setdefault("draw_result", None)


def go_to(page):
    st.session_state.page = page


def add_history(kind, value, confidence):
    st.session_state.history.append({
        "Type": kind,
        "Result": str(value),
        "Confidence": round(float(confidence), 2),
        "Date & Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })


def log_once(state_key, file_id, kind, value, confidence):
    """Add a history entry only once per uploaded file (Streamlit reruns the script often)."""
    if st.session_state.get(state_key) != file_id:
        add_history(kind, value, confidence)
        st.session_state[state_key] = file_id


def clear_history():
    st.session_state.history = []


def history_stats():
    history = st.session_state.history
    total = len(history)
    average = sum(item["Confidence"] for item in history) / total if total else 0.0
    return {
        "total": total,
        "single": sum(1 for item in history if item["Type"] == TYPE_SINGLE),
        "sequence": sum(1 for item in history if item["Type"] == TYPE_SEQUENCE),
        "drawing": sum(1 for item in history if item["Type"] == TYPE_DRAWING),
        "average": average,
    }


# ---------------------------------------------------------------------------
# Reusable display helpers
# ---------------------------------------------------------------------------
def confidence_level(confidence):
    if confidence >= HIGH_CONFIDENCE:
        return "High confidence", "ok"
    if confidence >= LOW_CONFIDENCE:
        return "Moderate confidence", "mid"
    return "Low confidence", "low"


def result_card(label, value, confidence, sequence=False):
    """Large predicted value with the real model confidence."""
    text, level = confidence_level(confidence)
    css = "result-seq" if sequence else "result-digit"
    html(f"""
        <div class="result-label">{label}</div>
        <div class="{css}">{value}</div>
        <div class="conf-row"><span>Model confidence</span><b>{confidence:.2f}%</b></div>
        <div class="conf-track"><div class="conf-fill" style="width:{confidence:.2f}%"></div></div>
        <span class="badge badge-{level}">{text}</span>
    """)


def probability_chart(probabilities, predicted):
    """Bar chart of the 10 softmax probabilities; the predicted digit is highlighted."""
    data = pd.DataFrame({
        "Digit": list(range(10)),
        "Probability": [float(p) * 100 for p in probabilities],
        "Selected": [i == predicted for i in range(10)],
    })
    spec = {
        "mark": {"type": "bar", "cornerRadiusTopLeft": 4, "cornerRadiusTopRight": 4},
        "encoding": {
            "x": {"field": "Digit", "type": "ordinal", "axis": {"labelAngle": 0, "title": "Digit"}},
            "y": {"field": "Probability", "type": "quantitative",
                  "scale": {"domain": [0, 100]}, "axis": {"title": "Probability (%)"}},
            "color": {"condition": {"test": "datum.Selected", "value": "#6D5BD0"}, "value": "#CBD2E1"},
            "tooltip": [
                {"field": "Digit", "type": "ordinal"},
                {"field": "Probability", "type": "quantitative", "format": ".2f", "title": "Probability (%)"},
            ],
        },
        "height": 250,
        "config": {
            "background": "transparent",
            "view": {"stroke": None},
            "axis": {"gridColor": "#EEF0F6", "domainColor": "#E3E6EF", "tickColor": "#E3E6EF",
                     "labelColor": "#6B7280", "titleColor": "#6B7280", "labelFontSize": 12},
        },
    }
    st.vega_lite_chart(data, spec, use_container_width=True)


def enlarge(image, size=140):
    """Enlarge a small image without blurring so the 28x28 pixels stay visible."""
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_NEAREST)


def pipeline_images(gray, mask, model_input):
    """Show the three preprocessing stages side by side."""
    first, second, third = st.columns(3)
    first.image(cv2.resize(gray, (140, 140), interpolation=cv2.INTER_AREA), caption="1. Grayscale")
    second.image(cv2.resize(mask, (140, 140), interpolation=cv2.INTER_AREA), caption="2. Threshold (digit white)")
    third.image(enlarge((model_input * 255).astype("uint8")), caption="3. Model input 28×28")


def square_tile(crop, size=96):
    """Place a digit crop in the middle of a square tile so every crop looks the same size."""
    height, width = crop.shape[:2]
    side = int(max(height, width) * 1.3)
    background = [int(v) for v in np.median(np.concatenate([crop[0], crop[-1]]), axis=0)]
    top, left = (side - height) // 2, (side - width) // 2
    tile = cv2.copyMakeBorder(crop, top, side - height - top, left, side - width - left,
                              cv2.BORDER_CONSTANT, value=background)
    return cv2.resize(tile, (size, size), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar_menu():
    with st.sidebar:
        html("""
            <div class="brand"><div class="brand-logo">DV</div>
            <div><div class="brand-name">DigitVision</div>
            <div class="brand-tag">Handwritten Digit Recognition</div></div></div>
            <div class="nav-label">MENU</div>
        """)
        for name, icon in PAGES:
            is_active = st.session_state.page == name
            st.button(f":material/{icon}: {name}", key=f"nav_{name}", use_container_width=True,
                      type="primary" if is_active else "secondary", on_click=go_to, args=(name,))


def render_sidebar_footer(model):
    with st.sidebar:
        count = len(st.session_state.history)
        html(f"""
            <div class="side-note">
            <div><span class="side-dot"></span><b>Model ready</b></div>
            <div>ANN · {model.count_params():,} parameters</div>
            <div>Predictions this session: <b>{count}</b></div>
            </div>
        """)


# ---------------------------------------------------------------------------
# Page: Dashboard
# ---------------------------------------------------------------------------
def page_dashboard():
    stats = history_stats()

    html("""
        <div class="hero">
        <div class="hero-eyebrow">Industrial Internship Project</div>
        <div class="hero-title">Welcome to DigitVision</div>
        <p class="hero-text">DigitVision recognizes handwritten digits using an Artificial Neural Network trained on the
        MNIST dataset. Upload a single digit, read a whole number from an image, or simply draw a digit
        and see the prediction together with the real confidence of the model.</p>
        <span class="chip">ANN model</span><span class="chip">28×28 input</span>
        <span class="chip">OpenCV segmentation</span><span class="chip">Streamlit</span>
        </div>
    """)

    # Statistics
    cards = [
        ("Total predictions", stats["total"], "#6D5BD0", f"Average confidence {stats['average']:.1f}%" if stats["total"] else "No predictions yet"),
        ("Single digit", stats["single"], "#3B82F6", "Uploaded images"),
        ("Sequence", stats["sequence"], "#8B7CF6", "Multi-digit numbers"),
        ("Drawn digits", stats["drawing"], "#10B981", "Canvas drawings"),
    ]
    for column, (label, value, colour, sub) in zip(st.columns(4, gap="medium"), cards):
        with column:
            html(f"""
                <div class="stat"><div class="stat-bar" style="background:{colour}"></div>
                <div class="stat-label">{label}</div><div class="stat-value">{value}</div>
                <div class="stat-sub">{sub}</div></div>
            """)

    # Feature cards
    html('<div class="section-heading">Recognition modes</div>')
    features = [
        ("image", "Single Digit Recognition",
         "Upload a PNG or JPG of one handwritten digit and get the predicted digit, confidence and class probabilities.",
         "Single Digit Recognition"),
        ("columns", "Sequence Recognition",
         "Upload an image of a number such as 202612. Digits are separated with OpenCV and read one by one.",
         "Sequence Recognition"),
        ("pen", "Draw & Recognize",
         "Draw one digit with your mouse or touchpad and recognize it instantly on the canvas.",
         "Draw & Recognize"),
    ]
    for column, (icon, title, text, target) in zip(st.columns(3, gap="medium"), features):
        with column:
            with card():
                html(f"""
                    <div class="feature-icon"><svg viewBox="0 0 24 24">{ICONS[icon]}</svg></div>
                    <div class="feature-title">{title}</div><div class="feature-text">{text}</div>
                """)
                st.button("Open", key=f"open_{target}", on_click=go_to, args=(target,), use_container_width=True)

    # Recent activity and workflow
    html('<div class="section-heading">Activity and workflow</div>')
    left, right = st.columns([1.25, 1], gap="medium")

    with left:
        with card():
            card_title("Recent prediction activity", "The latest results from this session")
            recent = list(reversed(st.session_state.history))[:6]
            if not recent:
                empty_state("No predictions yet.<br>Open a recognition mode to get started.")
            for item in recent:
                pill = {TYPE_SINGLE: "single", TYPE_SEQUENCE: "sequence", TYPE_DRAWING: "drawing"}[item["Type"]]
                html(f"""
                    <div class="activity-row"><span class="pill pill-{pill}">{item['Type']}</span>
                    <span class="activity-result">{item['Result']}</span>
                    <span class="activity-meta">{item['Confidence']:.1f}%<br>{item['Date & Time'][11:]}</span></div>
                """)

    with right:
        with card():
            card_title("How recognition works", "From image to predicted digit")
            steps = [
                ("Input", "Upload an image or draw on the canvas."),
                ("Grayscale and threshold", "The image is converted to grayscale and inverted so the digit is white."),
                ("Segmentation", "For numbers, OpenCV contours split the image into single digits."),
                ("Resize and normalize", "Each digit is fitted into 28×28 pixels with values from 0 to 1."),
                ("ANN prediction", "The neural network returns 10 probabilities (softmax)."),
                ("Result", "The highest probability is the predicted digit and its confidence."),
            ]
            for number, (title, text) in enumerate(steps, start=1):
                html(f"""
                    <div class="step"><div class="step-num">{number}</div>
                    <div><div class="step-title">{title}</div><div class="step-text">{text}</div></div></div>
                """)


# ---------------------------------------------------------------------------
# Page: Single digit recognition
# ---------------------------------------------------------------------------
def page_single(model):
    page_header("Single Digit Recognition", "Upload an image of one handwritten digit and let the ANN predict it.")

    left, right = st.columns(2, gap="large")
    rgb = None

    with left:
        with card():
            card_title("Upload image", "PNG, JPG or JPEG")
            uploaded = st.file_uploader("Image", type=["png", "jpg", "jpeg"], key="single_upload",
                                        label_visibility="collapsed")
            if uploaded is not None:
                try:
                    rgb = load_image(uploaded)
                    st.image(rgb, caption="Uploaded image", width=300)
                except ValueError as error:
                    st.error(str(error))
            else:
                st.caption("Best results: one dark digit on a light background, cropped close to the digit.")

    result = gray = mask = model_input = None
    with right:
        with card():
            card_title("Prediction")
            if rgb is None:
                empty_state("Upload an image to see the prediction.")
            else:
                gray = to_gray(rgb)
                try:
                    mask, model_input = preprocess_gray(gray)
                except ValueError:
                    st.warning("No digit could be detected. Please upload a clearer image of a single digit.")
                else:
                    result = predict_digit(model, model_input)
                    result_card("Predicted digit", result["digit"], result["confidence"])
                    log_once("last_single_id", uploaded.file_id, TYPE_SINGLE, result["digit"], result["confidence"])
                    if result["confidence"] < LOW_CONFIDENCE:
                        st.warning("The model is not confident. Try a clearer or better cropped image.")

    if result is not None:
        chart_col, steps_col = st.columns(2, gap="large")
        with chart_col:
            with card():
                card_title("Class probabilities", "Output of the ANN for digits 0 to 9")
                probability_chart(result["probabilities"], result["digit"])
        with steps_col:
            with card():
                card_title("Preprocessing", "What the model actually receives")
                pipeline_images(gray, mask, model_input)


# ---------------------------------------------------------------------------
# Page: Sequence recognition
# ---------------------------------------------------------------------------
def page_sequence(model):
    page_header("Sequence Recognition", "Upload an image containing a number. Digits are separated and read one by one.")

    with card():
        card_title("Upload image", "A single line of digits, for example 12345 or 202612")
        uploaded = st.file_uploader("Image", type=["png", "jpg", "jpeg"], key="sequence_upload",
                                    label_visibility="collapsed")
        if uploaded is None:
            st.caption("Best results: dark digits on a light background with small gaps between the digits.")

    if uploaded is None:
        return

    try:
        rgb = load_image(uploaded)
    except ValueError as error:
        st.error(str(error))
        return

    segmentation = segment_digits(rgb)

    left, right = st.columns(2, gap="large")
    with left:
        with card():
            card_title("Original image", "As uploaded")
            st.image(rgb, use_column_width=True)
    with right:
        with card():
            card_title("Detected digits", "Numbered from left to right")
            st.image(segmentation["annotated"], use_column_width=True)

    if not segmentation["masks"]:
        for message in segmentation["warnings"]:
            st.warning(message)
        return

    # Predict all digits with one model call
    model_inputs = [mask_to_model_input(mask) for mask in segmentation["masks"]]
    results = predict_digits(model, model_inputs)
    # Digits from the same blue box stay together: 5 | 9 | 14
    groups = {}
    for group, r in zip(segmentation["groups"], results):
        groups[group] = groups.get(group, "") + str(r["digit"])
    sequence = " | ".join(groups.values())
    confidences = [r["confidence"] for r in results]
    average = sum(confidences) / len(confidences)
    log_once("last_sequence_id", uploaded.file_id, TYPE_SEQUENCE, sequence, average)

    # Warnings
    for message in segmentation["warnings"]:
        st.warning(message)
    weak = [str(i + 1) for i, c in enumerate(confidences) if c < LOW_CONFIDENCE]
    if weak:
        st.warning("Low confidence for digit " + ", ".join(weak) + ". Please check these predictions.")

    with card():
        result_card("Recognized sequence", sequence, average, sequence=True)
        html(f"""
            <div style="margin-top:18px">
            <div class="mini-stat"><div class="v">{len(results)}</div><div class="l">Digits found</div></div>
            <div class="mini-stat"><div class="v">{average:.2f}%</div><div class="l">Average confidence</div></div>
            <div class="mini-stat"><div class="v">{min(confidences):.2f}%</div><div class="l">Lowest confidence</div></div>
            </div>
        """)

    # Individual digits
    with card():
        card_title("Individual predictions", "Each separated digit with its own confidence")
        per_row = 6
        for start in range(0, len(results), per_row):
            columns = st.columns(per_row)
            for offset, column in enumerate(columns):
                index = start + offset
                if index >= len(results):
                    break
                with column:
                    st.image(square_tile(segmentation["crops"][index]), use_column_width=True)
                    html(f"""
                        <div class="digit-box"><div class="n">Digit {index + 1}</div>
                        <div class="d">{results[index]['digit']}</div>
                        <div class="c">{results[index]['confidence']:.2f}%</div></div>
                    """)

    with st.expander("View the 28×28 model inputs"):
        columns = st.columns(per_row)
        for index, model_input in enumerate(model_inputs):
            columns[index % per_row].image(enlarge((model_input * 255).astype("uint8"), 112),
                                           caption=f"Digit {index + 1}")


# ---------------------------------------------------------------------------
# Page: Draw & Recognize
# ---------------------------------------------------------------------------
def clear_canvas():
    st.session_state.canvas_n += 1          # a new key gives a fresh, empty canvas
    st.session_state.draw_result = None


def page_draw(model):
    page_header("Draw & Recognize", "Draw one digit with your mouse or touchpad and press Recognize.")

    left, right = st.columns(2, gap="large")

    with left:
        with card():
            card_title("Drawing canvas", "Draw a single large digit in the middle")
            brush = st.slider("Brush size", 10, 30, 18, key="brush_size")
            canvas = st_canvas(
                fill_color="rgba(0, 0, 0, 0)",
                stroke_width=brush,
                stroke_color="#000000",
                background_color="#FFFFFF",
                height=320,
                width=320,
                drawing_mode="freedraw",
                display_toolbar=False,
                key=f"canvas_{st.session_state.canvas_n}",
            )
            recognize_col, clear_col = st.columns(2)
            recognize = recognize_col.button("Recognize", type="primary", use_container_width=True)
            clear_col.button("Clear", use_container_width=True, on_click=clear_canvas)
            st.caption("This mode recognizes one digit at a time. To read several digits, "
                       "use Sequence Recognition with an uploaded image.")

    drawing = canvas.image_data
    drawing_id = hashlib.md5(drawing.tobytes()).hexdigest() if drawing is not None else None

    if recognize:
        gray = canvas_to_gray(drawing) if drawing is not None else None
        try:
            if gray is None:
                raise ValueError("empty canvas")
            mask, model_input = preprocess_gray(gray)
        except ValueError:
            st.session_state.draw_result = {"status": "empty"}
        else:
            result = predict_digit(model, model_input)
            add_history(TYPE_DRAWING, result["digit"], result["confidence"])
            st.session_state.draw_result = {"status": "ok", "result": result,
                                            "model_input": model_input, "drawing_id": drawing_id}

    with right:
        with card():
            card_title("Prediction")
            saved = st.session_state.draw_result
            if saved is None:
                empty_state("Draw a digit on the canvas,<br>then press Recognize.")
            elif saved["status"] == "empty":
                st.warning("The canvas is empty. Please draw a digit first.")
            elif saved["drawing_id"] != drawing_id:
                empty_state("The drawing has changed.<br>Press Recognize to update the prediction.")
            else:
                result = saved["result"]
                result_card("Predicted digit", result["digit"], result["confidence"])
                if result["confidence"] < LOW_CONFIDENCE:
                    st.warning("The model is not confident. Try drawing the digit larger and clearer.")

        if saved is not None and saved["status"] == "ok" and saved["drawing_id"] == drawing_id:
            with card():
                card_title("Class probabilities")
                probability_chart(saved["result"]["probabilities"], saved["result"]["digit"])


# ---------------------------------------------------------------------------
# Page: Prediction history
# ---------------------------------------------------------------------------
def page_history():
    page_header("Prediction History", "All predictions made in this session. History is cleared when the page is refreshed.")

    history = st.session_state.history
    with card():
        if not history:
            empty_state("No predictions yet.<br>Results will appear here after you use a recognition mode.")
        else:
            stats = history_stats()
            html(f"""
                <div class="mini-stat"><div class="v">{stats['total']}</div><div class="l">Total</div></div>
                <div class="mini-stat"><div class="v">{stats['single']}</div><div class="l">Single digit</div></div>
                <div class="mini-stat"><div class="v">{stats['sequence']}</div><div class="l">Sequence</div></div>
                <div class="mini-stat"><div class="v">{stats['drawing']}</div><div class="l">Drawn</div></div>
                <div class="mini-stat"><div class="v">{stats['average']:.1f}%</div><div class="l">Average confidence</div></div>
            """)
            table = pd.DataFrame(list(reversed(history)))
            table.insert(0, "#", range(len(table), 0, -1))
            st.dataframe(
                table, use_container_width=True, hide_index=True,
                column_config={"#": st.column_config.NumberColumn("#", width="small"),
                               "Confidence": st.column_config.NumberColumn("Confidence", format="%.2f%%")},
            )
            download_col, clear_col, _ = st.columns([1, 1, 2])
            download_col.download_button("Download CSV", table.to_csv(index=False), "digitvision_history.csv",
                                         "text/csv", use_container_width=True)
            clear_col.button("Clear history", on_click=clear_history, use_container_width=True)


# ---------------------------------------------------------------------------
# Page: About
# ---------------------------------------------------------------------------
def page_about(model):
    page_header("About Project", "DigitVision - Handwritten Digit Recognition System")

    left, right = st.columns([1.2, 1], gap="large")
    with left:
        with card():
            card_title("Project overview")
            st.markdown(
                "DigitVision is a handwritten digit recognition application built for an industrial internship. "
                "It reuses a trained Artificial Neural Network (ANN) and adds image preprocessing, OpenCV digit "
                "segmentation, an interactive drawing canvas and a session history inside a Streamlit interface."
            )
            st.markdown("**Recognition modes**")
            st.markdown(
                "- **Single digit:** one uploaded image, one prediction with probabilities.\n"
                "- **Sequence:** contours separate the digits, the ANN predicts each one, and the results are joined.\n"
                "- **Draw & Recognize:** one digit drawn on a canvas."
            )
        with card():
            card_title("Known limitations")
            st.markdown(
                "- The ANN was trained on MNIST, so it works best on clear, single-stroke, handwritten-style digits.\n"
                "- Sequence mode expects one line of digits with small gaps. Digits that touch each other may be merged.\n"
                "- Photos with strong shadows, ruled paper or a busy background can reduce accuracy.\n"
                "- The drawing canvas recognizes one digit at a time.\n"
                "- History is stored in the browser session only (no database)."
            )

    with right:
        with card():
            card_title("Model details", "ann_model.keras (original model, not retrained)")
            rows = []
            for layer in model.layers:
                activation = getattr(getattr(layer, "activation", None), "__name__", "-")
                rows.append({"Layer": layer.__class__.__name__, "Activation": activation,
                             "Parameters": layer.count_params()})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.markdown(f"Input: **28 × 28** grayscale, values 0 to 1  \nOutput: **10** classes (digits 0 to 9)  \n"
                        f"Total parameters: **{model.count_params():,}**")
        with card():
            card_title("Technology")
            st.markdown("Python · Streamlit · TensorFlow/Keras · OpenCV · NumPy · Pillow · Pandas · "
                        "Streamlit Drawable Canvas")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    init_state()
    st.markdown(CSS, unsafe_allow_html=True)
    render_sidebar_menu()

    try:
        model = load_model()
    except Exception as error:
        st.error(f"The model could not be loaded: {error}")
        st.stop()

    page = st.session_state.page
    if page == "Dashboard":
        page_dashboard()
    elif page == "Single Digit Recognition":
        page_single(model)
    elif page == "Sequence Recognition":
        page_sequence(model)
    elif page == "Draw & Recognize":
        page_draw(model)
    elif page == "Prediction History":
        page_history()
    else:
        page_about(model)

    render_sidebar_footer(model)


main()
