"""
Streamlit demo: upload a dermoscopic image -> real model inference, probabilities,
research-prototype risk score and Grad-CAM explanation.

Run from the project root:
    streamlit run app/streamlit_app.py

The app only uses trained checkpoints in models/ (<model>_best.pth). Nothing is hard-coded:
if no checkpoint exists it tells you how to train one.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402

import config  # noqa: E402
from src.gradcam import side_by_side_figure  # noqa: E402
from src.predict import analyze_image, available_models, load_for_inference  # noqa: E402
from src.risk_scoring import (BAND_LOW_MAX, BAND_MODERATE_MAX, DISCLAIMER,  # noqa: E402
                              MEL_SAFEGUARD_PROB, RISK_WEIGHTS)

st.set_page_config(page_title="Skin Lesion Analysis (Research Prototype)", page_icon="🩺",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg,#0f3d5e,#1f7a8c); color:white; padding:2rem 2.2rem;
       border-radius:16px; margin-bottom:1.2rem;}
.hero h1 {color:white; margin:0 0 .4rem 0; font-size:2rem;}
.hero p {color:#e6f2f5; margin:0; font-size:1.05rem;}
.card {background:#ffffff; border:1px solid #e3e8ee; border-radius:14px; padding:1.1rem 1.3rem;
       box-shadow:0 1px 3px rgba(0,0,0,.05); color:#1b2733;}
.card h4 {margin:0 0 .3rem 0; color:#4a5b6b; font-size:.85rem; text-transform:uppercase; letter-spacing:.05em;}
.card .big {font-size:1.6rem; font-weight:700; color:#0f3d5e;}
.badge {display:inline-block; padding:.35rem .9rem; border-radius:999px; font-weight:700; color:white; font-size:1.05rem;}
.b-Low {background:#2e9e5b;} .b-Moderate {background:#e08a00;} .b-High {background:#d33a3a;}
.disclaimer {background:#fff4e5; border-left:6px solid #e08a00; padding:.9rem 1.1rem; border-radius:8px; color:#5b3a00;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model ...")
def get_model(name: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_for_inference(name, device)
    return model, meta, device


def disclaimer_box():
    st.markdown(f'<div class="disclaimer"><b>⚠ Medical disclaimer.</b> {DISCLAIMER}</div>',
                unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_home():
    st.markdown("""<div class="hero"><h1>Skin Lesion Classification &amp; Risk Scoring</h1>
    <p>Explainable deep learning on dermoscopic images (HAM10000) &mdash; B.Tech CSE (AI/ML) project</p></div>""",
                unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="card"><h4>1 · Classify</h4>7 lesion categories using EfficientNet-B0, '
                'ResNet50 or a custom CNN.</div>', unsafe_allow_html=True)
    c2.markdown('<div class="card"><h4>2 · Score</h4>Transparent, research-prototype risk score built '
                'from class probabilities.</div>', unsafe_allow_html=True)
    c3.markdown('<div class="card"><h4>3 · Explain</h4>Grad-CAM heat-maps show which image regions '
                'drove the prediction.</div>', unsafe_allow_html=True)
    st.write("")
    models_found = available_models()
    if models_found:
        st.success(f"Trained models available: {', '.join(models_found)}. Open **Analyze Image** in the sidebar.")
    else:
        st.info("No trained model found in `models/`. Train one with "
                "`python -m src.train --model efficientnet_b0`, then reload this page.")
    disclaimer_box()


def page_project_info():
    st.header("Project information")
    st.markdown("""
**Problem.** Skin cancer is common and early detection matters. Dermoscopic images are
difficult to interpret and classifiers are usually black boxes with no notion of risk.

**Approach.** Three CNNs (custom CNN, ResNet50, EfficientNet-B0) are trained on HAM10000 with a
*lesion-level, leakage-free* data split, class-imbalance handling and augmentation. Each prediction
is accompanied by a transparent prototype risk score and a Grad-CAM explanation.
""")
    st.subheader("Dataset: HAM10000 (Tschandl et al., 2018)")
    names = config.CLASS_FULL_NAMES
    df = pd.DataFrame({"Code": config.CLASSES, "Category": [names[c] for c in config.CLASSES],
                       "Images (documented)": [config.DOCUMENTED_COUNTS[c] for c in config.CLASSES],
                       "Risk weight w": [RISK_WEIGHTS[c] for c in config.CLASSES]})
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.subheader("Risk score")
    st.latex(r"R = 100 \sum_{c} w_c \, p_c")
    st.markdown(f"Bands: **Low** R < {BAND_LOW_MAX:.0f} · **Moderate** {BAND_LOW_MAX:.0f}–{BAND_MODERATE_MAX:.0f} · "
                f"**High** R ≥ {BAND_MODERATE_MAX:.0f}. Melanoma safeguard: if p(mel) ≥ {MEL_SAFEGUARD_PROB:.2f} the band is "
                "raised to at least Moderate. Weights are author-defined and **not clinically validated**.")
    st.markdown("""
| Quantity | Meaning |
|---|---|
| Model confidence | Softmax probability of the top class (about the *label*, may be over-confident) |
| Prototype risk score | Weighted sum of class probabilities (a research construct) |
| Clinical risk | Determined only by a clinician (not estimated here) |
""")


def page_analyze():
    st.header("Analyze a dermoscopic image")
    disclaimer_box()
    st.write("")
    models_found = available_models()
    if not models_found:
        st.error("No trained checkpoint found in `models/`. Train a model first:\n\n"
                 "`python -m src.train --model efficientnet_b0`")
        return

    left, right = st.columns([1, 1])
    with left:
        model_name = st.selectbox("Model", models_found,
                                  index=models_found.index("efficientnet_b0") if "efficientnet_b0" in models_found else 0)
        up = st.file_uploader("Upload a dermoscopic image (JPG, JPEG or PNG)", type=["jpg", "jpeg", "png"])
        image = None
        if up is not None:
            try:
                image = Image.open(up).convert("RGB")
            except (UnidentifiedImageError, OSError):
                st.error("Could not read this file as an image.")
            if image is not None:
                st.image(image, caption=f"Uploaded image ({image.width}×{image.height})", use_container_width=True)
                if min(image.size) < 100:
                    st.warning("Very small image; results may be unreliable.")
        go = st.button("Predict", type="primary", disabled=image is None)

    if go and image is not None:
        model, meta, device = get_model(model_name)
        with st.spinner("Running inference and Grad-CAM ..."):
            st.session_state["result"] = (analyze_image(image, model, model_name, device,
                                                        meta.get("img_size", config.IMG_SIZE)), model_name)

    with right:
        if "result" not in st.session_state:
            st.info("Upload an image and press **Predict**.")
            return
        res, used = st.session_state["result"]
        r = res["risk"]
        st.caption(f"Model used: {used}")
        c1, c2 = st.columns(2)
        c1.markdown(f'<div class="card"><h4>Predicted category</h4><div class="big">{r["predicted_class"]}</div>'
                    f'{r["predicted_name"]}</div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="card"><h4>Model confidence</h4><div class="big">{r["confidence"]*100:.1f}%</div>'
                    f'softmax probability of top class</div>', unsafe_allow_html=True)
        st.write("")
        st.markdown(f'<div class="card"><h4>Prototype risk score (not a diagnosis)</h4>'
                    f'<span class="badge b-{r["risk_band"]}">{r["risk_band"]} risk</span> '
                    f'&nbsp; <span class="big">{r["risk_score"]:.1f} / 100</span></div>', unsafe_allow_html=True)
        if r["low_confidence"]:
            st.warning("Low model confidence: treat this output as unreliable.")
        st.progress(min(int(r["risk_score"]), 100))

    st.subheader("Class probability distribution")
    prob_df = pd.DataFrame({"class": list(res["probs"].keys()), "probability": list(res["probs"].values())})
    prob_df["name"] = prob_df["class"].map(config.CLASS_FULL_NAMES)
    prob_df = prob_df.sort_values("probability", ascending=False)
    cc1, cc2 = st.columns([3, 2])
    with cc1:
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        ax.barh(prob_df["class"][::-1], prob_df["probability"][::-1], color="#1f7a8c")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Probability")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)
    with cc2:
        st.dataframe(prob_df.assign(probability=prob_df["probability"].map(lambda v: f"{v*100:.2f}%"))
                     [["class", "name", "probability"]], hide_index=True, use_container_width=True)

    st.subheader("Risk explanation")
    st.write(r["explanation"])
    contrib = pd.DataFrame({"class": list(r["contributions"].keys()),
                            "points": [round(v, 2) for v in r["contributions"].values()],
                            "weight": [RISK_WEIGHTS[c] for c in r["contributions"]]}).sort_values("points", ascending=False)
    with st.expander("Per-class contribution to the risk score"):
        st.dataframe(contrib, hide_index=True, use_container_width=True)

    st.subheader("Grad-CAM explanation")
    fig = side_by_side_figure(res["rgb"], res["cam"], f"Explaining class: {res['cam_class']}")
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Warm regions contributed most to the explained class. Grad-CAM shows where the model "
               "looked; it does not prove the reasoning is clinically valid.")
    disclaimer_box()


def page_model_info():
    st.header("Model information")
    st.markdown("""
| Model | Type | Notes |
|---|---|---|
| Custom CNN | 4 conv blocks (32→256 ch), BN, ReLU, GAP | Trained from scratch; baseline |
| ResNet50 | 50-layer residual network | ImageNet-pretrained, 2-stage fine-tuning |
| EfficientNet-B0 | Compound-scaled MBConv + SE | ImageNet-pretrained, 2-stage fine-tuning |
""")
    st.markdown(f"**Input:** {config.IMG_SIZE}×{config.IMG_SIZE} RGB, ImageNet normalisation · **Loss:** class-weighted "
                f"cross-entropy · **Optimiser:** AdamW · **Scheduler:** ReduceLROnPlateau · **Early stopping** on val macro-F1.")
    comp = config.RESULTS_DIR / "model_comparison.csv"
    if comp.exists():
        st.subheader("Test-set comparison (from your own experiments)")
        st.dataframe(pd.read_csv(comp), hide_index=True, use_container_width=True)
        img = config.RESULTS_DIR / "confusion_matrix.png"
        if img.exists():
            st.image(str(img), caption="Confusion matrix of the best model (test set)", use_container_width=True)
    else:
        st.info("No results yet. Run `python -m src.evaluate --model all` to populate this section.")
    for name in config.MODEL_NAMES:
        h = config.RESULTS_DIR / name / "history.json"
        if h.exists():
            d = json.loads(h.read_text())
            st.caption(f"{name}: best epoch {d['best_epoch']}, best val macro-F1 {d['best_val_macro_f1']:.4f}, "
                       f"{d['params']['total']/1e6:.2f} M parameters.")


def page_disclaimer():
    st.header("Medical disclaimer & limitations")
    disclaimer_box()
    st.markdown("""
- Trained on HAM10000 only: dermoscopic images, mainly light skin, from specific clinics. Performance on other
  populations, devices or on smartphone photos is unknown and probably worse.
- Softmax confidence is not a calibrated probability; the risk score is a research construct with author-chosen weights.
- HAM10000 has repeated images of the same lesion and about half of the labels are histopathology-confirmed; the
  rest rely on follow-up, expert consensus or confocal microscopy.
- No clinical context (age, history, lesion evolution) is used.
- Grad-CAM is a coarse visual aid, not proof of correct reasoning.
""")


PAGES = {"Home": page_home, "Project Info": page_project_info, "Analyze Image": page_analyze,
         "Model Info": page_model_info, "Disclaimer": page_disclaimer}

st.sidebar.title("🩺 Skin Lesion Analysis")
choice = st.sidebar.radio("Navigate", list(PAGES.keys()))
st.sidebar.markdown("---")
st.sidebar.caption("Research prototype · not for clinical use")
PAGES[choice]()
