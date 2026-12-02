"""
Generate the 10-slide presentation (with speaker notes).

    python research/make_ppt.py

Before training, result slides contain clearly marked TBD placeholders. After
`python -m src.evaluate --model all`, run this script again: slide 8 is filled from
results/model_comparison.csv and slide 9 uses any screenshots you save in results/screenshots/.
Edit the STUDENT block below first.
"""
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = Path(__file__).resolve().parent / "figures"
RES = ROOT / "results"
OUT = Path(__file__).resolve().parent / "Skin_Lesion_Presentation.pptx"

# ------------------------- EDIT THIS ------------------------------------------------
STUDENT = {"name": "[Your Name]", "roll": "[Roll No.]", "guide": "[Guide Name]",
           "dept": "Department of Computer Science and Engineering (AI & ML)",
           "univ": "[University Name]", "date": "[Date]"}
# -------------------------------------------------------------------------------------

NAVY, TEAL, LIGHT = RGBColor(0x0F, 0x3D, 0x5E), RGBColor(0x1F, 0x7A, 0x8C), RGBColor(0xE8, 0xF1, 0xF5)
ORANGE, RED, GREY, WHITE = RGBColor(0xE0, 0x8A, 0x00), RGBColor(0xC0, 0x28, 0x28), RGBColor(0x5B, 0x6B, 0x79), RGBColor(255, 255, 255)
FONT = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
counter = {"n": 0}


def rect(slide, x, y, w, h, fill, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
    s.shadow.inherit = False
    return s


def text(slide, x, y, w, h, content, size=18, bold=False, color=NAVY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    lines = content if isinstance(content, list) else [content]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run(); r.text = ln
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, FONT
    return tb


def bullets(slide, x, y, w, h, items, size=18, color=RGBColor(0x1B, 0x27, 0x33), gap=8):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        r = p.add_run(); r.text = "▪  " + it
        r.font.size, r.font.color.rgb, r.font.name = Pt(size), color, FONT
    return tb


def new_slide(title, notes):
    s = prs.slides.add_slide(BLANK)
    counter["n"] += 1
    rect(s, 0, 0, 13.333, 1.1, NAVY)
    rect(s, 0, 1.1, 13.333, 0.06, TEAL)
    text(s, 0.6, 0.18, 12, 0.8, title, size=30, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 12.2, 7.05, 1, 0.3, str(counter["n"]), size=11, color=GREY, align=PP_ALIGN.RIGHT)
    text(s, 0.6, 7.05, 9, 0.3, "Skin Lesion Classification & Risk Scoring | Research prototype - not a medical device", size=10, color=GREY)
    s.notes_slide.notes_text_frame.text = notes
    return s


def pic(slide, path, x, y, w=None, h=None):
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)


def card(slide, x, y, w, h, title, body, fill=LIGHT, tcolor=NAVY, size=15):
    rect(slide, x, y, w, h, fill)
    text(slide, x + 0.15, y + 0.08, w - 0.3, 0.4, title, size=16, bold=True, color=tcolor)
    text(slide, x + 0.15, y + 0.5, w - 0.3, h - 0.55, body, size=size, color=RGBColor(0x1B, 0x27, 0x33))


def placeholder(slide, x, y, w, h, msg):
    r = rect(slide, x, y, w, h, RGBColor(0xFD, 0xEC, 0xEC), RED)
    r.line.dash_style = 4
    text(slide, x + 0.1, y, w - 0.2, h, msg, size=14, bold=True, color=RED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


# ---------------------------------------------------------------- Slide 1
s = prs.slides.add_slide(BLANK); counter["n"] += 1
rect(s, 0, 0, 13.333, 7.5, NAVY); rect(s, 0, 4.9, 13.333, 0.07, TEAL)
text(s, 0.9, 1.1, 11.5, 2.4, ["Skin Lesion Classification and", "Risk Scoring Using Deep Learning",
                               "and Dermoscopic Images"], size=40, bold=True, color=WHITE)
text(s, 0.9, 3.7, 11.5, 0.8, "An explainable deep learning framework (HAM10000 | ResNet50 | EfficientNet-B0 | Grad-CAM)", size=20, color=RGBColor(0xBF, 0xDD, 0xE6))
text(s, 0.9, 5.2, 11.5, 1.8, [f"{STUDENT['name']}  |  {STUDENT['roll']}", STUDENT["dept"], f"{STUDENT['univ']}",
                               f"Guide: {STUDENT['guide']}  |  {STUDENT['date']}"], size=18, color=WHITE)
s.notes_slide.notes_text_frame.text = (
    "Good morning. My project is about classifying skin lesions from dermoscopic images using deep learning, "
    "giving a transparent risk score, and explaining each prediction with Grad-CAM. I will cover the problem, "
    "data, models, results and limitations. Please note this is a research prototype, not a diagnostic tool.")

# ---------------------------------------------------------------- Slide 2
s = new_slide("Introduction and Background",
    "Skin cancer is common and early detection improves outcomes. Dermoscopy helps, but interpretation needs experience. "
    "Deep CNNs have matched dermatologists on benchmark tasks, and public datasets like HAM10000 let us reproduce research. "
    "The three challenges on the right are what my project focuses on: leakage-free evaluation, explainability and a graded, "
    "transparent output. Mention the reference paper: it is a smart-bandage wound-care study, which motivates AI in wound/skin care "
    "but gives no standard ML evaluation, so it is an adjacent reference rather than a baseline.")
bullets(s, 0.6, 1.5, 6.2, 5, [
    "Skin cancer is among the most common cancers; early detection matters",
    "Dermoscopy improves accuracy but interpretation is expertise-dependent",
    "Deep CNNs reach dermatologist-level results on curated benchmarks",
    "Public data (HAM10000, ISIC) enable reproducible research",
    "Reference study: AI smart bandage for wound care (ICETM 2025) - sensor + AI, no standard ML metrics reported"], size=19)
card(s, 7.2, 1.6, 5.5, 1.5, "1 - Evaluation leakage", "Several images of one lesion can land in both train and test sets")
card(s, 7.2, 3.3, 5.5, 1.5, "2 - Opacity", "A bare label does not show what the network used")
card(s, 7.2, 5.0, 5.5, 1.5, "3 - No graded output", "Users must interpret a raw probability vector")

# ---------------------------------------------------------------- Slide 3
s = new_slide("Problem Statement and Research Gap",
    "Formally: given a dermoscopic image, predict one of seven classes, evaluate it without leakage, provide a graded risk summary and a visual explanation. "
    "The gaps: many studies do not say how duplicates were handled; explanations are often missing; risk is rarely separated from confidence; "
    "and application-oriented proposals, including the reference paper, often skip standard evaluation. My project addresses each of these.")
text(s, 0.6, 1.4, 12, 0.5, "Problem: classify a dermoscopic image into 7 lesion classes, grade its concern, and explain the prediction", size=19, bold=True)
tb = [("Research gap", "How this project responds"),
      ("G1  Duplicate lesions may leak across splits", "Lesion-level stratified split + automatic leakage assertion"),
      ("G2  Black-box predictions", "Grad-CAM heat-map overlays"),
      ("G3  No transparent graded output; confidence confused with risk", "Weighted risk score with explicit safeguards; confidence, risk score and clinical risk kept separate"),
      ("G4  Missing standard metrics / reproducibility", "Accuracy, macro-F1, sensitivity, specificity, ROC-AUC, seeds, scripts")]
t = s.shapes.add_table(5, 2, Inches(0.6), Inches(2.2), Inches(12.1), Inches(4.2)).table
t.columns[0].width, t.columns[1].width = Inches(5.6), Inches(6.5)
for i, (a, b) in enumerate(tb):
    for j, v in enumerate((a, b)):
        c = t.cell(i, j); c.text = v
        c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (LIGHT if i % 2 else WHITE)
        for p in c.text_frame.paragraphs:
            for r in p.runs:
                r.font.size, r.font.name, r.font.bold = Pt(16), FONT, i == 0
                r.font.color.rgb = WHITE if i == 0 else RGBColor(0x1B, 0x27, 0x33)

# ---------------------------------------------------------------- Slide 4
s = new_slide("Objectives and Proposed Solution",
    "Walk through the pipeline left to right: dataset, leakage-free split, preprocessing and augmentation, the CNN, then softmax probabilities. "
    "From the probabilities we compute a risk score and a Grad-CAM explanation. Finally, everything is wrapped in a Streamlit app that does real inference.")
bullets(s, 0.6, 1.4, 12, 1.9, [
    "Build a reproducible, leakage-free 7-class classifier and compare three CNNs fairly",
    "Provide a transparent, auditable risk score - clearly NOT a diagnosis",
    "Explain predictions with Grad-CAM; deliver an interactive Streamlit demo"], size=19)
pic(s, FIG / "fig_pipeline.png", 1.4, 3.1, w=10.5)

# ---------------------------------------------------------------- Slide 5
s = new_slide("Dataset and Data Preprocessing",
    "HAM10000 has 10,015 dermoscopic images in seven classes; counts are from the dataset paper. Notice the strong imbalance: nevi are about two thirds of the data. "
    "HAM10000 has no patient ID, only lesion ID, and one lesion can have several images, so I split by lesion, stratified by class, and the code asserts zero overlap. "
    "Augmentation is only applied to training data. Imbalance is handled with inverse-frequency class weights in the loss.")
pic(s, FIG / "fig_class_distribution.png", 0.5, 1.5, w=6.3)
bullets(s, 7.0, 1.5, 5.9, 5.3, [
    "HAM10000: 10,015 images, 7 classes, CC BY-NC 4.0",
    "Lesion-level, class-stratified split (~70/15/15), seed 42, zero-overlap assertion",
    "Resize 224x224, ImageNet normalisation",
    "Augmentation (train only): rotation, flips, crop/zoom, brightness and contrast jitter",
    "Imbalance: class-weighted cross-entropy  w = N / (K * n_c)"], size=17)

# ---------------------------------------------------------------- Slide 6
s = new_slide("System Architecture and Deep Learning Models",
    "I compare three networks. The custom CNN is a baseline trained from scratch. ResNet50 and EfficientNet-B0 are pretrained on ImageNet. "
    "Transfer learning is two-stage: first train only the new head with the backbone frozen, then unfreeze and fine-tune with a small learning rate. "
    "I use AdamW, a plateau scheduler, early stopping on validation macro-F1, and save the best checkpoint. I chose these models because ResNet50 is the standard strong baseline "
    "and EfficientNet-B0 is accurate with far fewer parameters, which suits limited compute.")
pic(s, FIG / "fig_models.png", 0.5, 1.4, w=8.3)
bullets(s, 9.0, 1.5, 4.0, 5.2, [
    "Same data, seed and protocol for all models",
    "Stage 1: frozen backbone, head only",
    "Stage 2: fine-tune all layers (lr 1e-4)",
    "AdamW + ReduceLROnPlateau",
    "Early stopping on val macro-F1",
    "Best checkpoint saved"], size=16)

# ---------------------------------------------------------------- Slide 7
s = new_slide("Risk Scoring and Explainable AI (Grad-CAM)",
    "The risk score is R equals 100 times the sum of weight times probability. The weights are mine, they are illustrative and not clinically validated. "
    "Bands are low, moderate, high. There is a melanoma safeguard and a low-confidence flag. Emphasise: model confidence, the prototype risk score, and actual clinical risk are three different things. "
    "Grad-CAM weights the last convolutional feature maps by the gradient of the class score and overlays the result, so we can see where the model looked - it does not prove the reasoning is clinically valid.")
text(s, 0.6, 1.35, 6, 0.4, "Prototype risk score", size=20, bold=True, color=TEAL)
text(s, 0.6, 1.8, 6, 0.6, "R = 100 · Σ w_c · p_c", size=26, bold=True)
pic(s, FIG / "fig_risk_weights.png", 0.6, 2.5, w=5.0)
bullets(s, 0.6, 5.2, 6, 1.8, ["Low < 25 | Moderate 25-50 | High ≥ 50",
                            "Melanoma safeguard: p(mel) ≥ 0.25 → at least Moderate",
                            "Not a diagnosis, not a probability of cancer"], size=15, gap=4)
text(s, 7.0, 1.35, 6, 0.4, "Grad-CAM explanation", size=20, bold=True, color=TEAL)
gc = sorted((RES / "gradcam_visualizations").rglob("*.png")) if (RES / "gradcam_visualizations").exists() else []
if gc:
    pic(s, gc[0], 6.9, 1.9, w=6.0)
else:
    placeholder(s, 7.0, 1.9, 5.8, 2.4, "TBD: insert a Grad-CAM example (python -m src.gradcam), then re-run make_ppt.py")
bullets(s, 7.0, 4.6, 5.9, 2.4, ["Heat-map = where the model looked", "Layer: last conv block (layer4 / features[-1])",
                                "Original | heat-map | overlay"], size=15, gap=4)

# ---------------------------------------------------------------- Slide 8
s = new_slide("Experimental Results and Model Comparison",
    "Present only the numbers from your own experiments. Point out the best model by macro-F1, and talk about melanoma sensitivity separately because missing a melanoma is the costliest error. "
    "Explain that accuracy is misleading here because nevi are about 67 percent of images. Mention the confusion matrix: which classes were confused. "
    "Be honest about single-seed variation and confidence intervals.")
comp = RES / "model_comparison.csv"
if comp.exists():
    d = pd.read_csv(comp)
    cols = ["Model", "Accuracy", "Macro F1", "Weighted F1", "Macro AUC", "Mel Sensitivity", "Mel Specificity"]
    d = d[cols]
    t = s.shapes.add_table(len(d) + 1, len(cols), Inches(0.6), Inches(1.5), Inches(12.1), Inches(0.5 * (len(d) + 1))).table
    for j, c in enumerate(cols):
        t.cell(0, j).text = c
    for i, row in enumerate(d.itertuples(index=False), 1):
        for j, v in enumerate(row):
            t.cell(i, j).text = f"{v:.3f}" if isinstance(v, float) else str(v)
    for i in range(len(d) + 1):
        for j in range(len(cols)):
            c = t.cell(i, j); c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (LIGHT if i % 2 else WHITE)
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size, r.font.name, r.font.bold = Pt(15), FONT, i == 0
                    r.font.color.rgb = WHITE if i == 0 else RGBColor(0x1B, 0x27, 0x33)
    cm = RES / "confusion_matrix.png"
    if cm.exists():
        pic(s, cm, 0.6, 3.5, h=3.4)
    roc = RES / "roc_curves.png"
    if roc.exists():
        pic(s, roc, 8.3, 3.4, h=3.5)
else:
    cols = ["Model", "Accuracy", "Macro F1", "Macro AUC", "Mel Sensitivity"]
    t = s.shapes.add_table(4, 5, Inches(0.6), Inches(1.6), Inches(12.1), Inches(2.4)).table
    for i in range(4):
        for j in range(5):
            c = t.cell(i, j)
            c.text = cols[j] if i == 0 else (["Custom CNN", "ResNet50", "EfficientNet-B0"][i - 1] if j == 0 else "TBD")
            c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else LIGHT
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size, r.font.name, r.font.bold = Pt(18), FONT, i == 0
                    r.font.color.rgb = WHITE if i == 0 else (RED if j else NAVY)
    placeholder(s, 0.6, 4.4, 12.1, 2.2, "No results yet. Train and evaluate (python -m src.evaluate --model all), then re-run research/make_ppt.py. "
                                       "Nothing on this slide is invented.")

# ---------------------------------------------------------------- Slide 9
s = new_slide("Streamlit Application: Screenshots and Output",
    "Do a live demo if possible: upload a dermoscopic image, press Predict, and show the predicted class, probability chart, risk badge with explanation, and Grad-CAM. "
    "State that the app loads the trained checkpoint and performs real inference; there are no hard-coded outputs. Show the disclaimer.")
shots = sorted((RES / "screenshots").glob("*.png")) if (RES / "screenshots").exists() else []
if shots:
    n = min(len(shots), 2)
    for i, p in enumerate(shots[:n]):
        pic(s, p, 0.6 + i * 6.2, 1.5, w=6.0)
else:
    placeholder(s, 0.6, 1.5, 7.4, 4.6, "TBD: add 1-2 screenshots of the running app to results/screenshots/ (e.g. app_result.png) and re-run make_ppt.py")
    bullets(s, 8.3, 1.5, 4.6, 5, ["Upload JPG / JPEG / PNG", "Predicted class + probability chart", "Risk score badge + explanation",
                                  "Grad-CAM side-by-side", "Model info and medical disclaimer"], size=17)

# ---------------------------------------------------------------- Slide 10
s = new_slide("Conclusion, Limitations and Future Scope",
    "Summarise: a reproducible, leakage-aware, explainable pipeline with a transparent risk score. Be upfront about limitations: one dataset, mostly light skin, no external validation, lesion-level rather than patient-level split, "
    "uncalibrated probabilities and heuristic risk weights. Future work: external validation, calibration, metadata, ensembles, clinician study. Close with the disclaimer and thank the audience.")
card(s, 0.6, 1.5, 4.0, 4.2, "Conclusion", ["Leakage-aware 7-class pipeline", "Three CNNs compared fairly",
                                          "Transparent risk score + Grad-CAM", "Working Streamlit demo"], size=16)
card(s, 4.8, 1.5, 4.0, 4.2, "Limitations", ["Single dataset, dermoscopy only", "Limited skin-tone diversity", "No external validation",
                                           "Uncalibrated probabilities", "Heuristic risk weights"], fill=RGBColor(0xFF, 0xF4, 0xE5), tcolor=RGBColor(0x7A, 0x4A, 0x00), size=16)
card(s, 9.0, 1.5, 3.8, 4.2, "Future scope", ["External validation (ISIC, BCN20000)", "Calibration", "Metadata fusion", "Ensembles / transformers",
                                            "Clinician study"], fill=RGBColor(0xE6, 0xF4, 0xEA), tcolor=RGBColor(0x1E, 0x6B, 0x3C), size=16)
text(s, 0.6, 6.0, 12, 0.5, "Thank you  |  Questions?   (Research prototype - not a medical diagnosis)", size=18, bold=True, color=TEAL, align=PP_ALIGN.CENTER)

prs.save(OUT)
print("saved", OUT)
