"""
Transparent, interpretable risk-scoring module (RESEARCH PROTOTYPE).

Three different quantities must never be confused:

 1. Model prediction confidence : the softmax probability of the top class. It says how sure
    the network is about the *label*, not how dangerous the lesion is. Softmax outputs are
    often over-confident and are not calibrated probabilities.
 2. Research-prototype risk score: a weighted sum of the class probabilities (below). The
    weights are author-defined, illustrative and NOT clinically validated.
 3. Actual clinical risk         : determined only by a clinician using the full clinical
    picture and, where indicated, histopathology. This software does not estimate it.

Risk score
----------
    R = 100 * sum_c  w_c * p_c            (p_c = softmax probability, w_c in [0, 1])

Weights encode a coarse, general ordering of clinical concern (malignant > pre-malignant /
locally invasive > benign). Bands: Low  R < 25;  Moderate 25 <= R < 50;  High R >= 50.

Safeguards (also transparent):
 * Melanoma safeguard: if p(mel) >= 0.25 the band is raised to at least "Moderate", because a
   missed melanoma is far costlier than a false alarm.
 * Low-confidence flag: if max probability < 0.50 the output is marked as unreliable.

Limitations: weights are not derived from outcome data; the score inherits the classifier's
errors and miscalibration; HAM10000 is a single-modality, mostly light-skinned, specialist-
referred dataset; there is no clinical context (age, history, evolution); score != probability
of cancer.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

RISK_WEIGHTS = {
    "mel": 1.00,     # melanoma (malignant)
    "bcc": 0.70,     # basal cell carcinoma (malignant, locally invasive)
    "akiec": 0.60,   # actinic keratosis / intraepithelial carcinoma (pre-malignant / in situ)
    "bkl": 0.15,     # benign keratosis-like lesions
    "nv": 0.05,      # melanocytic nevi (benign)
    "df": 0.05,      # dermatofibroma (benign)
    "vasc": 0.05,    # vascular lesions (benign)
}
BAND_LOW_MAX = 25.0
BAND_MODERATE_MAX = 50.0
MEL_SAFEGUARD_PROB = 0.25
LOW_CONFIDENCE_THRESHOLD = 0.50

DISCLAIMER = (
    "Research prototype for educational purposes only. This is NOT a medical diagnosis and NOT a "
    "clinically validated probability of cancer. Any skin lesion that is changing, bleeding or "
    "worrying you should be examined by a qualified dermatologist."
)


def _band(score: float) -> str:
    if score < BAND_LOW_MAX:
        return "Low"
    if score < BAND_MODERATE_MAX:
        return "Moderate"
    return "High"


def normalized_entropy(probs: np.ndarray) -> float:
    """Shannon entropy divided by log(K): 0 = certain, 1 = completely uncertain."""
    p = np.clip(probs, 1e-12, 1.0)
    return float(-(p * np.log(p)).sum() / math.log(len(p)))


def assess_risk(probs, classes=None, weights=None) -> dict:
    """Turn a probability vector into an interpretable risk assessment dictionary."""
    classes = list(classes or config.CLASSES)
    weights = weights or RISK_WEIGHTS
    probs = np.asarray(probs, dtype=float)
    if probs.shape != (len(classes),):
        raise ValueError(f"expected {len(classes)} probabilities, got shape {probs.shape}")
    if not np.isclose(probs.sum(), 1.0, atol=1e-3):
        raise ValueError(f"probabilities must sum to 1 (got {probs.sum():.4f})")

    contributions = {c: 100.0 * weights[c] * float(p) for c, p in zip(classes, probs)}
    score = float(sum(contributions.values()))
    band = _band(score)

    top = int(np.argmax(probs))
    pred_class, confidence = classes[top], float(probs[top])
    p_mel = float(probs[classes.index("mel")]) if "mel" in classes else 0.0

    override = False
    if p_mel >= MEL_SAFEGUARD_PROB and band == "Low":
        band, override = "Moderate", True

    low_conf = confidence < LOW_CONFIDENCE_THRESHOLD
    ranked = sorted(contributions.items(), key=lambda kv: kv[1], reverse=True)[:3]
    parts = ", ".join(f"{c} {v:.1f} pts (p={probs[classes.index(c)]:.2f} x w={weights[c]:.2f})"
                      for c, v in ranked)
    explanation = (
        f"Prototype risk score = 100 x sum(w_c * p_c) = {score:.1f}/100 -> {band}. "
        f"Largest contributions: {parts}."
    )
    if override:
        explanation += (f" Melanoma safeguard applied: p(mel) = {p_mel:.2f} >= "
                        f"{MEL_SAFEGUARD_PROB:.2f}, so the band was raised to Moderate.")
    if low_conf:
        explanation += (f" Model confidence is low ({confidence:.2f} < {LOW_CONFIDENCE_THRESHOLD:.2f}); "
                        "treat this output as unreliable.")

    return {
        "predicted_class": pred_class,
        "predicted_name": config.CLASS_FULL_NAMES.get(pred_class, pred_class),
        "confidence": confidence,
        "normalized_entropy": normalized_entropy(probs),
        "low_confidence": low_conf,
        "risk_score": score,
        "risk_band": band,
        "melanoma_safeguard_applied": override,
        "contributions": contributions,
        "explanation": explanation,
        "disclaimer": DISCLAIMER,
    }


if __name__ == "__main__":
    demo = np.array([0.02, 0.03, 0.10, 0.01, 0.30, 0.50, 0.04])
    r = assess_risk(demo)
    print(r["explanation"])
