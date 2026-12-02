"""
Inference: prediction + risk score + Grad-CAM for a single image.

    python -m src.predict --image path/to/lesion.jpg --model efficientnet_b0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.gradcam import explain_image  # noqa: E402
from src.model import load_checkpoint  # noqa: E402
from src.risk_scoring import assess_risk  # noqa: E402


def available_models() -> list[str]:
    """Names of trained (non-smoke-test) checkpoints present in models/."""
    return [n for n in config.MODEL_NAMES if (config.MODELS_DIR / f"{n}_best.pth").exists()]


def load_for_inference(model_name: str, device: torch.device | str = "cpu"):
    path = config.MODELS_DIR / f"{model_name}_best.pth"
    if not path.exists():
        raise FileNotFoundError(f"No trained checkpoint at {path}. Run: python -m src.train --model {model_name}")
    return load_checkpoint(path, device)


def analyze_image(pil_image: Image.Image, model, model_name: str, device, img_size: int = config.IMG_SIZE,
                  with_gradcam: bool = True) -> dict:
    """Real inference: softmax probabilities, risk assessment and (optionally) Grad-CAM."""
    res = explain_image(pil_image, model, model_name, device, img_size)   # runs one forward pass
    probs = np.asarray(res["probs"], dtype=float)
    probs = probs / probs.sum()
    risk = assess_risk(probs)
    out = {"probs": dict(zip(config.CLASSES, probs.tolist())), "risk": risk, "rgb": res["rgb"]}
    if with_gradcam:
        out.update({"cam": res["cam"], "heat": res["heat"], "overlay": res["overlay"],
                    "cam_class": config.CLASSES[res["class_idx"]]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", default="efficientnet_b0", choices=config.MODEL_NAMES)
    ap.add_argument("--save-cam", default=None, help="optional path to save the Grad-CAM figure")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    model, meta = load_for_inference(args.model, device)
    result = analyze_image(Image.open(args.image), model, args.model, device, meta.get("img_size", config.IMG_SIZE))
    r = result["risk"]
    print(f"Predicted class : {r['predicted_class']} ({r['predicted_name']})")
    print(f"Confidence      : {r['confidence']:.3f}")
    print(f"Risk score      : {r['risk_score']:.1f}/100 -> {r['risk_band']}")
    print("Probabilities   :", {k: round(v, 3) for k, v in result["probs"].items()})
    print(r["explanation"])
    print("\n" + r["disclaimer"])
    if args.save_cam:
        from src.gradcam import side_by_side_figure
        side_by_side_figure(result["rgb"], result["cam"], f"predicted: {r['predicted_class']}").savefig(args.save_cam, dpi=150)
        print("Grad-CAM saved to", args.save_cam)


if __name__ == "__main__":
    main()
