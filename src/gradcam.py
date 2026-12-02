"""
Grad-CAM (Selvaraju et al., ICCV 2017).

For a target class c and the last convolutional feature maps A^k:
    alpha_k^c = (1/Z) * sum_ij  d y^c / d A^k_ij        (global-average-pooled gradients)
    L^c       = ReLU( sum_k alpha_k^c * A^k )            (coarse localisation map)
The map is up-sampled to the input size, min-max normalised and overlaid on the image, showing
which regions most increased the score of the explained class.

Caveat: Grad-CAM shows where the model looked, not proof that its reasoning is clinically valid.

CLI (gallery of random test images):
    python -m src.gradcam --model efficientnet_b0 --per-class 2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.augmentation import get_eval_transforms  # noqa: E402
from src.model import get_target_layer, load_checkpoint  # noqa: E402


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model.eval()
        self.activations = None
        self.gradients = None
        self._handle = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output.detach()
        if output.requires_grad:
            output.register_hook(lambda g: setattr(self, "gradients", g.detach()))

    def close(self) -> None:
        self._handle.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        """x: (1,3,H,W) normalised tensor. Returns (cam in [0,1] as HxW array, class_idx, probs)."""
        if x.dim() != 4 or x.size(0) != 1:
            raise ValueError("GradCAM expects a single image of shape (1,3,H,W)")
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = x.detach().clone().requires_grad_(True)   # guarantees a graph even with frozen params
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)
            if class_idx is None:
                class_idx = int(logits.argmax(1).item())
            logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx, probs[0].detach().cpu().numpy()


def overlay_heatmap(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45):
    """Blend a JET heat-map onto an RGB uint8 image. Returns (heatmap_rgb, overlay_rgb)."""
    h, w = rgb.shape[:2]
    cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = np.clip((1 - alpha) * rgb + alpha * heat, 0, 255).astype(np.uint8)
    return heat, overlay


def side_by_side_figure(rgb, cam, title: str = ""):
    """Original | Grad-CAM heat-map | overlay, as a matplotlib Figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    heat, overlay = overlay_heatmap(rgb, cam)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7))
    for ax, im, t in zip(axes, (rgb, heat, overlay), ("Original", "Grad-CAM heat-map", "Overlay")):
        ax.imshow(im)
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def explain_image(pil_image: Image.Image, model, model_name: str, device, img_size: int = config.IMG_SIZE,
                  class_idx: int | None = None):
    """Run Grad-CAM on a PIL image. Returns dict(rgb, cam, overlay, heat, class_idx, probs)."""
    rgb = np.array(pil_image.convert("RGB").resize((img_size, img_size)))
    x = get_eval_transforms(img_size)(pil_image.convert("RGB")).unsqueeze(0).to(device)
    cammer = GradCAM(model, get_target_layer(model, model_name))
    try:
        cam, idx, probs = cammer(x, class_idx)
    finally:
        cammer.close()
    heat, overlay = overlay_heatmap(rgb, cam)
    return {"rgb": rgb, "cam": cam, "heat": heat, "overlay": overlay, "class_idx": idx, "probs": probs}


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="efficientnet_b0", choices=config.MODEL_NAMES)
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    ckpt = config.MODELS_DIR / f"{args.model}_best.pth"
    if not ckpt.exists():
        sys.exit(f"{ckpt} not found. Train first: python -m src.train --model {args.model}")
    model, meta = load_checkpoint(ckpt, device)
    test_df = pd.read_csv(config.SPLITS_DIR / "test.csv")
    out_dir = config.GRADCAM_DIR / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    for c in config.CLASSES:
        sub = test_df[test_df["dx"] == c]
        for _, row in sub.sample(min(args.per_class, len(sub)), random_state=args.seed).iterrows():
            res = explain_image(Image.open(row["path"]), model, args.model, device, meta.get("img_size", config.IMG_SIZE))
            pred = config.CLASSES[res["class_idx"]]
            fig = side_by_side_figure(res["rgb"], res["cam"],
                                      f"true: {c} | predicted: {pred} ({res['probs'][res['class_idx']]:.2f})")
            fig.savefig(out_dir / f"{c}_{row['image_id']}.png", dpi=150)
            fig.clf()
    print(f"Grad-CAM visualisations saved to {out_dir}")


if __name__ == "__main__":
    main()
