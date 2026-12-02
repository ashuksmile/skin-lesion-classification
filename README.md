# Skin Lesion Classification & Risk Scoring

Deep learning pipeline for classifying dermoscopic skin lesion images into the 7 **HAM10000** categories, paired with **Grad-CAM** visual explanations, an interpretable **0–100 risk score**, and a **Streamlit** web app for inference.

> **Disclaimer:** Educational / research prototype only. Not a medical device, not a clinical diagnosis, and the risk score is not a clinically validated probability of cancer.

---

## Why This Project

Automated skin lesion classification has two classic pitfalls that inflate accuracy on paper but fail in practice:

1. **Lesion-level data leakage:** HAM10000 contains 10,015 images from 7,470 lesions—meaning 1,956 lesions appear multiple times from different angles. A random split leaks the same lesion across train and test sets. This repo uses `StratifiedGroupKFold` grouped by `lesion_id` with an explicit overlap assertion.
2. **Severe class imbalance:** Melanocytic nevi (`nv`) make up 67% of the dataset while rare classes like dermatofibroma (`df`) are ~1%. Training uses inverse-frequency class weights in `CrossEntropyLoss` (with an optional `WeightedRandomSampler`) and evaluates with **Macro-F1**, **Balanced Accuracy**, and **Melanoma Sensitivity**.

---

## Model Benchmark (Test Set, n = 1,441)

Three architectures were trained and evaluated on the exact same lesion-grouped test split:

| Model | Params | Accuracy | Balanced Acc | Macro-F1 | Macro-AUC | Mel Sensitivity | Mel Specificity | Mel AUC |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN (from scratch) | 1.21M | 48.99% | 49.12% | 0.3474 | 0.8545 | 58.90% | 74.98% | 0.7673 |
| **ResNet50** (2-stage transfer) | 23.52M | **82.44%** | 71.06% | **0.6857** | **0.9527** | 45.21% | **94.67%** | 0.8615 |
| **EfficientNet-B0** (2-stage transfer) | 4.02M | 79.18% | **72.04%** | 0.6597 | 0.9496 | **63.70%** | 89.58% | **0.8795** |

*ResNet50 95% bootstrap CIs (1,000 resamples): Accuracy `[80.5%, 84.3%]`, Macro-F1 `[0.629, 0.731]`.*

**Takeaways:**
- **Transfer learning vs. scratch:** ImageNet-pretrained backbones improve accuracy by +30–33 points and roughly double Macro-F1.
- **ResNet50 vs. EfficientNet-B0:** ResNet50 leads in overall Accuracy (82.44%) and Macro-F1 (0.6857). EfficientNet-B0 achieves higher Balanced Accuracy (72.04%) and catches significantly more melanomas (63.70% vs. 45.21% sensitivity) while using **~6x fewer parameters**.

<p align="center">
  <img src="results/model_comparison.png" width="75%" alt="Model Comparison">
</p>

| Confusion Matrix (ResNet50) | One-vs-Rest ROC Curves (ResNet50) |
|:---:|:---:|
| <img src="results/confusion_matrix.png" width="100%" alt="Confusion Matrix"> | <img src="results/roc_curves.png" width="100%" alt="ROC Curves"> |

---

## Explainability & Risk Score

- **Grad-CAM:** Extracts gradients from the last convolutional layer (`layer4[-1]` for ResNet50, `features[-1]` for EfficientNet-B0) to show which regions of the lesion drove the prediction.

<p align="center">
  <img src="research/figures_results/gradcam_example.png" width="80%" alt="Grad-CAM Example">
</p>

- **Risk Score:** Combines predicted class probabilities with severity weights ($R = 100 \sum_c w_c p_c$):
  - Weights: `mel: 1.00`, `bcc: 0.70`, `akiec: 0.60`, `bkl: 0.15`, `nv / df / vasc: 0.05`
  - Bands: **Low** ($< 25$), **Moderate** ($25–50$), **High** ($\ge 50$)
  - **Safeguards:** If $p(\text{mel}) \ge 0.25$, the band is raised to at least **Moderate**. Predictions with top-class confidence $< 0.50$ are flagged as unreliable.

---

## Project Structure

```text
skin-lesion-classification/
├── config.py                  # Paths, class labels, and training hyperparameters
├── requirements.txt           # Python dependencies
├── src/
│   ├── data_preprocessing.py  # Dataset checks, StratifiedGroupKFold split, class weights
│   ├── augmentation.py        # Train augmentations & deterministic eval transforms
│   ├── dataset_loader.py      # PyTorch Dataset, DataLoaders, WeightedRandomSampler
│   ├── model.py               # CustomCNN, ResNet50, EfficientNet-B0 & checkpoint I/O
│   ├── train.py               # 2-stage transfer learning, ReduceLROnPlateau, EarlyStopping
│   ├── evaluate.py            # Per-class metrics, 95% bootstrap CIs, ROC & comparison plots
│   ├── risk_scoring.py        # Weighted risk formula + melanoma/uncertainty safeguards
│   ├── gradcam.py             # Grad-CAM heatmaps & gallery generator
│   └── predict.py             # Single-image CLI inference
├── app/
│   └── streamlit_app.py       # Interactive web app (real inference, Grad-CAM, risk score)
├── notebooks/                 # EDA, preprocessing, training & Colab T4 GPU runner
├── results/                   # Evaluation metrics, plots, and Grad-CAM visualizations
├── research/                  # LaTeX paper, slides (.pptx), and viva prep guide
├── dataset/                   # Place HAM10000 images & metadata CSV here
└── models/                    # Saved checkpoints (<model>_best.pth)
```

---

## Getting Started

### 1. Setup

```bash
git clone https://github.com/ashuksmile/skin-lesion-classification.git
cd skin-lesion-classification

python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Dataset

Download **HAM10000** from [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) or [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) and place the files in `dataset/`:

```text
dataset/
├── HAM10000_images_part_1/
├── HAM10000_images_part_2/
└── HAM10000_metadata.csv
```

### 3. Run

```bash
# Verify dataset & create leakage-free train/val/test splits
python -m src.data_preprocessing

# Train models (GPU recommended; see notebooks/Colab_Run.ipynb for Colab T4)
python -m src.train --model efficientnet_b0
python -m src.train --model resnet50
python -m src.train --model custom_cnn

# Evaluate all models & generate plots
python -m src.evaluate --model all

# Generate Grad-CAM gallery
python -m src.gradcam --model efficientnet_b0 --per-class 2

# Single-image CLI prediction
python -m src.predict --image path/to/lesion.jpg --model efficientnet_b0

# Launch web demo
streamlit run app/streamlit_app.py
```

---

## Citation

> P. Tschandl, C. Rosendahl, and H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions," *Scientific Data*, vol. 5, art. 180161, 2018. DOI: [10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)
