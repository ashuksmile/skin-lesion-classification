"""
Central configuration for the Skin Lesion Classification & Risk Scoring project.

Every script imports from here, so paths and hyper-parameters stay consistent.
Run all scripts from the project root (the folder that contains this file), e.g.
    python -m src.train --model efficientnet_b0
"""
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
METADATA_CSV = DATASET_DIR / "HAM10000_metadata.csv"
SPLITS_DIR = DATASET_DIR / "splits"          # train.csv / val.csv / test.csv are written here
MODELS_DIR = ROOT / "models"                 # <model>_best.pth checkpoints
RESULTS_DIR = ROOT / "results"               # plots, metrics, reports
GRADCAM_DIR = RESULTS_DIR / "gradcam_visualizations"

for _d in (SPLITS_DIR, MODELS_DIR, RESULTS_DIR, GRADCAM_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Classes (HAM10000 diagnostic categories, alphabetical order = fixed label index)
# --------------------------------------------------------------------------- #
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}
NUM_CLASSES = len(CLASSES)

CLASS_FULL_NAMES = {
    "akiec": "Actinic keratoses / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}

# Image counts reported in Tschandl et al., Scientific Data 5:180161 (2018), Table 1.
# preprocessing code compares your downloaded metadata against these numbers.
DOCUMENTED_COUNTS = {
    "akiec": 327, "bcc": 514, "bkl": 1099, "df": 115,
    "mel": 1113, "nv": 6705, "vasc": 142,
}
DOCUMENTED_TOTAL = 10015

# --------------------------------------------------------------------------- #
# Data / training hyper-parameters
# --------------------------------------------------------------------------- #
SEED = 42
IMG_SIZE = 224
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MODEL_NAMES = ["custom_cnn", "resnet50", "efficientnet_b0"]

BATCH_SIZE = 32
EPOCHS = 30
FREEZE_EPOCHS = 3          # epochs with frozen backbone (transfer-learning stage 1)
LR_HEAD = 1e-3             # learning rate while only the head is trained
LR_FINETUNE = 1e-4         # learning rate for full fine-tuning
LR_CUSTOM = 1e-3           # learning rate for the custom CNN (trained from scratch)
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
EARLY_STOP_PATIENCE = 6    # epochs without val macro-F1 improvement
SCHED_PATIENCE = 2
SCHED_FACTOR = 0.5
