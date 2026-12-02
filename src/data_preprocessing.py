"""
Data preprocessing for HAM10000.

Steps implemented here (see README for the rationale of each):
  1. Locate every image on disk and attach its path to the metadata table.
  2. Verify the downloaded dataset against the published statistics.
  3. Analyse the class distribution.
  4. Create a LEAKAGE-FREE split: stratified by diagnosis and grouped by lesion_id,
     so that multiple photographs of the same lesion never straddle train/val/test.
  5. Compute class weights for imbalance-aware training.
  6. Optional Shades-of-Gray colour constancy (disabled by default).

HAM10000 has no patient identifier; `lesion_id` is the finest grouping key available,
so the split is lesion-level (the closest possible proxy for patient-level).

Run:  python -m src.data_preprocessing
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# allow `python src/data_preprocessing.py` as well as `python -m src.data_preprocessing`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


# --------------------------------------------------------------------------- #
# 1. Metadata loading
# --------------------------------------------------------------------------- #
def build_image_index(dataset_dir: Path = config.DATASET_DIR) -> dict[str, str]:
    """Map image_id (file stem) -> absolute path for every .jpg/.jpeg/.png under dataset_dir.

    Searching recursively makes the loader independent of how the two HAM10000 image
    folders were unpacked (Kaggle and Dataverse use slightly different folder names).
    """
    index: dict[str, str] = {}
    for root, _dirs, files in os.walk(dataset_dir, followlinks=True):
        if "splits" in root:
            continue
        for fname in files:
            p = Path(root) / fname
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                index[p.stem] = str(p)
    return index


def load_metadata(metadata_csv: Path = config.METADATA_CSV,
                  dataset_dir: Path = config.DATASET_DIR) -> pd.DataFrame:
    """Read HAM10000_metadata.csv and add `path` and integer `label` columns."""
    if not Path(metadata_csv).exists():
        raise FileNotFoundError(
            f"{metadata_csv} not found. Download HAM10000 and place the files in "
            f"'{dataset_dir}' (see README, section 'Dataset')."
        )
    df = pd.read_csv(metadata_csv)
    required = {"lesion_id", "image_id", "dx"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Metadata is missing columns: {missing_cols}")

    index = build_image_index(dataset_dir)
    df["path"] = df["image_id"].map(index)
    n_missing = int(df["path"].isna().sum())
    if n_missing:
        raise FileNotFoundError(
            f"{n_missing} images listed in the metadata were not found under {dataset_dir}. "
            "Check that BOTH image folders (part_1 and part_2) were extracted."
        )
    df["label"] = df["dx"].map(config.CLASS_TO_IDX)
    if df["label"].isna().any():
        raise ValueError("Unknown diagnosis codes found in 'dx' column.")
    df["label"] = df["label"].astype(int)
    return df


# --------------------------------------------------------------------------- #
# 2/3. Verification and class-distribution analysis
# --------------------------------------------------------------------------- #
def verify_against_documentation(df: pd.DataFrame) -> bool:
    """Compare class counts with the published HAM10000 numbers and print the result."""
    counts = df["dx"].value_counts().to_dict()
    ok = True
    for c in config.CLASSES:
        got, exp = counts.get(c, 0), config.DOCUMENTED_COUNTS[c]
        flag = "OK" if got == exp else "MISMATCH"
        if got != exp:
            ok = False
        print(f"  {c:6s} found={got:5d} documented={exp:5d}  {flag}")
    print(f"  total  found={len(df):5d} documented={config.DOCUMENTED_TOTAL:5d}")
    return ok and len(df) == config.DOCUMENTED_TOTAL


def class_distribution(df: pd.DataFrame, label: str = "all") -> pd.DataFrame:
    """Return a table with count and percentage for each class."""
    counts = df["dx"].value_counts().reindex(config.CLASSES).fillna(0).astype(int)
    out = pd.DataFrame({"count": counts, "percent": (100 * counts / counts.sum()).round(2)})
    out.index.name = f"class ({label})"
    return out


def lesion_statistics(df: pd.DataFrame) -> dict:
    """How many unique lesions exist, and how many have more than one image."""
    per_lesion = df.groupby("lesion_id").size()
    return {
        "images": int(len(df)),
        "unique_lesions": int(per_lesion.shape[0]),
        "lesions_with_multiple_images": int((per_lesion > 1).sum()),
        "images_belonging_to_multi_image_lesions": int(per_lesion[per_lesion > 1].sum()),
    }


# --------------------------------------------------------------------------- #
# 4. Leakage-free splitting
# --------------------------------------------------------------------------- #
def grouped_stratified_split(df: pd.DataFrame,
                             val_fraction: float = config.VAL_FRACTION,
                             test_fraction: float = config.TEST_FRACTION,
                             seed: int = config.SEED):
    """Split into train/val/test, stratified by `dx` and grouped by `lesion_id`.

    StratifiedGroupKFold keeps every group (lesion) inside a single fold while
    approximately preserving the class proportions. We take one fold as the test
    set, then one fold of the remainder as validation. Fractions are approximate
    because whole lesions must be moved together.
    """
    n_test_folds = max(2, round(1.0 / test_fraction))
    sgkf = StratifiedGroupKFold(n_splits=n_test_folds, shuffle=True, random_state=seed)
    trainval_idx, test_idx = next(sgkf.split(df, df["dx"], groups=df["lesion_id"]))
    trainval, test = df.iloc[trainval_idx], df.iloc[test_idx]

    rel_val = val_fraction / (1.0 - test_fraction)
    n_val_folds = max(2, round(1.0 / rel_val))
    sgkf2 = StratifiedGroupKFold(n_splits=n_val_folds, shuffle=True, random_state=seed)
    train_idx, val_idx = next(sgkf2.split(trainval, trainval["dx"], groups=trainval["lesion_id"]))
    train, val = trainval.iloc[train_idx], trainval.iloc[val_idx]
    return (train.reset_index(drop=True), val.reset_index(drop=True),
            test.reset_index(drop=True))


def assert_no_leakage(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> None:
    """Hard check: no lesion_id and no image_id may appear in more than one split."""
    sets = {"train": set(train["lesion_id"]), "val": set(val["lesion_id"]),
            "test": set(test["lesion_id"])}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sets[a] & sets[b]
        assert not overlap, f"LEAKAGE: {len(overlap)} lesion_ids shared between {a} and {b}"
    img_sets = [set(d["image_id"]) for d in (train, val, test)]
    assert not (img_sets[0] & img_sets[1] or img_sets[0] & img_sets[2] or img_sets[1] & img_sets[2]), \
        "LEAKAGE: duplicate image_ids across splits"
    assert len(train) + len(val) + len(test) == sum(len(s) for s in img_sets)


def save_splits(train, val, test, out_dir: Path = config.SPLITS_DIR) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    val.to_csv(out_dir / "val.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)


def load_splits(split_dir: Path = config.SPLITS_DIR):
    """Load previously saved splits (created by `python -m src.data_preprocessing`)."""
    split_dir = Path(split_dir)
    files = [split_dir / f"{n}.csv" for n in ("train", "val", "test")]
    if not all(f.exists() for f in files):
        raise FileNotFoundError("Split files not found. Run: python -m src.data_preprocessing")
    return tuple(pd.read_csv(f) for f in files)


# --------------------------------------------------------------------------- #
# 5. Class-imbalance handling
# --------------------------------------------------------------------------- #
def compute_class_weights(train_df: pd.DataFrame) -> np.ndarray:
    """Inverse-frequency weights  w_c = N / (K * n_c)  (same rule as sklearn 'balanced').

    Used as per-class weights in the cross-entropy loss so that rare, clinically
    important classes (e.g. melanoma, dermatofibroma) contribute more to the loss.
    """
    counts = train_df["label"].value_counts().reindex(range(config.NUM_CLASSES)).fillna(0).values
    counts = np.maximum(counts, 1)
    weights = len(train_df) / (config.NUM_CLASSES * counts)
    return weights.astype(np.float32)


# --------------------------------------------------------------------------- #
# 6. Optional colour constancy (Shades of Gray, Minkowski p=6)
# --------------------------------------------------------------------------- #
def shades_of_gray(img_rgb: np.ndarray, power: float = 6.0) -> np.ndarray:
    """Normalise illumination colour so images from different devices look more alike.

    img_rgb: uint8 array (H, W, 3). Returns uint8 array of the same shape.
    """
    img = img_rgb.astype(np.float64)
    illum = np.power(np.mean(np.power(img, power), axis=(0, 1)), 1.0 / power)
    illum = illum / (np.linalg.norm(illum) + 1e-8)
    img = img / (illum * np.sqrt(3) + 1e-8)
    return np.clip(img, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Plotting helper
# --------------------------------------------------------------------------- #
def plot_class_distribution(train, val, test, out_path: Path | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = []
    for name, d in (("train", train), ("val", val), ("test", test)):
        t = class_distribution(d, name)["count"].rename(name)
        frames.append(t)
    table = pd.concat(frames, axis=1)
    table.index = config.CLASSES
    ax = table.plot(kind="bar", figsize=(8, 4.5), width=0.8)
    ax.set_ylabel("Number of images")
    ax.set_title("HAM10000 class distribution per split (lesion-level grouped split)")
    ax.set_yscale("log")
    plt.xticks(rotation=0)
    plt.tight_layout()
    out_path = Path(out_path or config.RESULTS_DIR / "class_distribution.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    return out_path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    print("Loading metadata ...")
    df = load_metadata()
    print("\nVerifying against published HAM10000 statistics:")
    ok = verify_against_documentation(df)
    print("  -> matches documentation" if ok else "  -> WARNING: differs from documentation")

    print("\nLesion statistics:", lesion_statistics(df))
    print("\nOverall class distribution:\n", class_distribution(df))

    train, val, test = grouped_stratified_split(df)
    assert_no_leakage(train, val, test)
    print("\nNo lesion_id or image_id is shared between splits.")
    for name, d in (("train", train), ("val", val), ("test", test)):
        print(f"\n{name}: {len(d)} images, {d['lesion_id'].nunique()} lesions")
        print(class_distribution(d, name))

    save_splits(train, val, test)
    print(f"\nSplits saved to {config.SPLITS_DIR}")
    print("Class weights (train):", dict(zip(config.CLASSES, compute_class_weights(train).round(3))))
    print("Saved plot:", plot_class_distribution(train, val, test))


if __name__ == "__main__":
    main()
