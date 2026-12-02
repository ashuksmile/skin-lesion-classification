"""
Fill the paper with REAL results after training/evaluation.

    python -m src.evaluate --model all
    python research/fill_results.py

Creates (next to main.tex):
    results_main.tex, results_perclass.tex, figures_results/*.png
Then compile main.tex (pdflatex main.tex, run twice) or upload the research/ folder to Overleaf.
Also prints the key numbers you need to write the abstract, discussion and conclusion.
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = Path(__file__).resolve().parent
FIG = OUT / "figures_results"
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

NICE = {"custom_cnn": "Custom CNN", "resnet50": "ResNet50", "efficientnet_b0": "EfficientNet-B0"}


def main():
    comp = RES / "model_comparison.csv"
    if not comp.exists():
        sys.exit("results/model_comparison.csv not found. Run: python -m src.evaluate --model all")
    df = pd.read_csv(comp)
    best = df.sort_values("Macro F1", ascending=False).iloc[0]["Model"]

    rows = []
    for _, r in df.iterrows():
        m = json.loads((RES / r["Model"] / "metrics.json").read_text())
        a, f = m["accuracy_ci95"], m["macro_f1_ci95"]
        rows.append(f"{NICE[r['Model']]} & {r['Accuracy']:.3f} & {r['Macro F1']:.3f} "
                    f"({f[0]:.3f}--{f[1]:.3f}) & {r['Weighted F1']:.3f} & {r['Macro AUC']:.3f} & "
                    f"{r['Mel Sensitivity']:.3f} & {r['Params (M)']:.1f}\\\\")
    main_tex = ("\\begin{table*}[t]\\centering\\caption{Test-set performance on the held-out lesion-level split "
                "(macro-F1 with bootstrap 95\\% CI)}\\label{tab:main}\n\\small\\begin{tabular}{@{}lcccccc@{}}\\toprule\n"
                "Model & Acc. & Macro-F1 (95\\% CI) & W-F1 & Macro-AUC & Mel sens. & Params (M)\\\\\\midrule\n"
                + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table*}\n")
    (OUT / "results_main.tex").write_text(main_tex)

    m = json.loads((RES / best / "metrics.json").read_text())
    pc = [f"{c} & {v['sensitivity_recall']:.3f} & {v['specificity']:.3f} & {v['auc']:.3f}\\\\"
          for c, v in m["per_class"].items()]
    per_tex = (f"\\begin{{table}}[t]\\centering\\caption{{Per-class results of the best model "
               f"({NICE[best]}) on the test set}}\\label{{tab:cmp}}\n\\small\\begin{{tabular}}{{@{{}}lccc@{{}}}}\\toprule\n"
               "Class & Sensitivity & Specificity & AUC\\\\\\midrule\n" + "\n".join(pc) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    (OUT / "results_perclass.tex").write_text(per_tex)

    FIG.mkdir(exist_ok=True)
    for f in ("training_accuracy.png", "training_loss.png", "confusion_matrix.png", "roc_curves.png"):
        src = RES / best / f
        if src.exists():
            shutil.copy(src, FIG / f)
    cams = sorted((config.GRADCAM_DIR).rglob("*.png"))
    if cams:
        shutil.copy(cams[0], FIG / "gradcam_example.png")

    print(f"Best model by macro-F1: {best}")
    print(df.to_string(index=False))
    print(f"\nTest images: {m['n_test']} | accuracy 95% CI {m['accuracy_ci95']} | macro-F1 95% CI {m['macro_f1_ci95']}")
    print("Melanoma:", {k: round(v, 3) for k, v in m["melanoma"].items()})
    print("\nWritten: results_main.tex, results_perclass.tex, figures_results/. Now compile main.tex "
          "and replace the red [PENDING] text with your own sentences based on these numbers.")


if __name__ == "__main__":
    main()
