"""
Visualization utilities — saves all plots to results/figures/.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # no display required
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.metrics import roc_curve, auc


# ── palette ───────────────────────────────────────────────────────────────────
COLORS = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4"]
MODEL_DISPLAY = {
    "ecapa_tdnn":      "ECAPA-TDNN",
    "resnet34_se":     "ResNet34-SE",
    "tdnn_xvector":    "TDNN x-vector",
    "cnn_bilstm_attn": "CNN-BiLSTM-Attn",
    "conformer":       "Conformer",
    "thin_resnet34":   "ThinResNet34",
}


def _savefig(fig, path: str):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Plot] Saved → {os.path.basename(path)}")


# ── 1. Training curves ────────────────────────────────────────────────────────

def plot_training_curves(result: dict, figures_dir: str):
    """Loss and accuracy curves for a single model."""
    name    = result["model_name"]
    history = result["history"]
    epochs  = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Training Curves — {MODEL_DISPLAY.get(name, name)}", fontsize=13)

    axes[0].plot(epochs, history["train_loss"], label="Train", color="#2196F3")
    axes[0].plot(epochs, history["val_loss"],   label="Val",   color="#F44336")
    axes[0].set_xlabel("Epoch");  axes[0].set_ylabel("Loss")
    axes[0].set_title("Cross-Entropy Loss");  axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train", color="#2196F3")
    axes[1].plot(epochs, history["val_acc"],   label="Val",   color="#F44336")
    axes[1].set_xlabel("Epoch");  axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Accuracy");  axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    _savefig(fig, os.path.join(figures_dir, f"{name}_training.png"))


# ── 2. Model comparison bar chart ─────────────────────────────────────────────

def plot_model_comparison(results: list[dict], figures_dir: str):
    """
    Side-by-side bars for Test Accuracy, F1, EER, and Precision across models.
    """
    names    = [MODEL_DISPLAY.get(r["model_name"], r["model_name"]) for r in results]
    acc      = [r["test_acc"]  for r in results]
    f1       = [r["f1"]        for r in results]
    eer      = [r["eer"]       for r in results]
    prec     = [r["precision"] for r in results]

    x   = np.arange(len(names))
    w   = 0.20
    fig, ax = plt.subplots(figsize=(14, 6))

    bars_acc  = ax.bar(x - 1.5*w, acc,  w, label="Accuracy (%)",  color=COLORS[0])
    bars_prec = ax.bar(x - 0.5*w, prec, w, label="Precision (%)", color=COLORS[2])
    bars_f1   = ax.bar(x + 0.5*w, f1,   w, label="F1 Score (%)",  color=COLORS[3])
    bars_eer  = ax.bar(x + 1.5*w, eer,  w, label="EER (%)",       color=COLORS[1])

    # value labels
    for bars in [bars_acc, bars_prec, bars_f1, bars_eer]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                    f"{h:.1f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Comparison — Speaker Authentication on LibriSpeech")
    ax.legend(loc="upper right")
    ax.set_ylim(0, max(max(acc), max(f1), max(prec)) + 12)
    ax.grid(axis="y", alpha=0.3)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f"))

    _savefig(fig, os.path.join(figures_dir, "model_comparison.png"))


# ── 3. Confusion matrix ───────────────────────────────────────────────────────

def plot_confusion_matrix(result: dict, figures_dir: str, max_classes: int = 30):
    """
    Heatmap of the confusion matrix (clipped to max_classes for readability).
    """
    name = result["model_name"]
    cm   = result["conf_matrix"].astype(float)

    n = min(cm.shape[0], max_classes)
    cm = cm[:n, :n]

    # Normalise rows to [0, 1]
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum != 0)

    fig, ax = plt.subplots(figsize=(max(8, n // 2), max(6, n // 2)))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.03)
    ax.set_xlabel("Predicted Speaker")
    ax.set_ylabel("True Speaker")
    ax.set_title(f"Confusion Matrix (row-normalised) — {MODEL_DISPLAY.get(name, name)}")
    if n <= 20:
        ax.set_xticks(range(n));  ax.set_yticks(range(n))

    _savefig(fig, os.path.join(figures_dir, f"{name}_confusion.png"))


# ── 4. ROC curves ────────────────────────────────────────────────────────────

def plot_roc_curves(results: list[dict], figures_dir: str):
    """
    Macro-average ROC curve for each model on the same axes.
    """
    fig, ax = plt.subplots(figsize=(8, 7))

    for i, r in enumerate(results):
        labels = r["labels"]
        probs  = r["probs"]
        n_cls  = probs.shape[1]

        # one-vs-rest macro average
        tprs, aucs, base_fpr = [], [], np.linspace(0, 1, 200)
        for c in range(n_cls):
            bl = (labels == c).astype(int)
            if bl.sum() == 0:
                continue
            fpr, tpr, _ = roc_curve(bl, probs[:, c])
            aucs.append(auc(fpr, tpr))
            tprs.append(np.interp(base_fpr, fpr, tpr))

        mean_tpr = np.mean(tprs, axis=0)
        mean_auc = np.mean(aucs)
        name     = MODEL_DISPLAY.get(r["model_name"], r["model_name"])
        ax.plot(base_fpr, mean_tpr, color=COLORS[i % len(COLORS)],
                label=f"{name}  AUC={mean_auc:.3f}", lw=2)

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Macro-Average ROC Curves")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)

    _savefig(fig, os.path.join(figures_dir, "roc_curves.png"))


# ── 5. Summary metrics table ─────────────────────────────────────────────────

def plot_summary_table(results: list[dict], figures_dir: str):
    """Render a clean metrics table as a PNG."""
    cols   = ["Model", "Params (M)", "Test Acc%", "Precision%", "Recall%", "F1%", "EER%"]
    rows   = []
    for r in results:
        rows.append([
            MODEL_DISPLAY.get(r["model_name"], r["model_name"]),
            f"{r['n_params'] / 1e6:.2f}",
            f"{r['test_acc']:.2f}",
            f"{r['precision']:.2f}",
            f"{r['recall']:.2f}",
            f"{r['f1']:.2f}",
            f"{r['eer']:.2f}",
        ])

    fig, ax = plt.subplots(figsize=(14, max(3, len(rows) * 0.5 + 1.5)))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.2, 1.8)

    # Colour header
    for j in range(len(cols)):
        tbl[0, j].set_facecolor("#1565C0")
        tbl[0, j].set_text_props(color="white", fontweight="bold")

    ax.set_title("Speaker Authentication — Model Comparison Summary",
                 fontsize=13, pad=20)

    _savefig(fig, os.path.join(figures_dir, "summary_table.png"))
