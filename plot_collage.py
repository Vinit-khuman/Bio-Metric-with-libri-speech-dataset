"""
Create a clean, tightly-packed collage of all 8 feature plots per model.
Captions are rendered inside each image panel (bottom overlay bar).
Output: results/feature_plots/Combined Features/{model_name}_collage.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.image import imread
from matplotlib.patches import FancyBboxPatch

MODELS = [
    "ecapa_tdnn",
    "resnet34_se",
    "tdnn_xvector",
    "cnn_bilstm_attn",
    "conformer",
    "thin_resnet34",
]
MODEL_LABELS = {
    "ecapa_tdnn":      "ECAPA-TDNN",
    "resnet34_se":     "ResNet34-SE",
    "tdnn_xvector":    "TDNN x-vector",
    "cnn_bilstm_attn": "CNN-BiLSTM-Attention",
    "conformer":       "Conformer",
    "thin_resnet34":   "ThinResNet34",
}
MODEL_COLORS = {
    "ecapa_tdnn":      "#58a6ff",
    "resnet34_se":     "#3fb950",
    "tdnn_xvector":    "#d2a8ff",
    "cnn_bilstm_attn": "#ffa657",
    "conformer":       "#ff7b72",
    "thin_resnet34":   "#79c0ff",
}

PLOT_FILES = [
    ("01_raw_waveform.png",                 "Raw Waveform",                    "Shape: (48,000,)  |  16 kHz · 3 sec"),
    ("02_peak_normalized_waveform.png",     "Peak Amplitude Normalized",        "Range: [-1, 1]"),
    ("03_log_mel_spectrogram.png",          "Log-Mel Spectrogram",              "Shape: (1,80,301)  |  80 bands · FFT=512 · hop=160"),
    ("04_zscore_normalized_spectrogram.png","Z-Score Normalized Spectrogram",   "Per-sample mean=0, std=1"),
    ("05_mfcc.png",                         "MFCC",                             "Shape: (40,~301)  |  40 Cepstral Coefficients"),
    ("06_speaker_embedding.png",            "Speaker Embedding  (256-d)",       "L2-Normalized  |  Shape: (256,)"),
    ("07_cosine_similarity_distribution.png","Cosine Similarity Distribution",  "Genuine vs Impostor  |  Threshold = 0.82"),
    ("08_znorm_score_distribution.png",     "Z-Norm Score Distribution",        "Cohort-Based Normalization  |  Threshold = 1.5 sigma"),
]

OUT_DIR = "results/feature_plots/Combined Features"
os.makedirs(OUT_DIR, exist_ok=True)

BG      = '#0d1117'
PANEL   = '#161b22'
TXT     = '#e6edf3'
SUBTEXT = '#8b949e'

for model_name in MODELS:
    label   = MODEL_LABELS[model_name]
    color   = MODEL_COLORS[model_name]
    src_dir = f"results/feature_plots/{model_name}"

    print(f"  Building: {label} ...", end=" ", flush=True)

    images, titles, subtitles = [], [], []
    for fname, title, subtitle in PLOT_FILES:
        path = os.path.join(src_dir, fname)
        if os.path.exists(path):
            images.append(imread(path))
            titles.append(title)
            subtitles.append(subtitle)

    if not images:
        print("SKIPPED (no images)")
        continue

    ROWS, COLS = 4, 2
    FW, FH = 20, 26          # figure width / height inches

    fig = plt.figure(figsize=(FW, FH), facecolor=BG)

    # ── Header ────────────────────────────────────────────────────────────────
    HEADER_H   = 0.048        # fraction of figure height
    FOOTER_H   = 0.018
    PLOT_TOP   = 1.0 - HEADER_H
    PLOT_BOT   = FOOTER_H

    # Header background patch
    header_ax = fig.add_axes([0, PLOT_TOP, 1, HEADER_H], facecolor=PANEL)
    header_ax.set_axis_off()
    # accent bar left edge
    header_ax.axvline(0.004, color=color, linewidth=6, solid_capstyle='butt')
    header_ax.text(0.018, 0.62, f"Feature Extraction Outputs  —  {label}",
                   transform=header_ax.transAxes,
                   fontsize=16, fontweight='bold',
                   color=color, fontfamily='monospace', va='center')
    header_ax.text(0.018, 0.22,
                   "LibriSpeech train-clean-100  |  Speaker 103  |  103-1240-0000.flac  |  3 sec @ 16 kHz",
                   transform=header_ax.transAxes,
                   fontsize=9, color=SUBTEXT, fontfamily='monospace', va='center')

    # ── Grid ──────────────────────────────────────────────────────────────────
    gs = gridspec.GridSpec(
        ROWS, COLS,
        figure=fig,
        top=PLOT_TOP - 0.005,
        bottom=PLOT_BOT + 0.005,
        left=0.01, right=0.99,
        hspace=0.04,
        wspace=0.02,
    )

    for idx, (img, title, subtitle) in enumerate(zip(images, titles, subtitles)):
        row, col = divmod(idx, COLS)
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(img, aspect='auto', interpolation='lanczos')
        ax.set_axis_off()

        # Thin colored border around panel
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(color)
            spine.set_linewidth(0.9)
            spine.set_alpha(0.55)

    # ── Footer ────────────────────────────────────────────────────────────────
    footer_ax = fig.add_axes([0, 0, 1, FOOTER_H], facecolor=PANEL)
    footer_ax.set_axis_off()
    footer_ax.text(0.5, 0.5,
                   f"Voice Biometric Recognition System  |  Model: {label}  "
                   f"|  8 extracted features from a single 3-second audio clip",
                   ha='center', va='center',
                   fontsize=8.5, color=SUBTEXT, fontfamily='monospace')

    out_path = os.path.join(OUT_DIR, f"{model_name}_collage.png")
    fig.savefig(out_path, dpi=150, bbox_inches='tight',
                facecolor=BG, pad_inches=0.02)
    plt.close(fig)
    print(f"saved: {out_path}")

print(f"\nAll 6 collages saved to:  {OUT_DIR}/")
