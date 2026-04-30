"""
Speech Biometric Authentication — Entry Point
=============================================
Trains and evaluates deep-learning speaker-recognition models on
LibriSpeech train-clean-100 and writes all results to results/.

Usage examples
--------------
    python main.py                              # train all 6 models
    python main.py --model ecapa_tdnn           # train one model
    python main.py --model all --speakers 100   # change number of speakers
    python main.py --model resnet34_se --epochs 20 --batch-size 16
    python main.py --compare                    # regenerate plots from saved CSVs
"""

import os
import sys
import csv
import argparse
import random
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src.dataset       import get_dataloaders
from src.models        import get_model, count_parameters
from src.trainer       import train_model
from src.visualization import (
    plot_training_curves,
    plot_model_comparison,
    plot_confusion_matrix,
    plot_roc_curves,
    plot_summary_table,
)

ALL_MODELS = [
    "ecapa_tdnn",
    "resnet34_se",
    "tdnn_xvector",
    "cnn_bilstm_attn",
    "conformer",
    "thin_resnet34",
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser(description="Speech Biometric Authentication")
    p.add_argument("--model",    type=str, default="all",
                   help=f"Model to train: {', '.join(ALL_MODELS)}, or 'all'")
    p.add_argument("--speakers", type=int, default=None,
                   help="Override N_SPEAKERS in config (e.g. --speakers 50)")
    p.add_argument("--epochs",   type=int, default=None,
                   help="Override EPOCHS in config (e.g. --epochs 20)")
    p.add_argument("--batch-size", type=int, default=None, dest="batch_size",
                   help="Override BATCH_SIZE in config (e.g. --batch-size 16)")
    p.add_argument("--lr",       type=float, default=None,
                   help="Override LEARNING_RATE (e.g. --lr 1e-4)")
    p.add_argument("--compare",  action="store_true",
                   help="Skip training — reload saved CSV and regenerate comparison plots only")
    return p.parse_args()


def apply_overrides(args):
    """Push CLI overrides into the config module at runtime."""
    if args.speakers  is not None: config.N_SPEAKERS    = args.speakers
    if args.epochs    is not None: config.EPOCHS        = args.epochs
    if args.batch_size is not None: config.BATCH_SIZE   = args.batch_size
    if args.lr        is not None: config.LEARNING_RATE = args.lr


def compare_from_csv():
    """Regenerate aggregate plots from an existing metrics_summary.csv."""
    csv_path = os.path.join(config.REPORTS_DIR, "metrics_summary.csv")
    if not os.path.exists(csv_path):
        print(f"[Error] No CSV found at {csv_path}. Run training first.")
        sys.exit(1)

    results = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            results.append({
                "model_name":  row["model"],
                "n_params":    int(row["n_params"]),
                "best_val_acc":float(row["best_val_acc"]),
                "test_acc":    float(row["test_acc"]),
                "precision":   float(row["precision"]),
                "recall":      float(row["recall"]),
                "f1":          float(row["f1"]),
                "eer":         float(row["eer"]),
                # comparison plots don't need preds/labels/conf_matrix
                "labels": np.array([]), "probs": np.zeros((1, 1)),
                "conf_matrix": np.zeros((1, 1)),
            })

    print(f"[Compare] Loaded {len(results)} models from CSV.")
    plot_model_comparison(results, config.FIGURES_DIR)
    plot_summary_table(results, config.FIGURES_DIR)
    print(f"[Compare] Plots saved to {config.FIGURES_DIR}")


def save_report(result: dict):
    path = os.path.join(config.REPORTS_DIR, f"{result['model_name']}_report.txt")
    with open(path, "w") as f:
        f.write(f"Model          : {result['model_name']}\n")
        f.write(f"Parameters     : {result['n_params']:,}\n")
        f.write(f"Best Val Acc   : {result['best_val_acc']:.2f}%\n")
        f.write(f"Test Accuracy  : {result['test_acc']:.2f}%\n")
        f.write(f"Precision (mac): {result['precision']:.2f}%\n")
        f.write(f"Recall (macro) : {result['recall']:.2f}%\n")
        f.write(f"F1 (macro)     : {result['f1']:.2f}%\n")
        f.write(f"EER            : {result['eer']:.2f}%\n\n")
        f.write("Classification Report:\n")
        f.write(result["clf_report"])
    print(f"  [Report] {result['model_name']}_report.txt")


def save_csv(results: list):
    path = os.path.join(config.REPORTS_DIR, "metrics_summary.csv")
    fields = ["model", "n_params", "best_val_acc", "test_acc",
              "precision", "recall", "f1", "eer"]
    # Append mode so single-model runs accumulate results
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        for r in results:
            w.writerow({
                "model":        r["model_name"],
                "n_params":     r["n_params"],
                "best_val_acc": f"{r['best_val_acc']:.2f}",
                "test_acc":     f"{r['test_acc']:.2f}",
                "precision":    f"{r['precision']:.2f}",
                "recall":       f"{r['recall']:.2f}",
                "f1":           f"{r['f1']:.2f}",
                "eer":          f"{r['eer']:.2f}",
            })
    print("  [CSV] metrics_summary.csv")


def print_summary(results: list):
    print("\n" + "=" * 72)
    print(f"  {'Model':<22} {'Params':>8} {'Val Acc':>9} {'Test Acc':>9} {'F1':>7} {'EER':>7}")
    print("  " + "-" * 68)
    for r in sorted(results, key=lambda x: x["test_acc"], reverse=True):
        print(f"  {r['model_name']:<22} {r['n_params']/1e6:>6.2f}M"
              f"  {r['best_val_acc']:>7.1f}%"
              f"  {r['test_acc']:>7.1f}%"
              f"  {r['f1']:>5.1f}%"
              f"  {r['eer']:>5.1f}%")
    print("=" * 72)
    print(f"\n  Results saved to: {config.RESULTS_DIR}\n")


def main():
    args = parse_args()
    apply_overrides(args)

    if args.compare:
        compare_from_csv()
        return

    if args.model == "all":
        models_to_run = ALL_MODELS
    elif args.model in ALL_MODELS:
        models_to_run = [args.model]
    else:
        print(f"[Error] Unknown model '{args.model}'.")
        print(f"        Choose from: {', '.join(ALL_MODELS)} or all")
        sys.exit(1)

    set_seed(config.SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[System] Device   : {device}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True      # auto-tune conv kernels (fixed input size)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        free, total = torch.cuda.mem_get_info()
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        config._AMP_DTYPE = amp_dtype              # store for trainer
        print(f"         GPU      : {torch.cuda.get_device_name(0)}")
        print(f"         VRAM     : {total/1e9:.1f} GB total, {free/1e9:.1f} GB free")
        print(f"         AMP      : {amp_dtype} ({'on' if config.MIXED_PRECISION else 'off'})")
        print(f"         compile  : {'on' if config.COMPILE_MODEL else 'off'}")
    else:
        config._AMP_DTYPE = None
    print(f"[Config] Speakers : {config.N_SPEAKERS}  |  "
          f"Epochs : {config.EPOCHS}  |  "
          f"Batch  : {config.BATCH_SIZE}  |  "
          f"LR     : {config.LEARNING_RATE}")

    train_loader, val_loader, test_loader, n_classes, _ = get_dataloaders(
        config.DATASET_PATH, config
    )

    all_results = []

    for model_name in models_to_run:
        set_seed(config.SEED)
        model = get_model(model_name, n_classes, config).to(device)

        if config.COMPILE_MODEL and device.type == "cuda":
            try:
                model = torch.compile(model)
                print(f"  [compile] torch.compile applied to {model_name}")
            except Exception as e:
                print(f"  [compile] skipped ({e})")

        result = train_model(model_name, model,
                             train_loader, val_loader, test_loader,
                             config, device)
        all_results.append(result)

        plot_training_curves(result, config.FIGURES_DIR)
        plot_confusion_matrix(result, config.FIGURES_DIR)
        save_report(result)

    # Aggregate plots (meaningful when >1 model trained)
    if len(all_results) > 1:
        print("\n[Plots] Generating aggregate figures ...")
        plot_model_comparison(all_results, config.FIGURES_DIR)
        plot_roc_curves(all_results, config.FIGURES_DIR)
        plot_summary_table(all_results, config.FIGURES_DIR)

    save_csv(all_results)
    print_summary(all_results)


if __name__ == "__main__":
    main()
