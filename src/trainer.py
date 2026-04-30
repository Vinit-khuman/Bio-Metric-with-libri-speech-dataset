"""
Training, evaluation, and metric computation for speaker authentication.

Metrics reported per model
--------------------------
- Train / Val / Test accuracy
- Macro-averaged Precision, Recall, F1
- Equal Error Rate (EER)  — computed from per-class softmax scores
- Best validation accuracy (for model selection)
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)
from scipy.optimize import brentq
from scipy.interpolate import interp1d


# ── EER helper ────────────────────────────────────────────────────────────────

def compute_eer(labels: np.ndarray, scores: np.ndarray) -> float:
    """
    Compute Equal Error Rate (EER) for speaker identification.

    For each speaker class c, we create a binary verification trial:
        positive = samples whose true label is c (score = P(class=c))
        negative = all others

    We then sweep a threshold and find the point where
    False Accept Rate (FAR) == False Reject Rate (FRR).

    Args:
        labels : int array (N,) — ground-truth speaker labels
        scores : float array (N, n_classes) — softmax probabilities

    Returns:
        Mean EER across all speakers (0–100 %).
    """
    n_classes = scores.shape[1]
    eers = []
    for c in range(n_classes):
        bin_labels = (labels == c).astype(int)
        if bin_labels.sum() == 0:
            continue
        pos_scores = scores[:, c]

        thresholds  = np.sort(np.unique(pos_scores))[::-1]
        far_list, frr_list = [], []
        for thr in thresholds:
            pred_pos = (pos_scores >= thr).astype(int)
            tp = ((pred_pos == 1) & (bin_labels == 1)).sum()
            fp = ((pred_pos == 1) & (bin_labels == 0)).sum()
            fn = ((pred_pos == 0) & (bin_labels == 1)).sum()
            tn = ((pred_pos == 0) & (bin_labels == 0)).sum()
            far = fp / (fp + tn + 1e-9)
            frr = fn / (fn + tp + 1e-9)
            far_list.append(far)
            frr_list.append(frr)

        far_arr = np.array(far_list)
        frr_arr = np.array(frr_list)
        # Find the EER via interpolation
        try:
            eer = brentq(lambda x: interp1d(far_arr, frr_arr - x)(x), 0, 1)
        except (ValueError, Exception):
            eer = (far_arr + frr_arr).min() / 2   # fallback
        eers.append(eer * 100)

    return float(np.mean(eers)) if eers else 50.0


# ── Single epoch ──────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, device, optimizer=None, grad_clip=5.0, amp_dtype=None):
    """
    Run one epoch.  If optimizer is provided → training mode; else → eval mode.

    Args:
        amp_dtype : torch.bfloat16 / torch.float16 to enable autocast, or None to disable.

    Returns:
        avg_loss  : float
        accuracy  : float  (0–100 %)
        all_preds : np.ndarray (N,)
        all_labels: np.ndarray (N,)
        all_probs : np.ndarray (N, n_classes)
    """
    is_train  = optimizer is not None
    use_amp   = amp_dtype is not None and device.type == "cuda"
    model.train(is_train)

    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []

    with torch.set_grad_enabled(is_train):
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(x)
                loss   = criterion(logits, y)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            # Cast to float32 before softmax for numerical stability
            probs = torch.softmax(logits.detach().float(), dim=-1)
            preds = probs.argmax(dim=-1)

            total_loss  += loss.item() * x.size(0)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(y.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    all_preds  = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    all_probs  = np.concatenate(all_probs)
    avg_loss   = total_loss / len(all_labels)
    accuracy   = 100.0 * (all_preds == all_labels).mean()

    return avg_loss, accuracy, all_preds, all_labels, all_probs


# ── Full training pipeline ────────────────────────────────────────────────────

def train_model(
    model_name:   str,
    model:        nn.Module,
    train_loader,
    val_loader,
    test_loader,
    cfg,
    device:       torch.device,
) -> dict:
    """
    Train one model to completion with:
      - AdamW + CosineAnnealingLR
      - Label-smoothing cross-entropy
      - Early stopping (patience = cfg.EARLY_STOPPING_PATIENCE)
      - Best-checkpoint saving

    Returns a dict with full history and final test metrics.
    """
    criterion  = nn.CrossEntropyLoss(label_smoothing=cfg.LABEL_SMOOTHING)
    optimizer  = AdamW(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    scheduler  = CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS, eta_min=1e-6)
    ckpt_path  = os.path.join(cfg.MODELS_DIR, f"{model_name}_best.pt")

    # bfloat16 autocast — no GradScaler needed (bfloat16 has float32 dynamic range)
    amp_dtype  = getattr(cfg, "_AMP_DTYPE", None) if getattr(cfg, "MIXED_PRECISION", False) else None

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss":   [], "val_acc":  [],
    }
    best_val_acc  = -1.0
    patience_cnt  = 0

    # ── log file setup ────────────────────────────────────────────────────────
    log_path = os.path.join(cfg.REPORTS_DIR, f"{model_name}_training_log.txt")
    os.makedirs(cfg.REPORTS_DIR, exist_ok=True)
    run_start = time.time()

    def _log(msg: str):
        print(msg)
        with open(log_path, "a", encoding="utf-8") as _f:
            _f.write(msg + "\n")

    header = (
        f"\n{'='*60}\n"
        f"  Training : {model_name.upper()}\n"
        f"  Params   : {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n"
        f"  Started  : {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"{'='*60}"
    )
    _log(header)

    for epoch in range(1, cfg.EPOCHS + 1):
        t0 = time.time()

        tr_loss, tr_acc, _, _, _  = run_epoch(model, train_loader, criterion, device, optimizer, cfg.GRADIENT_CLIP, amp_dtype)
        vl_loss, vl_acc, _, _, _  = run_epoch(model, val_loader,   criterion, device, amp_dtype=amp_dtype)

        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(vl_loss)
        history["val_acc"].append(vl_acc)

        elapsed = time.time() - t0
        _log(f"  Epoch {epoch:02d}/{cfg.EPOCHS} | "
             f"Train Loss={tr_loss:.4f} Acc={tr_acc:.1f}% | "
             f"Val Loss={vl_loss:.4f} Acc={vl_acc:.1f}% | "
             f"{elapsed:.1f}s")

        # ── checkpoint ────────────────────────────────────────────────────────
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            patience_cnt = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_cnt += 1
            if patience_cnt >= cfg.EARLY_STOPPING_PATIENCE:
                _log(f"  Early stopping at epoch {epoch}  "
                     f"(best val acc={best_val_acc:.1f}%)")
                break

    # ── load best checkpoint for test evaluation ───────────────────────────────
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    _, test_acc, preds, labels, probs = run_epoch(model, test_loader, criterion, device, amp_dtype=amp_dtype)
    eer   = compute_eer(labels, probs)
    prec  = 100.0 * precision_score(labels, preds, average="macro", zero_division=0)
    rec   = 100.0 * recall_score(   labels, preds, average="macro", zero_division=0)
    f1    = 100.0 * f1_score(       labels, preds, average="macro", zero_division=0)
    clf_report = classification_report(labels, preds, zero_division=0)
    cm         = confusion_matrix(labels, preds)

    total_time = time.time() - run_start
    h, rem = divmod(int(total_time), 3600)
    m, s   = divmod(rem, 60)
    _log(f"\n  Test Results — {model_name}")
    _log(f"    Accuracy  : {test_acc:.2f}%")
    _log(f"    Precision : {prec:.2f}%   Recall: {rec:.2f}%   F1: {f1:.2f}%")
    _log(f"    EER       : {eer:.2f}%")
    _log(f"    Total runtime : {h:02d}h {m:02d}m {s:02d}s")
    _log(f"  Finished  : {time.strftime('%Y-%m-%d %H:%M:%S')}")

    return {
        "model_name":    model_name,
        "history":       history,
        "best_val_acc":  best_val_acc,
        "test_acc":      test_acc,
        "precision":     prec,
        "recall":        rec,
        "f1":            f1,
        "eer":           eer,
        "preds":         preds,
        "labels":        labels,
        "probs":         probs,
        "clf_report":    clf_report,
        "conf_matrix":   cm,
        "n_params":      sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
