"""
Voice Biometric System — Interactive Demo
==========================================
Demonstrates speaker enrollment, verification, and identification
using a trained model checkpoint from results/models/.

Usage
-----
    # Run full demo with ECAPA-TDNN (best model) on LibriSpeech test speakers
    python demo.py

    # Choose a different model
    python demo.py --model tdnn_xvector

    # Specify number of demo speakers
    python demo.py --n-speakers 5

    # Verify a single audio file against enrolled speakers
    python demo.py --verify-file path/to/audio.flac --claimed-speaker alice

    # Identify speaker from an audio file
    python demo.py --identify-file path/to/audio.flac
"""

import os
import sys
import argparse
import random

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src.dataset import discover_speakers, split_dataset
from src.biometric_system import VoiceBiometricSystem


# ── Helpers ───────────────────────────────────────────────────────────────────

def banner(text: str):
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}")


def score_bar(score: float, width: int = 30) -> str:
    filled = int(score * width)
    bar = "█" * filled + "░" * (width - filled)
    return f"[{bar}] {score:.4f}"


# ── Demo Modes ────────────────────────────────────────────────────────────────

def demo_full(args):
    """
    End-to-end demo:
      1. Discover LibriSpeech speakers
      2. Enroll N speakers using their training utterances
      3. Run verification trials (genuine + impostor)
      4. Run identification on held-out utterances
    """
    banner("Voice Biometric System — Full Demo")

    # ── Load biometric system ──────────────────────────────────────────────────
    ckpt_path = os.path.join(config.MODELS_DIR, f"{args.model}_best.pt")
    if not os.path.exists(ckpt_path):
        print(f"[Error] Checkpoint not found: {ckpt_path}")
        print(f"        Train the model first with:  python main.py --model {args.model}")
        sys.exit(1)

    system = VoiceBiometricSystem(
        model_name = args.model,
        ckpt_path  = ckpt_path,
        cfg        = config,
        n_classes  = config.N_SPEAKERS,
        threshold  = args.threshold,
    )

    # ── Discover speakers & split ─────────────────────────────────────────────
    print(f"\n[Data] Discovering speakers in {config.DATASET_PATH} ...")
    speaker_files = discover_speakers(
        config.DATASET_PATH,
        n_speakers  = config.N_SPEAKERS,
        min_samples = config.MIN_SAMPLES_PER_SPEAKER,
    )
    train_s, val_s, test_s, label_map = split_dataset(
        speaker_files,
        train_ratio = config.TRAIN_RATIO,
        val_ratio   = config.VAL_RATIO,
        seed        = config.SEED,
    )

    # Build per-speaker file lists for train and test
    speakers = list(speaker_files.keys())[:args.n_speakers]

    # Group test files by speaker
    test_by_speaker: dict[str, list[str]] = {spk: [] for spk in speakers}
    for path, label in test_s:
        spk = speakers[label] if label < len(speakers) else None
        if spk and spk in test_by_speaker:
            test_by_speaker[spk].append(path)

    # Build train file lists for enrollment
    train_by_speaker: dict[str, list[str]] = {spk: [] for spk in speakers}
    for path, label in train_s:
        spk = speakers[label] if label < len(speakers) else None
        if spk and spk in train_by_speaker:
            train_by_speaker[spk].append(path)

    # ── Enrollment ────────────────────────────────────────────────────────────
    banner("Step 1 — Speaker Enrollment")
    enrolled_speakers = []
    for spk in speakers:
        enroll_files = train_by_speaker[spk][:args.enroll_files]
        if not enroll_files:
            print(f"  [Skip] '{spk}' — no training files available")
            continue
        system.enroll(spk, enroll_files)
        enrolled_speakers.append(spk)

    print(f"\n  Enrolled {len(enrolled_speakers)} speaker(s): {enrolled_speakers}")

    # ── Verification ─────────────────────────────────────────────────────────
    banner("Step 2 — Verification Trials (1:1)")

    genuine_results, impostor_results = [], []

    # Genuine trials: correct speaker
    print("\n  [Genuine Trials] — Same speaker")
    print(f"  {'Speaker':<15} {'File':<35} {'Score':<38} {'Decision'}")
    print(f"  {'-'*100}")
    for spk in enrolled_speakers[:5]:
        test_files = test_by_speaker[spk]
        if not test_files:
            continue
        f = test_files[0]
        accepted, score = system.verify(spk, f)
        result = "ACCEPT ✓" if accepted else "REJECT ✗"
        print(f"  {spk:<15} {os.path.basename(f):<35} {score_bar(score):<38} {result}")
        genuine_results.append((accepted, score))

    # Impostor trials: wrong speaker
    print(f"\n  [Impostor Trials] — Different speaker (should REJECT)")
    print(f"  {'Claimed':<15} {'Actual File Owner':<18} {'Score':<38} {'Decision'}")
    print(f"  {'-'*100}")
    for i, spk in enumerate(enrolled_speakers[:5]):
        # claim to be spk but use audio from the NEXT speaker
        actual_spk = enrolled_speakers[(i + 1) % len(enrolled_speakers)]
        test_files = test_by_speaker[actual_spk]
        if not test_files:
            continue
        f = test_files[0]
        accepted, score = system.verify(spk, f)
        result = "ACCEPT ✗ (FA!)" if accepted else "REJECT ✓"
        print(f"  {spk:<15} {actual_spk:<18} {score_bar(score):<38} {result}")
        impostor_results.append((accepted, score))

    # Summary
    if genuine_results:
        g_acc = sum(1 for a, _ in genuine_results if a) / len(genuine_results) * 100
        g_avg = np.mean([s for _, s in genuine_results])
        print(f"\n  Genuine  — Accept rate: {g_acc:.0f}%  |  Avg score: {g_avg:.4f}")
    if impostor_results:
        i_acc = sum(1 for a, _ in impostor_results if not a) / len(impostor_results) * 100
        i_avg = np.mean([s for _, s in impostor_results])
        print(f"  Impostor — Reject rate: {i_acc:.0f}%  |  Avg score: {i_avg:.4f}")

    # ── Identification ────────────────────────────────────────────────────────
    banner("Step 3 — Speaker Identification (1:N)")

    print(f"\n  {'True Speaker':<20} {'Identified As':<20} {'Score':<38} {'Correct?'}")
    print(f"  {'-'*100}")

    correct = 0
    total   = 0
    for spk in enrolled_speakers[:8]:
        test_files = test_by_speaker[spk]
        if not test_files:
            continue
        f = test_files[0]
        identified, score = system.identify(f)
        correct += (identified == spk)
        total   += 1
        match = "✓" if identified == spk else "✗"
        id_name = identified if identified else "UNKNOWN"
        print(f"  {spk:<20} {id_name:<20} {score_bar(score):<38} {match}")

    if total:
        print(f"\n  Identification accuracy: {correct}/{total} = {correct/total*100:.0f}%")

    # ── Top-K Identification ──────────────────────────────────────────────────
    banner("Step 4 — Top-3 Speaker Ranking")
    spk_demo = enrolled_speakers[0]
    test_file = test_by_speaker[spk_demo][0] if test_by_speaker[spk_demo] else None
    if test_file:
        top3 = system.identify_top_k(test_file, k=3)
        print(f"\n  Query audio: {os.path.basename(test_file)} (true speaker: {spk_demo})\n")
        for rank, (name, score) in enumerate(top3, 1):
            marker = " ← TRUE" if name == spk_demo else ""
            print(f"    Rank {rank}: {name:<20} {score_bar(score)}{marker}")

    # ── Save / load database ─────────────────────────────────────────────────
    banner("Step 5 — Database Persistence")
    db_path = os.path.join(config.RESULTS_DIR, "speaker_database.json")
    system.save_database(db_path)

    # Demonstrate reload
    system2 = VoiceBiometricSystem(
        model_name = args.model,
        ckpt_path  = ckpt_path,
        cfg        = config,
        n_classes  = config.N_SPEAKERS,
    )
    system2.load_database(db_path)
    print(f"  Re-loaded {len(system2.enrolled)} speakers successfully.")

    banner("Demo Complete")
    print(f"  Model      : {args.model}")
    print(f"  Threshold  : {args.threshold}")
    print(f"  Database   : {db_path}")
    print(f"  Figures    : {config.FIGURES_DIR}")
    print()


def demo_verify_file(args):
    """Verify a single audio file against a claimed speaker."""
    ckpt_path = os.path.join(config.MODELS_DIR, f"{args.model}_best.pt")
    system = VoiceBiometricSystem(
        model_name = args.model,
        ckpt_path  = ckpt_path,
        cfg        = config,
        n_classes  = config.N_SPEAKERS,
        threshold  = args.threshold,
    )

    db_path = os.path.join(config.RESULTS_DIR, "speaker_database.json")
    if os.path.exists(db_path):
        system.load_database(db_path)
    else:
        print("[Error] No speaker database found. Run the full demo first: python demo.py")
        sys.exit(1)

    print(f"\n[Verify] Claimed speaker : {args.claimed_speaker}")
    print(f"         Audio file      : {args.verify_file}")

    accepted, score = system.verify(args.claimed_speaker, args.verify_file)
    decision = "ACCEPTED" if accepted else "REJECTED"
    print(f"         Score           : {score:.4f}")
    print(f"         Threshold       : {system.threshold:.4f}")
    print(f"         Decision        : {decision}")


def demo_identify_file(args):
    """Identify the speaker in a single audio file."""
    ckpt_path = os.path.join(config.MODELS_DIR, f"{args.model}_best.pt")
    system = VoiceBiometricSystem(
        model_name = args.model,
        ckpt_path  = ckpt_path,
        cfg        = config,
        n_classes  = config.N_SPEAKERS,
        threshold  = args.threshold,
    )

    db_path = os.path.join(config.RESULTS_DIR, "speaker_database.json")
    if os.path.exists(db_path):
        system.load_database(db_path)
    else:
        print("[Error] No speaker database found. Run the full demo first: python demo.py")
        sys.exit(1)

    print(f"\n[Identify] Audio file : {args.identify_file}")

    top3 = system.identify_top_k(args.identify_file, k=3)
    best_name, best_score = top3[0]

    if best_score < system.threshold:
        print(f"           Result    : UNKNOWN speaker (best score {best_score:.4f} < threshold {system.threshold:.4f})")
    else:
        print(f"           Result    : {best_name}  (score={best_score:.4f})")
        print(f"\n  Top-3 candidates:")
        for rank, (name, score) in enumerate(top3, 1):
            print(f"    {rank}. {name:<25} score={score:.4f}")


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Voice Biometric System Demo")
    p.add_argument("--model",       type=str, default="ecapa_tdnn",
                   help="Model checkpoint to use (default: ecapa_tdnn)")
    p.add_argument("--threshold",   type=float, default=0.82,
                   help="Cosine similarity threshold (default: 0.82)")
    p.add_argument("--n-speakers",  type=int, default=10,
                   help="Number of speakers to enroll in demo (default: 10)")
    p.add_argument("--enroll-files", type=int, default=10,
                   help="Training files per speaker used for enrollment (default: 10)")
    p.add_argument("--verify-file",  type=str, default=None,
                   help="Path to audio file to verify against --claimed-speaker")
    p.add_argument("--claimed-speaker", type=str, default=None,
                   help="Claimed speaker name for --verify-file mode")
    p.add_argument("--identify-file",   type=str, default=None,
                   help="Path to audio file to identify (1:N search)")
    return p.parse_args()


def main():
    args = parse_args()

    if args.verify_file:
        if not args.claimed_speaker:
            print("[Error] --verify-file requires --claimed-speaker")
            sys.exit(1)
        demo_verify_file(args)
    elif args.identify_file:
        demo_identify_file(args)
    else:
        demo_full(args)


if __name__ == "__main__":
    main()
