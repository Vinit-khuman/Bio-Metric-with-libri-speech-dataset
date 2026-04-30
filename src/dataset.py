"""
LibriSpeech dataset loader for speaker biometric authentication.

Directory structure expected:
    LibriSpeech/train-clean-100/
        {speaker_id}/
            {chapter_id}/
                {speaker_id}-{chapter_id}-{utterance_id}.flac
"""

import os
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader


# ── Discovery ──────────────────────────────────────────────────────────────────

def discover_speakers(dataset_path: str, n_speakers=None, min_samples: int = 10) -> dict:
    """
    Walk the LibriSpeech directory and return:
        { speaker_id (str) : [list of .flac file paths] }

    Args:
        dataset_path : path to train-clean-100/
        n_speakers   : keep only the first N sorted speakers (None = all)
        min_samples  : skip speakers with fewer files than this
    """
    root = Path(dataset_path)
    speaker_files: dict[str, list[str]] = {}

    for spk_dir in sorted(root.iterdir()):
        if not spk_dir.is_dir():
            continue
        flac_files = sorted(spk_dir.rglob("*.flac"))
        if len(flac_files) >= min_samples:
            speaker_files[spk_dir.name] = [str(f) for f in flac_files]

    if n_speakers is not None:
        keys = sorted(speaker_files.keys())[:n_speakers]
        speaker_files = {k: speaker_files[k] for k in keys}

    return speaker_files


# ── Split ──────────────────────────────────────────────────────────────────────

def split_dataset(
    speaker_files: dict,
    train_ratio: float = 0.70,
    val_ratio: float   = 0.15,
    seed: int          = 42,
):
    """
    Chapter-level stratified split — each recording session (chapter) goes
    entirely into ONE of train / val / test.  This prevents data leakage
    caused by near-identical acoustics across utterances in the same session.

    LibriSpeech path format:
        .../train-clean-100/{speaker_id}/{chapter_id}/{spk}-{ch}-XXXX.flac

    Returns:
        train, val, test : list of (file_path, label_int)
        label_map        : {speaker_id -> int}
    """
    rng = random.Random(seed)
    train, val, test = [], [], []

    speakers  = sorted(speaker_files.keys())
    label_map = {spk: idx for idx, spk in enumerate(speakers)}

    for spk, files in speaker_files.items():
        label = label_map[spk]

        # Group utterances by chapter (parent directory name)
        chapters: dict[str, list[str]] = {}
        for f in files:
            ch = os.path.basename(os.path.dirname(f))
            chapters.setdefault(ch, []).append(f)

        ch_list = sorted(chapters.keys())
        rng.shuffle(ch_list)
        n = len(ch_list)

        if n == 1:
            # Only one session — put everything in train
            for f in chapters[ch_list[0]]:
                train.append((f, label))
            continue

        n_val   = max(1, round(n * val_ratio))
        n_test  = max(1, round(n * (1 - train_ratio - val_ratio)))
        n_train = n - n_val - n_test
        if n_train < 1:          # edge case: 2 chapters → 1 train, 1 test
            n_train, n_val, n_test = 1, 0, 1

        for ch in ch_list[:n_train]:
            for f in chapters[ch]:
                train.append((f, label))
        for ch in ch_list[n_train : n_train + n_val]:
            for f in chapters[ch]:
                val.append((f, label))
        for ch in ch_list[n_train + n_val :]:
            for f in chapters[ch]:
                test.append((f, label))

    return train, val, test, label_map


# ── Dataset ────────────────────────────────────────────────────────────────────

class LibriSpeechDataset(Dataset):
    """
    Returns:
        mel  : FloatTensor (1, n_mels, T)  — normalised log-mel spectrogram
        label: int
    """

    def __init__(
        self,
        samples:         list,
        segment_samples: int,
        sample_rate:     int,
        n_mels:          int,
        n_fft:           int,
        win_length:      int,
        hop_length:      int,
        f_min:           float,
        f_max:           float,
        augment:         bool = False,
    ):
        self.samples         = samples
        self.segment_samples = segment_samples
        self.augment         = augment

        self.n_mels = n_mels
        self.mel_transform = T.MelSpectrogram(
            sample_rate = sample_rate,
            n_fft       = n_fft,
            win_length  = win_length,
            hop_length  = hop_length,
            f_min       = f_min,
            f_max       = f_max,
            n_mels      = n_mels,
            power       = 2.0,
        )
        self.amp_to_db = T.AmplitudeToDB(top_db=80)
        # SpecAugment transforms (applied on mel after normalisation)
        self.freq_mask = T.FrequencyMasking(freq_mask_param=15)
        self.time_mask = T.TimeMasking(time_mask_param=30)

    # ── helpers ────────────────────────────────────────────────────────────────

    def _load(self, path: str) -> torch.Tensor:
        # Use soundfile directly — compatible with torchaudio 2.11+ (no torchcodec needed)
        data, sr = sf.read(path, dtype="float32", always_2d=True)  # (T, C)
        wav = torch.from_numpy(data.T)           # (C, T)
        if wav.shape[0] > 1:                     # stereo → mono
            wav = wav.mean(dim=0, keepdim=True)
        if sr != self.mel_transform.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.mel_transform.sample_rate)
        return wav.squeeze(0)                    # (T_samples,)

    def _segment(self, wav: torch.Tensor) -> torch.Tensor:
        n = wav.shape[0]
        if n >= self.segment_samples:
            start = random.randint(0, n - self.segment_samples)
            return wav[start : start + self.segment_samples]
        # Shorter than target → tile
        reps = (self.segment_samples // n) + 1
        return wav.repeat(reps)[: self.segment_samples]

    def _augment(self, wav: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.5:
            wav = wav + torch.randn_like(wav) * 0.005
        if random.random() < 0.5:
            wav = wav * random.uniform(0.8, 1.2)
        return wav

    # ── Dataset API ────────────────────────────────────────────────────────────

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        wav = self._load(path)
        wav = self._segment(wav)
        if self.augment:
            wav = self._augment(wav)

        mel = self.mel_transform(wav)            # (n_mels, T)
        mel = self.amp_to_db(mel)
        mel = (mel - mel.mean()) / (mel.std() + 1e-9)   # instance norm

        if self.augment:
            mel = self.freq_mask(mel)
            mel = self.time_mask(mel)

        return mel.unsqueeze(0), label           # (1, n_mels, T)


# ── Convenience factory ────────────────────────────────────────────────────────

def get_dataloaders(dataset_path: str, cfg):
    """
    Args:
        dataset_path : path to train-clean-100/
        cfg          : config module
    Returns:
        train_loader, val_loader, test_loader, n_classes, label_map
    """
    speaker_files = discover_speakers(
        dataset_path,
        n_speakers  = cfg.N_SPEAKERS,
        min_samples = cfg.MIN_SAMPLES_PER_SPEAKER,
    )
    n_classes = len(speaker_files)
    print(f"[Dataset] {n_classes} speakers | "
          f"{sum(len(v) for v in speaker_files.values())} total utterances")

    train_s, val_s, test_s, label_map = split_dataset(
        speaker_files,
        train_ratio = cfg.TRAIN_RATIO,
        val_ratio   = cfg.VAL_RATIO,
        seed        = cfg.SEED,
    )
    print(f"[Dataset] Train={len(train_s)}  Val={len(val_s)}  Test={len(test_s)}")

    ds_kwargs = dict(
        segment_samples = cfg.SEGMENT_SAMPLES,
        sample_rate     = cfg.SAMPLE_RATE,
        n_mels          = cfg.N_MELS,
        n_fft           = cfg.N_FFT,
        win_length      = cfg.WIN_LENGTH,
        hop_length      = cfg.HOP_LENGTH,
        f_min           = cfg.F_MIN,
        f_max           = cfg.F_MAX,
    )
    train_ds = LibriSpeechDataset(train_s, augment=True,  **ds_kwargs)
    val_ds   = LibriSpeechDataset(val_s,   augment=False, **ds_kwargs)
    test_ds  = LibriSpeechDataset(test_s,  augment=False, **ds_kwargs)

    persistent = cfg.NUM_WORKERS > 0
    loader_kwargs = dict(
        batch_size         = cfg.BATCH_SIZE,
        num_workers        = cfg.NUM_WORKERS,
        pin_memory         = torch.cuda.is_available(),
        persistent_workers = persistent,
        prefetch_factor    = getattr(cfg, "PREFETCH_FACTOR", 2) if persistent else None,
    )
    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader, n_classes, label_map
