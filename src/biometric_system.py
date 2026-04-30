"""
Voice Biometric System
======================
Provides speaker enrollment, verification (1:1), and identification (1:N)
on top of any trained model checkpoint.

Usage
-----
    from src.biometric_system import VoiceBiometricSystem

    sys = VoiceBiometricSystem("ecapa_tdnn", "results/models/ecapa_tdnn_best.pt", cfg)
    sys.enroll("alice", ["alice1.flac", "alice2.flac", "alice3.flac"])
    accepted, score = sys.verify("alice", "test_audio.flac")
    name, score     = sys.identify("test_audio.flac")
"""

import os
import json
import pickle
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T

import config as cfg_module
from src.models import get_model


# ── Audio preprocessing ───────────────────────────────────────────────────────

def load_audio(path: str, sample_rate: int = 16000) -> torch.Tensor:
    """Load an audio file and return a mono waveform at the target sample rate."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.T)          # (C, T)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)  # stereo → mono
    if sr != sample_rate:
        wav = torchaudio.functional.resample(wav, sr, sample_rate)
    return wav.squeeze(0)                   # (T,)


def extract_mel(
    wav: torch.Tensor,
    sample_rate: int = 16000,
    n_mels: int = 80,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
    f_min: float = 20.0,
    f_max: float = 8000.0,
) -> torch.Tensor:
    """Convert waveform → normalised log-mel spectrogram (1, n_mels, T)."""
    mel_tf = T.MelSpectrogram(
        sample_rate=sample_rate, n_fft=n_fft, win_length=win_length,
        hop_length=hop_length, f_min=f_min, f_max=f_max,
        n_mels=n_mels, power=2.0,
    )
    amp_to_db = T.AmplitudeToDB(top_db=80)
    mel = amp_to_db(mel_tf(wav))            # (n_mels, T)
    mel = (mel - mel.mean()) / (mel.std() + 1e-9)
    return mel.unsqueeze(0)                 # (1, n_mels, T)


def segment_audio(wav: torch.Tensor, segment_samples: int) -> torch.Tensor:
    """Segment or tile audio to a fixed length."""
    n = wav.shape[0]
    if n >= segment_samples:
        start = (n - segment_samples) // 2   # take centre segment
        return wav[start: start + segment_samples]
    reps = (segment_samples // n) + 1
    return wav.repeat(reps)[:segment_samples]


# ── Core Biometric System ─────────────────────────────────────────────────────

class VoiceBiometricSystem:
    """
    Speaker biometric system supporting enrollment, verification, and identification.

    Parameters
    ----------
    model_name  : one of {ecapa_tdnn, resnet34_se, tdnn_xvector,
                          cnn_bilstm_attn, conformer, thin_resnet34}
    ckpt_path   : path to the trained .pt checkpoint
    cfg         : config module (imported from config.py)
    n_classes   : number of training classes (required to re-instantiate model head)
    threshold   : cosine similarity threshold for accept/reject decision (default 0.75)
    device      : torch.device; auto-detected if None
    """

    def __init__(
        self,
        model_name: str,
        ckpt_path: str,
        cfg=None,
        n_classes: int = 251,
        threshold: float = 0.82,
        device: torch.device = None,
    ):
        if cfg is None:
            cfg = cfg_module

        self.cfg             = cfg
        self.model_name      = model_name
        self.threshold       = threshold   # raw cosine threshold (used when <3 speakers)
        self.znorm_threshold = 1.5         # Z-norm threshold (used when ≥3 speakers)
        self.device          = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.enrolled: dict[str, np.ndarray] = {}   # name → mean embedding (256-dim)

        # Build model and load checkpoint
        self.model = get_model(model_name, n_classes, cfg).to(self.device)
        state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        print(f"[BiometricSystem] Loaded {model_name} from {ckpt_path}  |  device={self.device}")

    # ── Embedding extraction ──────────────────────────────────────────────────

    @torch.no_grad()
    def _embed_file(self, audio_path: str) -> np.ndarray:
        """Extract L2-normalised 256-dim embedding for one audio file."""
        wav = load_audio(audio_path, self.cfg.SAMPLE_RATE)
        wav = segment_audio(wav, self.cfg.SEGMENT_SAMPLES)
        mel = extract_mel(
            wav,
            sample_rate=self.cfg.SAMPLE_RATE,
            n_mels=self.cfg.N_MELS,
            n_fft=self.cfg.N_FFT,
            win_length=self.cfg.WIN_LENGTH,
            hop_length=self.cfg.HOP_LENGTH,
            f_min=self.cfg.F_MIN,
            f_max=self.cfg.F_MAX,
        )
        mel = mel.unsqueeze(0).to(self.device)      # (1, 1, n_mels, T)
        emb = self.model.get_embedding(mel)         # (1, 256)
        return emb.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def _embed_waveform(self, wav: torch.Tensor) -> np.ndarray:
        """Extract embedding from a raw waveform tensor (already at SAMPLE_RATE)."""
        wav = segment_audio(wav, self.cfg.SEGMENT_SAMPLES)
        mel = extract_mel(
            wav,
            sample_rate=self.cfg.SAMPLE_RATE,
            n_mels=self.cfg.N_MELS,
            n_fft=self.cfg.N_FFT,
            win_length=self.cfg.WIN_LENGTH,
            hop_length=self.cfg.HOP_LENGTH,
            f_min=self.cfg.F_MIN,
            f_max=self.cfg.F_MAX,
        )
        mel = mel.unsqueeze(0).to(self.device)
        emb = self.model.get_embedding(mel)
        return emb.squeeze(0).cpu().numpy()

    # ── Enrollment ────────────────────────────────────────────────────────────

    def enroll(self, speaker_name: str, audio_files: list[str]) -> None:
        """
        Register a speaker from one or more reference audio files.
        The mean of all per-file embeddings is stored as the speaker template.

        Parameters
        ----------
        speaker_name : unique name/ID for the speaker
        audio_files  : list of paths to reference .flac / .wav files
        """
        if not audio_files:
            raise ValueError("Provide at least one audio file for enrollment.")

        embeddings = []
        for f in audio_files:
            if not os.path.exists(f):
                raise FileNotFoundError(f"Audio file not found: {f}")
            emb = self._embed_file(f)
            embeddings.append(emb)

        # Mean embedding then re-normalise
        mean_emb = np.mean(embeddings, axis=0)
        mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-9)
        self.enrolled[speaker_name] = mean_emb
        print(f"[Enroll] '{speaker_name}' enrolled from {len(audio_files)} file(s).")

    def enroll_from_dataset(self, speaker_dir: str, speaker_name: str = None) -> None:
        """
        Enroll a speaker from all .flac files inside a directory.

        Parameters
        ----------
        speaker_dir  : path to directory containing .flac files
        speaker_name : display name; defaults to the directory basename
        """
        p = Path(speaker_dir)
        files = sorted(p.rglob("*.flac")) + sorted(p.rglob("*.wav"))
        if not files:
            raise ValueError(f"No .flac / .wav files found in {speaker_dir}")
        name = speaker_name or p.name
        self.enroll(name, [str(f) for f in files])

    def unenroll(self, speaker_name: str) -> None:
        """Remove a speaker from the database."""
        if speaker_name in self.enrolled:
            del self.enrolled[speaker_name]
            print(f"[Unenroll] '{speaker_name}' removed.")
        else:
            print(f"[Unenroll] Speaker '{speaker_name}' not found.")

    def list_speakers(self) -> list[str]:
        """Return names of all enrolled speakers."""
        return list(self.enrolled.keys())

    # ── Score normalization helpers ───────────────────────────────────────────

    def _raw_scores(self, test_emb: np.ndarray) -> dict[str, float]:
        """Cosine similarity of test_emb against every enrolled speaker."""
        return {n: float(np.dot(test_emb, e)) for n, e in self.enrolled.items()}

    def _znorm(self, scores: dict[str, float], exclude: str = None) -> dict[str, float]:
        """
        Z-normalize scores using cohort (all enrolled speakers except `exclude`).
        Requires ≥2 cohort members; returns raw scores unchanged otherwise.
        """
        cohort = [s for n, s in scores.items() if n != exclude]
        if len(cohort) < 2:
            return scores
        mu = float(np.mean(cohort))
        sd = float(np.std(cohort)) + 1e-9
        return {n: (s - mu) / sd for n, s in scores.items()}

    def _decide(self, raw_score: float, znorm_score: float, use_znorm: bool) -> bool:
        """Accept/reject using Z-norm when available, else raw cosine threshold."""
        if use_znorm:
            return znorm_score >= self.znorm_threshold
        return raw_score >= self.threshold

    # ── Verification (1 : 1) ─────────────────────────────────────────────────

    def verify(self, claimed_name: str, audio_path: str) -> tuple[bool, float]:
        """
        1-to-1 verification: does this audio match the claimed speaker?

        Uses Z-norm cohort scoring when ≥3 speakers enrolled for better
        discrimination of unseen speakers.  Falls back to raw cosine when
        fewer speakers are enrolled.

        Returns
        -------
        accepted : True if the speaker passes the biometric check
        score    : raw cosine similarity (0–1) for display
        """
        if claimed_name not in self.enrolled:
            raise KeyError(f"Speaker '{claimed_name}' is not enrolled.")

        test_emb  = self._embed_file(audio_path)
        raw       = self._raw_scores(test_emb)
        raw_score = raw[claimed_name]

        use_znorm   = len(self.enrolled) >= 3
        znorm       = self._znorm(raw, exclude=claimed_name) if use_znorm else raw
        znorm_score = znorm[claimed_name]

        accepted = self._decide(raw_score, znorm_score, use_znorm)
        return accepted, raw_score

    def verify_waveform(self, claimed_name: str, wav: torch.Tensor) -> tuple[bool, float]:
        """Same as verify() but accepts a raw waveform tensor."""
        if claimed_name not in self.enrolled:
            raise KeyError(f"Speaker '{claimed_name}' is not enrolled.")

        test_emb  = self._embed_waveform(wav)
        raw       = self._raw_scores(test_emb)
        raw_score = raw[claimed_name]

        use_znorm   = len(self.enrolled) >= 3
        znorm       = self._znorm(raw, exclude=claimed_name) if use_znorm else raw
        znorm_score = znorm[claimed_name]

        accepted = self._decide(raw_score, znorm_score, use_znorm)
        return accepted, raw_score

    # ── Identification (1 : N) ────────────────────────────────────────────────

    def identify(self, audio_path: str) -> tuple[str | None, float]:
        """
        1-to-N identification: find the closest enrolled speaker.

        Returns
        -------
        speaker_name : name of best matching speaker, or None if below threshold
        score        : raw cosine similarity of best match
        """
        if not self.enrolled:
            raise RuntimeError("No speakers enrolled. Call enroll() first.")

        test_emb  = self._embed_file(audio_path)
        raw       = self._raw_scores(test_emb)
        use_znorm = len(self.enrolled) >= 3
        decision  = self._znorm(raw) if use_znorm else raw

        best_name   = max(decision, key=decision.get)
        best_znorm  = decision[best_name]
        best_raw    = raw[best_name]

        accepted = self._decide(best_raw, best_znorm, use_znorm)
        return (best_name if accepted else None), best_raw

    def identify_top_k(self, audio_path: str, k: int = 3) -> list[tuple[str, float]]:
        """
        Return the top-k most similar enrolled speakers with raw cosine scores,
        ordered by Z-normalized score when ≥3 speakers enrolled.

        Returns
        -------
        list of (speaker_name, raw_cosine_score) sorted descending
        """
        if not self.enrolled:
            raise RuntimeError("No speakers enrolled. Call enroll() first.")

        test_emb  = self._embed_file(audio_path)
        raw       = self._raw_scores(test_emb)
        use_znorm = len(self.enrolled) >= 3
        order_by  = self._znorm(raw) if use_znorm else raw

        ranked = sorted(order_by.items(), key=lambda x: x[1], reverse=True)[:k]
        return [(name, raw[name]) for name, _ in ranked]

    # ── Persistence ───────────────────────────────────────────────────────────

    def save_database(self, path: str) -> None:
        """Save enrolled speaker database to disk."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        data = {
            "model_name":      self.model_name,
            "threshold":       self.threshold,
            "znorm_threshold": self.znorm_threshold,
            "enrolled":        {k: v.tolist() for k, v in self.enrolled.items()},
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[DB] Saved {len(self.enrolled)} speaker(s) to {path}")

    def load_database(self, path: str) -> None:
        """Load previously saved speaker database."""
        with open(path) as f:
            data = json.load(f)
        if data.get("model_name") != self.model_name:
            print(f"[Warning] DB was saved with model '{data.get('model_name')}', "
                  f"current model is '{self.model_name}'.")
        self.threshold       = data.get("threshold",       self.threshold)
        self.znorm_threshold = data.get("znorm_threshold", self.znorm_threshold)
        self.enrolled        = {k: np.array(v) for k, v in data["enrolled"].items()}
        print(f"[DB] Loaded {len(self.enrolled)} speaker(s) from {path}")
        print(f"[DB] Loaded {len(self.enrolled)} speaker(s) from {path}")

    # ── Threshold calibration ─────────────────────────────────────────────────

    def calibrate_threshold(
        self,
        genuine_pairs:  list[tuple[str, str]],
        impostor_pairs: list[tuple[str, str]],
        target_eer: bool = True,
    ) -> float:
        """
        Compute the optimal cosine threshold from labelled trial pairs.

        Parameters
        ----------
        genuine_pairs  : list of (audio_path_A, audio_path_B) same-speaker pairs
        impostor_pairs : list of (audio_path_A, audio_path_B) different-speaker pairs
        target_eer     : if True, set threshold to the EER point

        Returns
        -------
        optimal threshold (also updates self.threshold)
        """
        genuine_scores, impostor_scores = [], []

        for a, b in genuine_pairs:
            ea = self._embed_file(a)
            eb = self._embed_file(b)
            genuine_scores.append(float(np.dot(ea, eb)))

        for a, b in impostor_pairs:
            ea = self._embed_file(a)
            eb = self._embed_file(b)
            impostor_scores.append(float(np.dot(ea, eb)))

        all_scores = np.array(genuine_scores + impostor_scores)
        all_labels = np.array([1] * len(genuine_scores) + [0] * len(impostor_scores))

        thresholds = np.linspace(all_scores.min(), all_scores.max(), 200)
        best_thr, best_diff = 0.5, float("inf")

        for thr in thresholds:
            preds = (all_scores >= thr).astype(int)
            tp = ((preds == 1) & (all_labels == 1)).sum()
            fp = ((preds == 1) & (all_labels == 0)).sum()
            fn = ((preds == 0) & (all_labels == 1)).sum()
            tn = ((preds == 0) & (all_labels == 0)).sum()
            far = fp / (fp + tn + 1e-9)
            frr = fn / (fn + tp + 1e-9)
            diff = abs(far - frr)
            if diff < best_diff:
                best_diff = diff
                best_thr  = thr

        self.threshold = float(best_thr)
        print(f"[Calibrate] Optimal threshold = {self.threshold:.4f}  "
              f"(EER ≈ {(best_diff / 2 * 100):.2f}%)")
        return self.threshold

    # ── Batch evaluation ─────────────────────────────────────────────────────

    def evaluate(
        self,
        test_pairs: list[tuple[str, str, int]],
    ) -> dict:
        """
        Evaluate the system on a list of labelled trials.

        Parameters
        ----------
        test_pairs : list of (audio_path_A, audio_path_B, label)
                     label=1 → same speaker, label=0 → different speaker

        Returns
        -------
        dict with keys: accuracy, far, frr, eer_threshold, scores
        """
        scores, labels = [], []
        for a, b, label in test_pairs:
            ea = self._embed_file(a)
            eb = self._embed_file(b)
            scores.append(float(np.dot(ea, eb)))
            labels.append(label)

        scores = np.array(scores)
        labels = np.array(labels)
        preds  = (scores >= self.threshold).astype(int)

        tp = ((preds == 1) & (labels == 1)).sum()
        fp = ((preds == 1) & (labels == 0)).sum()
        fn = ((preds == 0) & (labels == 1)).sum()
        tn = ((preds == 0) & (labels == 0)).sum()

        acc = 100.0 * (tp + tn) / len(labels)
        far = 100.0 * fp / (fp + tn + 1e-9)
        frr = 100.0 * fn / (fn + tp + 1e-9)

        return {
            "accuracy":  acc,
            "far":       far,
            "frr":       frr,
            "threshold": self.threshold,
            "scores":    scores.tolist(),
            "labels":    labels.tolist(),
        }
