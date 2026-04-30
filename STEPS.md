# Voice Biometric Recognition System — Running Steps

## Overview

This project implements a **speaker biometric authentication system** that:
- Trains 6 deep-learning models on the LibriSpeech dataset
- Compares their performance (accuracy, EER, F1)
- Provides a full biometric pipeline: **enrollment → verification → identification**
- Includes an **interactive web UI** for recording voice samples directly from the browser

---

## Project Structure

```
Bio-Metric-with-libri-speech-dataset/
├── main.py                     # Train & evaluate all 6 models
├── app.py                      # Interactive web application (FastAPI)
├── demo.py                     # CLI demo (enroll / verify / identify from files)
├── config.py                   # All hyperparameters and paths
├── requirements.txt            # Python dependencies
├── STEPS.md                    # This file
│
├── frontend/                   # Web UI (served by app.py)
│   ├── index.html              # Main page — 3-tab layout
│   ├── style.css               # Dark glassmorphism design
│   └── app.js                  # AudioRecorder + API calls
│
├── src/
│   ├── biometric_system.py     # Core biometric engine (VoiceBiometricSystem)
│   ├── dataset.py              # LibriSpeech data loader
│   ├── trainer.py              # Training loop + EER computation
│   ├── visualization.py        # Plot generation
│   └── models/
│       ├── ecapa_tdnn.py       # Best model — ECAPA-TDNN (85.2% acc, 0.96% EER)
│       ├── resnet34_se.py      # ResNet-34 with Squeeze-Excitation
│       ├── tdnn_xvector.py     # Classic x-vector baseline
│       ├── cnn_bilstm_attn.py  # CNN-BiLSTM with attention
│       ├── conformer.py        # Conformer (conv + self-attention)
│       └── thin_resnet34.py    # Lightweight ResNet-34
│
├── LibriSpeech/
│   └── train-clean-100/        # Dataset (251 speakers, ~17k utterances)
│
└── results/
    ├── models/                 # Trained checkpoints (*_best.pt)
    ├── figures/                # Generated plots (PNG)
    ├── reports/                # Metrics CSV + per-model reports + training logs
    └── speaker_database.json   # Enrolled speaker registry (created at runtime)
```

---

## Step 1 — Environment Setup

### 1.1 Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 1.2 Install dependencies

```bash
pip install -r requirements.txt
```

| Package | Purpose |
|---------|---------|
| `torch ≥ 2.0` | Deep learning framework |
| `torchaudio ≥ 2.0` | Mel spectrogram, audio I/O |
| `soundfile` | FLAC/WAV loading |
| `scikit-learn` | Metrics (accuracy, F1, confusion matrix) |
| `scipy` | EER calculation |
| `matplotlib` | Visualisation |
| `numpy` | Numerical arrays |
| `tqdm` | Progress bars |
| `fastapi` | Web application backend |
| `uvicorn[standard]` | ASGI web server |
| `python-multipart` | Audio file uploads |

### 1.3 Verify GPU availability (optional but recommended)

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

> **Note:** If `torchaudio` is not found after installing requirements, install it manually to match your torch version:
> ```bash
> pip install torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
> ```

---

## Step 2 — Dataset

The dataset is already present in the project directory:
```
LibriSpeech/train-clean-100/
    {speaker_id}/
        {chapter_id}/
            {speaker_id}-{chapter_id}-{utterance_id}.flac
```
251 speakers, ~17,000 utterances total.

---

## Step 3 — Train the Models

### 3.1 Train all 6 models (full benchmark)

```bash
\
```

Trains: `ecapa_tdnn`, `resnet34_se`, `tdnn_xvector`, `cnn_bilstm_attn`, `conformer`, `thin_resnet34`

> **GPU (RTX 4000 Ada):** ~4–6 hours total · **CPU:** use `--epochs 5` for a quick test

### 3.2 Train a single model (recommended first run)

```bash
python main.py --model ecapa_tdnn
```

### 3.3 Quick test run

```bash
python main.py --model ecapa_tdnn --epochs 5 --batch-size 32
```

### 3.4 Fewer speakers (faster)

```bash
python main.py --model ecapa_tdnn --speakers 50
```

### 3.5 Regenerate plots from saved results (no retraining)

```bash
python main.py --compare
```

### CLI options

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `all` | Model name or `all` |
| `--speakers` | 251 | Override number of speakers |
| `--epochs` | 30 | Number of training epochs |
| `--batch-size` | 128 | Training batch size |
| `--lr` | 2e-4 | Learning rate |
| `--compare` | — | Regenerate comparison plots only |

> **RTX 4000 Ada estimate:** ~22–27 min per model · ~1h 47min – 2h 11min for all 6 at 30 epochs

---

## Step 4 — View Training Results

Results are written to `results/` automatically:

```
results/
├── models/
│   ├── ecapa_tdnn_best.pt           # Best checkpoint (highest val accuracy)
│   └── ...
├── figures/
│   ├── ecapa_tdnn_training.png      # Loss & accuracy curves
│   ├── model_comparison.png         # Side-by-side bar chart
│   ├── roc_curves.png               # ROC curves
│   ├── summary_table.png            # Metrics table image
│   └── *_confusion.png              # Per-model confusion matrices
└── reports/
    ├── metrics_summary.csv          # All results in one CSV
    ├── *_report.txt                 # Per-model classification reports
    └── *_training_log.txt           # Per-model training logs (epoch times + final metrics)
```

### Benchmark results (251 speakers, LibriSpeech train-clean-100)

| Model | Params | Test Accuracy | EER |
|-------|--------|--------------|-----|
| **ECAPA-TDNN** | 5.86M | **85.22%** | **0.96%** |
| CNN-BiLSTM-Attn | 30.09M | 84.58% | 1.08% |
| TDNN x-vector | 4.55M | 80.00% | 1.52% |
| ThinResNet34 | 5.45M | 78.76% | 1.88% |
| Conformer | 6.24M | 77.92% | 2.03% |
| ResNet34-SE | 21.62M | 75.97% | 2.35% |

---

## Step 5 — Launch the Interactive Web Application

The web app lets you **record voice directly from your browser** to enroll, verify, and identify speakers — no audio files needed.

### 5.1 Start the server

```bash
python app.py
```

Then open **http://localhost:8000** in your browser.

```
python app.py --port 8080          # change port
python app.py --host 0.0.0.0       # expose on local network
python app.py --reload             # auto-reload on code changes (dev mode)
```

> The app auto-loads the best available trained checkpoint (ECAPA-TDNN preferred).
> If no checkpoint exists, train a model first: `python main.py --model ecapa_tdnn`

### 5.2 Biometric Scoring Modes

The system automatically selects the scoring method based on how many speakers are enrolled:

| Enrolled Speakers | Scoring Mode | Threshold |
|---|---|---|
| < 3 | **Cosine Direct** — raw cosine similarity | 0.82 |
| ≥ 3 | **Z-Norm Cohort** — score normalised against all other enrolled speakers | 1.5 σ above mean |

Z-Norm prevents false accepts by requiring the test voice to stand out distinctly above the entire cohort — a voice that scores similarly against everyone (random/unknown) will be rejected.

The active mode is shown in the result panel (`// MODE: Z-NORM COHORT` or `// MODE: COSINE DIRECT`).

### 5.3 Web UI — What each section does

**Left sidebar — Speaker Registry**
- Lists all enrolled speakers with their initials avatar
- Click **✕** next to any name to remove them instantly
- **Similarity Threshold** slider — drag to adjust the raw cosine threshold

**Tab 1: Enroll Speaker**
1. Type a name or ID in the text field
2. Click **Start Recording** — a live waveform animates while you speak (speak clearly for 5–10 seconds)
3. Click **Stop Recording** — an audio preview appears so you can review it
4. Click **Enroll Speaker** — the speaker is saved to the registry and persisted to disk immediately
5. If the speaker already exists, you are asked whether to overwrite their template

**Tab 2: Verify (1:1)**
1. Select the claimed speaker from the dropdown
2. Record a voice sample
3. Click **Verify Identity**
4. Result shows **⊕ ACCESS GRANTED** or **⊗ ACCESS DENIED** with a similarity score bar and active scoring mode

**Tab 3: Identify (1:N)**
1. Record a voice sample (no need to specify who it is)
2. Click **Identify Speaker**
3. The system searches all enrolled speakers and returns ranked top-5 candidates
4. Displays **"◎ SUBJECT IDENTIFIED"** or **"◉ UNKNOWN SUBJECT"** with scores

### 5.4 Speaker Database Persistence

Enrolled speakers are saved automatically to `results/speaker_database.json` after every enrollment or deletion. They are reloaded on the next `python app.py` start — no re-enrollment needed after restarting.

### 5.5 REST API endpoints (used by the UI, also callable directly)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/status` | System status, model, enrolled count, thresholds, znorm_active flag |
| `GET` | `/api/speakers` | List all enrolled speakers |
| `POST` | `/api/enroll` | Enroll a speaker from audio upload (`speaker_name`, `audio`, `overwrite`) |
| `POST` | `/api/verify` | Verify claimed speaker — returns `accepted`, `score`, `znorm_active` |
| `POST` | `/api/identify` | Identify speaker (1:N) — returns `identified`, `score`, `top_k`, `znorm_active` |
| `DELETE` | `/api/speakers/{name}` | Remove a specific speaker |
| `DELETE` | `/api/speakers` | Clear all enrolled speakers |
| `POST` | `/api/threshold` | Update the similarity threshold |
| `POST` | `/api/reload` | Reload model checkpoint |

---

## Step 6 — CLI Demo (file-based, no browser required)

The `demo.py` script runs the same biometric pipeline using existing audio files.

### 6.1 Full end-to-end demo (enrolls 10 LibriSpeech speakers)

```bash
python demo.py
```

### 6.2 Options

```bash
python demo.py --model tdnn_xvector      # use a different model
python demo.py --n-speakers 20           # enroll more speakers
python demo.py --threshold 0.82          # set raw cosine threshold
python demo.py --enroll-files 15         # more training files per speaker
```

### 6.3 Verify a specific audio file

```bash
python demo.py --verify-file path/to/audio.flac --claimed-speaker 19
```

Output:
```
[Verify] Claimed speaker : 19
         Audio file      : path/to/audio.flac
         Score           : 0.8712
         Threshold       : 0.8200
         Decision        : ACCEPTED
```

### 6.4 Identify the speaker in an audio file

```bash
python demo.py --identify-file path/to/audio.flac
```

Output:
```
[Identify] Audio file : path/to/audio.flac
           Result     : 19  (score=0.8712)

  Top-3 candidates:
    1. 19     score=0.8712
    2. 26     score=0.4231
    3. 40     score=0.3118
```

---

## Step 7 — Use the Python API in Your Own Code

```python
import config
from src.biometric_system import VoiceBiometricSystem

# 1. Load system with trained model
system = VoiceBiometricSystem(
    model_name = "ecapa_tdnn",
    ckpt_path  = "results/models/ecapa_tdnn_best.pt",
    cfg        = config,
    n_classes  = 251,
    threshold  = 0.82,   # raw cosine threshold (used when <3 speakers enrolled)
)
# system.znorm_threshold = 1.5  # Z-norm threshold (used when ≥3 speakers enrolled)

# 2. Enroll a speaker from audio files
system.enroll("alice", [
    "LibriSpeech/train-clean-100/19/198/19-198-0001.flac",
    "LibriSpeech/train-clean-100/19/198/19-198-0002.flac",
])

# Or enroll from an entire speaker directory
system.enroll_from_dataset("LibriSpeech/train-clean-100/19", speaker_name="alice")

# 3. Remove a speaker
system.unenroll("alice")

# 4. Verify (1:1) — is this audio from "alice"?
accepted, score = system.verify("alice", "path/to/test.flac")
print(f"Accepted: {accepted}, Score: {score:.4f}")

# 5. Identify (1:N) — who is speaking?
name, score = system.identify("path/to/test.flac")

# 6. Top-K candidates
top3 = system.identify_top_k("path/to/test.flac", k=3)
for speaker, score in top3:
    print(f"  {speaker}: {score:.4f}")

# 7. Save / load speaker database
system.save_database("my_speakers.json")
system.load_database("my_speakers.json")

# 8. Calibrate threshold from labelled pairs
optimal_thr = system.calibrate_threshold(
    genuine_pairs  = [("a1.flac", "a2.flac")],   # same speaker
    impostor_pairs = [("a1.flac", "b1.flac")],   # different speakers
)

# 9. Evaluate on a labelled test set
results = system.evaluate([
    ("a1.flac", "a2.flac", 1),   # label=1 → same speaker
    ("a1.flac", "b1.flac", 0),   # label=0 → different speaker
])
print(f"Accuracy: {results['accuracy']:.1f}%  FAR: {results['far']:.2f}%  FRR: {results['frr']:.2f}%")
```

---

## Key Concepts

### Equal Error Rate (EER)
The threshold where False Accept Rate = False Reject Rate. Lower is better.
ECAPA-TDNN achieves **0.96% EER** on 251-speaker LibriSpeech.

### Cosine Similarity Threshold
Speaker embeddings are L2-normalised 256-d vectors. Similarity ∈ [−1, 1].
Genuine pairs typically score > 0.80; impostors < 0.5. Default raw cosine threshold: **0.82**.

### Z-Norm Cohort Scoring
When ≥3 speakers are enrolled, each verification score is Z-normalized against the scores of all other enrolled speakers. This prevents false accepts for voices that score uniformly high across the cohort (e.g. unknown speakers or noisy recordings). The Z-norm threshold is **1.5 σ** above the cohort mean.

### Enrollment Quality
Averaging multiple utterance embeddings per speaker produces a more robust template.
Recommend **5–15 utterances** (10–30 seconds total) per speaker for best accuracy.

### Audio Pipeline (Web UI)
The browser captures raw PCM via the Web Audio API → resamples to 16 kHz → encodes as WAV → uploads to the server. No plugins or ffmpeg required.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `No trained checkpoint found` | Run `python main.py --model ecapa_tdnn` first |
| `ModuleNotFoundError: torchaudio` | `pip install torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121` |
| `ModuleNotFoundError: fastapi` | `pip install fastapi uvicorn[standard] python-multipart` |
| `CUDA out of memory` | Reduce `--batch-size 32` or `--batch-size 16` |
| `No module named 'src'` | Run all commands from the project root directory |
| Microphone not working in browser | Use Chrome/Edge; allow microphone permission when prompted |
| Everyone gets ACCESS GRANTED | Enroll ≥3 speakers to activate Z-Norm mode; or raise threshold slider |
| Enrolled speakers gone after restart | Check `results/speaker_database.json` exists; ensure `results/` is writable |
| Enrollment error 500 | Check terminal — full traceback is printed; usually an audio read issue |
| Low identification accuracy | Speak clearly for 5–10 seconds during enrollment; enroll multiple times |
| Slow training on CPU | Use `--speakers 50 --epochs 10` for a quick test |

---

## Configuration Reference ([config.py](config.py))

| Parameter | Default | Description |
|-----------|---------|-------------|
| `N_SPEAKERS` | 251 | Number of speakers from LibriSpeech |
| `SAMPLE_RATE` | 16000 | Audio sample rate (Hz) |
| `SEGMENT_DURATION` | 3.0 | Seconds per training clip |
| `N_MELS` | 80 | Mel filterbank bins |
| `BATCH_SIZE` | 128 | Training batch size |
| `EPOCHS` | 30 | Max training epochs |
| `LEARNING_RATE` | 2e-4 | AdamW learning rate |
| `EMBEDDING_DIM` | 256 | Speaker embedding dimension |
| `EARLY_STOPPING_PATIENCE` | 7 | Epochs without improvement before stop |
| `MIXED_PRECISION` | True | bfloat16 autocast (requires CUDA) |
| `SEED` | 42 | Random seed for reproducibility |
