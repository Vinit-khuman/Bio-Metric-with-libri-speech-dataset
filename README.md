# Voice Biometric Recognition System

A complete **speaker biometric authentication system** built on 6 state-of-the-art deep learning architectures, trained on the LibriSpeech dataset. Includes an interactive web application for real-time voice enrollment, verification, and identification directly from the browser.

---

## Features

- **6 deep learning models** trained from scratch and benchmarked side-by-side
- **Interactive web UI** — record voice samples in the browser; no audio files needed
- **Speaker enrollment** — register any number of speakers from recorded or file-based audio
- **1:1 Verification** — confirm whether a voice sample matches a claimed speaker
- **1:N Identification** — find the closest speaker from the full registry
- **Z-Norm Cohort Scoring** — automatic false-accept prevention when ≥3 speakers enrolled
- **Training log files** — per-epoch timing, loss, and accuracy saved to `results/reports/`
- **Live waveform visualiser** during recording
- **Persistent speaker database** saved as JSON — survives server restarts
- **Adjustable similarity threshold** with real-time UI control

---

## Models Compared

| # | Model | Architecture | Params |
|---|-------|-------------|--------|
| 1 | **ECAPA-TDNN** | Multi-scale Res2Net + SE + Attentive Stats Pooling | ~5.8M |
| 2 | **ResNet34-SE** | 2D CNN on mel-spectrogram + Squeeze-Excitation | ~21.6M |
| 3 | **TDNN x-vector** | Time-Delay NN with dilation + Statistics Pooling | ~4.5M |
| 4 | **CNN-BiLSTM-Attn** | CNN frontend → BiLSTM → Self-Attention pooling | ~30M |
| 5 | **Conformer** | Multi-Head Self-Attention + Depthwise Conv hybrid | ~6.2M |
| 6 | **ThinResNet34** | Lightweight 2D ResNet baseline (no SE blocks) | ~5.4M |

---

## Benchmark Results

Trained on LibriSpeech `train-clean-100`, 251 speakers, chapter-level split.

| Model | Params | Test Accuracy | F1 (macro) | EER |
|-------|--------|:------------:|:----------:|:---:|
| **ECAPA-TDNN** | 5.86M | **85.22%** | **70.40%** | **0.96%** |
| CNN-BiLSTM-Attn | 30.09M | 84.58% | 71.05% | 1.08% |
| TDNN x-vector | 4.55M | 80.00% | 65.12% | 1.52% |
| ThinResNet34 | 5.45M | 78.76% | 64.08% | 1.88% |
| Conformer | 6.24M | 77.92% | 63.57% | 2.03% |
| ResNet34-SE | 21.62M | 75.97% | 62.50% | 2.35% |

### Model Comparison

![Model Comparison](results/figures/model_comparison.png)

![Summary Table](results/figures/summary_table.png)

### ROC Curves

![ROC Curves](results/figures/roc_curves.png)

### Training Curves & Confusion Matrices

<details>
<summary>ECAPA-TDNN (Best Model — 85.22% accuracy, 0.96% EER)</summary>

![ECAPA-TDNN Training](results/figures/ecapa_tdnn_training.png)
![ECAPA-TDNN Confusion](results/figures/ecapa_tdnn_confusion.png)

</details>

<details>
<summary>CNN-BiLSTM-Attn</summary>

![CNN-BiLSTM-Attn Training](results/figures/cnn_bilstm_attn_training.png)
![CNN-BiLSTM-Attn Confusion](results/figures/cnn_bilstm_attn_confusion.png)

</details>

<details>
<summary>TDNN x-vector</summary>

![TDNN x-vector Training](results/figures/tdnn_xvector_training.png)
![TDNN x-vector Confusion](results/figures/tdnn_xvector_confusion.png)

</details>

<details>
<summary>ThinResNet34</summary>

![ThinResNet34 Training](results/figures/thin_resnet34_training.png)
![ThinResNet34 Confusion](results/figures/thin_resnet34_confusion.png)

</details>

<details>
<summary>Conformer</summary>

![Conformer Training](results/figures/conformer_training.png)
![Conformer Confusion](results/figures/conformer_confusion.png)

</details>

<details>
<summary>ResNet34-SE</summary>

![ResNet34-SE Training](results/figures/resnet34_se_training.png)
![ResNet34-SE Confusion](results/figures/resnet34_se_confusion.png)

</details>

---

## Project Structure

```
Bio-Metric-with-libri-speech-dataset/
├── main.py                     # Train & evaluate all 6 models
├── app.py                      # Interactive web application (FastAPI)
├── demo.py                     # CLI demo (file-based biometric pipeline)
├── config.py                   # All hyperparameters and paths
├── requirements.txt            # Python dependencies
├── STEPS.md                    # Detailed running steps
│
├── frontend/                   # Web UI (served by app.py)
│   ├── index.html              # Main page — 3-tab layout
│   ├── style.css               # Dark glassmorphism design
│   └── app.js                  # AudioRecorder + API calls
│
├── src/
│   ├── biometric_system.py     # VoiceBiometricSystem — enroll/verify/identify
│   ├── dataset.py              # LibriSpeech loader + SpecAugment
│   ├── trainer.py              # Training loop + EER computation
│   ├── visualization.py        # Plots (training curves, ROC, confusion matrix)
│   └── models/
│       ├── ecapa_tdnn.py
│       ├── resnet34_se.py
│       ├── tdnn_xvector.py
│       ├── cnn_bilstm_attn.py
│       ├── conformer.py
│       └── thin_resnet34.py
│
├── LibriSpeech/
│   └── train-clean-100/        # 251 speakers, ~17k utterances
│
└── results/
    ├── models/                 # Trained checkpoints (*_best.pt)
    ├── figures/                # Generated plots (PNG)
    ├── reports/                # metrics_summary.csv + per-model reports + training logs
    └── speaker_database.json   # Enrolled speaker registry (persists across restarts)
```

---

## Pretrained Models

Trained checkpoints are available in the [GitHub Releases](../../releases) section.

Download the `.pt` file for your chosen model and place it in `results/models/`.

| Model | File | Size |
|-------|------|------|
| ECAPA-TDNN | `ecapa_tdnn_best.pt` | 23 MB |
| CNN-BiLSTM-Attn | `cnn_bilstm_attn_best.pt` | 115 MB |
| TDNN x-vector | `tdnn_xvector_best.pt` | 18 MB |
| ThinResNet34 | `thin_resnet34_best.pt` | 21 MB |
| Conformer | `conformer_best.pt` | 24 MB |
| ResNet34-SE | `resnet34_se_best.pt` | 84 MB |

---

## Setup

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# 2. Install dependencies
pip install -r requirements.txt

# If torchaudio is not found, install it manually to match your torch build:
pip install torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

**Python 3.10+ and PyTorch 2.0+ required. CUDA GPU recommended.**

---

## Quick Start

### Step 1 — Train a model

```bash
python main.py --model ecapa_tdnn          # train best model only
python main.py                             # train all 6 models
python main.py --model ecapa_tdnn --epochs 5 --batch-size 32   # quick test
```

### Step 2 — Launch the web application

```bash
python app.py
```

Open **http://localhost:8000** in your browser.

### Step 3 — Enroll, verify, identify

Use the browser UI to:
1. **Enroll** — type a name, click Record, speak, click Enroll
2. **Verify** — select the claimed speaker, record, verify
3. **Identify** — record a voice, find the closest match across all enrolled speakers

---

## Web Application

The interactive frontend is served automatically by `app.py`.

| Tab | Function |
|-----|---------|
| **Enroll Speaker** | Record voice → register speaker; record again to update |
| **Verify (1:1)** | Claimed speaker + recording → ACCEPTED / REJECTED + score bar |
| **Identify (1:N)** | Recording → ranked top-5 candidates with similarity scores |

The sidebar shows all enrolled speakers. Click **✕** to remove any speaker. The **Similarity Threshold** slider (default 0.82) controls the raw cosine accept/reject boundary.

**Scoring mode** is shown in every result panel:
- `// MODE: COSINE DIRECT` — used when fewer than 3 speakers are enrolled (raw cosine ≥ 0.82)
- `// MODE: Z-NORM COHORT` — used when 3 or more speakers enrolled (score must be ≥ 1.5 σ above all other enrolled speakers)

### REST API

```
GET    /api/status                  Status, model, enrolled count, znorm_active flag
GET    /api/speakers                List enrolled speakers
POST   /api/enroll                  Enroll speaker (speaker_name, audio, overwrite)
POST   /api/verify                  1:1 verification → accepted, score, znorm_active
POST   /api/identify                1:N identification → identified, score, top_k
DELETE /api/speakers/{name}         Remove a speaker
DELETE /api/speakers                Clear all speakers
POST   /api/threshold               Update similarity threshold
POST   /api/reload                  Reload model checkpoint
```

---

## Training Options

```bash
python main.py --model ecapa_tdnn           # single model
python main.py --model all --speakers 50    # fewer speakers (faster)
python main.py --model conformer --epochs 20 --batch-size 16 --lr 1e-4
python main.py --compare                    # regenerate plots from saved CSV
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `all` | Model name or `all` |
| `--speakers` | 251 | Number of speakers to use |
| `--epochs` | 30 | Training epochs |
| `--batch-size` | 128 | Batch size |
| `--lr` | 2e-4 | Learning rate |
| `--compare` | — | Plots only, no retraining |

> **Training logs** are saved per model to `results/reports/{model}_training_log.txt` — includes per-epoch timing, loss/accuracy, and total runtime.

---

## CLI Demo (file-based)

```bash
python demo.py                                          # full pipeline, 10 speakers
python demo.py --model tdnn_xvector --n-speakers 20
python demo.py --verify-file audio.flac --claimed-speaker alice
python demo.py --identify-file audio.flac
```

---

## Python API

```python
import config
from src.biometric_system import VoiceBiometricSystem

system = VoiceBiometricSystem(
    model_name="ecapa_tdnn",
    ckpt_path="results/models/ecapa_tdnn_best.pt",
    cfg=config, n_classes=251,
    threshold=0.82,        # raw cosine threshold (< 3 speakers)
    # znorm_threshold=1.5  # Z-norm threshold (≥ 3 speakers, set automatically)
)

system.enroll("alice", ["utt1.flac", "utt2.flac"])
system.enroll_from_dataset("LibriSpeech/train-clean-100/19", speaker_name="bob")

accepted, score = system.verify("alice", "test.flac")
name, score     = system.identify("test.flac")
top5            = system.identify_top_k("test.flac", k=5)

system.unenroll("alice")
system.save_database("speakers.json")
system.load_database("speakers.json")
```

---

## Key Design Decisions

- **Chapter-level train/val/test split** — prevents acoustic leakage from the same recording session
- **SpecAugment** — frequency and time masking to reduce overfitting
- **Attentive Statistics Pooling** — attention-weighted mean + std for variable-length input
- **L2-normalised 256-d embeddings** — cosine similarity for verification/identification
- **Z-Norm Cohort Scoring** — false-accept prevention for unseen speakers; activates automatically when ≥3 speakers enrolled
- **AdamW + CosineAnnealingLR** with early stopping (patience = 7)
- **Label smoothing 0.1** and **Dropout 0.2** for better generalisation
- **EER** computed via one-vs-rest binary classification per speaker
- **Web Audio API** in the browser — raw PCM captured, resampled to 16 kHz, encoded as WAV client-side; no server-side audio conversion needed
- **Training logs** written per model with epoch-level timing, loss, and total runtime

---

## Dataset

**LibriSpeech train-clean-100** — 251 speakers, ~17,000 utterances  
Already present in the project directory at `LibriSpeech/train-clean-100/`.  
Source: [openslr.org/12](https://www.openslr.org/12/)

**Split:** Chapter-level stratified — Train 70% | Val 15% | Test 15%

---

## Requirements

- Python 3.10+
- PyTorch 2.0+ (CUDA GPU strongly recommended)
- See `requirements.txt` for the full list
