import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "LibriSpeech", "train-clean-100")
RESULTS_DIR  = os.path.join(BASE_DIR, "results")
MODELS_DIR   = os.path.join(RESULTS_DIR, "models")
FIGURES_DIR  = os.path.join(RESULTS_DIR, "figures")
REPORTS_DIR  = os.path.join(RESULTS_DIR, "reports")

# ── Dataset ────────────────────────────────────────────────────────────────────
# Use first N speakers sorted by ID (None = use all 251)
N_SPEAKERS            = 251
MIN_SAMPLES_PER_SPEAKER = 10
TRAIN_RATIO           = 0.70
VAL_RATIO             = 0.15
TEST_RATIO            = 1 - TRAIN_RATIO - VAL_RATIO

# ── Audio ──────────────────────────────────────────────────────────────────────
SAMPLE_RATE      = 16000
SEGMENT_DURATION = 3.0                             # seconds per training clip
SEGMENT_SAMPLES  = int(SAMPLE_RATE * SEGMENT_DURATION)  # 48 000 samples

# ── Mel-spectrogram ────────────────────────────────────────────────────────────
N_MELS     = 80
N_FFT      = 512
WIN_LENGTH = 400   # 25 ms @ 16 kHz
HOP_LENGTH = 160   # 10 ms @ 16 kHz  →  T ≈ 301 frames per 3-s clip
F_MIN      = 20
F_MAX      = 8000

# ── Training ───────────────────────────────────────────────────────────────────
BATCH_SIZE              = 128   # RTX 4000 Ada (20 GB) comfortably handles 128+
EPOCHS                  = 30
LEARNING_RATE           = 2e-4
WEIGHT_DECAY            = 5e-4
LABEL_SMOOTHING         = 0.1
GRADIENT_CLIP           = 5.0
EARLY_STOPPING_PATIENCE = 7

# ── Model ──────────────────────────────────────────────────────────────────────
EMBEDDING_DIM = 256   # speaker embedding size shared across models

# ── GPU / Performance ──────────────────────────────────────────────────────────
MIXED_PRECISION = True   # bfloat16 autocast — full-speed on Ada Lovelace
COMPILE_MODEL   = False  # torch.compile: faster after 1st epoch; adds ~60 s startup
NUM_WORKERS     = 6      # RTX 4000 Ada workstation can sustain 6 parallel loaders
PREFETCH_FACTOR = 4      # batches queued per worker

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42
