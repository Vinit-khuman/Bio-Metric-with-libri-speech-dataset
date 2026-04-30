"""
Voice Biometric System — Web Application
=========================================
FastAPI backend that serves the interactive frontend and exposes
REST endpoints for speaker enrollment, verification, and identification.

Usage
-----
    python app.py                  # starts on http://localhost:8000
    python app.py --port 8080
    python app.py --host 0.0.0.0   # expose on LAN
"""

import os
import sys
import csv
import json
import shutil
import argparse
import tempfile
import traceback
import datetime
import soundfile as sf
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List

import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src.biometric_system import VoiceBiometricSystem

# ── Global state ───────────────────────────────────────────────────────────────

biometric_sys: VoiceBiometricSystem | None = None
loaded_model:  str | None = None
DB_PATH        = os.path.join(config.RESULTS_DIR, "speaker_database.json")
AUDIT_LOG_PATH = os.path.join(config.REPORTS_DIR, "audit_log.csv")
MIN_AUDIO_DURATION = 1.5   # seconds — reject recordings shorter than this


def _write_audit(operation: str, speaker: str, score: float,
                 accepted: bool | None, znorm_active: bool):
    """Append one row to the audit log CSV."""
    os.makedirs(os.path.dirname(AUDIT_LOG_PATH), exist_ok=True)
    write_header = not os.path.exists(AUDIT_LOG_PATH)
    with open(AUDIT_LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["timestamp", "operation", "speaker", "score",
                        "accepted", "znorm_active", "model"])
        w.writerow([
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            operation, speaker,
            f"{score:.4f}" if score is not None else "",
            accepted, znorm_active,
            loaded_model or "",
        ])

# Best-first order — matches benchmark ranking
MODEL_PRIORITY = [
    "ecapa_tdnn", "cnn_bilstm_attn", "tdnn_xvector",
    "thin_resnet34", "conformer", "resnet34_se",
]


def _load_system(model_name: str | None = None) -> bool:
    """Attempt to load the biometric system. Returns True on success."""
    global biometric_sys, loaded_model

    candidates = [model_name] if model_name else MODEL_PRIORITY
    for name in candidates:
        ckpt = os.path.join(config.MODELS_DIR, f"{name}_best.pt")
        if os.path.exists(ckpt):
            try:
                biometric_sys = VoiceBiometricSystem(
                    model_name = name,
                    ckpt_path  = ckpt,
                    cfg        = config,
                    n_classes  = config.N_SPEAKERS,
                    threshold  = 0.82,   # raw cosine threshold (used when <3 speakers enrolled)
                )
                if os.path.exists(DB_PATH):
                    biometric_sys.load_database(DB_PATH)
                loaded_model = name
                print(f"[App] Model loaded: {name}")
                return True
            except Exception as e:
                print(f"[App] Failed to load {name}: {e}")

    print("[App] No trained checkpoint found. Train a model first with:  python main.py")
    return False


# ── App lifecycle ──────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    os.makedirs(config.MODELS_DIR,  exist_ok=True)
    _load_system()
    yield


app = FastAPI(title="Voice Biometric System", lifespan=lifespan)

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "frontend")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


# ── Frontend ───────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


# ── Status & Config ────────────────────────────────────────────────────────────

@app.get("/api/status")
async def get_status():
    n_enrolled = len(biometric_sys.enrolled) if biometric_sys else 0
    return {
        "ready":           biometric_sys is not None,
        "model":           loaded_model,
        "n_enrolled":      n_enrolled,
        "threshold":       biometric_sys.threshold       if biometric_sys else 0.82,
        "znorm_threshold": biometric_sys.znorm_threshold if biometric_sys else 1.5,
        "znorm_active":    n_enrolled >= 3,
        "models_available": [
            n for n in MODEL_PRIORITY
            if os.path.exists(os.path.join(config.MODELS_DIR, f"{n}_best.pt"))
        ],
    }


@app.post("/api/threshold")
async def set_threshold(threshold: float = Form(...)):
    if not biometric_sys:
        raise HTTPException(503, "No model loaded — train a model first.")
    if not 0.0 <= threshold <= 1.0:
        raise HTTPException(400, "Threshold must be in [0.0, 1.0]")
    biometric_sys.threshold = threshold
    return {"threshold": threshold}


@app.post("/api/reload")
async def reload_model(model_name: str = Form(None)):
    """Reload the system (optionally specifying a model name)."""
    success = _load_system(model_name or None)
    if not success:
        raise HTTPException(503, "No checkpoint found. Train a model first.")
    return {"model": loaded_model, "ready": True}


# ── Speaker management ─────────────────────────────────────────────────────────

@app.get("/api/speakers")
async def list_speakers():
    if not biometric_sys:
        raise HTTPException(503, "No model loaded.")
    return {"speakers": biometric_sys.list_speakers()}


@app.delete("/api/speakers/{name}")
async def remove_speaker(name: str):
    if not biometric_sys:
        raise HTTPException(503, "No model loaded.")
    if name not in biometric_sys.enrolled:
        raise HTTPException(404, f"Speaker '{name}' not found in registry.")
    biometric_sys.unenroll(name)
    biometric_sys.save_database(DB_PATH)
    return {
        "message":  f"Speaker '{name}' removed successfully.",
        "speakers": biometric_sys.list_speakers(),
    }


@app.delete("/api/speakers")
async def clear_all_speakers():
    """Remove every enrolled speaker."""
    if not biometric_sys:
        raise HTTPException(503, "No model loaded.")
    names = biometric_sys.list_speakers()
    for n in names:
        biometric_sys.unenroll(n)
    biometric_sys.save_database(DB_PATH)
    return {"message": f"Cleared {len(names)} speaker(s).", "speakers": []}


# ── Enrollment ─────────────────────────────────────────────────────────────────

@app.post("/api/enroll")
async def enroll_speaker(
    speaker_name: str              = Form(...),
    audio:        List[UploadFile] = File(...),   # accepts 1–5 audio files
    overwrite:    str              = Form("false"),
):
    if not biometric_sys:
        raise HTTPException(503, "No model loaded.")

    name = speaker_name.strip()
    if not name:
        raise HTTPException(400, "Speaker name must not be empty.")

    overwrite_bool = overwrite.strip().lower() in ("true", "1", "yes")

    if name in biometric_sys.enrolled and not overwrite_bool:
        raise HTTPException(
            409,
            f"Speaker '{name}' already enrolled. "
            "Send overwrite=true to replace their voice template."
        )

    tmp_paths = []
    try:
        for upload in audio:
            suffix = Path(upload.filename or "audio.wav").suffix or ".wav"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                shutil.copyfileobj(upload.file, tmp)
                tmp_paths.append(tmp.name)

        # Validate each file — reject if too short
        for path in tmp_paths:
            try:
                info = sf.info(path)
                duration = info.frames / info.samplerate
                if duration < MIN_AUDIO_DURATION:
                    raise HTTPException(
                        400,
                        f"Recording too short ({duration:.1f}s). "
                        f"Please record at least {MIN_AUDIO_DURATION:.0f} seconds of speech."
                    )
            except HTTPException:
                raise
            except Exception:
                pass   # if soundfile can't read it, let enroll() surface the error

        # ── Persist audio samples to disk ────────────────────────────────────
        speaker_audio_dir = os.path.join(config.RESULTS_DIR, "audio_samples", name)
        os.makedirs(speaker_audio_dir, exist_ok=True)
        for i, path in enumerate(tmp_paths, start=1):
            suffix = Path(path).suffix or ".wav"
            dest = os.path.join(speaker_audio_dir, f"sample_{i}{suffix}")
            shutil.copy2(path, dest)
            print(f"[Enroll] Audio saved → {dest}")

        if name in biometric_sys.enrolled:
            biometric_sys.unenroll(name)
        biometric_sys.enroll(name, tmp_paths)
        biometric_sys.save_database(DB_PATH)
        n = len(tmp_paths)
        print(f"[Enroll] '{name}' saved ({n} sample(s)). Total enrolled: {len(biometric_sys.enrolled)}")
        return {
            "success":  True,
            "message":  f"'{name}' enrolled from {n} sample(s).",
            "speakers": biometric_sys.list_speakers(),
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"Enrollment error: {e}")
    finally:
        for p in tmp_paths:
            if os.path.exists(p):
                os.unlink(p)


# ── Verification ───────────────────────────────────────────────────────────────

@app.post("/api/verify")
async def verify_speaker(
    claimed_speaker: str       = Form(...),
    audio:           UploadFile = File(...),
):
    if not biometric_sys:
        raise HTTPException(503, "No model loaded.")
    if claimed_speaker not in biometric_sys.enrolled:
        raise HTTPException(404, f"Speaker '{claimed_speaker}' is not enrolled.")

    suffix = Path(audio.filename or "audio.wav").suffix or ".wav"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            shutil.copyfileobj(audio.file, tmp)
            tmp_path = tmp.name

        accepted, score = biometric_sys.verify(claimed_speaker, tmp_path)
        use_znorm = len(biometric_sys.enrolled) >= 3
        _write_audit("verify", claimed_speaker, score, accepted, use_znorm)
        return {
            "accepted":        accepted,
            "score":           round(float(score), 4),
            "threshold":       biometric_sys.threshold,
            "znorm_active":    use_znorm,
            "claimed_speaker": claimed_speaker,
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"Verification error: {e}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ── Identification ─────────────────────────────────────────────────────────────

@app.post("/api/identify")
async def identify_speaker(
    audio: UploadFile = File(...),
    top_k: int        = Form(5),
):
    if not biometric_sys:
        raise HTTPException(503, "No model loaded.")
    if not biometric_sys.enrolled:
        raise HTTPException(400, "No speakers enrolled. Enroll speakers first.")

    top_k = max(1, min(top_k, len(biometric_sys.enrolled)))

    suffix = Path(audio.filename or "audio.wav").suffix or ".wav"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            shutil.copyfileobj(audio.file, tmp)
            tmp_path = tmp.name

        # identify() applies Z-norm internally for the decision
        identified_name, best_score = biometric_sys.identify(tmp_path)
        top_results = biometric_sys.identify_top_k(tmp_path, k=top_k)
        use_znorm   = len(biometric_sys.enrolled) >= 3
        _write_audit("identify", identified_name or "UNKNOWN", best_score,
                     identified_name is not None, use_znorm)
        return {
            "identified": identified_name,
            "score":      round(float(best_score), 4),
            "threshold":  biometric_sys.threshold,
            "znorm_active": use_znorm,
            "top_k": [
                {"name": n, "score": round(float(s), 4)}
                for n, s in top_results
            ],
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"Identification error: {e}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ── Audit log ─────────────────────────────────────────────────────────────────

@app.get("/api/audit-log")
async def get_audit_log(limit: int = 100):
    """Return the last `limit` audit log entries as JSON."""
    if not os.path.exists(AUDIT_LOG_PATH):
        return {"entries": []}
    rows = []
    with open(AUDIT_LOG_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return {"entries": rows[-limit:]}


# ── Speaker export / import ────────────────────────────────────────────────────

@app.get("/api/speakers/export")
async def export_speakers():
    """Download the current speaker database as a JSON file."""
    if not biometric_sys:
        raise HTTPException(503, "No model loaded.")
    if not os.path.exists(DB_PATH):
        # Save current state first
        biometric_sys.save_database(DB_PATH)
    return FileResponse(
        DB_PATH,
        media_type="application/json",
        filename="speaker_database.json",
    )


@app.post("/api/speakers/import")
async def import_speakers(
    file:      UploadFile = File(...),
    overwrite: str        = Form("false"),
):
    """
    Upload a speaker_database.json file.
    If overwrite=true, replaces the entire registry.
    Otherwise, merges — existing speakers are kept unless the import contains the same name.
    """
    if not biometric_sys:
        raise HTTPException(503, "No model loaded.")

    overwrite_bool = overwrite.strip().lower() in ("true", "1", "yes")
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        with open(tmp_path, encoding="utf-8") as f:
            data = json.load(f)

        if "enrolled" not in data:
            raise HTTPException(400, "Invalid speaker database file — missing 'enrolled' key.")

        import numpy as np
        imported = {k: np.array(v) for k, v in data["enrolled"].items()}

        if overwrite_bool:
            biometric_sys.enrolled = imported
        else:
            biometric_sys.enrolled.update(imported)   # merge, import wins on conflict

        biometric_sys.save_database(DB_PATH)
        return {
            "success":  True,
            "imported": len(imported),
            "total":    len(biometric_sys.enrolled),
            "speakers": biometric_sys.list_speakers(),
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"Import error: {e}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ── Entry point ────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Voice Biometric System Web App")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p.add_argument("--reload", action="store_true", help="Enable auto-reload (development)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(f"\n  Voice Biometric System")
    print(f"  Open: http://{args.host}:{args.port}\n")
    uvicorn.run(
        "app:app",
        host    = args.host,
        port    = args.port,
        reload  = args.reload,
    )
