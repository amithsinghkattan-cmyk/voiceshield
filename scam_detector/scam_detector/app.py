from __future__ import annotations

import time
from pathlib import Path

import joblib
import librosa
import numpy as np
import onnxruntime as ort

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

BASE = Path(__file__).resolve().parent
AASIST_PATH = BASE / "aasist.onnx"
MODEL_PATH = BASE / "trained_model" / "voice_call_model.joblib"
STATIC_DIR = BASE / "static"
TEMPLATE_DIR = BASE / "templates"
SR = 16000
AASIST_SAMPLES = 64600

for path in (AASIST_PATH, MODEL_PATH, STATIC_DIR, TEMPLATE_DIR):
    if not path.exists():
        raise FileNotFoundError(f"Required file/folder missing:\n{path}")

app = FastAPI(title="Voice Call AI Detector", version="2.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATE_DIR))

print("=" * 70)
print("SCAM_DETECTOR / VOICE_CALL PROJECT")
print("Loading AASIST...")
aasist_session = ort.InferenceSession(str(AASIST_PATH), providers=["CPUExecutionProvider"])
aasist_input = aasist_session.get_inputs()[0]
print("AASIST loaded:", aasist_input.name, aasist_input.shape)
print("Loading NEW voice_call model...")
package = joblib.load(MODEL_PATH)
classifier = package["model"]
scaler = package["scaler"]
print("Model:", MODEL_PATH)
print("Features:", package.get("feature_count"))
print("=" * 70)


def get_aasist_features(y: np.ndarray):
    if len(y) < AASIST_SAMPLES:
        audio = np.pad(y, (0, AASIST_SAMPLES - len(y)))
    else:
        audio = y[:AASIST_SAMPLES]
    x = audio.reshape(1, AASIST_SAMPLES).astype(np.float32)
    output = aasist_session.run(None, {aasist_input.name: x})
    logits = np.asarray(output[0], dtype=np.float32).reshape(-1)
    if len(logits) != 2:
        raise RuntimeError("Unexpected AASIST output.")
    return [float(logits[0]), float(logits[1]), float(logits[0] - logits[1])]


def get_acoustic_features(y: np.ndarray):
    # These settings intentionally match train.py's feature order.
    centroid = librosa.feature.spectral_centroid(y=y, sr=SR)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=SR)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=SR, roll_percent=0.85)
    flatness = librosa.feature.spectral_flatness(y=y)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13)
    features = np.asarray([
        float(np.mean(centroid)), float(np.std(centroid)),
        float(np.mean(bandwidth)), float(np.std(bandwidth)),
        float(np.mean(rolloff)), float(np.std(rolloff)),
        float(np.mean(flatness)), float(np.std(flatness)),
        float(np.mean(zcr)), float(np.std(zcr)),
        float(np.mean(rms)), float(np.std(rms)),
        float(np.mean(np.std(mfcc, axis=1))),
    ], dtype=np.float32)
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).tolist()


def get_prosody_features(y: np.ndarray):
    try:
        if y is None or len(y) < 1024:
            return [0.0] * 6
        f0, voiced_flag, _ = librosa.pyin(
            y,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=SR,
        )
        valid_f0 = f0[np.isfinite(f0)]
        if len(valid_f0) > 0:
            pitch_mean = float(np.mean(valid_f0))
            pitch_std = float(np.std(valid_f0))
            pitch_range = float(np.max(valid_f0) - np.min(valid_f0))
        else:
            pitch_mean = pitch_std = pitch_range = 0.0
        voiced_ratio = float(np.mean(voiced_flag.astype(np.float32))) if voiced_flag is not None else 0.0
        if len(valid_f0) > 2:
            differences = np.diff(valid_f0)
            mean_period_change = np.mean(np.abs(differences))
            mean_f0 = np.mean(valid_f0)
            jitter_like = float(mean_period_change / mean_f0) if mean_f0 > 0 else 0.0
        else:
            jitter_like = 0.0
        rms = librosa.feature.rms(y=y)[0]
        if len(rms) > 1:
            energy_mean = np.mean(rms)
            energy_variation = float(np.std(rms) / energy_mean) if energy_mean > 0 else 0.0
        else:
            energy_variation = 0.0
        features = np.array([
            pitch_mean, pitch_std, pitch_range,
            voiced_ratio, jitter_like, energy_variation,
        ], dtype=np.float32)
        return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).tolist()
    except Exception:
        return [0.0] * 6


def extract_features(y: np.ndarray):
    features = get_aasist_features(y) + get_acoustic_features(y) + get_prosody_features(y)
    if len(features) != 22:
        raise RuntimeError(f"Expected 22 features, received {len(features)}")
    return np.nan_to_num(np.asarray(features, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def decode_audio(audio_bytes: bytes):
    from audio.preprocessing import decode_audio as decoder
    return decoder(audio_bytes)


def normalize_audio(y: np.ndarray):
    y = np.asarray(y, dtype=np.float32)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    y = y - np.mean(y)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 1e-8:
        y = y / peak
    return y.astype(np.float32)


def voice_metrics(y: np.ndarray):
    """Lightweight speech-presence gate. It does not alter model features."""
    if y is None or len(y) < int(0.25 * SR):
        return {"voice_detected": False, "rms": 0.0, "voiced_ratio": 0.0}
    rms = float(np.sqrt(np.mean(np.square(y)) + 1e-12))
    try:
        _, voiced, _ = librosa.pyin(
            y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"), sr=SR
        )
        voiced_ratio = float(np.mean(voiced.astype(np.float32))) if voiced is not None else 0.0
    except Exception:
        voiced_ratio = 0.0
    # The RMS check catches complete silence; voiced ratio catches most non-speech noise.
    detected = rms >= 1e-4 and (voiced_ratio >= 0.02 or rms >= 0.012)
    return {"voice_detected": bool(detected), "rms": round(rms, 6), "voiced_ratio": round(voiced_ratio, 4)}


def predict(y: np.ndarray):
    features = extract_features(y)
    scaled = scaler.transform(features.reshape(1, -1))
    prediction = int(classifier.predict(scaled)[0])
    probabilities = classifier.predict_proba(scaled)[0]
    human_probability = 0.0
    ai_probability = 0.0
    for cls, probability in zip(classifier.classes_, probabilities):
        if int(cls) == 0:
            human_probability = float(probability)
        elif int(cls) == 1:
            ai_probability = float(probability)
    ai_percent = ai_probability * 100.0
    label = "HUMAN" if prediction == 0 else "AI / SPOOF"
    signal = "GREEN" if ai_percent < 40 else ("YELLOW" if ai_percent < 70 else "RED")
    aasist = get_aasist_features(y)
    return {
        "label": label,
        "signal": signal,
        "risk_score": round(ai_percent, 2),
        "human_confidence": round(human_probability * 100, 2),
        "ai_probability": round(ai_percent, 2),
        "aasist": {"spoof_logit": aasist[0], "bona_fide_logit": aasist[1], "logit_difference": aasist[2]},
        "message": f"The new voice_call model classified the audio as {label}.",
    }


def base_response(result, metadata, latency):
    return {
        "success": True,
        "project": "voice_call",
        "model": "voice_call_model.joblib",
        "label": result["label"],
        "signal": result["signal"],
        "risk_score": result["risk_score"],
        "human_confidence": result["human_confidence"],
        "ai_probability": result["ai_probability"],
        "aasist": result["aasist"],
        "latency_ms": latency,
        "metadata": metadata,
        "message": result["message"],
        "privacy": "Audio is processed temporarily and is not intentionally stored by this API endpoint.",
    }


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/upload", response_class=HTMLResponse)
async def upload_page(request: Request):
    return templates.TemplateResponse("upload.html", {"request": request})


@app.get("/health")
async def health():
    return {
        "status": "online", "project": "voice_call", "model": "voice_call_model.joblib",
        "model_version": "NEW", "features": 22, "sample_rate": SR,
        "aasist_samples": AASIST_SAMPLES, "classification": ["HUMAN", "AI/SPOOF"],
    }


@app.post("/check_voice")
async def check_voice(audio: UploadFile = File(...)):
    start = time.perf_counter()
    try:
        data = await audio.read()
        if not data:
            return JSONResponse(status_code=400, content={"success": False, "error": "Empty audio."})
        y, metadata = decode_audio(data)
        metrics = voice_metrics(y)
        if not metrics["voice_detected"]:
            latency = round((time.perf_counter() - start) * 1000, 2)
            return {
                "success": True, "voice_detected": False, "label": "NO VOICE DETECTED",
                "signal": "GREY", "risk_score": 0.0, "human_confidence": 0.0,
                "ai_probability": 0.0, "latency_ms": latency, "metadata": metadata,
                "voice_metrics": metrics, "message": "No voice is detected in the supplied audio.",
                "privacy": "Audio is processed temporarily and is not intentionally stored by this API endpoint.",
            }
        y = normalize_audio(y)
        result = predict(y)
        latency = round((time.perf_counter() - start) * 1000, 2)
        response = base_response(result, metadata, latency)
        response["voice_detected"] = True
        response["voice_metrics"] = metrics
        return response
    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
