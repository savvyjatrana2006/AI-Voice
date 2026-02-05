import base64
import io
import os
import numpy as np
import librosa
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("API_KEY")

SUPPORTED_LANGUAGES = [
    "Tamil",
    "English",
    "Hindi",
    "Malayalam",
    "Telugu"
]

app = FastAPI(title="AI Voice Detection API")

class VoiceRequest(BaseModel):
    language: str
    audioFormat: str
    audioBase64: str

def extract_audio_features(audio_bytes):
    y, sr = librosa.load(io.BytesIO(audio_bytes), sr=None)
    pitch = librosa.yin(y, fmin=50, fmax=300)
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(y))

    return {
        "pitch_std": float(np.std(pitch)),
        "spectral_centroid": float(spectral_centroid),
        "zcr": float(zero_crossing_rate)
    }

def classify_voice(features):
    if features["pitch_std"] < 8 and features["zcr"] < 0.05:
        return "AI_GENERATED", 0.90, "Unnatural pitch consistency and robotic speech patterns detected"
    else:
        return "HUMAN", 0.85, "Natural pitch variation and human-like speech dynamics detected"

@app.post("/api/voice-detection")
def detect_voice(payload: VoiceRequest, x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key or malformed request")

    if payload.language not in SUPPORTED_LANGUAGES:
        raise HTTPException(status_code=400, detail="Unsupported language")

    if payload.audioFormat.lower() != "mp3":
        raise HTTPException(status_code=400, detail="Only MP3 audio is supported")

    try:
        audio_bytes = base64.b64decode(payload.audioBase64)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid Base64 audio")

    features = extract_audio_features(audio_bytes)
    classification, confidence, explanation = classify_voice(features)

    return {
        "status": "success",
        "language": payload.language,
        "classification": classification,
        "confidenceScore": round(confidence, 2),
        "explanation": explanation
    }