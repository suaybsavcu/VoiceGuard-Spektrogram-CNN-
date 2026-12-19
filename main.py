"""VoiceGuard - FastAPI servisi.

Çalıştırma: uvicorn main:app --reload

Karar eşiği: ``/predict?threshold=0.42`` ile istek bazında verilebilir. Verilmezse
``VOICEGUARD_THRESHOLD`` ortam değişkeni (ör. evaluate.py'nin raporladığı EER eşiği),
o da yoksa argmax kullanılır.
"""
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from infer import load_model, predict

app = FastAPI(title="VoiceGuard API", description="Ses deepfake tespit servisi")

MODEL_PATH = Path(__file__).resolve().parent / "checkpoints" / "voiceguard.pt"
ALLOWED_SUFFIXES = (".wav", ".mp3", ".flac")
model = None


def default_threshold() -> Optional[float]:
    """Read the default decision threshold from ``VOICEGUARD_THRESHOLD``.

    Returns ``None`` (argmax) when the variable is unset or empty.
    Raises ``ValueError`` if it is set but not a number in [0, 1].
    """
    raw = os.environ.get("VOICEGUARD_THRESHOLD", "").strip()
    if not raw:
        return None
    value = float(raw)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"VOICEGUARD_THRESHOLD must be in [0, 1], got {value}")
    return value


@app.on_event("startup")
def startup_event():
    global model
    default_threshold()  # fail fast on a misconfigured threshold
    if MODEL_PATH.exists():
        model = load_model(str(MODEL_PATH))
    else:
        print(f"UYARI: Model bulunamadı ({MODEL_PATH}). Önce train.py çalıştırın.")


@app.get("/")
def root():
    return {
        "status": "VoiceGuard API çalışıyor",
        "model_loaded": model is not None,
        "default_threshold": default_threshold(),
    }


@app.post("/predict")
async def predict_endpoint(
    file: UploadFile = File(...),
    threshold: Optional[float] = Query(
        None, ge=0.0, le=1.0, description="Fake olasılığı için karar eşiği (0-1)"
    ),
):
    if model is None:
        raise HTTPException(status_code=503, detail="Model henüz yüklenmedi.")

    if not (file.filename or "").lower().endswith(ALLOWED_SUFFIXES):
        raise HTTPException(status_code=400, detail="Yalnızca .wav, .mp3, .flac desteklenir.")

    if threshold is None:
        threshold = default_threshold()

    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = predict(tmp_path, model, threshold=threshold)
    except Exception as exc:  # librosa/soundfile raise various errors on corrupt audio
        raise HTTPException(status_code=422, detail=f"Ses dosyası okunamadı: {type(exc).__name__}")
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return {**result, "threshold": threshold}
