"""VoiceGuard - FastAPI servisi.

Çalıştırma: uvicorn api.main:app --reload
"""
import shutil
import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from infer import load_model, predict  # noqa: E402

app = FastAPI(title="VoiceGuard API", description="Ses deepfake tespit servisi")

MODEL_PATH = Path(__file__).resolve().parent.parent / "checkpoints" / "voiceguard.pt"
model = None


@app.on_event("startup")
def startup_event():
    global model
    if MODEL_PATH.exists():
        model = load_model(str(MODEL_PATH))
    else:
        print(f"UYARI: Model bulunamadı ({MODEL_PATH}). Önce train.py çalıştırın.")


@app.get("/")
def root():
    return {"status": "VoiceGuard API çalışıyor", "model_loaded": model is not None}


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model henüz yüklenmedi.")

    if not file.filename.lower().endswith((".wav", ".mp3", ".flac")):
        raise HTTPException(status_code=400, detail="Yalnızca .wav, .mp3, .flac desteklenir.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = predict(tmp_path, model)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return result
