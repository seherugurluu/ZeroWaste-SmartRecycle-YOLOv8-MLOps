"""ZeroWaste SmartRecycle FastAPI uygulaması."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from threading import Lock

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "models/cnn/best_model.pth"))
METRICS_PATH = PROJECT_ROOT / "reports/cnn/metrics.json"
WEB_DIR = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

DISPOSAL_GUIDANCE = {
    "cardboard": {
        "bin_color": "Mavi",
        "bin_hex": "#3b82f6",
        "message": "Karton kutuyu mümkünse temizleyip düzleştirdikten sonra mavi kutuya atın.",
    },
    "paper": {
        "bin_color": "Mavi",
        "bin_hex": "#3b82f6",
        "message": "Kağıdı kuru ve temiz halde mavi kağıt kutusuna atın.",
    },
    "plastic": {
        "bin_color": "Sarı",
        "bin_hex": "#facc15",
        "message": "Plastik ambalajı boşaltıp sarı plastik kutusuna atın.",
    },
    "glass": {
        "bin_color": "Yeşil",
        "bin_hex": "#22c55e",
        "message": "Camı kapağından ayırıp yeşil cam kutusuna atın.",
    },
    "metal": {
        "bin_color": "Gri",
        "bin_hex": "#94a3b8",
        "message": "Metal ambalajı temizleyip gri metal kutusuna atın.",
    },
    "trash": {
        "bin_color": "Siyah",
        "bin_hex": "#334155",
        "message": "Bu atık geri dönüştürülemiyorsa siyah genel atık kutusuna atın.",
    },
}

app = FastAPI(title="ZeroWaste SmartRecycle", version="1.0.0")
_model = None
_classes: list[str] = []
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model_lock = Lock()

preprocess = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def load_model():
    """Modeli ilk tahminde belleğe alır; sunucu başlangıcını hızlı tutar."""
    global _model, _classes
    if _model is not None:
        return _model, _classes
    with _model_lock:
        if _model is not None:
            return _model, _classes
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model bulunamadı: {MODEL_PATH}")
        checkpoint = torch.load(MODEL_PATH, map_location=_device)
        _classes = checkpoint["classes"]
        model = models.resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(_classes))
        model.load_state_dict(checkpoint["model"])
        _model = model.to(_device).eval()
    return _model, _classes


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok" if MODEL_PATH.exists() else "degraded",
        "model_exists": MODEL_PATH.exists(),
        "model_loaded": _model is not None,
        "device": str(_device),
    }


@app.get("/api/metrics")
def metrics() -> dict:
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Metrik raporu bulunamadı.")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=415, detail="Lütfen bir görsel dosyası yükleyin."
        )
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413, detail="Görsel boyutu en fazla 10 MB olabilir."
        )
    try:
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400, detail="Geçerli bir görsel yükleyin."
        ) from exc

    try:
        model, classes = load_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    tensor = preprocess(image).unsqueeze(0).to(_device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    top_indices = torch.topk(probabilities, min(3, len(classes))).indices.tolist()
    predictions = [
        {
            "class_name": classes[index],
            "confidence": round(float(probabilities[index]) * 100, 2),
        }
        for index in top_indices
    ]
    prediction = predictions[0]
    guidance = DISPOSAL_GUIDANCE.get(
        prediction["class_name"].strip().lower(),
        {
            "bin_color": "Yerel kurala göre",
            "bin_hex": "#6ee7b7",
            "message": "Kutunun üzerindeki yerel yönlendirmeyi kontrol edin.",
        },
    )
    return {
        "filename": file.filename,
        "prediction": prediction,
        "disposal": guidance,
        "top_predictions": predictions,
    }
