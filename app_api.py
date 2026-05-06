"""
Apollo9 FastAPI backend.
Exposes /predict/rgb and /predict/thermal endpoints consumed by the Streamlit frontend.
"""

import io
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from PIL import Image
import numpy as np

from inference import predict_image_from_pil
from thermal_inference import predict_thermal_from_pil

app = FastAPI(title="Apollo9 Solar Panel Classification API", version="1.0.0")

# Keys that contain non-JSON-serializable objects (PIL images, numpy arrays, model)
_SKIP_KEYS = {"pil_image", "array_image", "input_tensor", "model"}


def _make_serializable(result: dict) -> dict:
    """Strip non-serializable values before sending as JSON."""
    clean = {}
    for k, v in result.items():
        if k in _SKIP_KEYS:
            continue
        if isinstance(v, np.ndarray):
            clean[k] = v.tolist()
        elif isinstance(v, (np.floating, np.float32, np.float64)):
            clean[k] = float(v)
        elif isinstance(v, (np.integer, np.int32, np.int64)):
            clean[k] = int(v)
        else:
            clean[k] = v
    return clean


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict/rgb")
async def predict_rgb(
    file: UploadFile = File(...),
    site_name: str = Form("Default Site"),
    panel_id: str = Form(""),
):
    contents = await file.read()
    img_pil = Image.open(io.BytesIO(contents)).convert("RGB")
    result = predict_image_from_pil(
        img_pil=img_pil,
        filename=file.filename or "uploaded_image",
        site_name=site_name,
        panel_id=panel_id,
    )
    return JSONResponse(content=_make_serializable(result))


@app.post("/predict/thermal")
async def predict_thermal(
    file: UploadFile = File(...),
    site_name: str = Form("Default Site"),
    panel_id: str = Form(""),
):
    contents = await file.read()
    img_pil = Image.open(io.BytesIO(contents)).convert("RGB")
    result = predict_thermal_from_pil(
        img_pil=img_pil,
        filename=file.filename or "thermal_uploaded_image",
        site_name=site_name,
        panel_id=panel_id,
    )
    return JSONResponse(content=_make_serializable(result))
