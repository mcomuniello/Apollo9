from io import BytesIO
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from PIL import Image

from inference import predict_image_from_pil
from thermal_inference import predict_thermal_from_pil

app = FastAPI(title="Apollo9 API", version="1.0.0")


def make_json_safe(value: Any):
    if isinstance(value, dict):
        return {k: make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, Image.Image):
        return None
    return value


def strip_non_json_fields(result: dict) -> dict:
    cleaned = dict(result)
    cleaned.pop("pil_image", None)
    cleaned.pop("array_image", None)
    cleaned.pop("input_tensor", None)
    cleaned.pop("model", None)
    return make_json_safe(cleaned)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict/rgb")
async def predict_rgb(
    file: UploadFile = File(...),
    site_name: str = Form("Default Site"),
    panel_id: str = Form("")
):
    try:
        content = await file.read()
        img = Image.open(BytesIO(content)).convert("RGB")

        result = predict_image_from_pil(
            img_pil=img,
            filename=file.filename or "uploaded_image",
            site_name=site_name,
            panel_id=panel_id
        )
        return strip_non_json_fields(result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RGB prediction failed: {e}")


@app.post("/predict/thermal")
async def predict_thermal(
    file: UploadFile = File(...),
    site_name: str = Form("Default Site"),
    panel_id: str = Form("")
):
    try:
        content = await file.read()
        img = Image.open(BytesIO(content)).convert("RGB")

        result = predict_thermal_from_pil(
            img_pil=img,
            filename=file.filename or "thermal_uploaded_image",
            site_name=site_name,
            panel_id=panel_id
        )
        return strip_non_json_fields(result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Thermal prediction failed: {e}")