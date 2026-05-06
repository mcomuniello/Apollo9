import json
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "thermal_model"

THERMAL_CLASSES = ["Clean", "Degraded"]

thermal_model = None
thermal_class_names = THERMAL_CLASSES
thermal_metadata = {}
IMG_H = 288
IMG_W = 288
recommended_threshold = 0.35

keras_files = list(MODEL_DIR.glob("*.keras"))
classes_file = MODEL_DIR / "class_names.json"
meta_file = MODEL_DIR / "model_metadata.json"

if keras_files and classes_file.exists():
    thermal_model = tf.keras.models.load_model(keras_files[0])

    with open(classes_file, "r") as f:
        thermal_class_names = json.load(f)

    if meta_file.exists():
        with open(meta_file, "r") as f:
            thermal_metadata = json.load(f)

    IMG_H = int(thermal_model.input_shape[1])
    IMG_W = int(thermal_model.input_shape[2])
    recommended_threshold = float(thermal_metadata.get("recommended_degraded_threshold", 0.35))


def thermal_confidence_label(conf: float) -> str:
    if conf >= 0.90:
        return "Very High Confidence"
    if conf >= 0.80:
        return "High Confidence"
    if conf >= 0.65:
        return "Moderate Confidence"
    return "Review Recommended"


def preprocess_thermal_image(img_pil: Image.Image):
    img = img_pil.convert("RGB")
    display_img = img.copy()
    resized = img.resize((IMG_W, IMG_H))
    arr = np.array(resized, dtype=np.float32)
    x = np.expand_dims(arr, axis=0)
    x = preprocess_input(x)
    return display_img, arr, x


def thermal_quality_metrics(arr_rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(arr_rgb.astype("uint8"), cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))

    warnings = []
    if blur_score < 20:
        warnings.append("Thermal image appears blurry.")
    if brightness < 25:
        warnings.append("Thermal image appears too dark.")
    if brightness > 235:
        warnings.append("Thermal image appears too bright.")

    return {
        "blur_score": blur_score,
        "brightness": brightness,
        "quality_warning": " ".join(warnings) if warnings else None
    }


def thermal_predict_with_tta(model_obj, arr: np.ndarray) -> np.ndarray:
    versions = [
        arr,
        np.fliplr(arr),
        np.clip(arr * 1.03, 0, 255),
        np.clip(arr * 0.97, 0, 255),
    ]

    preds = []
    for v in versions:
        x = np.expand_dims(v.astype(np.float32), axis=0)
        x = preprocess_input(x)
        preds.append(model_obj.predict(x, verbose=0)[0])

    return np.mean(preds, axis=0)


def estimate_thermal_severity(pred_class: str, confidence: float, arr_rgb: np.ndarray):
    gray = cv2.cvtColor(arr_rgb.astype("uint8"), cv2.COLOR_RGB2GRAY)
    hotspot_threshold = np.percentile(gray, 92)
    hotspot_mask = (gray >= hotspot_threshold).astype(np.uint8)
    hotspot_area_pct = float(np.mean(hotspot_mask) * 100.0)

    if pred_class == "Clean":
        return "Low", 8, "No immediate thermal anomaly detected. Continue routine monitoring."

    if confidence >= 0.90 and hotspot_area_pct >= 12:
        return "High", 88, "Strong thermal anomaly detected. Prioritize detailed inspection."
    if confidence >= 0.75 and hotspot_area_pct >= 5:
        return "Moderate", 58, "Noticeable thermal anomaly detected. Schedule maintenance review."
    return "Low", 30, "Minor thermal irregularity detected. Reinspect and monitor."


def thermal_health_index_from_priority(priority: int) -> int:
    return max(5, 100 - priority)


def build_thermal_analysis_details(pred_class: str, confidence: float, severity: str) -> str:
    if pred_class == "Clean":
        return f"The thermal model predicted Clean with {confidence:.2%} confidence. No major thermal anomaly was detected."
    return f"The thermal model predicted Degraded with {confidence:.2%} confidence. Estimated severity is {severity} based on anomaly strength and area."


def _demo_result(img_pil: Image.Image, site_name: str, panel_id: str) -> dict:
    display_img, arr, x = preprocess_thermal_image(img_pil)
    pred_class = "Degraded"
    confidence = 0.82

    quality = thermal_quality_metrics(arr)
    severity, priority, recommendation = estimate_thermal_severity(pred_class, confidence, arr)
    health = thermal_health_index_from_priority(priority)

    return {
        "timestamp": datetime.now().isoformat(),
        "filename": "thermal_uploaded_image",
        "site_name": site_name,
        "panel_id": panel_id,
        "pred_class": pred_class,
        "triage": pred_class,
        "confidence": confidence,
        "confidence_label": thermal_confidence_label(confidence),
        "severity": severity,
        "maintenance": recommendation,
        "maintenance_priority_score": priority,
        "panel_health_index": health,
        "analysis_details": build_thermal_analysis_details(pred_class, confidence, severity),
        "recommendations": recommendation,
        "quality_warning": quality["quality_warning"],
        "blur_score": quality["blur_score"],
        "brightness": quality["brightness"],
        "pil_image": display_img,
        "array_image": arr,
        "input_tensor": x,
        "pred_idx": 1,
        "probs": np.array([0.18, 0.82], dtype=np.float32),
        "class_names": thermal_class_names,
        "model": thermal_model,
        "is_demo_mode": True,
        "degraded_probability": 0.82,
        "clean_probability": 0.18,
    }


def predict_thermal_from_pil(
    img_pil: Image.Image,
    filename: str = "thermal_uploaded_image",
    site_name: str = "Default Site",
    panel_id: str = ""
) -> dict:
    display_img, arr, x = preprocess_thermal_image(img_pil)

    if thermal_model is None:
        result = _demo_result(img_pil, site_name, panel_id)
        result["filename"] = filename
        return result

    probs = thermal_predict_with_tta(thermal_model, arr)

    clean_index = thermal_class_names.index("Clean") if "Clean" in thermal_class_names else 0
    degraded_index = thermal_class_names.index("Degraded") if "Degraded" in thermal_class_names else 1

    p_clean = float(probs[clean_index])
    p_degraded = float(probs[degraded_index])

    pred_class = "Degraded" if p_degraded >= recommended_threshold else "Clean"
    pred_idx = degraded_index if pred_class == "Degraded" else clean_index
    confidence = p_degraded if pred_class == "Degraded" else p_clean

    quality = thermal_quality_metrics(arr)
    severity, priority, recommendation = estimate_thermal_severity(pred_class, confidence, arr)
    health = thermal_health_index_from_priority(priority)

    return {
        "timestamp": datetime.now().isoformat(),
        "filename": filename,
        "site_name": site_name,
        "panel_id": panel_id,
        "pred_class": pred_class,
        "triage": pred_class,
        "confidence": float(confidence),
        "confidence_label": thermal_confidence_label(float(confidence)),
        "severity": severity,
        "maintenance": recommendation,
        "maintenance_priority_score": float(priority),
        "panel_health_index": float(health),
        "analysis_details": build_thermal_analysis_details(pred_class, float(confidence), severity),
        "recommendations": recommendation,
        "quality_warning": quality["quality_warning"],
        "blur_score": float(quality["blur_score"]),
        "brightness": float(quality["brightness"]),
        "pil_image": display_img,
        "array_image": arr,
        "input_tensor": x,
        "pred_idx": int(pred_idx),
        "probs": probs,
        "class_names": thermal_class_names,
        "model": thermal_model,
        "is_demo_mode": False,
        "degraded_probability": p_degraded,
        "clean_probability": p_clean,
    }


def predict_thermal_image(uploaded_file, site_name: str = "Default Site", panel_id: str = "") -> dict:
    img_pil = Image.open(uploaded_file).convert("RGB")
    return predict_thermal_from_pil(
        img_pil=img_pil,
        filename=getattr(uploaded_file, "name", "thermal_uploaded_image"),
        site_name=site_name,
        panel_id=panel_id
    )