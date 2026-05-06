import json
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "model"

DEFAULT_CLASSES = [
    "Bird-drop",
    "Clean",
    "Dusty",
    "Electrical-damage",
    "Physical-Damage",
    "Snow-Covered",
]

model = None
class_names = DEFAULT_CLASSES
metadata = {}
clean_index = None
unknown_threshold = 0.70
IMG_H = 300
IMG_W = 300
is_demo_mode = True

keras_files = list(MODEL_DIR.glob("*.keras"))
classes_file = MODEL_DIR / "class_names.json"
meta_file = MODEL_DIR / "model_metadata.json"

if keras_files and classes_file.exists():
    model = tf.keras.models.load_model(keras_files[0])
    with open(classes_file, "r") as f:
        class_names = json.load(f)

    if meta_file.exists():
        with open(meta_file, "r") as f:
            metadata = json.load(f)

    clean_index = class_names.index("Clean") if "Clean" in class_names else None
    unknown_threshold = float(metadata.get("unknown_threshold", 0.70))
    IMG_H = int(model.input_shape[1])
    IMG_W = int(model.input_shape[2])
    is_demo_mode = False
else:
    clean_index = class_names.index("Clean") if "Clean" in class_names else None


def confidence_label(conf: float) -> str:
    if conf >= 0.90:
        return "Very High Confidence"
    if conf >= 0.80:
        return "High Confidence"
    if conf >= 0.65:
        return "Moderate Confidence"
    return "Review Recommended"


def image_quality_metrics(arr_rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(arr_rgb.astype("uint8"), cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))

    warnings = []
    if blur_score < 30:
        warnings.append("Image appears blurry.")
    if brightness < 40:
        warnings.append("Image appears too dark.")
    if brightness > 220:
        warnings.append("Image appears too bright.")

    return {
        "blur_score": blur_score,
        "brightness": brightness,
        "quality_warning": " ".join(warnings) if warnings else None
    }


def predict_with_tta(model_obj, arr: np.ndarray) -> np.ndarray:
    versions = [
        arr,
        np.fliplr(arr),
        np.clip(arr * 1.05, 0, 255),
        np.clip(arr * 0.95, 0, 255),
    ]

    preds = []
    for v in versions:
        x = np.expand_dims(v.astype(np.float32), axis=0)
        p = model_obj.predict(x, verbose=0)[0]
        preds.append(p)

    return np.mean(preds, axis=0)


def compute_priority_and_health(
    pred_class: str,
    triage: str,
    confidence: float,
    quality_warning: str | None
) -> tuple[int, int, str, str]:
    if pred_class == "Unknown":
        severity = "Moderate"
        priority = 60
        health = 55
        maintenance = "Manual review recommended"
    elif triage == "Clean":
        severity = "Low"
        priority = 10
        health = int(88 + min(confidence, 1.0) * 10)
        maintenance = "None"
    else:
        class_priority_map = {
            "Physical-Damage": 92,
            "Electrical-damage": 88,
            "Snow-Covered": 58,
            "Dusty": 45,
            "Bird-drop": 38,
            "Clean": 10,
        }
        base_priority = class_priority_map.get(pred_class, 60)
        priority = int(base_priority + (confidence * 8))

        if priority >= 85:
            severity = "High"
            maintenance = "Urgent maintenance required"
        elif priority >= 55:
            severity = "Moderate"
            maintenance = "Inspection recommended"
        else:
            severity = "Low"
            maintenance = "Monitor"

        health = max(5, 100 - priority)

    if quality_warning:
        priority = min(100, priority + 8)
        health = max(0, health - 8)
        if pred_class == "Unknown":
            maintenance = "Manual review recommended"

    return priority, health, severity, maintenance


def build_recommendations(pred_class: str, triage: str, quality_warning: str | None) -> str:
    if pred_class == "Unknown":
        base = "The image does not confidently match any trained class. Manual review is recommended."
    elif triage == "Clean":
        base = "No immediate maintenance action is required."
    elif pred_class == "Physical-Damage":
        base = "Inspect the panel for cracking and schedule repair or replacement as soon as possible."
    elif pred_class == "Electrical-damage":
        base = "Inspect wiring, connectors, and electrical pathways to verify safe operation."
    elif pred_class == "Snow-Covered":
        base = "Remove snow coverage and reassess panel output after clearing."
    elif pred_class == "Dusty":
        base = "Clean the panel surface and monitor performance improvement."
    elif pred_class == "Bird-drop":
        base = "Clean the affected region and recheck for persistent localized obstruction."
    else:
        base = "Further inspection is recommended."

    if quality_warning:
        base += f" Note: {quality_warning}"

    return base


def preprocess_pil_image(img_pil: Image.Image) -> tuple[Image.Image, np.ndarray, np.ndarray]:
    img = img_pil.convert("RGB")
    display_img = img.copy()
    resized = img.resize((IMG_W, IMG_H))
    arr = np.array(resized, dtype=np.float32)
    x = np.expand_dims(arr, axis=0)
    return display_img, arr, x


def _demo_result(img_pil: Image.Image, site_name: str, panel_id: str) -> dict:
    pred_class = "Physical-Damage"
    confidence = 0.85
    triage = "Degraded"
    quality = image_quality_metrics(np.array(img_pil.resize((IMG_W, IMG_H))).astype(np.uint8))
    priority, health, severity, maintenance = compute_priority_and_health(
        pred_class, triage, confidence, quality["quality_warning"]
    )
    recommendations = build_recommendations(pred_class, triage, quality["quality_warning"])

    return {
        "timestamp": datetime.now().isoformat(),
        "filename": "uploaded_image",
        "site_name": site_name,
        "panel_id": panel_id,
        "pred_class": pred_class,
        "triage": triage,
        "confidence": confidence,
        "confidence_label": confidence_label(confidence),
        "severity": severity,
        "maintenance": maintenance,
        "maintenance_priority_score": priority,
        "panel_health_index": health,
        "analysis_details": "Demo prediction shown because no trained model was loaded.",
        "recommendations": recommendations,
        "quality_warning": quality["quality_warning"],
        "blur_score": quality["blur_score"],
        "brightness": quality["brightness"],
        "pil_image": img_pil,
        "array_image": np.array(img_pil.resize((IMG_W, IMG_H)), dtype=np.float32),
        "input_tensor": np.expand_dims(np.array(img_pil.resize((IMG_W, IMG_H)), dtype=np.float32), axis=0),
        "pred_idx": 4,
        "probs": np.array([0.03, 0.02, 0.03, 0.03, 0.85, 0.04]),
        "class_names": class_names,
        "model": None,
        "is_demo_mode": True,
    }


def predict_image_from_pil(
    img_pil: Image.Image,
    filename: str = "uploaded_image",
    site_name: str = "Default Site",
    panel_id: str = ""
) -> dict:
    display_img, arr, x = preprocess_pil_image(img_pil)

    if model is None:
        result = _demo_result(display_img, site_name, panel_id)
        result["filename"] = filename
        return result

    probs = predict_with_tta(model, arr)
    pred_idx = int(np.argmax(probs))
    max_conf = float(probs[pred_idx])

    pred_class = "Unknown" if max_conf < unknown_threshold else class_names[pred_idx]

    if clean_index is not None:
        p_clean = float(probs[clean_index])
        triage = "Degraded" if p_clean < 0.50 else "Clean"
    else:
        p_clean = None
        triage = "Unknown"

    quality = image_quality_metrics(arr.astype(np.uint8))
    priority, health, severity, maintenance = compute_priority_and_health(
        pred_class, triage, max_conf, quality["quality_warning"]
    )

    details = f"The model predicted {pred_class} with {max_conf:.2%} confidence."
    recommendations = build_recommendations(pred_class, triage, quality["quality_warning"])

    return {
        "timestamp": datetime.now().isoformat(),
        "filename": filename,
        "site_name": site_name,
        "panel_id": panel_id,
        "pred_class": pred_class,
        "triage": triage,
        "confidence": max_conf,
        "confidence_label": confidence_label(max_conf),
        "severity": severity,
        "maintenance": maintenance,
        "maintenance_priority_score": priority,
        "panel_health_index": health,
        "analysis_details": details,
        "recommendations": recommendations,
        "quality_warning": quality["quality_warning"],
        "blur_score": quality["blur_score"],
        "brightness": quality["brightness"],
        "pil_image": display_img,
        "array_image": arr,
        "input_tensor": x,
        "pred_idx": pred_idx,
        "probs": probs,
        "class_names": class_names,
        "model": model,
        "is_demo_mode": False,
        "p_clean": p_clean,
    }


def predict_image(uploaded_file, site_name: str = "Default Site", panel_id: str = "") -> dict:
    img_pil = Image.open(uploaded_file).convert("RGB")
    return predict_image_from_pil(
        img_pil=img_pil,
        filename=getattr(uploaded_file, "name", "uploaded_image"),
        site_name=site_name,
        panel_id=panel_id
    )


def predict_image_from_path(image_path: str | Path, site_name: str = "Default Site", panel_id: str = "") -> dict:
    image_path = Path(image_path)
    img_pil = Image.open(image_path).convert("RGB")
    return predict_image_from_pil(
        img_pil=img_pil,
        filename=image_path.name,
        site_name=site_name,
        panel_id=panel_id
    )