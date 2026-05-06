import warnings
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf
from scipy.ndimage import gaussian_filter
from skimage.segmentation import mark_boundaries, slic
from lime import lime_image

try:
    import shap  # type: ignore
    SHAP_AVAILABLE = True
except Exception:
    shap = None
    SHAP_AVAILABLE = False

EPS = 1e-8


# ============================================================
# Basic helpers
# ============================================================
def _to_float32(x):
    return np.asarray(x, dtype=np.float32)


def _to_uint8_image(x):
    x = np.asarray(x)
    if x.dtype != np.uint8:
        x = np.clip(x, 0, 255).astype(np.uint8)
    return x


def _normalize_01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    if x_max - x_min < EPS:
        return np.zeros_like(x, dtype=np.float32)
    return (x - x_min) / (x_max - x_min + EPS)


def _overlay_text(
    img: np.ndarray,
    lines: List[str],
    x: int = 16,
    y: int = 24,
    line_gap: int = 24
) -> np.ndarray:
    out = img.copy()
    for i, line in enumerate(lines):
        yy = y + i * line_gap
        cv2.putText(out, line, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, line, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _ensure_image_batch(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)

    if x.ndim == 3:
        x = np.expand_dims(x, axis=0)
    elif x.ndim == 4:
        pass
    elif x.ndim == 5 and x.shape[0] == 1:
        x = np.squeeze(x, axis=0)
    else:
        raise ValueError(f"Unsupported input tensor shape: {x.shape}")

    if x.ndim != 4:
        raise ValueError(f"Input tensor must be 4D after normalization, got: {x.shape}")

    return x


def _fix_rank4_tensor(x: tf.Tensor) -> tf.Tensor:
    while len(x.shape) > 4:
        squeezed = False
        for axis, dim in enumerate(x.shape):
            if dim == 1:
                x = tf.squeeze(x, axis=axis)
                squeezed = True
                break
        if not squeezed:
            raise ValueError(f"Could not squeeze tensor to rank 4. Current shape: {x.shape}")

    if len(x.shape) != 4:
        raise ValueError(f"Tensor must be rank 4 after squeezing. Got: {x.shape}")

    return x


# ============================================================
# Model helpers
# ============================================================
def _find_backbone(model):
    for layer in model.layers:
        if "efficientnet" in layer.name.lower():
            return layer
    raise RuntimeError("EfficientNet backbone not found in model.")


def _find_layer_by_name(model, name):
    for layer in model.layers:
        if layer.name == name:
            return layer
    return None


def _preprocess_for_backbone(model, input_tensor):
    x = tf.cast(input_tensor, tf.float32)

    aug = _find_layer_by_name(model, "aug")
    if aug is not None:
        x = aug(x, training=False)

    backbone = _find_backbone(model)
    backbone_name = backbone.name.lower()

    if "v2" in backbone_name:
        from tensorflow.keras.applications.efficientnet_v2 import preprocess_input
    else:
        from tensorflow.keras.applications.efficientnet import preprocess_input

    x = preprocess_input(x)
    return tf.cast(x, tf.float32)


def _model_predict_probs(model, images: np.ndarray) -> np.ndarray:
    x = _ensure_image_batch(images)
    preds = model(tf.convert_to_tensor(x, dtype=tf.float32), training=False).numpy()
    return np.asarray(preds, dtype=np.float32)


# ============================================================
# Panel-region helpers
# ============================================================
def _estimate_panel_mask(img_uint8: np.ndarray) -> np.ndarray:
    img = _to_uint8_image(img_uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray_eq = cv2.equalizeHist(gray)
    blur = cv2.GaussianBlur(gray_eq, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 130)

    kernel = np.ones((5, 5), np.uint8)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    dilated = cv2.dilate(closed, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = gray.shape[:2]
    image_area = h * w
    best_mask = None
    best_score = -1.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.10 * image_area:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 0.20 * w or bh < 0.20 * h:
            continue

        rect_area = float(bw * bh)
        fill_ratio = area / (rect_area + EPS)
        aspect = bw / (bh + EPS)

        if 0.3 <= aspect <= 4.0 and fill_ratio > 0.25:
            score = area * fill_ratio
            if score > best_score:
                best_score = score
                best_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(best_mask, [cnt], -1, 255, thickness=-1)

    if best_mask is None:
        return np.ones((h, w), dtype=np.float32)

    best_mask = cv2.morphologyEx(best_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=1)
    best_mask = cv2.GaussianBlur(best_mask, (11, 11), 0)
    best_mask = best_mask.astype(np.float32) / 255.0

    if np.mean(best_mask > 0.25) < 0.15:
        return np.ones((h, w), dtype=np.float32)

    return best_mask


def _apply_mask_to_heatmap(heatmap: np.ndarray, panel_mask: np.ndarray) -> np.ndarray:
    hm = _normalize_01(heatmap)
    pm = _normalize_01(panel_mask)
    return _normalize_01(hm * pm)


def _quadrant_label(cx: float, cy: float) -> str:
    if cy < 0.5 and cx < 0.5:
        return "upper-left"
    if cy < 0.5 and cx >= 0.5:
        return "upper-right"
    if cy >= 0.5 and cx < 0.5:
        return "lower-left"
    return "lower-right"


# ============================================================
# Grad-CAM
# ============================================================
def _get_gradcam_candidate_layers(model) -> List[tf.keras.layers.Layer]:
    backbone = _find_backbone(model)
    candidates = []

    preferred_names = [
        "top_conv",
        "post_swish",
    ]

    for name in preferred_names:
        try:
            layer = backbone.get_layer(name)
            if len(layer.output.shape) == 4:
                candidates.append(layer)
        except Exception:
            pass

    preferred_keywords = [
        "top_conv",
        "post_swish",
        "project_conv",
        "expand_conv",
        "add",
    ]

    for layer in reversed(backbone.layers):
        try:
            if len(layer.output.shape) == 4 and any(k in layer.name.lower() for k in preferred_keywords):
                if layer not in candidates:
                    candidates.append(layer)
        except Exception:
            pass

    for layer in reversed(backbone.layers):
        try:
            if len(layer.output.shape) == 4 and layer not in candidates:
                candidates.append(layer)
        except Exception:
            pass

    if not candidates:
        raise RuntimeError("No suitable 4D backbone layers found for Grad-CAM.")

    return candidates


def _get_head_layers(model):
    gap_layer = None
    dropout_layer = None
    dense_layer = None

    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D):
            gap_layer = layer
        elif isinstance(layer, tf.keras.layers.Dropout):
            dropout_layer = layer

    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Dense):
            dense_layer = layer
            break

    if gap_layer is None or dense_layer is None:
        raise RuntimeError("Could not find GAP and Dense head layers for Grad-CAM.")

    return gap_layer, dropout_layer, dense_layer


def _try_gradcam_for_layer(
    model,
    target_layer,
    input_tensor,
    pred_idx=None,
):
    backbone = _find_backbone(model)
    gap_layer, dropout_layer, dense_layer = _get_head_layers(model)

    backbone_cam_model = tf.keras.Model(
        inputs=backbone.input,
        outputs=[target_layer.output, backbone.output]
    )

    # Pass raw 0-255 input directly. EfficientNetV2 has Rescaling+Normalization
    # built into the backbone. Calling preprocess_input here causes double-
    # preprocessing which saturates activations and zeros out all gradients.
    raw_x = tf.convert_to_tensor(input_tensor, dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs, features = backbone_cam_model(raw_x, training=False)

        conv_outputs = tf.cast(conv_outputs, tf.float32)
        features = tf.cast(features, tf.float32)

        conv_outputs = _fix_rank4_tensor(conv_outputs)
        features = _fix_rank4_tensor(features)

        y = gap_layer(features)
        if dropout_layer is not None:
            y = dropout_layer(y, training=False)
        predictions = dense_layer(y)

        if pred_idx is None:
            pred_idx_local = int(tf.argmax(predictions[0]).numpy())
        else:
            pred_idx_local = int(pred_idx)

        class_score = predictions[:, pred_idx_local]

    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        return None

    grads = tf.cast(grads, tf.float32)
    grads = _fix_rank4_tensor(grads)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]

    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap.numpy().astype(np.float32)

    if np.max(heatmap) <= 0:
        return None

    return heatmap, pred_idx_local, target_layer.name


def make_gradcam_heatmap(
    model,
    input_tensor,
    pred_idx=None,
    smooth_sigma: float = 2.0,
    use_panel_mask: bool = True,
    top_percentile: float = 85.0,
):
    input_tensor = _ensure_image_batch(input_tensor)
    candidates = _get_gradcam_candidate_layers(model)

    chosen_heatmap = None
    chosen_pred_idx = None
    chosen_layer_name = None

    for layer in candidates:
        result = _try_gradcam_for_layer(
            model=model,
            target_layer=layer,
            input_tensor=input_tensor,
            pred_idx=pred_idx,
        )
        if result is not None:
            chosen_heatmap, chosen_pred_idx, chosen_layer_name = result
            break

    if chosen_heatmap is None:
        raise RuntimeError(
            "Grad-CAM failed for all candidate backbone layers. "
            "This model likely needs a manually locked target layer."
        )

    heatmap = chosen_heatmap

    if smooth_sigma > 0:
        heatmap = gaussian_filter(heatmap, sigma=smooth_sigma)

    heatmap = _normalize_01(heatmap)

    img_uint8 = _to_uint8_image(np.squeeze(input_tensor, axis=0))
    img_h, img_w = img_uint8.shape[:2]

    heatmap = cv2.resize(heatmap, (img_w, img_h), interpolation=cv2.INTER_CUBIC)
    heatmap = _normalize_01(heatmap)

    panel_mask = _estimate_panel_mask(img_uint8) if use_panel_mask else np.ones((img_h, img_w), dtype=np.float32)
    heatmap = _apply_mask_to_heatmap(heatmap, panel_mask)

    thresh = np.percentile(heatmap, top_percentile)
    strong_mask = (heatmap >= thresh).astype(np.float32)

    ys, xs = np.where(strong_mask > 0)
    if len(xs) > 0 and len(ys) > 0:
        cx = float(np.mean(xs) / max(img_w - 1, 1))
        cy = float(np.mean(ys) / max(img_h - 1, 1))
    else:
        cx, cy = 0.5, 0.5

    stats = {
        "pred_idx": int(chosen_pred_idx),
        "target_layer": chosen_layer_name,
        "hotspot_area_pct": float(np.mean(strong_mask) * 100.0),
        "mean_activation": float(np.mean(heatmap)),
        "max_activation": float(np.max(heatmap)),
        "dominant_quadrant": _quadrant_label(cx, cy),
        "strong_mask": strong_mask,
        "panel_mask": panel_mask,
    }

    return heatmap, stats


def overlay_heatmap(
    img_uint8,
    heatmap,
    alpha: float = 0.52,
    colormap: int = cv2.COLORMAP_TURBO,
    show_contours: bool = True
):
    img_uint8 = _to_uint8_image(img_uint8)
    heatmap = _normalize_01(heatmap)

    heatmap_uint8 = np.uint8(255 * heatmap)
    colored = cv2.applyColorMap(heatmap_uint8, colormap)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(img_uint8, 1.0 - alpha, colored, alpha, 0)

    if show_contours:
        thresh = np.percentile(heatmap, 88)
        binary = (heatmap >= thresh).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)

    return overlay


def create_focus_overlay(img_uint8: np.ndarray, heatmap: np.ndarray, strong_mask: np.ndarray) -> np.ndarray:
    img = _to_uint8_image(img_uint8)
    focus = np.maximum(_normalize_01(heatmap), strong_mask)
    focus = gaussian_filter(focus, sigma=1.0)
    focus = _normalize_01(focus)

    out = img.astype(np.float32).copy()
    dim_factor = 0.18 + 0.82 * focus[..., None]
    out *= dim_factor
    out = np.clip(out, 0, 255).astype(np.uint8)

    binary = (strong_mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 215, 0), 2)
    return out


def summarize_gradcam_stats(stats: Dict[str, Any]) -> List[str]:
    area = stats["hotspot_area_pct"]
    quadrant = stats["dominant_quadrant"]
    peak = stats["max_activation"]
    mean_act = stats["mean_activation"]
    layer_name = stats.get("target_layer", "unknown_layer")

    localized = "localized" if area < 14 else "diffuse"
    return [
        f"Attention is {localized}.",
        f"Strongest response is in the {quadrant} quadrant.",
        f"High-importance area covers {area:.1f}%.",
        f"Peak activation: {peak:.2f} | Mean activation: {mean_act:.2f}",
        f"Grad-CAM layer: {layer_name}",
    ]


def generate_gradcam_overlay(
    model,
    array_image,
    input_tensor,
    pred_idx,
    return_metadata: bool = False
):
    array_image = _to_float32(array_image)
    input_tensor = _ensure_image_batch(input_tensor)

    heatmap, stats = make_gradcam_heatmap(
        model=model,
        input_tensor=input_tensor,
        pred_idx=pred_idx,
        smooth_sigma=2.0,
        use_panel_mask=True,
        top_percentile=85.0
    )

    overlay = overlay_heatmap(
        array_image,
        heatmap,
        alpha=0.52,
        colormap=cv2.COLORMAP_TURBO,
        show_contours=True
    )

    focus_overlay = create_focus_overlay(array_image, heatmap, stats["strong_mask"])
    summary_lines = summarize_gradcam_stats(stats)
    overlay_with_text = _overlay_text(overlay, summary_lines[:4])

    if return_metadata:
        return {
            "overlay": overlay_with_text,
            "focus_overlay": focus_overlay,
            "heatmap": heatmap,
            "stats": stats,
            "summary_lines": summary_lines,
        }

    return overlay_with_text


# ============================================================
# LIME
# ============================================================
def _predict_fn_for_lime(model):
    """LIME passes raw 0-255 uint8 images. The backbone already has Rescaling
    and Normalization built in, so no preprocessing should be applied here."""
    def predict_fn(images):
        x = np.asarray(images, dtype=np.float32)
        return _model_predict_probs(model, x)
    return predict_fn


def generate_lime_overlay(
    model,
    array_image,
    num_samples: int = 2600,
    n_segments: int = 170,
    compactness: float = 6.0,
    sigma: float = 0.7,
    positive_only: bool = True,
    num_features: int = 16,
    min_weight: float = 0.005,
    return_metadata: bool = False
):
    img_uint8 = _to_uint8_image(array_image)
    explainer = lime_image.LimeImageExplainer(random_state=42)

    explanation = explainer.explain_instance(
        img_uint8,
        classifier_fn=_predict_fn_for_lime(model),
        top_labels=1,
        hide_color=0,
        num_samples=num_samples,
        segmentation_fn=lambda x: slic(
            x,
            n_segments=n_segments,
            compactness=compactness,
            sigma=sigma,
            start_label=1
        )
    )

    pred_idx = explanation.top_labels[0]
    temp, mask = explanation.get_image_and_mask(
        pred_idx,
        positive_only=positive_only,
        num_features=num_features,
        hide_rest=False,
        min_weight=min_weight
    )

    base = np.clip(temp, 0, 255).astype(np.uint8)

    lime_img = mark_boundaries(
        base / 255.0,
        mask,
        color=(1.0, 0.95, 0.0),
        mode="thick"
    )
    lime_img = np.clip(lime_img * 255, 0, 255).astype(np.uint8)

    region = (mask > 0).astype(np.float32)
    emphasis = img_uint8.copy().astype(np.float32)
    emphasis *= (0.15 + 0.85 * region[..., None])
    emphasis = np.clip(emphasis, 0, 255).astype(np.uint8)

    contours = (region * 255).astype(np.uint8)
    cnts, _ = cv2.findContours(contours, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(emphasis, cnts, -1, (255, 215, 0), 2)

    selected_pct = float(np.mean(mask > 0) * 100.0)
    lines = [
        "LIME highlights influential superpixel regions.",
        f"Selected region coverage: {selected_pct:.1f}%",
        f"Top explained class index: {pred_idx}",
    ]
    lime_img = _overlay_text(lime_img, lines)

    if return_metadata:
        return {
            "overlay": lime_img,
            "focus_overlay": emphasis,
            "mask": mask.astype(np.uint8),
            "pred_idx": int(pred_idx),
            "selected_pct": selected_pct,
            "summary_lines": lines,
        }

    return lime_img


# ============================================================
# SHAP
# ============================================================
def generate_shap_overlay(
    model,
    array_image,
    max_evals: int = 900,
    batch_size: int = 32,
    blur_sigma: Tuple[int, int] = (16, 16),
    return_metadata: bool = False
):
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP is not installed. Run: pip install shap")

    img_uint8 = _to_uint8_image(array_image)
    image_batch = np.expand_dims(img_uint8.astype(np.float32), axis=0)

    masker = shap.maskers.Image(f"blur({blur_sigma[0]},{blur_sigma[1]})", img_uint8.shape)

    # The backbone already has Rescaling+Normalization built in, so pass
    # raw 0-255 values directly — no preprocess_input needed here.
    def f(x):
        x = np.asarray(x, dtype=np.float32)
        return _model_predict_probs(model, x)

    # Determine number of output classes so SHAP gets proper output_names
    try:
        n_classes = model.output_shape[-1]
        output_names = [str(i) for i in range(n_classes)]
    except Exception:
        output_names = None

    explainer = shap.Explainer(f, masker, output_names=output_names)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shap_values = explainer(
            image_batch,
            max_evals=max_evals,
            batch_size=batch_size
        )

    preds = f(image_batch)[0]
    pred_idx = int(np.argmax(preds))

    # shap_values.values shape varies by SHAP version:
    #   older: (1, H, W, C, n_classes)  -> index [0, ..., pred_idx]
    #   newer: (1, H, W, n_classes)     -> index [0, :, :, pred_idx]
    # Use .values and flatten to (H, W) safely.
    sv = shap_values.values
    if sv is None:
        raise RuntimeError("SHAP returned no values.")

    # Drop the batch dim
    sv = sv[0]  # now (H, W, C, n_cls) or (H, W, n_cls)

    # Pull out the predicted class slice
    if sv.ndim == 4:          # (H, W, C, n_cls)
        vals = sv[..., pred_idx]          # (H, W, C)
        vals = np.mean(np.abs(vals), axis=-1)  # (H, W)
    elif sv.ndim == 3:        # (H, W, n_cls)  — some SHAP versions collapse C
        vals = np.abs(sv[..., pred_idx])  # (H, W)
    else:                      # unexpected — just take abs mean over all trailing dims
        vals = np.mean(np.abs(sv), axis=tuple(range(1, sv.ndim)))

    vals = _normalize_01(vals)
    vals = gaussian_filter(vals, sigma=1.8)

    panel_mask = _estimate_panel_mask(img_uint8)
    vals = _apply_mask_to_heatmap(vals, panel_mask)

    thresh = np.percentile(vals, 86)
    strong_mask = (vals >= thresh).astype(np.float32)

    overlay = overlay_heatmap(
        img_uint8,
        vals,
        alpha=0.50,
        colormap=cv2.COLORMAP_TURBO,
        show_contours=True
    )

    focus_overlay = create_focus_overlay(img_uint8, vals, strong_mask)

    area_pct = float(np.mean(strong_mask) * 100.0)
    lines = [
        "SHAP shows pixel regions that most affect prediction.",
        f"Explained class index: {pred_idx}",
        f"Strong attribution area: {area_pct:.1f}%",
    ]
    overlay = _overlay_text(overlay, lines)

    if return_metadata:
        return {
            "overlay": overlay,
            "focus_overlay": focus_overlay,
            "heatmap": vals,
            "strong_mask": strong_mask,
            "pred_idx": pred_idx,
            "selected_pct": area_pct,
            "summary_lines": lines,
        }

    return overlay


# ============================================================
# Global output summary
# ============================================================
def summarize_global_modality(
    class_names: Optional[List[str]],
    probs: np.ndarray,
    top_k: int = 3
) -> List[Dict[str, Any]]:
    probs = np.asarray(probs, dtype=np.float32).flatten()
    order = np.argsort(probs)[::-1][:top_k]

    results = []
    for idx in order:
        label = class_names[idx] if class_names is not None and idx < len(class_names) else f"class_{idx}"
        results.append({
            "class_index": int(idx),
            "class_name": label,
            "probability": float(probs[idx]),
        })
    return results


def build_global_modality_text(
    class_names: Optional[List[str]],
    probs: np.ndarray,
    top_k: int = 3
) -> List[str]:
    ranked = summarize_global_modality(class_names, probs, top_k=top_k)
    lines = ["Top model outputs:"]
    for item in ranked:
        lines.append(f"- {item['class_name']}: {item['probability'] * 100:.1f}%")
    return lines