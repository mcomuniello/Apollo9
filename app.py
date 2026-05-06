from pathlib import Path
from datetime import datetime
from io import BytesIO

import pandas as pd
from PIL import Image
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT

from api_client import call_rgb_api, call_thermal_api
from inference import predict_image_from_path, metadata as rgb_model_metadata
from explainability import (
    SHAP_AVAILABLE,
    generate_gradcam_overlay,
    generate_lime_overlay,
    generate_shap_overlay,
)
from thermal_inference import thermal_metadata, predict_thermal_from_pil


# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Apollo9",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# PATHS
# ============================================================
BASE_DIR = Path(__file__).parent
HISTORY_DIR = BASE_DIR / "history"
UPLOADS_DIR = BASE_DIR / "assets" / "uploads"
LOGO_DIR = BASE_DIR / "assets" / "logo"
ICON_PATH = LOGO_DIR / "apollo9_icon.png"

HISTORY_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
LOGO_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_FILE = HISTORY_DIR / "analysis_history.csv"

# ============================================================
# STATIC MODEL INFO
# ============================================================
RGB_MODEL_INFO = {
    "dataset_name": "Faulty_solar_panel + ITC RGB Clean Calibration Set",
    "dataset_source": "Public RGB solar panel fault dataset plus 91 verified clean ITC Building RGB images captured at Binghamton University",
    "dataset_summary": (
        "The RGB branch is a six-class visible-condition classifier. The base training set came from the public "
        "Faulty_solar_panel dataset, which includes visible examples of clean panels, dust, bird droppings, snow coverage, "
        "electrical damage, and physical damage. After field testing at the ITC Building, 91 real campus RGB images were added "
        "as verified Clean examples to improve field calibration and reduce false-positive defect predictions on clean panels. "
        "The purpose of this refinement was not to create artificial defects, but to teach the model what real clean Binghamton "
        "campus panels look like under actual lighting, distance, angle, and environmental conditions."
    ),
    "field_calibration_summary": (
        "ITC RGB images were treated as verified Clean field-calibration examples. They were added to the Clean class and oversampled "
        "during training so that the model would better recognize clean campus imagery while preserving defect patterns learned from "
        "the public dataset."
    ),
    "license": "Public dataset / educational project use; ITC images captured by Apollo9 team",
    "usability": "Field-calibrated prototype",
    "classes": [
        "Bird-drop",
        "Clean",
        "Dusty",
        "Electrical-damage",
        "Physical-Damage",
        "Snow-Covered",
    ],
    "class_counts": {
        "Bird-drop": 207,
        "Clean": 557,
        "Dusty": 190,
        "Electrical-damage": 103,
        "Physical-Damage": 69,
        "Snow-Covered": 123,
    },
    "total_images": 1249,
    "itc_images_added": 91,
    "split_sizes": {"Train": 874, "Validation": 187, "Test": 188},
    "balanced_train_count_per_class": 390,
    "input_size": "300 x 300 x 3",
    "tensorflow_version": "2.19.0",
    "mixed_precision": "mixed_float16",
    "backbone": "EfficientNetV2-B3",
    "model_name": "apollo9_rgb_effnetv2b3_itc_calibrated",
    "training_strategy": [
        "Six-class RGB condition classification",
        "EfficientNetV2B3 transfer learning with ImageNet initialization",
        "Verified ITC campus RGB images added as Clean field-calibration examples",
        "Class-balanced oversampling of the training split only",
        "Two-stage fine-tuning with checkpointing, early stopping, and learning-rate reduction",
        "Unknown / Review gating when maximum class confidence is below threshold",
        "Binary Clean vs Degraded reporting derived from the six-class prediction",
    ],
    "final_metrics": {
        "validation_accuracy": 0.8663,
        "validation_macro_f1": 0.8289,
        "test_accuracy": 0.9149,
        "test_macro_f1": 0.9063,
        "binary_test_accuracy": 0.9468,
        "binary_test_macro_f1": 0.9462,
        "unknown_threshold": 0.70,
        "unknown_flagged_test": "13 / 188",
        "itc_clean_prediction_rate": 1.0000,
        "itc_average_clean_probability": 0.9995,
        "itc_average_max_confidence": 0.9995,
    },
    "test_report_rows": [
        {"Class": "Bird-drop", "Precision": 0.9333, "Recall": 0.9032, "F1": 0.9180, "Support": 31},
        {"Class": "Clean", "Precision": 0.9405, "Recall": 0.9405, "F1": 0.9405, "Support": 84},
        {"Class": "Dusty", "Precision": 0.7812, "Recall": 0.8621, "F1": 0.8197, "Support": 29},
        {"Class": "Electrical-damage", "Precision": 0.9286, "Recall": 0.8667, "F1": 0.8966, "Support": 15},
        {"Class": "Physical-Damage", "Precision": 1.0000, "Recall": 0.8000, "F1": 0.8889, "Support": 10},
        {"Class": "Snow-Covered", "Precision": 0.9500, "Recall": 1.0000, "F1": 0.9744, "Support": 19},
    ],
    "binary_report_rows": [
        {"Class": "Clean", "Precision": 0.9405, "Recall": 0.9405, "F1": 0.9405, "Support": 84},
        {"Class": "Degraded", "Precision": 0.9519, "Recall": 0.9519, "F1": 0.9519, "Support": 104},
    ],
    "notes": (
        "The RGB model should be presented as a visible-condition classifier. It is strongest when images are clear, centered, "
        "and show the panel surface. Results should be interpreted with confidence, image quality warnings, and explainability overlays."
    ),
}

THERMAL_MODEL_INFO_DEFAULT = {
    "dataset_name": "PVF-10 + ITC Testo 860i Clean Calibration Set",
    "dataset_source": "PVF thermal photovoltaic fault dataset plus 91 verified clean ITC thermal images captured with a Testo 860i",
    "dataset_summary": (
        "The thermal branch is a binary Clean versus Degraded anomaly-screening model. PVF-10 healthy images were mapped to Clean, "
        "and abnormal thermal categories were mapped to Degraded. During field testing, the original thermal model over-flagged visually "
        "clean ITC panels as degraded because the Testo 860i field images differed from the public thermal dataset. To reduce this domain shift, "
        "91 ITC thermal images were added as verified Clean field-calibration examples. The thermal output should be interpreted as a maintenance "
        "triage signal, not a standalone confirmation of electrical failure."
    ),
    "field_calibration_summary": (
        "ITC Testo 860i thermal images were incorporated as verified Clean examples to teach the model the appearance of clean campus thermal imagery. "
        "This improved the Clean prediction rate on the ITC validation set while preserving PVF degraded examples for anomaly detection."
    ),
    "license": "PVF source-defined research dataset / educational project use; ITC images captured by Apollo9 team",
    "classes": ["Clean", "Degraded"],
    "class_counts": {
        "Clean": 3464,
        "Degraded": 3657,
    },
    "pvf_train_counts": {"Clean": 1368, "Degraded": 3657},
    "pvf_test_counts": {"Clean": 151, "Degraded": 403},
    "total_train_images_after_calibration": 7121,
    "test_images": 554,
    "itc_images_added": 91,
    "input_size": "300 x 300 x 3",
    "backbone": "EfficientNetV2-B3",
    "model_name": "apollo9_thermal_effnetv2b3_itc_clean_calibrated",
    "task_type": "Binary thermal anomaly screening and maintenance triage",
    "training_strategy": [
        "PVF healthy images mapped to Clean",
        "PVF abnormal thermal categories mapped to Degraded",
        "ITC Testo 860i thermal images added as verified Clean field-calibration examples",
        "EfficientNetV2B3 transfer learning with ImageNet initialization",
        "Class-balanced training after clean calibration",
        "Threshold-based Degraded decision rule",
        "ITC field validation to measure false-positive reduction on clean campus panels",
        "Severity estimation after prediction using anomaly strength and area",
    ],
    "final_metrics": {
        "test_accuracy": 0.9116,
        "test_macro_f1": 0.8955,
        "clean_precision": 0.7742,
        "clean_recall": 0.9536,
        "clean_f1": 0.8546,
        "degraded_precision": 0.9810,
        "degraded_recall": 0.8958,
        "degraded_f1": 0.9364,
        "recommended_degraded_threshold": 0.37,
        "threshold_tuned_accuracy": 0.9404,
        "threshold_tuned_macro_f1": 0.9265,
        "itc_average_clean_probability": 0.9895,
        "itc_average_degraded_probability": 0.0105,
        "itc_clean_rate_argmax": 1.0000,
        "itc_clean_rate_threshold": 1.0000,
    },
    "test_report_rows": [
        {"Class": "Clean", "Precision": 0.7742, "Recall": 0.9536, "F1": 0.8546, "Support": 151},
        {"Class": "Degraded", "Precision": 0.9810, "Recall": 0.8958, "F1": 0.9364, "Support": 403},
    ],
    "notes": (
        "The thermal model is best described as an anomaly-screening branch. A Degraded prediction means the thermal pattern deserves review; "
        "it does not prove a specific fault without field context, comparison to neighboring panels, and visual confirmation."
    ),
}

THERMAL_GUIDE = [
    {
        "title": "Localized Hotspot",
        "description": "A concentrated hot region that may indicate a localized cell anomaly, connector issue, shading effect, soiling concentration, or early-stage electrical irregularity.",
        "severity": "Low to High depending on intensity, size, and persistence",
        "recommendation": "Reinspect the same panel, compare with neighboring panels, review the paired RGB image, and prioritize inspection if the hotspot is intense or repeated."
    },
    {
        "title": "Diffuse Elevated Heating",
        "description": "A broad warming pattern across much of the module, which may be associated with environmental loading, surface contamination, mismatch, or generalized underperformance.",
        "severity": "Moderate",
        "recommendation": "Check capture conditions, inspect surface condition, compare power output if available, and repeat the thermal capture under similar conditions."
    },
    {
        "title": "Linear / String-Like Thermal Band",
        "description": "An elongated thermal band that may follow internal electrical pathways, substrings, bypass-diode areas, or row-level effects.",
        "severity": "Moderate to High",
        "recommendation": "Review wiring, substrings, connectors, and electrical pathways. Escalate when the band is strong, persistent, or aligned with repeated output loss."
    },
    {
        "title": "Edge or Junction Region Abnormality",
        "description": "Heating near panel edges, junction regions, connectors, or module boundaries that can suggest connection-related concerns or localized stress.",
        "severity": "Moderate to High",
        "recommendation": "Inspect junction-related components, wiring paths, connector areas, and panel edges. Compare against the paired RGB image for visible damage."
    },
    {
        "title": "Patchy Thermal Non-Uniformity",
        "description": "Irregular mixed-temperature patterns that may be caused by shading, reflection, uneven soiling, environmental effects, or multiple degradation mechanisms.",
        "severity": "Low to Moderate",
        "recommendation": "Retake the image, check for glare or shading, compare with future captures, and escalate only if the pattern remains consistent."
    },
]

# ============================================================
# SESSION STATE
# ============================================================
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

if "selected_record" not in st.session_state:
    st.session_state.selected_record = None

if "xai_cache" not in st.session_state:
    st.session_state.xai_cache = {}


# ============================================================
# HISTORY SCHEMA
# ============================================================
HISTORY_COLUMNS = [
    "timestamp",
    "date",
    "system_type",
    "filename",
    "site_name",
    "panel_id",
    "pred_class",
    "triage",
    "confidence",
    "confidence_label",
    "severity",
    "maintenance",
    "maintenance_priority_score",
    "panel_health_index",
    "analysis_details",
    "recommendations",
    "quality_warning",
    "blur_score",
    "brightness",
    "image_path",
]

NUMERIC_COLUMNS = [
    "confidence",
    "maintenance_priority_score",
    "panel_health_index",
    "blur_score",
    "brightness",
]

NUMERIC_DEFAULTS = {
    "confidence": 0.0,
    "maintenance_priority_score": 50.0,
    "panel_health_index": 50.0,
    "blur_score": 0.0,
    "brightness": 0.0,
}


# ============================================================
# HELPERS
# ============================================================
def safe_image(size=(900, 520), color=(239, 246, 255)) -> Image.Image:
    return Image.new("RGB", size, color)


def triage_badge_color(triage: str) -> str:
    return {
        "Clean": "#10b981",
        "Degraded": "#ef4444",
        "Unknown": "#f59e0b",
    }.get(triage, "#64748b")


def health_color(v: float) -> str:
    if v >= 70:
        return "#10b981"
    if v >= 40:
        return "#f59e0b"
    return "#ef4444"


def system_badge_color(system_type: str) -> str:
    return {"RGB": "#2563eb", "Thermal": "#7c3aed"}.get(system_type, "#475569")


def resolve_image_path(filename: str, image_path: str) -> str:
    if image_path and Path(image_path).exists():
        return image_path
    if filename:
        candidate = UPLOADS_DIR / filename
        if candidate.exists():
            return str(candidate)
    return ""


def save_uploaded_file(uploaded_file) -> str:
    target = UPLOADS_DIR / uploaded_file.name
    with open(target, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return str(target)


def metric_card(title: str, value: str, caption: str, variant: str = "default") -> None:
    extra = " thermal-card" if variant == "thermal" else ""
    st.markdown(
        f'''
        <div class="metric-card{extra}">
            <div class="card-title">{title}</div>
            <div class="card-value">{value}</div>
            <div class="card-caption">{caption}</div>
        </div>
        ''',
        unsafe_allow_html=True
    )


def info_row(label: str, value: str) -> str:
    return f'<div class="info-row"><span>{label}</span><strong>{value}</strong></div>'


def format_date_value(v) -> str:
    try:
        ts = pd.to_datetime(v)
        if pd.isna(ts):
            return "—"
        return ts.strftime("%b %d, %Y")
    except Exception:
        return str(v)


# ============================================================
# HISTORY FUNCTIONS
# ============================================================
def clean_history_df(df: pd.DataFrame) -> pd.DataFrame:
    for col in HISTORY_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(NUMERIC_DEFAULTS[col])

    text_cols = [
        "system_type",
        "filename",
        "site_name",
        "panel_id",
        "pred_class",
        "triage",
        "confidence_label",
        "severity",
        "maintenance",
        "analysis_details",
        "recommendations",
        "quality_warning",
        "image_path",
    ]
    for col in text_cols:
        df[col] = df[col].fillna("").astype(str)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["image_path"] = df.apply(
        lambda row: resolve_image_path(str(row.get("filename", "")), str(row.get("image_path", ""))),
        axis=1
    )
    df["system_type"] = df["system_type"].replace("", "RGB")
    return df


def load_history() -> pd.DataFrame:
    if HISTORY_FILE.exists():
        try:
            return clean_history_df(pd.read_csv(HISTORY_FILE))
        except Exception:
            pass

    demo = pd.DataFrame([
        {
            "timestamp": datetime.now().isoformat(),
            "date": datetime.now().strftime("%Y-%m-%d"),
            "system_type": "RGB",
            "filename": "sample_damage.jpg",
            "site_name": "ITC Building",
            "panel_id": "ITC-A1",
            "pred_class": "Physical-Damage",
            "triage": "Degraded",
            "confidence": 0.91,
            "confidence_label": "Very High Confidence",
            "severity": "High",
            "maintenance": "Urgent maintenance required",
            "maintenance_priority_score": 93,
            "panel_health_index": 12,
            "analysis_details": "Visible cracks and damage likely reduce efficiency.",
            "recommendations": "Immediate inspection and repair recommended.",
            "quality_warning": "",
            "blur_score": 120.0,
            "brightness": 110.0,
            "image_path": "",
        },
        {
            "timestamp": datetime.now().isoformat(),
            "date": datetime.now().strftime("%Y-%m-%d"),
            "system_type": "Thermal",
            "filename": "sample_thermal.jpg",
            "site_name": "ITC Building",
            "panel_id": "ITC-T2",
            "pred_class": "Degraded",
            "triage": "Degraded",
            "confidence": 0.89,
            "confidence_label": "High Confidence",
            "severity": "Moderate",
            "maintenance": "Noticeable thermal anomaly detected. Schedule maintenance review.",
            "maintenance_priority_score": 58,
            "panel_health_index": 42,
            "analysis_details": "Thermal anomaly pattern suggests a degraded panel region.",
            "recommendations": "Schedule maintenance review and compare against neighboring panels.",
            "quality_warning": "",
            "blur_score": 80.0,
            "brightness": 135.0,
            "image_path": "",
        },
    ])
    demo.to_csv(HISTORY_FILE, index=False)
    return clean_history_df(demo)


history_df = load_history()


def refresh_history() -> None:
    global history_df
    history_df = load_history()


def save_analysis_row(row: dict, system_type: str) -> None:
    global history_df

    save_row = {
        "timestamp": row.get("timestamp", datetime.now().isoformat()),
        "date": datetime.now().strftime("%Y-%m-%d"),
        "system_type": system_type,
        "filename": row.get("filename", "uploaded_image"),
        "site_name": row.get("site_name", "Default Site"),
        "panel_id": row.get("panel_id", ""),
        "pred_class": row.get("pred_class", "Unknown"),
        "triage": row.get("triage", "Unknown"),
        "confidence": float(row.get("confidence", 0.0)),
        "confidence_label": row.get("confidence_label", "Review Recommended"),
        "severity": row.get("severity", "Moderate"),
        "maintenance": row.get("maintenance", "Manual review recommended"),
        "maintenance_priority_score": float(row.get("maintenance_priority_score", 50)),
        "panel_health_index": float(row.get("panel_health_index", 50)),
        "analysis_details": row.get("analysis_details", ""),
        "recommendations": row.get("recommendations", ""),
        "quality_warning": row.get("quality_warning", ""),
        "blur_score": float(row.get("blur_score", 0)),
        "brightness": float(row.get("brightness", 0)),
        "image_path": row.get("image_path", ""),
    }

    history_df = pd.concat([history_df, pd.DataFrame([save_row])], ignore_index=True)
    history_df = clean_history_df(history_df)
    history_df.to_csv(HISTORY_FILE, index=False)


# ============================================================
# DETAIL / XAI HELPERS
# ============================================================
def prepare_record_for_detail(row_dict: dict) -> dict:
    image_path = row_dict.get("image_path", "")
    system_type = row_dict.get("system_type", "RGB")

    if not image_path or not Path(image_path).exists():
        return row_dict

    try:
        if system_type == "RGB":
            result = predict_image_from_path(
                image_path=image_path,
                site_name=row_dict.get("site_name", "Default Site"),
                panel_id=row_dict.get("panel_id", "")
            )
            result["image_path"] = image_path
            result["system_type"] = "RGB"
            return result

        if system_type == "Thermal":
            img_pil = Image.open(image_path).convert("RGB")
            result = predict_thermal_from_pil(
                img_pil=img_pil,
                filename=Path(image_path).name,
                site_name=row_dict.get("site_name", "Default Site"),
                panel_id=row_dict.get("panel_id", "")
            )
            result["image_path"] = image_path
            result["system_type"] = "Thermal"
            return result
    except Exception:
        return row_dict

    return row_dict


def get_xai_result(record: dict, xai_mode: str):
    record_key = f"{record.get('filename', 'image')}_{record.get('system_type', 'RGB')}_{xai_mode}"

    if record_key in st.session_state.xai_cache:
        return st.session_state.xai_cache[record_key]

    model = record.get("model", None)
    array_image = record.get("array_image", None)
    input_tensor = record.get("input_tensor", None)
    pred_idx = record.get("pred_idx", None)

    if model is None or array_image is None:
        return None

    if xai_mode == "Grad-CAM":
        result = generate_gradcam_overlay(
            model=model,
            array_image=array_image,
            input_tensor=input_tensor,
            pred_idx=pred_idx,
            return_metadata=True,
        )
    elif xai_mode == "LIME":
        result = generate_lime_overlay(
            model=model,
            array_image=array_image,
            return_metadata=True,
        )
    elif xai_mode == "SHAP":
        result = generate_shap_overlay(
            model=model,
            array_image=array_image,
            return_metadata=True,
        )
    else:
        result = None

    if result is not None:
        st.session_state.xai_cache[record_key] = result

    return result


def render_probability_chart(record: dict) -> None:
    probs = record.get("probs", None)
    class_names = record.get("class_names", None)

    if probs is None or class_names is None:
        st.info("Class probability chart is unavailable for this record.")
        return

    prob_df = pd.DataFrame({
        "Class": class_names,
        "Probability": [float(p) * 100 for p in probs],
    }).sort_values("Probability", ascending=False)

    fig = px.bar(
        prob_df,
        x="Probability",
        y="Class",
        orientation="h",
        text="Probability",
        color="Probability",
        color_continuous_scale="blues",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        height=320,
        margin=dict(l=0, r=0, t=10, b=10),
        yaxis={"categoryorder": "total ascending"},
        xaxis_title="Probability (%)",
        coloraxis_showscale=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_gauge(title: str, value: int, min_val: int = 0, max_val: int = 100, color: str = "#2563eb") -> None:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": title},
        gauge={
            "axis": {"range": [min_val, max_val]},
            "bar": {"color": color},
            "steps": [
                {"range": [min_val, max_val * 0.4], "color": "#fee2e2"},
                {"range": [max_val * 0.4, max_val * 0.7], "color": "#fef3c7"},
                {"range": [max_val * 0.7, max_val], "color": "#dcfce7"},
            ],
        }
    ))
    fig.update_layout(
        height=240,
        margin=dict(l=10, r=10, t=35, b=10),
        paper_bgcolor="white"
    )
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# PDF
# ============================================================
def pil_to_temp_png_bytes(img: Image.Image) -> BytesIO:
    bio = BytesIO()
    img.save(bio, format="PNG")
    bio.seek(0)
    return bio


def build_pdf_report(record: dict, pil_image=None, xai_image=None, xai_label: str = "Grad-CAM") -> BytesIO:
    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="SmallBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        alignment=TA_LEFT,
    ))

    story = []
    story.append(Paragraph("<b>Apollo9 AI Inspection Report</b>", styles["Title"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph("Solar Panel Analysis Summary", styles["Heading2"]))
    story.append(Spacer(1, 14))

    summary_data = [
        ["System", str(record.get("system_type", "RGB"))],
        ["Filename", str(record.get("filename", ""))],
        ["Site", str(record.get("site_name", "Default Site"))],
        ["Panel ID", str(record.get("panel_id", ""))],
        ["Predicted Class", str(record.get("pred_class", ""))],
        ["Triage", str(record.get("triage", ""))],
        ["Confidence", f"{float(record.get('confidence', 0)) * 100:.1f}%"],
        ["Confidence Label", str(record.get("confidence_label", ""))],
        ["Severity", str(record.get("severity", ""))],
        ["Maintenance", str(record.get("maintenance", ""))],
        ["Maintenance Priority Score", str(int(float(record.get("maintenance_priority_score", 0))))],
        ["Panel Health Index", str(int(float(record.get("panel_health_index", 0))))],
        ["Generated", datetime.now().strftime("%b %d, %Y %I:%M %p")],
    ]

    summary_table = Table(summary_data, colWidths=[170, 330])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eff6ff")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0f172a")),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.extend([summary_table, Spacer(1, 16)])

    story.append(Paragraph("<b>Analysis Details</b>", styles["Heading3"]))
    story.append(Paragraph(str(record.get("analysis_details", "")), styles["SmallBody"]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("<b>Recommendations</b>", styles["Heading3"]))
    story.append(Paragraph(str(record.get("recommendations", "")), styles["SmallBody"]))
    story.append(Spacer(1, 10))

    if pil_image is not None:
        story.append(Paragraph("<b>Uploaded Image</b>", styles["Heading3"]))
        story.append(RLImage(pil_to_temp_png_bytes(pil_image), width=240, height=160))
        story.append(Spacer(1, 12))

    if xai_image is not None:
        if getattr(xai_image, "dtype", None) != "uint8":
            xai_image = xai_image.clip(0, 255).astype("uint8")
        xai_pil = Image.fromarray(xai_image)
        story.append(Paragraph(f"<b>{xai_label} Visualization</b>", styles["Heading3"]))
        story.append(RLImage(pil_to_temp_png_bytes(xai_pil), width=240, height=160))
        story.append(Spacer(1, 12))

    doc.build(story)
    buffer.seek(0)
    return buffer


# ============================================================
# STYLING
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', Arial, sans-serif;
    background:
      radial-gradient(circle at top right, rgba(250, 204, 21, 0.16), transparent 22%),
      radial-gradient(circle at top left, rgba(59, 130, 246, 0.12), transparent 20%),
      linear-gradient(180deg, #f7fbff 0%, #eef5ff 58%, #eef3fb 100%);
}

h1, h2, h3, .brand, .section-title {
    font-family: 'Space Grotesk', 'Inter', sans-serif !important;
}

.stApp {
    background:
      radial-gradient(circle at top right, rgba(250, 204, 21, 0.16), transparent 22%),
      radial-gradient(circle at top left, rgba(59, 130, 246, 0.12), transparent 20%),
      linear-gradient(180deg, #f7fbff 0%, #eef5ff 58%, #eef3fb 100%);
}

.block-container {
    padding-top: 1rem;
    padding-bottom: 2.2rem;
    max-width: 1560px;
}

div[data-testid="stTabs"] button {
    font-weight: 700 !important;
    border-radius: 14px !important;
    height: 50px !important;
}

div[data-testid="stFileUploaderDropzone"] {
    background: linear-gradient(180deg, #ffffff 0%, #fbfdff 100%);
    border: 2px dashed #bfd3ff !important;
    border-radius: 24px !important;
    min-height: 170px;
}

.top-shell {
    background: linear-gradient(180deg, rgba(255,255,255,0.96) 0%, rgba(251,253,255,0.96) 100%);
    border: 1px solid #dbe7f5;
    border-radius: 26px;
    padding: 18px 22px;
    margin-bottom: 20px;
    box-shadow: 0 14px 30px rgba(37, 99, 235, 0.08);
}

.hero-card {
    background: linear-gradient(135deg, #0f172a 0%, #172554 58%, #1e3a8a 100%);
    border-radius: 28px;
    padding: 28px 30px;
    color: white;
    border: 1px solid rgba(191, 219, 254, 0.22);
    box-shadow: 0 22px 42px rgba(15, 23, 42, 0.22);
    overflow: hidden;
    position: relative;
    margin-bottom: 22px;
}

.hero-card:before {
    content: "";
    position: absolute;
    top: -40px;
    right: -10px;
    width: 210px;
    height: 210px;
    border-radius: 999px;
    background: radial-gradient(circle, rgba(250,204,21,0.24), rgba(250,204,21,0.02));
}

.hero-title {
    font-size: 40px;
    font-weight: 800;
    line-height: 1.05;
    margin-bottom: 12px;
    letter-spacing: -0.8px;
}

.hero-subtitle {
    color: rgba(255,255,255,0.82);
    font-size: 16px;
    max-width: 760px;
    line-height: 1.6;
}

.hero-pill {
    display: inline-block;
    padding: 7px 12px;
    border-radius: 999px;
    background: rgba(255,255,255,0.10);
    color: #f8fafc;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 0.3px;
    margin: 6px 8px 0 0;
    border: 1px solid rgba(255,255,255,0.12);
}

.brand-row {
    display: flex;
    align-items: center;
    gap: 14px;
}

.brand {
    font-size: 30px;
    font-weight: 800;
    color: #0f172a;
    letter-spacing: -0.6px;
}

.brand-sub {
    color: #2563eb;
    font-size: 15px;
    font-weight: 700;
}

.brand-small {
    color: #64748b;
    font-size: 14px;
    margin-top: 2px;
}

.nav-wrap button {
    width: 100%;
    min-height: 48px;
    border-radius: 16px !important;
    border: 1px solid #dbe7f5 !important;
    background: linear-gradient(180deg, #ffffff 0%, #fbfdff 100%) !important;
    color: #0f172a !important;
    font-weight: 700 !important;
    box-shadow: 0 5px 10px rgba(37, 99, 235, 0.03);
}

.nav-wrap button:hover {
    border-color: #93c5fd !important;
    color: #1d4ed8 !important;
    transform: translateY(-1px);
}

.section-title {
    font-size: 34px;
    font-weight: 800;
    color: #0f172a;
    margin-bottom: 2px;
    letter-spacing: -0.5px;
}

.section-subtitle {
    color: #64748b;
    font-size: 16px;
    margin-bottom: 18px;
    max-width: 900px;
}

.metric-card {
    background: linear-gradient(180deg, #ffffff 0%, #fcfdff 100%);
    border-radius: 24px;
    padding: 24px;
    border: 1px solid #dbe7f5;
    min-height: 150px;
    box-shadow: 0 12px 26px rgba(37, 99, 235, 0.05);
}

.thermal-card {
    border-color: #ddd6fe;
    box-shadow: 0 12px 26px rgba(124, 58, 237, 0.06);
}

.card-title {
    color: #64748b;
    font-size: 12px;
    font-weight: 800;
    text-transform: uppercase;
    margin-bottom: 10px;
    letter-spacing: 0.8px;
}

.card-value {
    font-size: 42px;
    font-weight: 800;
    color: #0f172a;
    line-height: 1;
}

.card-caption {
    color: #64748b;
    font-size: 14px;
    margin-top: 12px;
}

.soft-card {
    background: linear-gradient(180deg, #ffffff 0%, #fbfdff 100%);
    border-radius: 24px;
    padding: 22px 24px;
    border: 1px solid #dbe7f5;
    margin-bottom: 18px;
    box-shadow: 0 12px 24px rgba(37, 99, 235, 0.045);
}

.panel-card {
    background: linear-gradient(180deg, #ffffff 0%, #fbfdff 100%);
    border-radius: 22px;
    padding: 16px 16px 18px 16px;
    border: 1px solid #dbe7f5;
    margin-bottom: 16px;
    box-shadow: 0 10px 20px rgba(37, 99, 235, 0.04);
}

.status-pill {
    display: inline-block;
    padding: 5px 11px;
    border-radius: 999px;
    color: white;
    font-size: 12px;
    font-weight: 800;
    margin-top: 8px;
    margin-bottom: 10px;
}

.system-pill {
    display: inline-block;
    padding: 5px 11px;
    border-radius: 999px;
    color: white;
    font-size: 12px;
    font-weight: 800;
    margin-right: 8px;
    margin-bottom: 10px;
}

.mini-badge {
    display: inline-block;
    padding: 5px 10px;
    border-radius: 999px;
    background: #fff7ed;
    color: #c2410c;
    font-size: 12px;
    font-weight: 800;
    border: 1px solid #fed7aa;
}

.info-chip {
    display: inline-block;
    padding: 6px 11px;
    border-radius: 999px;
    background: #eff6ff;
    color: #1d4ed8;
    font-size: 12px;
    font-weight: 800;
    border: 1px solid #bfdbfe;
    margin: 3px 6px 0 0;
}

.thermal-chip {
    display: inline-block;
    padding: 6px 11px;
    border-radius: 999px;
    background: #f5f3ff;
    color: #6d28d9;
    font-size: 12px;
    font-weight: 800;
    border: 1px solid #ddd6fe;
    margin: 3px 6px 0 0;
}

.kicker {
    display: inline-block;
    padding: 6px 10px;
    border-radius: 999px;
    background: #eef2ff;
    color: #3730a3;
    font-size: 12px;
    font-weight: 800;
    border: 1px solid #c7d2fe;
    margin-bottom: 12px;
}

.upload-stage {
    background: linear-gradient(135deg, #ffffff 0%, #fafcff 100%);
    border: 1px solid #dbe7f5;
    border-radius: 28px;
    padding: 24px;
    box-shadow: 0 16px 28px rgba(37, 99, 235, 0.06);
}

.upload-stage h3 {
    margin-top: 0;
}

.info-row {
    display: flex;
    justify-content: space-between;
    gap: 20px;
    padding: 9px 0;
    border-bottom: 1px dashed #e5edf8;
    font-size: 14px;
}

.info-row:last-child {
    border-bottom: none;
}

.info-row span {
    color: #64748b;
}

.info-row strong {
    color: #0f172a;
    text-align: right;
}

.panel-grid-caption {
    color: #64748b;
    font-size: 14px;
    margin-bottom: 14px;
}

hr.soft {
    border: none;
    border-top: 1px solid #e2e8f0;
    margin: 12px 0 16px 0;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# TOP NAV
# ============================================================
def nav_button(label: str, page_name: str) -> None:
    st.markdown('<div class="nav-wrap">', unsafe_allow_html=True)
    if st.button(label, key=f"nav_{page_name}", use_container_width=True):
        st.session_state.page = page_name
    st.markdown("</div>", unsafe_allow_html=True)


def render_top_nav() -> None:
    c1, c2, c3, c4, c5, c6, c7, c8 = st.columns([2.0, 1, 1, 1, 1, 1, 1, 1])

    with c1:
        logo_col, title_col = st.columns([0.24, 0.76])

        with logo_col:
            st.image(
                str(ICON_PATH),
                width=72
            )

        with title_col:
            st.markdown(
                """
                <div style="padding-top: 8px;">
                    <div style="font-size: 34px; font-weight: 800; color: #0f172a; line-height: 1.0; letter-spacing: -0.5px;">
                        Apollo9
                    </div>
                    <div style="font-size: 14px; color: #2563eb; font-weight: 700; margin-top: 5px;">
                        AI Solar Inspection
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with c2:
        nav_button("Dashboard", "Dashboard")

    with c3:
        nav_button("Upload & Analyze", "Upload")

    with c4:
        nav_button("Trends", "Trends")

    with c5:
        nav_button("History", "History")

    with c6:
        nav_button("Model Info", "Model")

    with c7:
        nav_button("Guide", "Guide")

    with c8:
        nav_button("User Manual", "Manual")


st.markdown('<div class="top-shell">', unsafe_allow_html=True)
render_top_nav()
st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# VISUAL CARDS
# ============================================================
def dashboard_record_card(row: pd.Series, idx: int) -> None:
    image_path = str(row.get("image_path", ""))

    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown(
        f'<span class="system-pill" style="background:{system_badge_color(row["system_type"])};">{row["system_type"]}</span>'
        f'<span class="status-pill" style="background:{triage_badge_color(row["triage"])};">{row["triage"]}</span>',
        unsafe_allow_html=True
    )

    if image_path and Path(image_path).exists():
        st.image(image_path, use_container_width=True)
    else:
        st.image(safe_image(), use_container_width=True)

    st.markdown(f"### {row['filename']}")
    st.write(f"**Prediction:** {row['pred_class']}")
    st.write(f"**Confidence:** {float(row['confidence']) * 100:.1f}%")
    st.write(f"**Site:** {row.get('site_name', 'Default Site')}")
    if str(row.get("panel_id", "")).strip():
        st.write(f"**Panel ID:** {row.get('panel_id', '')}")

    st.markdown(
        f'<span class="mini-badge">Priority {int(row["maintenance_priority_score"])}</span>'
        f' &nbsp; <span class="mini-badge">Health {int(row["panel_health_index"])}</span>',
        unsafe_allow_html=True
    )

    if st.button("Open detail view", key=f"open_detail_{idx}", use_container_width=True):
        st.session_state.selected_record = prepare_record_for_detail(row.to_dict())
        st.session_state.page = "Detail"
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


def upload_stage_card(system_name: str, helper_text: str, page_name: str, accent: str) -> None:
    st.markdown(
        f"""
        <div class="upload-stage">
            <span class="kicker">{system_name}</span>
            <div class="analysis-title" style="font-size:24px;font-weight:800;color:#0f172a;">{system_name} Quick Start</div>
            <div class="helper-text" style="margin-top:10px;color:#475569;font-size:15px;line-height:1.6;">{helper_text}</div>
            <div style="margin-top:14px;color:{accent};font-weight:700;">Use the Upload & Analyze page for full processing, report export, and explainability.</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    if st.button(f"Go to {system_name} Upload", key=f"goto_{page_name}_{system_name}", use_container_width=True):
        st.session_state.page = "Upload"
        st.rerun()


# ============================================================
# DASHBOARD
# ============================================================
def render_dashboard_page() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">AI-guided solar panel inspection built for Apollo9</div>
            <div class="hero-subtitle">
                Monitor panel health across visible and thermal modalities, triage maintenance needs,
                review explainability overlays, and export inspection reports from a single interface.
            </div>
            <div style="margin-top:16px;">
                <span class="hero-pill">RGB fault classification</span>
                <span class="hero-pill">Thermal anomaly screening</span>
                <span class="hero-pill">FastAPI + Streamlit workflow</span>
                <span class="hero-pill">PDF reporting with images</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Most important metrics, recent panel results, and quick access to both inspection workflows.</div>',
        unsafe_allow_html=True,
    )

    refresh_history()
    df = history_df.copy()

    total = len(df)
    rgb_count = int((df["system_type"] == "RGB").sum()) if not df.empty else 0
    thermal_count = int((df["system_type"] == "Thermal").sum()) if not df.empty else 0
    degraded_count = int((df["triage"] == "Degraded").sum()) if not df.empty else 0
    avg_conf = float(df["confidence"].mean()) * 100 if not df.empty else 0
    avg_health = float(df["panel_health_index"].mean()) if not df.empty else 0
    high_priority = int((df["maintenance_priority_score"] >= 80).sum()) if not df.empty else 0

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    with m1:
        metric_card("Total Analyses", str(total), "records in history")
    with m2:
        metric_card("RGB Analyses", str(rgb_count), "visible panel inspections")
    with m3:
        metric_card("Thermal Analyses", str(thermal_count), "thermal screening runs", variant="thermal")
    with m4:
        metric_card("Degraded Flags", str(degraded_count), "records requiring follow-up")
    with m5:
        metric_card("Avg Confidence", f"{avg_conf:.0f}%", "model confidence across records")
    with m6:
        metric_card("Avg Health", f"{avg_health:.0f}", "panel health index")

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([1.18, 0.82])

    with left:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Inspection Summary")
        summary_cols = st.columns(3)
        with summary_cols[0]:
            render_gauge("Average Panel Health", int(avg_health), color=health_color(avg_health))
        with summary_cols[1]:
            render_gauge("Average Confidence", int(avg_conf), color="#2563eb")
        with summary_cols[2]:
            render_gauge("High-Priority Cases", min(high_priority * 10, 100), color="#ef4444")
        st.markdown("</div>", unsafe_allow_html=True)

        if not df.empty:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("System Activity and Triage")
            c1, c2 = st.columns(2)
            with c1:
                dist = df["system_type"].value_counts().reset_index()
                dist.columns = ["System", "Count"]
                fig = px.pie(dist, names="System", values="Count", hole=0.5)
                fig.update_layout(height=300, margin=dict(l=0, r=0, t=0, b=0))
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                triage_df = df["triage"].value_counts().reset_index()
                triage_df.columns = ["Triage", "Count"]
                fig = px.bar(triage_df, x="Triage", y="Count", text="Count", color="Triage")
                fig.update_layout(height=300, margin=dict(l=0, r=0, t=0, b=0))
                st.plotly_chart(fig, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Recent Analysis Table")
            preview = df.sort_values("timestamp", ascending=False)[[
                "date", "system_type", "filename", "site_name", "panel_id",
                "pred_class", "triage", "confidence", "severity", "maintenance_priority_score"
            ]].copy()
            preview["date"] = preview["date"].map(format_date_value)
            preview["confidence"] = preview["confidence"].map(lambda x: f"{float(x) * 100:.1f}%")
            preview["maintenance_priority_score"] = preview["maintenance_priority_score"].map(lambda x: int(float(x)))
            preview.columns = ["Date", "System", "Filename", "Site", "Panel ID", "Prediction", "Triage", "Confidence", "Severity", "Priority"]
            st.dataframe(preview.head(10), use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Latest Panel Insights")
        st.markdown('<div class="panel-grid-caption">The most recent panels stay visible here with images, predicted class, confidence, and quick access to detail view.</div>', unsafe_allow_html=True)

        latest = df.sort_values("timestamp", ascending=False).head(4) if not df.empty else pd.DataFrame()
        if latest.empty:
            st.info("No recent records yet. Upload an RGB or thermal image to populate the dashboard.")
        else:
            g1, g2 = st.columns(2)
            for idx, (_, row) in enumerate(latest.iterrows()):
                target = g1 if idx % 2 == 0 else g2
                with target:
                    dashboard_record_card(row, idx)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    st.subheader("Upload & Analyze")
    st.markdown(
        '<div class="section-subtitle" style="margin-bottom:8px;">Large quick-start area placed directly on the dashboard for faster workflow access.</div>',
        unsafe_allow_html=True,
    )
    u1, u2 = st.columns(2)
    with u1:
        upload_stage_card(
            "RGB Inspection",
            "Upload visible-light panel images to classify surface faults such as dust, bird droppings, snow coverage, electrical damage, and physical damage.",
            "Upload",
            "#2563eb",
        )
    with u2:
        upload_stage_card(
            "Thermal Screening",
            "Upload thermal panel images to screen for Clean versus Degraded thermographic patterns, estimate severity, and prioritize maintenance review.",
            "Upload",
            "#7c3aed",
        )
    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# UPLOAD PAGE
# ============================================================
def analyze_single_upload(uploaded_file, system_type: str, site_name: str, panel_id: str) -> dict:
    """Run one uploaded image through the selected Apollo9 branch.

    The app first tries the FastAPI endpoint. If the backend is not running,
    it falls back to the local model functions already imported by app.py.
    This keeps the Streamlit demo usable during the final presentation.
    """
    image_path = save_uploaded_file(uploaded_file)

    try:
        if system_type == "RGB":
            result = call_rgb_api(uploaded_file, site_name, panel_id)
        else:
            result = call_thermal_api(uploaded_file, site_name, panel_id)
    except Exception:
        if system_type == "RGB":
            result = predict_image_from_path(
                image_path=image_path,
                site_name=site_name,
                panel_id=panel_id,
            )
        else:
            img_pil = Image.open(image_path).convert("RGB")
            result = predict_thermal_from_pil(
                img_pil=img_pil,
                filename=uploaded_file.name,
                site_name=site_name,
                panel_id=panel_id,
            )

    result["filename"] = uploaded_file.name
    result["image_path"] = image_path
    result["site_name"] = site_name
    result["panel_id"] = panel_id
    result["system_type"] = system_type
    return result


def build_batch_summary(results: list[dict]) -> pd.DataFrame:
    """Create a clean table for the upload page after batch processing."""
    rows = []
    for r in results:
        rows.append({
            "System": r.get("system_type", ""),
            "Filename": r.get("filename", ""),
            "Panel ID": r.get("panel_id", ""),
            "Prediction": r.get("pred_class", ""),
            "Triage": r.get("triage", ""),
            "Confidence": f"{float(r.get('confidence', 0)) * 100:.1f}%",
            "Severity": r.get("severity", ""),
            "Maintenance": r.get("maintenance", ""),
            "Health Index": int(float(r.get("panel_health_index", 0))),
            "Priority": int(float(r.get("maintenance_priority_score", 0))),
        })
    return pd.DataFrame(rows)


def preview_uploaded_images(files, caption_prefix: str) -> None:
    """Show a small preview grid for batch uploads without cluttering the page."""
    if not files:
        return

    preview_files = files[:6]
    cols = st.columns(min(3, len(preview_files)))
    for i, uploaded in enumerate(preview_files):
        with cols[i % len(cols)]:
            st.image(uploaded, caption=f"{caption_prefix} {i + 1}: {uploaded.name}", use_container_width=True)

    if len(files) > 6:
        st.caption(f"Showing first 6 of {len(files)} uploaded images.")


def render_batch_results(results: list[dict], key_prefix: str) -> None:
    """Render batch result metrics and let the user open one result in Detail View."""
    if not results:
        return

    summary_df = build_batch_summary(results)
    clean_count = int((summary_df["Triage"] == "Clean").sum()) if "Triage" in summary_df else 0
    degraded_count = int((summary_df["Triage"] == "Degraded").sum()) if "Triage" in summary_df else 0
    unknown_count = int((summary_df["Triage"] == "Unknown").sum()) if "Triage" in summary_df else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Images processed", len(results))
    with c2:
        st.metric("Clean", clean_count)
    with c3:
        st.metric("Degraded", degraded_count)
    with c4:
        st.metric("Unknown / Review", unknown_count)

    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    labels = [f"{i + 1}. {r.get('filename', 'image')} — {r.get('pred_class', '')}" for i, r in enumerate(results)]
    selected = st.selectbox("Open one result in Detail View", labels, key=f"{key_prefix}_detail_select")
    selected_index = labels.index(selected)

    if st.button("Open Selected Result", key=f"{key_prefix}_open_detail", use_container_width=True):
        st.session_state.selected_record = prepare_record_for_detail(results[selected_index])
        st.session_state.page = "Detail"
        st.rerun()

    csv_bytes = summary_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Batch Summary CSV",
        data=csv_bytes,
        file_name=f"apollo9_{key_prefix}_batch_summary.csv",
        mime="text/csv",
        use_container_width=True,
        key=f"{key_prefix}_download_csv",
    )


def render_upload_page() -> None:
    st.markdown('<div class="section-title">Upload & Analyze</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Dedicated full-width analysis workspace for RGB, thermal, and RGB and thermal batch inspection uploads. Each result is saved to history, can be reviewed in detail, explained, and exported as a PDF report.</div>',
        unsafe_allow_html=True,
    )

    tabs = st.tabs(["RGB Upload", "Thermal Upload"])

    with tabs[0]:
        lcol, rcol = st.columns([1.15, 0.85])

        with lcol:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("RGB Inspection Workspace")
            site_name = st.text_input("Site name", value="ITC Building", key="rgb_site")
            panel_prefix = st.text_input("Panel ID prefix", value="ITC_RGB", key="rgb_panel_prefix")
            uploaded_files = st.file_uploader(
                "Upload one or more RGB images",
                type=["png", "jpg", "jpeg"],
                accept_multiple_files=True,
                key="rgb_uploader_batch",
            )

            if uploaded_files:
                st.success(f"{len(uploaded_files)} RGB image(s) ready for analysis.")
                preview_uploaded_images(uploaded_files, "RGB")

            if st.button("Analyze RGB Batch", use_container_width=True, key="analyze_rgb_batch"):
                if not uploaded_files:
                    st.warning("Please upload at least one RGB image first.")
                else:
                    results = []
                    progress = st.progress(0)
                    status = st.empty()
                    for i, uploaded_file in enumerate(uploaded_files, start=1):
                        panel_id = f"{panel_prefix}_{i:03d}"
                        status.info(f"Analyzing RGB image {i} of {len(uploaded_files)}: {uploaded_file.name}")
                        try:
                            result = analyze_single_upload(uploaded_file, "RGB", site_name, panel_id)
                            save_analysis_row(result, "RGB")
                            results.append(result)
                        except Exception as e:
                            st.error(f"RGB analysis failed for {uploaded_file.name}: {e}")
                        progress.progress(i / len(uploaded_files))

                    status.success(f"Finished RGB batch analysis: {len(results)} result(s) saved to history.")
                    st.session_state["last_rgb_batch_results"] = results
                    refresh_history()

            if st.session_state.get("last_rgb_batch_results"):
                render_batch_results(st.session_state["last_rgb_batch_results"], "rgb")

            st.markdown("</div>", unsafe_allow_html=True)

        with rcol:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("What the RGB branch does")
            st.write("- Classifies visible panel conditions across six trained RGB classes.")
            st.write("- Supports batch uploads so field inspection sets can be processed quickly.")
            st.write("- Saves every image to history for dashboard metrics and trend analysis.")
            st.write("- Produces triage, severity, maintenance recommendation, confidence, and panel health index.")
            st.write("- Supports Grad-CAM, LIME, and SHAP explainability in the Detail View.")
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Recommended RGB image quality")
            st.write("- Capture the panel front clearly with minimal blur.")
            st.write("- Avoid severe glare, fingers in frame, and heavy cropping when possible.")
            st.write("- Keep panel context visible so faults are easier to interpret.")
            st.markdown("</div>", unsafe_allow_html=True)

    with tabs[1]:
        lcol, rcol = st.columns([1.15, 0.85])

        with lcol:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Thermal Screening Workspace")
            site_name_t = st.text_input("Site name", value="ITC Building", key="thermal_site")
            panel_prefix_t = st.text_input("Panel ID prefix", value="ITC_Thermal", key="thermal_panel_prefix")
            thermal_files = st.file_uploader(
                "Upload one or more thermal images",
                type=["png", "jpg", "jpeg"],
                accept_multiple_files=True,
                key="thermal_uploader_batch",
            )

            if thermal_files:
                st.success(f"{len(thermal_files)} thermal image(s) ready for analysis.")
                preview_uploaded_images(thermal_files, "Thermal")

            if st.button("Analyze Thermal Batch", use_container_width=True, key="analyze_thermal_batch"):
                if not thermal_files:
                    st.warning("Please upload at least one thermal image first.")
                else:
                    results = []
                    progress = st.progress(0)
                    status = st.empty()
                    for i, thermal_file in enumerate(thermal_files, start=1):
                        panel_id = f"{panel_prefix_t}_{i:03d}"
                        status.info(f"Analyzing thermal image {i} of {len(thermal_files)}: {thermal_file.name}")
                        try:
                            result = analyze_single_upload(thermal_file, "Thermal", site_name_t, panel_id)
                            save_analysis_row(result, "Thermal")
                            results.append(result)
                        except Exception as e:
                            st.error(f"Thermal analysis failed for {thermal_file.name}: {e}")
                        progress.progress(i / len(thermal_files))

                    status.success(f"Finished thermal batch analysis: {len(results)} result(s) saved to history.")
                    st.session_state["last_thermal_batch_results"] = results
                    refresh_history()

            if st.session_state.get("last_thermal_batch_results"):
                render_batch_results(st.session_state["last_thermal_batch_results"], "thermal")

            st.markdown("</div>", unsafe_allow_html=True)

        with rcol:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("What the thermal branch does")
            st.write("- Screens thermal panel images as Clean versus Degraded.")
            st.write("- Uses threshold-based anomaly screening and severity estimation for maintenance triage.")
            st.write("- Supports exported thermal field images as real-world inspection inputs.")
            st.write("- Works best when thermal images are clear, consistently exported, and visually focused on panels.")
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Recommended thermal image quality")
            st.write("- Use thermal images with clear panel visibility and limited blur.")
            st.write("- Colorized Testo exports are acceptable as long as the image quality is stable.")
            st.write("- Reinspect panels with repeated hotspots, edge heating, or broad thermal non-uniformity.")
            st.markdown("</div>", unsafe_allow_html=True)



# ============================================================
# TRENDS PAGE
# ============================================================
def render_trends_page() -> None:
    st.markdown('<div class="section-title">Trends</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Expanded trend analysis across confidence, health, system usage, severity, site activity, and maintenance priority.</div>',
        unsafe_allow_html=True,
    )

    refresh_history()
    df = history_df.copy()

    if df.empty:
        st.info("No trend data available yet.")
        return

    df["date_label"] = df["date"].map(format_date_value)
    df["confidence_pct"] = df["confidence"].astype(float) * 100.0
    df["priority"] = df["maintenance_priority_score"].astype(float)
    df["health"] = df["panel_health_index"].astype(float)

    tabs = st.tabs(["Overview", "RGB Trends", "Thermal Trends", "Operations"])

    with tabs[0]:
        a, b = st.columns(2)
        with a:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Analyses Over Time")
            daily = df.groupby(["date", "system_type"]).size().reset_index(name="Count")
            fig = px.line(daily, x="date", y="Count", color="system_type", markers=True)
            fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with b:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Average Confidence by System")
            conf = df.groupby("system_type", as_index=False)["confidence_pct"].mean()
            fig = px.bar(conf, x="system_type", y="confidence_pct", text="confidence_pct", color="system_type")
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=10), xaxis_title="System", yaxis_title="Confidence (%)")
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        c, d = st.columns(2)
        with c:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Panel Health by System")
            health_df = df.groupby("system_type", as_index=False)["health"].mean()
            fig = px.bar(health_df, x="system_type", y="health", text="health", color="system_type")
            fig.update_traces(texttemplate="%{text:.0f}", textposition="outside")
            fig.update_layout(height=330, margin=dict(l=0, r=0, t=10, b=10), xaxis_title="System", yaxis_title="Average Health")
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with d:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Severity Breakdown")
            sev = df["severity"].value_counts().reset_index()
            sev.columns = ["Severity", "Count"]
            fig = px.pie(sev, names="Severity", values="Count", hole=0.45)
            fig.update_layout(height=330, margin=dict(l=0, r=0, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

    with tabs[1]:
        rgb_df = df[df["system_type"] == "RGB"].copy()
        if rgb_df.empty:
            st.info("No RGB analyses available yet.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown('<div class="soft-card">', unsafe_allow_html=True)
                st.subheader("RGB Predicted Class Distribution")
                dist = rgb_df["pred_class"].value_counts().reset_index()
                dist.columns = ["Class", "Count"]
                fig = px.bar(dist, x="Class", y="Count", text="Count", color="Class")
                fig.update_layout(height=350, margin=dict(l=0, r=0, t=10, b=10))
                st.plotly_chart(fig, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with c2:
                st.markdown('<div class="soft-card">', unsafe_allow_html=True)
                st.subheader("RGB Confidence vs Priority")
                fig = px.scatter(
                    rgb_df,
                    x="confidence_pct",
                    y="priority",
                    color="pred_class",
                    size="health",
                    hover_data=["filename", "site_name", "panel_id"]
                )
                fig.update_layout(height=350, margin=dict(l=0, r=0, t=10, b=10), xaxis_title="Confidence (%)", yaxis_title="Priority")
                st.plotly_chart(fig, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

    with tabs[2]:
        th_df = df[df["system_type"] == "Thermal"].copy()
        if th_df.empty:
            st.info("No thermal analyses available yet.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown('<div class="soft-card">', unsafe_allow_html=True)
                st.subheader("Thermal Triage Distribution")
                dist = th_df["triage"].value_counts().reset_index()
                dist.columns = ["Triage", "Count"]
                fig = px.bar(dist, x="Triage", y="Count", text="Count", color="Triage")
                fig.update_layout(height=350, margin=dict(l=0, r=0, t=10, b=10))
                st.plotly_chart(fig, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with c2:
                st.markdown('<div class="soft-card">', unsafe_allow_html=True)
                st.subheader("Thermal Confidence vs Health")
                fig = px.scatter(
                    th_df,
                    x="confidence_pct",
                    y="health",
                    color="severity",
                    size="priority",
                    hover_data=["filename", "site_name", "panel_id"]
                )
                fig.update_layout(height=350, margin=dict(l=0, r=0, t=10, b=10), xaxis_title="Confidence (%)", yaxis_title="Health Index")
                st.plotly_chart(fig, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

    with tabs[3]:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Most Active Sites")
            site_df = df.groupby("site_name", as_index=False).size().rename(columns={"size": "Analyses"}).sort_values("Analyses", ascending=False)
            fig = px.bar(site_df.head(10), x="site_name", y="Analyses", text="Analyses", color="site_name")
            fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=10), xaxis_title="Site", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Maintenance Priority by Record")
            ordered = df.sort_values("timestamp", ascending=True).copy()
            fig = px.line(
                ordered,
                x="timestamp",
                y="priority",
                color="system_type",
                markers=True,
                hover_data=["filename", "site_name", "panel_id", "severity"]
            )
            fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=10), xaxis_title="Time", yaxis_title="Priority")
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)


# ============================================================

def render_history_page() -> None:
    st.markdown('<div class="section-title">Image History</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Complete searchable record of every RGB and thermal image uploaded into Apollo9. Open any record for full reporting and explainability.</div>', unsafe_allow_html=True)
    refresh_history()
    df = history_df.copy().sort_values("timestamp", ascending=False)
    if df.empty:
        st.info("No uploaded image history yet.")
        return
    c1, c2, c3, c4 = st.columns([1,1,1,1])
    with c1:
        system_filter = st.selectbox("System", ["All"] + sorted(df["system_type"].dropna().unique().tolist()))
    with c2:
        triage_filter = st.selectbox("Triage", ["All"] + sorted(df["triage"].dropna().unique().tolist()))
    with c3:
        site_filter = st.selectbox("Site", ["All"] + sorted(df["site_name"].dropna().unique().tolist()))
    with c4:
        search = st.text_input("Search filename or panel", value="")
    filtered = df.copy()
    if system_filter != "All":
        filtered = filtered[filtered["system_type"] == system_filter]
    if triage_filter != "All":
        filtered = filtered[filtered["triage"] == triage_filter]
    if site_filter != "All":
        filtered = filtered[filtered["site_name"] == site_filter]
    if search.strip():
        q = search.strip().lower()
        filtered = filtered[filtered["filename"].str.lower().str.contains(q, na=False) | filtered["panel_id"].str.lower().str.contains(q, na=False)]
    st.write(f"Showing **{len(filtered)}** of **{len(df)}** records.")
    for idx, row in filtered.iterrows():
        cols = st.columns([0.16, 0.24, 0.36, 0.24])
        with cols[0]:
            image_path = str(row.get("image_path", ""))
            if image_path and Path(image_path).exists():
                st.image(image_path, use_container_width=True)
            else:
                st.image(safe_image((300,200)), use_container_width=True)
        with cols[1]:
            st.markdown(f"**{row.get('filename','')}**")
            st.caption(f"{format_date_value(row.get('date'))} • {row.get('system_type','')}")
            st.markdown(f'<span class="system-pill" style="background:{system_badge_color(row.get("system_type", ""))};">{row.get("system_type", "")}</span>', unsafe_allow_html=True)
            st.markdown(f'<span class="status-pill" style="background:{triage_badge_color(row.get("triage", ""))};">{row.get("triage", "")}</span>', unsafe_allow_html=True)
        with cols[2]:
            st.write(f"**Prediction:** {row.get('pred_class','')}")
            st.write(f"**Confidence:** {float(row.get('confidence', 0))*100:.1f}%")
            st.write(f"**Site / Panel:** {row.get('site_name','')} / {row.get('panel_id','')}")
            st.write(f"**Recommendation:** {row.get('recommendations','')}")
        with cols[3]:
            st.write(f"**Health:** {int(float(row.get('panel_health_index', 0)))}")
            st.write(f"**Priority:** {int(float(row.get('maintenance_priority_score', 0)))}")
            if st.button("Open full report", key=f"history_open_{idx}", use_container_width=True):
                st.session_state.selected_record = prepare_record_for_detail(row.to_dict())
                st.session_state.page = "Detail"
                st.rerun()
        st.markdown("<hr class='soft'>", unsafe_allow_html=True)


# ============================================================
# MODEL INFO PAGE
# ============================================================
def render_model_page() -> None:
    st.markdown('<div class="section-title">Model Information</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Technical summary of the RGB and thermal branches, updated with ITC clean-field calibration results and comparison across tasks.</div>', unsafe_allow_html=True)
    tabs = st.tabs(["RGB Model", "Thermal Model", "Model Comparison"])
    with tabs[0]:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("RGB Model: Visible Defect Classification")
        st.write("The RGB branch classifies visible solar panel images into six surface-condition categories. It was trained from the public Faulty_solar_panel dataset and then calibrated with 91 clean ITC Building RGB images so the model better recognizes real clean campus panels under actual lighting, angle, and capture conditions.")
        c1, c2, c3, c4 = st.columns(4)
        with c1: metric_card("Test Accuracy", "91.49%", "6-class RGB evaluation")
        with c2: metric_card("Macro F1", "90.63%", "balanced multiclass score")

# MODEL INFO PAGE
# ============================================================
def render_model_page() -> None:
    st.markdown('<div class="section-title">Model Info</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Detailed technical documentation for the Apollo9 RGB and Thermal models, including datasets, field calibration, architecture, performance, limitations, and how each model should be interpreted.</div>',
        unsafe_allow_html=True,
    )

    tabs = st.tabs(["RGB Model", "Thermal Model", "Model Comparison"])

    with tabs[0]:
        metrics = RGB_MODEL_INFO["final_metrics"]
        top1, top2, top3, top4 = st.columns(4)
        with top1:
            metric_card("RGB Dataset", f"{RGB_MODEL_INFO['total_images']:,}", "total images after ITC calibration")
        with top2:
            metric_card("6-Class Test", f"{metrics['test_accuracy']*100:.1f}%", "multiclass accuracy")
        with top3:
            metric_card("Binary Test", f"{metrics['binary_test_accuracy']*100:.1f}%", "Clean vs Degraded")
        with top4:
            metric_card("ITC Clean Rate", f"{metrics['itc_clean_prediction_rate']*100:.0f}%", "91 campus RGB images")

        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("RGB Model Purpose")
        st.write(RGB_MODEL_INFO["dataset_summary"])
        st.write("**Best use:** visible inspection support for surface-level and visually apparent panel conditions. The RGB branch is the main model for identifying specific visible defect classes.")
        st.markdown("</div>", unsafe_allow_html=True)

        c1, c2 = st.columns([1.1, 1])
        with c1:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Dataset and Field Calibration")
            st.markdown(
                info_row("Dataset", RGB_MODEL_INFO["dataset_name"]) +
                info_row("Public classes", str(len(RGB_MODEL_INFO["classes"]))) +
                info_row("ITC clean images added", str(RGB_MODEL_INFO["itc_images_added"])) +
                info_row("Train / Val / Test", f"{RGB_MODEL_INFO['split_sizes']['Train']} / {RGB_MODEL_INFO['split_sizes']['Validation']} / {RGB_MODEL_INFO['split_sizes']['Test']}") +
                info_row("Balanced training count", f"{RGB_MODEL_INFO['balanced_train_count_per_class']} per class") +
                info_row("Input size", RGB_MODEL_INFO["input_size"]) +
                info_row("TensorFlow", RGB_MODEL_INFO["tensorflow_version"]),
                unsafe_allow_html=True,
            )
            st.write(RGB_MODEL_INFO["field_calibration_summary"])
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Final Class Counts")
            st.dataframe(pd.DataFrame({"Class": list(RGB_MODEL_INFO["class_counts"].keys()), "Images": list(RGB_MODEL_INFO["class_counts"].values())}), use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Architecture")
            st.markdown(
                info_row("Backbone", RGB_MODEL_INFO["backbone"]) +
                info_row("Model name", RGB_MODEL_INFO["model_name"]) +
                info_row("Mixed precision", RGB_MODEL_INFO["mixed_precision"]) +
                info_row("Unknown threshold", str(RGB_MODEL_INFO["final_metrics"]["unknown_threshold"])) +
                info_row("Unknown flagged on test", RGB_MODEL_INFO["final_metrics"]["unknown_flagged_test"]),
                unsafe_allow_html=True,
            )
            st.write("**Pipeline:** image upload → resize to 300×300 → EfficientNetV2B3 feature extraction → six-class softmax prediction → Clean/Degraded triage → confidence label → recommendation and explainability.")
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Training Strategy")
            for step in RGB_MODEL_INFO["training_strategy"]:
                st.write(f"• {step}")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("RGB Performance Summary")
        perf_rows = [
            {"Metric": "Validation Accuracy", "Value": f"{metrics['validation_accuracy']*100:.2f}%", "Meaning": "How well the model performed on held-out validation images during training."},
            {"Metric": "Validation Macro F1", "Value": f"{metrics['validation_macro_f1']*100:.2f}%", "Meaning": "Balances performance across all six classes."},
            {"Metric": "6-Class Test Accuracy", "Value": f"{metrics['test_accuracy']*100:.2f}%", "Meaning": "Final multiclass accuracy on unseen test images."},
            {"Metric": "6-Class Test Macro F1", "Value": f"{metrics['test_macro_f1']*100:.2f}%", "Meaning": "Final balanced performance across defect categories."},
            {"Metric": "Binary Clean vs Degraded Accuracy", "Value": f"{metrics['binary_test_accuracy']*100:.2f}%", "Meaning": "Whether the panel is clean or requires review."},
            {"Metric": "ITC RGB Clean Prediction Rate", "Value": f"{metrics['itc_clean_prediction_rate']*100:.2f}%", "Meaning": "Field validation on 91 visually clean campus RGB images."},
        ]
        st.dataframe(pd.DataFrame(perf_rows), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Six-Class RGB Classification Report")
        st.dataframe(pd.DataFrame(RGB_MODEL_INFO["test_report_rows"]), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Binary Clean vs Degraded Report")
        st.dataframe(pd.DataFrame(RGB_MODEL_INFO["binary_report_rows"]), use_container_width=True, hide_index=True)
        st.write(RGB_MODEL_INFO["notes"])
        st.markdown("</div>", unsafe_allow_html=True)

    with tabs[1]:
        info = THERMAL_MODEL_INFO_DEFAULT.copy()
        metrics = info["final_metrics"]
        top1, top2, top3, top4 = st.columns(4)
        with top1:
            metric_card("Thermal Train", f"{info['total_train_images_after_calibration']:,}", "after ITC clean calibration", variant="thermal")
        with top2:
            metric_card("PVF Test", f"{metrics['test_accuracy']*100:.1f}%", "binary accuracy", variant="thermal")
        with top3:
            metric_card("Threshold Tuned", f"{metrics['threshold_tuned_accuracy']*100:.1f}%", "accuracy", variant="thermal")
        with top4:
            metric_card("ITC Clean Rate", "100%", "91 thermal images", variant="thermal")

        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Thermal Model Purpose")
        st.write(info["dataset_summary"])
        st.write("**Best use:** thermal anomaly screening and maintenance triage. The thermal model answers whether a thermal image appears normal or should be reviewed further.")
        st.markdown("</div>", unsafe_allow_html=True)

        c1, c2 = st.columns([1.1, 1])
        with c1:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Dataset and Field Calibration")
            st.markdown(
                info_row("Dataset", info["dataset_name"]) +
                info_row("Task", info["task_type"]) +
                info_row("PVF train counts", f"Clean {info['pvf_train_counts']['Clean']} / Degraded {info['pvf_train_counts']['Degraded']}") +
                info_row("Final train counts", f"Clean {info['class_counts']['Clean']} / Degraded {info['class_counts']['Degraded']}") +
                info_row("PVF test images", str(info["test_images"])) +
                info_row("ITC thermal images added", str(info["itc_images_added"])) +
                info_row("Input size", info["input_size"]),
                unsafe_allow_html=True,
            )
            st.write(info["field_calibration_summary"])
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Thermal Classification Report")
            st.dataframe(pd.DataFrame(info["test_report_rows"]), use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Architecture and Decision Rule")
            st.markdown(
                info_row("Backbone", info["backbone"]) +
                info_row("Model name", info["model_name"]) +
                info_row("Classes", "Clean / Degraded") +
                info_row("Recommended threshold", str(metrics["recommended_degraded_threshold"])) +
                info_row("ITC avg Clean probability", f"{metrics['itc_average_clean_probability']*100:.2f}%") +
                info_row("ITC avg Degraded probability", f"{metrics['itc_average_degraded_probability']*100:.2f}%"),
                unsafe_allow_html=True,
            )
            st.write("The tuned threshold is used to reduce false positives and treat borderline thermal cases as clean or review-needed rather than automatically severe.")
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Training Strategy")
            for step in info["training_strategy"]:
                st.write(f"• {step}")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Thermal Performance Summary")
        thermal_rows = [
            {"Metric": "PVF Test Accuracy", "Value": f"{metrics['test_accuracy']*100:.2f}%", "Meaning": "Accuracy on the public PVF thermal test set."},
            {"Metric": "PVF Test Macro F1", "Value": f"{metrics['test_macro_f1']*100:.2f}%", "Meaning": "Balanced Clean and Degraded performance."},
            {"Metric": "Threshold-Tuned Accuracy", "Value": f"{metrics['threshold_tuned_accuracy']*100:.2f}%", "Meaning": "Accuracy after applying the recommended degraded threshold."},
            {"Metric": "Threshold-Tuned Macro F1", "Value": f"{metrics['threshold_tuned_macro_f1']*100:.2f}%", "Meaning": "Balanced performance after threshold tuning."},
            {"Metric": "Clean Recall", "Value": f"{metrics['clean_recall']*100:.2f}%", "Meaning": "Ability to correctly identify clean thermal images."},
            {"Metric": "Degraded Precision", "Value": f"{metrics['degraded_precision']*100:.2f}%", "Meaning": "When Degraded is predicted, how often the test label is degraded."},
            {"Metric": "ITC Thermal Clean Rate", "Value": "100.00%", "Meaning": "Field validation on 91 visually clean Testo 860i thermal images."},
        ]
        st.dataframe(pd.DataFrame(thermal_rows), use_container_width=True, hide_index=True)
        st.write(info["notes"])
        st.markdown("</div>", unsafe_allow_html=True)

    with tabs[2]:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Why Apollo9 Uses Two Models")
        st.write(
            "RGB and thermal images answer different inspection questions. RGB images are better for visible surface conditions such as dust, bird droppings, snow, cracks, and visible damage. Thermal images are better for screening heat-pattern abnormalities that may not be obvious in a normal photo. Apollo9 keeps these branches separate so that each model is evaluated and explained according to its modality."
        )
        st.markdown("</div>", unsafe_allow_html=True)

        comparison_rows = [
            {"Category": "Primary purpose", "RGB Model": "Visible condition classification", "Thermal Model": "Thermal anomaly screening"},
            {"Category": "Output classes", "RGB Model": "6 classes", "Thermal Model": "Clean / Degraded"},
            {"Category": "Field calibration", "RGB Model": "91 ITC RGB images added as Clean", "Thermal Model": "91 ITC Testo images added as Clean"},
            {"Category": "Best metric", "RGB Model": "91.49% 6-class test accuracy", "Thermal Model": "94.04% threshold-tuned accuracy"},
            {"Category": "Best use in demo", "RGB Model": "Specific visible issue identification", "Thermal Model": "Maintenance triage and review flagging"},
            {"Category": "Main limitation", "RGB Model": "Depends on visible surface quality", "Thermal Model": "Sensitive to camera scale and environmental conditions"},
        ]
        st.dataframe(pd.DataFrame(comparison_rows), use_container_width=True, hide_index=True)

        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Professional Interpretation")
        st.write(
            "A combined RGB and thermal imaging approach enables a more comprehensive evaluation of solar panel condition than either method alone. RGB imagery is effective for identifying visible surface-level issues such as dust accumulation, debris, snow coverage, and physical damage. However, many critical faults particularly those related to electrical performance may not present visible signs. Thermal imaging addresses this gap by detecting temperature variations across panels, allowing for the identification of hotspots, inefficient cells, and underlying degradation that are not externally visible. By integrating both modalities, inspections benefit from both visual clarity and thermal insight, improving diagnostic accuracy, reducing uncertainty, and supporting more informed maintenance decisions."
        )
        st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# GUIDE PAGE
# ============================================================
RGB_GUIDE = [
    {
        "title": "Clean",
        "status": "Normal / No visible defect detected",
        "what_it_means": "The image does not show a trained visible defect pattern. A Clean result is strongest when the image is sharp, centered, well-lit, and shows the full panel surface.",
        "risk": "Low",
        "recommended_actions": [
            "Record the panel as visually normal for this inspection session.",
            "Use the image as a baseline for future trend comparisons.",
            "Compare with the paired thermal result when available, especially if field conditions suggest a hidden issue.",
            "Continue routine monitoring; no immediate maintenance action is required from the RGB result alone.",
        ],
    },
    {
        "title": "Dusty",
        "status": "Degraded / Surface soiling",
        "what_it_means": "Dust or fine surface material may be blocking sunlight and reducing panel output. This is usually a maintenance/cleaning issue rather than permanent panel damage.",
        "risk": "Low to Moderate",
        "recommended_actions": [
            "Schedule cleaning when safe and operationally appropriate.",
            "Retake the image after cleaning to verify that the condition is resolved.",
            "Check Trends to see whether dust is recurring across the site or during certain weather periods.",
            "Use Grad-CAM or LIME to verify that the model focused on the dusty panel surface rather than the background.",
        ],
    },
    {
        "title": "Bird-drop",
        "status": "Degraded / Localized obstruction",
        "what_it_means": "Bird droppings can create a small but concentrated obstruction. Localized obstruction may reduce output and can contribute to localized heating if persistent.",
        "risk": "Low to Moderate",
        "recommended_actions": [
            "Clean the affected region and retake the image from the same angle.",
            "Compare with thermal imagery to see whether the obstruction corresponds to a heat concentration.",
            "Prioritize if multiple panels show repeated localized obstruction.",
            "Use explainability overlays to confirm that the highlighted region matches the obstruction.",
        ],
    },
    {
        "title": "Snow-Covered",
        "status": "Degraded / Temporary environmental coverage",
        "what_it_means": "Snow coverage blocks sunlight and can temporarily reduce production. It should not automatically be treated as permanent panel damage unless another issue remains after clearing.",
        "risk": "Moderate while covered",
        "recommended_actions": [
            "Clear snow only if approved and safe under site procedures.",
            "Retest after the panel is clear to confirm the model returns to Clean.",
            "Avoid using snow-covered images to make permanent defect decisions.",
            "Log the result as weather-related degradation for trend tracking.",
        ],
    },
    {
        "title": "Electrical-damage",
        "status": "Degraded / Possible electrical concern",
        "what_it_means": "The image matches visible patterns associated with electrical damage or electrical-pathway issues. Because RGB evidence alone may not confirm the exact electrical mechanism, this result should trigger follow-up review.",
        "risk": "High",
        "recommended_actions": [
            "Prioritize professional inspection of wiring, connectors, and electrical pathways.",
            "Compare with thermal results for hotspots, bands, edge heating, or junction-region abnormalities.",
            "Escalate when confidence is high, panel health is low, or the issue repeats across multiple captures.",
            "Do not attempt electrical maintenance without qualified personnel and site approval.",
        ],
    },
    {
        "title": "Physical-Damage",
        "status": "Degraded / Structural or surface damage",
        "what_it_means": "The panel may show cracking, broken glass, impact marks, frame issues, or module-level damage visible in the photo.",
        "risk": "High",
        "recommended_actions": [
            "Inspect the panel for cracks, impact damage, frame damage, or broken glass.",
            "Use Grad-CAM, LIME, or SHAP to verify that the model focused on the damaged region.",
            "Prioritize repair or replacement review when severity is high or panel health index is low.",
            "Compare against historical records to determine whether damage is new or worsening.",
        ],
    },
    {
        "title": "Unknown / Review Needed",
        "status": "Uncertain / Not enough confidence",
        "what_it_means": "The image did not confidently match one trained class. This can happen with glare, blur, unusual angles, cropped panels, shadows, background distractions, or real-world patterns outside the training distribution.",
        "risk": "Depends on field context",
        "recommended_actions": [
            "Retake the image with better lighting, framing, and focus.",
            "Make sure the panel fills most of the image and is not heavily obstructed by background objects.",
            "Compare with the paired thermal image and site history.",
            "Treat the result as a manual-review flag, not a final diagnosis.",
        ],
    },
]


def _render_guide_card(item: dict) -> None:
    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    st.subheader(item["title"])
    st.write(f"**Classification Status:** {item['status']}")
    st.write(f"**What it means:** {item['what_it_means']}")
    st.write(f"**Typical Risk Level:** {item['risk']}")
    st.write("**Recommended Actions:**")
    for i, action in enumerate(item["recommended_actions"], start=1):
        st.write(f"{i}. {action}")
    st.markdown("</div>", unsafe_allow_html=True)


def render_guide_page() -> None:
    st.markdown('<div class="section-title">Guide</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Professional interpretation guide for Apollo9 results, including RGB defect classes, thermal anomaly patterns, Clean vs Degraded logic, confidence, limitations, and recommended maintenance actions.</div>',
        unsafe_allow_html=True,
    )

    tabs = st.tabs(["Clean vs Degraded", "RGB Guide", "Thermal Guide", "Confidence & Actions"])

    with tabs[0]:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Full Report: Clean vs Degraded")
        st.write(
            "Apollo9 uses Clean and Degraded as operational triage labels. **Clean** means the image does not strongly match a trained visible defect or thermal anomaly pattern. **Degraded** means the image contains evidence that may reduce output, indicate obstruction, show visible damage, or deserve maintenance review. A Degraded result should be treated as a decision-support flag, not a final field diagnosis by itself."
        )
        st.write(
            "The most reliable interpretation comes from combining the predicted class, confidence score, image quality, explainability overlay, paired RGB/thermal result, and whether the same issue appears repeatedly across multiple images."
        )
        st.markdown("</div>", unsafe_allow_html=True)

        cols = st.columns(2)
        with cols[0]:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Clean Result")
            st.write("A Clean result means no major visible or thermal issue was detected by the model for the trained categories.")
            st.write("**Recommended response:** log the image, continue routine monitoring, and compare with future inspections. If the image was blurry, dark, angled, or cropped, retake the image even if the model predicted Clean.")
            st.markdown("</div>", unsafe_allow_html=True)
        with cols[1]:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.subheader("Degraded Result")
            st.write("A Degraded result means the panel image matched a visible defect class or thermal anomaly pattern.")
            st.write("**Recommended response:** review confidence, inspect the highlighted area, compare with the paired modality, and prioritize action based on severity and maintenance priority score.")
            st.markdown("</div>", unsafe_allow_html=True)

        degraded_rows = [
            {"Type": "Dusty", "Modality": "RGB", "Likely Cause": "Surface soiling", "Typical Risk": "Low–Moderate", "Recommended Action": "Clean panel surface and retest."},
            {"Type": "Bird-drop", "Modality": "RGB", "Likely Cause": "Localized obstruction", "Typical Risk": "Low–Moderate", "Recommended Action": "Clean obstruction; verify with overlay and thermal pair."},
            {"Type": "Snow-Covered", "Modality": "RGB", "Likely Cause": "Weather coverage", "Typical Risk": "Moderate while covered", "Recommended Action": "Clear safely and retest after clearing."},
            {"Type": "Electrical-damage", "Modality": "RGB + Thermal support", "Likely Cause": "Electrical pathway or connector issue", "Typical Risk": "High", "Recommended Action": "Escalate to qualified inspection; compare with thermal scan."},
            {"Type": "Physical-Damage", "Modality": "RGB", "Likely Cause": "Cracks, glass, impact, frame/module damage", "Typical Risk": "High", "Recommended Action": "Inspect structure; prioritize repair/replacement review."},
            {"Type": "Localized Hotspot", "Modality": "Thermal", "Likely Cause": "Cell anomaly, obstruction, connector issue, shading", "Typical Risk": "Low–High", "Recommended Action": "Compare neighboring panels; reinspect if persistent."},
            {"Type": "Diffuse Elevated Heating", "Modality": "Thermal", "Likely Cause": "Broad heating, contamination, load mismatch", "Typical Risk": "Moderate", "Recommended Action": "Review conditions/output and repeat capture."},
            {"Type": "Linear Thermal Band", "Modality": "Thermal", "Likely Cause": "String/submodule pathway issue", "Typical Risk": "Moderate–High", "Recommended Action": "Review wiring, substrings, and electrical pathways."},
            {"Type": "Edge/Junction Heating", "Modality": "Thermal", "Likely Cause": "Connector, junction, or edge-region stress", "Typical Risk": "Moderate–High", "Recommended Action": "Inspect connectors, edges, and junction components."},
            {"Type": "Patchy Non-Uniformity", "Modality": "Thermal", "Likely Cause": "Shading, glare, soiling, environmental effects", "Typical Risk": "Low–Moderate", "Recommended Action": "Retake, monitor, and compare future captures."},
        ]
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Degraded Types and Recommended Actions")
        st.dataframe(pd.DataFrame(degraded_rows), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with tabs[1]:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("RGB Guide: Visible Panel Conditions")
        st.write(
            "The RGB model classifies visible panel conditions into six classes. It is strongest when the panel is centered, the surface is visible, and lighting is clear. RGB is the best branch for explaining specific visible classes such as dust, bird droppings, snow, electrical damage, and physical damage."
        )
        st.markdown("</div>", unsafe_allow_html=True)
        for item in RGB_GUIDE:
            _render_guide_card(item)

    with tabs[2]:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Thermal Guide: Heat-Pattern Screening")
        st.write(
            "The thermal branch is a binary anomaly-screening model. It does not identify the exact fault type by itself. Instead, it flags whether the thermal image looks Clean or Degraded compared with learned thermal patterns. Because thermal images are sensitive to camera scale, palette, temperature range, sun exposure, angle, and environmental conditions, thermal results should always be interpreted with field context."
        )
        st.markdown("</div>", unsafe_allow_html=True)

        _render_guide_card({
            "title": "Thermal Clean",
            "status": "Normal / No strong thermal anomaly",
            "what_it_means": "The thermal model did not detect a strong abnormal heat pattern. In the calibrated model, verified clean ITC Testo 860i images are recognized as Clean more reliably.",
            "risk": "Low",
            "recommended_actions": [
                "Record as thermally normal for the inspection session.",
                "Compare with the RGB image to confirm there is no visible surface issue.",
                "Use as a baseline for future thermal comparisons.",
                "Retake only if the image quality is poor or field conditions were unusual.",
            ],
        })

        for card in THERMAL_GUIDE:
            _render_guide_card({
                "title": card["title"],
                "status": "Degraded / Thermal anomaly pattern",
                "what_it_means": card["description"],
                "risk": card["severity"],
                "recommended_actions": [
                    card["recommendation"],
                    "Compare with neighboring panels captured under the same conditions.",
                    "Review the paired RGB image for visible obstruction, damage, or glare.",
                    "Escalate only when the pattern is persistent, localized, high-confidence, or aligned with performance concerns.",
                ],
            })

    with tabs[3]:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("How to Interpret Confidence")
        st.write(
            "Confidence is the model's probability for the selected class. It should not be interpreted as a guarantee that the panel is defective or healthy. It means the image resembles one class more strongly than the alternatives in the training data."
        )
        confidence_rows = [
            {"Confidence Range": "90–100%", "Interpretation": "Strong model match", "Recommended Use": "Use result for decision support, but still verify image region and field context."},
            {"Confidence Range": "80–89%", "Interpretation": "Useful result", "Recommended Use": "Compare with paired RGB/thermal image and check explainability overlay."},
            {"Confidence Range": "65–79%", "Interpretation": "Moderate confidence", "Recommended Use": "Treat as review-needed if maintenance action is costly or high risk."},
            {"Confidence Range": "Below 65%", "Interpretation": "Weak / uncertain", "Recommended Use": "Retake image or manually review before making a decision."},
            {"Confidence Range": "Below unknown threshold", "Interpretation": "Unknown / Review", "Recommended Use": "Do not treat as final diagnosis; use manual review and better image capture."},
        ]
        st.dataframe(pd.DataFrame(confidence_rows), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Recommended Workflow After Any Result")
        st.write("1. Confirm the image is sharp, centered, and correctly labeled as RGB or thermal.")
        st.write("2. Read the predicted class, triage status, confidence, severity, and panel health index.")
        st.write("3. Open the detail view and generate Grad-CAM first. Use LIME or SHAP as supporting explanations when available.")
        st.write("4. Compare RGB and thermal outputs if both were captured for the same panel.")
        st.write("5. Use Trends to see whether the issue is isolated or recurring across the site.")
        st.write("6. Export a PDF report for documentation when the result needs to be shared or included in the final project report.")
        st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# USER MANUAL PAGE
# ============================================================
def render_manual_page() -> None:
    st.markdown('<div class="section-title">User Manual</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Complete operating guide for Apollo9, including upload workflows, batch processing, result interpretation, explainable AI, trend tracking, reporting, and presentation-ready limitations.</div>',
        unsafe_allow_html=True,
    )

    tabs = st.tabs(["Overview", "Upload Workflow", "Records & Reports", "Explainability", "Trends", "Best Practices"])

    with tabs[0]:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("What Apollo9 Does")
        st.write(
            "Apollo9 is a Streamlit-based solar panel inspection application that uses separate RGB and thermal machine-learning models to classify solar panel images, prioritize maintenance review, generate explainability overlays, track historical results, and export inspection reports."
        )
        st.write("**RGB branch:** six-class visible-condition classification.")
        st.write("**Thermal branch:** binary Clean versus Degraded thermal anomaly screening.")
        st.write("**History system:** stores each analysis with timestamp, site name, panel ID, prediction, confidence, severity, recommendations, image path, and quality metrics.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Main Pages")
        page_rows = [
            {"Page": "Dashboard", "Purpose": "High-level project overview, recent results, quick stats, and recent panel cards."},
            {"Page": "Upload & Analyze", "Purpose": "Batch or single-image analysis for RGB and thermal photos."},
            {"Page": "Detail View", "Purpose": "Full report for an individual record, including probabilities, confidence explanation, XAI, and PDF export."},
            {"Page": "Trends", "Purpose": "Charts showing Clean/Degraded counts, confidence, health, severity, site activity, and maintenance priorities."},
            {"Page": "Model Info", "Purpose": "Technical documentation for datasets, training, field calibration, architecture, and metrics."},
            {"Page": "Guide", "Purpose": "Interpretation guide for Clean vs Degraded, RGB defects, thermal anomaly patterns, and recommended actions."},
        ]
        st.dataframe(pd.DataFrame(page_rows), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with tabs[1]:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Single and Batch Uploads")
        st.write("1. Go to **Upload & Analyze**.")
        st.write("2. Select the correct tab: **RGB** for normal photos or **Thermal** for Testo/thermal images.")
        st.write("3. Enter a site name such as `ITC Building` and a panel ID naming format such as `ITC_RGB_001` or `ITC_THERMAL_001`.")
        st.write("4. Upload one image or multiple images. Batch mode creates a separate history record for every image.")
        st.write("5. Review each result in Detail View and use the arrows to move between records.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Recommended Naming Convention")
        st.write("Use consistent names so RGB and thermal images can be compared later:")
        st.code("ITC_RGB_001, ITC_RGB_002, ...\nITC_THERMAL_001, ITC_THERMAL_002, ...")
        st.write("If RGB and thermal images correspond to the same panel, keep the same number across both modalities.")
        st.markdown("</div>", unsafe_allow_html=True)

    with tabs[2]:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Record Navigation and Reports")
        st.write("Each analyzed image becomes a record in the history table. In Detail View, use the previous/next arrows to cycle through records like an inspection report book.")
        st.write("Each record includes system type, uploaded image, predicted class, triage status, confidence, severity, maintenance priority, panel health index, recommendations, and quality warnings.")
        st.write("The PDF report is intended for documentation and final presentation evidence. It can include the original image and the selected explainability visualization.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("What to Include in a Report")
        st.write("• Uploaded RGB or thermal image")
        st.write("• Predicted class and Clean/Degraded triage")
        st.write("• Confidence and confidence interpretation")
        st.write("• Severity and maintenance priority")
        st.write("• Recommended next steps")
        st.write("• Grad-CAM/LIME/SHAP overlay when available")
        st.write("• Notes about image quality or field context")
        st.markdown("</div>", unsafe_allow_html=True)

    with tabs[3]:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Explainable AI")
        st.write("Apollo9 includes Grad-CAM, LIME, and SHAP to make model decisions easier to inspect.")
        st.write("**Grad-CAM** highlights regions that influenced the model using deep feature maps. Use this first because it is fast and visually intuitive.")
        st.write("**LIME** perturbs image segments to estimate which superpixels support the prediction. Use it as a second opinion for visible regions.")
        st.write("**SHAP** estimates contribution patterns when available. It can be slower and should be treated as supporting evidence rather than the only explanation.")
        st.write("A good explanation overlay should focus on the panel region, not the sky, ground, frame, sidebar, or background objects.")
        st.markdown("</div>", unsafe_allow_html=True)

    with tabs[4]:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Trend Page Interpretation")
        st.write("The Trends page turns individual predictions into system-level insight. It helps answer whether issues are isolated, recurring, modality-specific, or site-wide.")
        trend_rows = [
            {"Trend Element": "Clean vs Degraded Count", "Use": "Shows overall site condition distribution."},
            {"Trend Element": "Average Confidence", "Use": "Shows how certain the model is across inspection images."},
            {"Trend Element": "Panel Health Index", "Use": "Summarizes estimated health based on prediction and severity."},
            {"Trend Element": "Maintenance Priority", "Use": "Ranks which records deserve review first."},
            {"Trend Element": "Modality Filter", "Use": "Separates RGB visible issues from thermal anomaly screening."},
            {"Trend Element": "Site and Panel ID", "Use": "Supports location-based inspection review."},
        ]
        st.dataframe(pd.DataFrame(trend_rows), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with tabs[5]:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Best Practices for Accurate Results")
        st.write("• Keep the panel centered and fill most of the image frame.")
        st.write("• Avoid fingers, glare, extreme shadows, and heavy cropping.")
        st.write("• Capture paired RGB and thermal images from similar angles when possible.")
        st.write("• For thermal images, keep camera settings and distance as consistent as possible.")
        st.write("• Treat Degraded thermal outputs as review flags, not confirmed failures.")
        st.write("• Use ITC field-calibration results transparently: they improved real-world recognition of clean campus panels and reduced false positives caused by domain shift.")
        st.write("• Always combine model output with human inspection, field context, and site safety procedures.")
        st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# DETAIL PAGE / PANEL INSPECTION REPORT VIEW
# ============================================================
def render_detail_page() -> None:
    st.markdown('<div class="section-title">Panel Inspection Report</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Full inspection record with prediction summary, image review, probabilities, explainability, and downloadable PDF report.</div>',
        unsafe_allow_html=True,
    )

    refresh_history()
    df = history_df.copy().sort_values("timestamp", ascending=False).reset_index(drop=True)

    record = st.session_state.get("selected_record", None)

    if record is None:
        if df.empty:
            st.warning("No inspection record is selected and no history records are available.")
            if st.button("Back to History", use_container_width=True):
                st.session_state.page = "History"
                st.rerun()
            return

        record = prepare_record_for_detail(df.iloc[0].to_dict())
        st.session_state.selected_record = record

    current_filename = str(record.get("filename", ""))
    current_timestamp = str(record.get("timestamp", ""))
    current_idx = 0

    if not df.empty:
        matches = df[
            (df["filename"].astype(str) == current_filename) &
            (df["timestamp"].astype(str) == current_timestamp)
        ]
        if not matches.empty:
            current_idx = int(matches.index[0])

    n1, n2, n3 = st.columns([1, 1, 1])

    with n1:
        if st.button("← Back to History", use_container_width=True):
            st.session_state.page = "History"
            st.rerun()

    with n2:
        if not df.empty and st.button("Previous Record", use_container_width=True):
            new_idx = max(0, current_idx - 1)
            st.session_state.selected_record = prepare_record_for_detail(df.iloc[new_idx].to_dict())
            st.rerun()

    with n3:
        if not df.empty and st.button("Next Record", use_container_width=True):
            new_idx = min(len(df) - 1, current_idx + 1)
            st.session_state.selected_record = prepare_record_for_detail(df.iloc[new_idx].to_dict())
            st.rerun()

    system_type = str(record.get("system_type", "RGB"))
    filename = str(record.get("filename", "Uploaded Image"))
    site_name = str(record.get("site_name", "Default Site"))
    panel_id = str(record.get("panel_id", ""))
    pred_class = str(record.get("pred_class", "Unknown"))
    triage = str(record.get("triage", "Unknown"))
    confidence = float(record.get("confidence", 0.0))
    confidence_label = str(record.get("confidence_label", "Review Recommended"))
    severity = str(record.get("severity", "Moderate"))
    maintenance = str(record.get("maintenance", "Manual review recommended"))
    priority = int(float(record.get("maintenance_priority_score", 50)))
    health = int(float(record.get("panel_health_index", 50)))
    quality_warning = str(record.get("quality_warning", "") or "")
    analysis_details = str(record.get("analysis_details", "No analysis details available."))
    recommendations = str(record.get("recommendations", "No recommendations available."))
    blur_score = float(record.get("blur_score", 0.0))
    brightness = float(record.get("brightness", 0.0))
    timestamp = str(record.get("timestamp", ""))

    image_path = resolve_image_path(filename, str(record.get("image_path", "")))
    pil_image = None

    if image_path and Path(image_path).exists():
        try:
            pil_image = Image.open(image_path).convert("RGB")
        except Exception:
            pil_image = None

    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    st.markdown(
        f'''
        <span class="system-pill" style="background:{system_badge_color(system_type)};">{system_type}</span>
        <span class="status-pill" style="background:{triage_badge_color(triage)};">{triage}</span>
        ''',
        unsafe_allow_html=True,
    )
    st.subheader(filename)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Prediction", pred_class)
    with c2:
        st.metric("Confidence", f"{confidence * 100:.1f}%")
    with c3:
        st.metric("Priority Score", priority)
    with c4:
        st.metric("Health Index", health)

    st.markdown("</div>", unsafe_allow_html=True)

    left, right = st.columns([1.05, 0.95])

    with left:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Uploaded Inspection Image")

        if pil_image is not None:
            st.image(pil_image, caption=filename, use_container_width=True)
        else:
            st.warning("Saved image file was not found. The record is still available, but the original image may have been moved or deleted.")
            st.image(safe_image(), caption="Image unavailable", use_container_width=True)

        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Record Information")

        st.markdown(info_row("System Type", system_type), unsafe_allow_html=True)
        st.markdown(info_row("Site Name", site_name), unsafe_allow_html=True)
        st.markdown(info_row("Panel ID", panel_id if panel_id else "—"), unsafe_allow_html=True)
        st.markdown(info_row("Triage", triage), unsafe_allow_html=True)
        st.markdown(info_row("Severity", severity), unsafe_allow_html=True)
        st.markdown(info_row("Confidence Label", confidence_label), unsafe_allow_html=True)
        st.markdown(info_row("Maintenance", maintenance), unsafe_allow_html=True)
        st.markdown(info_row("Timestamp", timestamp if timestamp else "—"), unsafe_allow_html=True)

        if quality_warning:
            st.warning(quality_warning)
        else:
            st.success("No major image quality warning was recorded.")

        st.markdown("</div>", unsafe_allow_html=True)

    g1, g2 = st.columns(2)
    with g1:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        render_gauge("Maintenance Priority Score", priority, color="#ef4444" if priority >= 70 else "#f59e0b")
        st.markdown("</div>", unsafe_allow_html=True)

    with g2:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        render_gauge("Panel Health Index", health, color=health_color(health))
        st.markdown("</div>", unsafe_allow_html=True)

    p1, p2 = st.columns([1.1, 0.9])

    with p1:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Class Probability Chart")
        render_probability_chart(record)
        st.markdown("</div>", unsafe_allow_html=True)

    with p2:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Image Quality Metrics")
        st.markdown(info_row("Blur Score", f"{blur_score:.2f}"), unsafe_allow_html=True)
        st.markdown(info_row("Brightness", f"{brightness:.2f}"), unsafe_allow_html=True)
        st.markdown(info_row("Quality Warning", quality_warning if quality_warning else "None"), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    d1, d2 = st.columns(2)

    with d1:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Analysis Details")
        st.write(analysis_details)
        st.markdown("</div>", unsafe_allow_html=True)

    with d2:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Recommendations")
        st.write(recommendations)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    st.subheader("Explainable AI Review")

    xai_options = ["Grad-CAM", "LIME"]
    if SHAP_AVAILABLE:
        xai_options.append("SHAP")

    xai_mode = st.selectbox("Select explainability method", xai_options, key=f"xai_mode_{filename}_{timestamp}")
    xai_image_for_pdf = st.session_state.get(f"last_xai_image_{filename}_{timestamp}", None)

    if st.button("Generate Explainability Overlay", use_container_width=True, key=f"gen_xai_{filename}_{timestamp}"):
        with st.spinner(f"Generating {xai_mode} overlay..."):
            try:
                xai_result = get_xai_result(record, xai_mode)

                if xai_result is None:
                    st.warning(
                        "Explainability is unavailable for this record. This can happen if the saved record does not include model tensors or the original image could not be reloaded."
                    )
                else:
                    overlay = xai_result.get("overlay", xai_result) if isinstance(xai_result, dict) else xai_result
                    focus_overlay = xai_result.get("focus_overlay", None) if isinstance(xai_result, dict) else None

                    if overlay is not None:
                        st.image(overlay, caption=f"{xai_mode} Overlay", use_container_width=True)
                        xai_image_for_pdf = overlay
                        st.session_state[f"last_xai_image_{filename}_{timestamp}"] = overlay

                    if focus_overlay is not None:
                        st.image(focus_overlay, caption=f"{xai_mode} Focus View", use_container_width=True)

                    if isinstance(xai_result, dict) and xai_result.get("summary_lines"):
                        st.write("**XAI Summary:**")
                        for line in xai_result.get("summary_lines", []):
                            st.write(f"- {line}")

            except Exception as e:
                st.error(f"Could not generate {xai_mode}: {e}")

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    st.subheader("Download Panel Inspection Report")

    try:
        pdf_buffer = build_pdf_report(
            record=record,
            pil_image=pil_image,
            xai_image=xai_image_for_pdf,
            xai_label=xai_mode,
        )

        safe_name = filename.replace(" ", "_").replace("/", "_").replace("\\", "_")
        st.download_button(
            "Download PDF Report",
            data=pdf_buffer,
            file_name=f"apollo9_report_{safe_name}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    except Exception as e:
        st.error(f"PDF report could not be generated: {e}")

    st.markdown("</div>", unsafe_allow_html=True)

# ============================================================
# ROUTING
# ============================================================
page = st.session_state.page

if page == "Dashboard":
    render_dashboard_page()
elif page == "Upload":
    render_upload_page()
elif page == "Trends":
    render_trends_page()
elif page == "History":
    render_history_page()
elif page == "Model":
    render_model_page()
elif page == "Guide":
    render_guide_page()
elif page == "Manual":
    render_manual_page()
elif page == "Detail":
    render_detail_page()
else:
    render_dashboard_page()

