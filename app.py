"""AI Image Detection - Individual Image Analysis Streamlit App"""

import sys
import traceback
from pathlib import Path
from datetime import datetime
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image


# -------------------------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent if (APP_DIR.parent / "config.yaml").exists() else APP_DIR
sys.path.insert(0, str(ROOT))

from src.utils import load_config, P, CLASS_NAMES
from src import explainability as X


# -------------------------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------------------------

st.set_page_config(
    page_title="AI Image Detection",
    page_icon="🔍",
    layout="wide",
)

cfg = load_config(ROOT)


# -------------------------------------------------------------------
# PROFESSIONAL DASHBOARD THEME
# -------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(circle at 10% 0%, rgba(20, 184, 166, .10), transparent 28%),
            linear-gradient(135deg, #07111f 0%, #0b1728 55%, #101d31 100%);
        color: #e8eef7;
    }
    [data-testid="stHeader"] {
        background: rgba(7, 17, 31, .82);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #091525 0%, #101f33 100%);
        border-right: 1px solid rgba(148, 163, 184, .16);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #cbd5e1;
    }
    h1, h2, h3 {
        color: #f8fafc !important;
        letter-spacing: -.035em;
    }
    h1 { font-weight: 800 !important; }
    h2, h3 { font-weight: 700 !important; }
    p, label, span, small {
        color: #d5deeb;
    }
    [data-testid="stMetric"] {
        background: rgba(19, 36, 57, .88);
        border: 1px solid rgba(148, 163, 184, .18);
        border-radius: 16px;
        padding: 17px 18px;
        box-shadow: 0 8px 28px rgba(0,0,0,.14);
    }
    [data-testid="stMetricLabel"] {
        color: #9fb2c9 !important;
        font-weight: 600;
    }
    [data-testid="stMetricValue"] {
        color: #5eead4 !important;
        font-weight: 800;
    }
    [data-testid="stFileUploader"] section {
        background: rgba(15, 31, 50, .8);
        border: 1px dashed #3b8290;
        border-radius: 16px;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        background: rgba(15, 31, 50, .72);
        border-radius: 14px;
    }
    .stButton > button {
        background: linear-gradient(90deg, #0d9488, #2563eb);
        color: white;
        border: 0;
        border-radius: 10px;
        padding: .65rem 1.2rem;
        font-weight: 700;
        transition: .2s ease;
    }
    .stButton > button:hover {
        border: 1px solid #5eead4;
        color: white;
        transform: translateY(-1px);
    }
    div[data-baseweb="select"] > div {
        background: #14263c;
        border-color: #334b66;
        border-radius: 10px;
    }
    hr {
        border-color: rgba(148, 163, 184, .18);
    }
    [data-testid="stAlert"] {
        border-radius: 12px;
    }
    .app-brand {
        padding: 18px 16px;
        margin: 4px 0 22px 0;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(13,148,136,.22), rgba(37,99,235,.20));
        border: 1px solid rgba(94,234,212,.22);
    }
    .app-brand .brand-title {
        font-size: 20px;
        font-weight: 800;
        color: #f8fafc;
        margin: 0;
    }
    .app-brand .brand-sub {
        color: #9fb2c9;
        font-size: 11px;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin-top: 5px;
    }
    .top-banner {
        padding: 14px 18px;
        margin: 0 0 22px 0;
        border-radius: 14px;
        background: linear-gradient(90deg, rgba(13,148,136,.16), rgba(37,99,235,.12));
        border: 1px solid rgba(94,234,212,.20);
        color: #dffdfa;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown(
    """
    <div class="app-brand">
        <div class="brand-title">🔍 ImageGuard AI</div>
        <div class="brand-sub">Image Intelligence System</div>
    </div>
    """,
    unsafe_allow_html=True,
)

page = st.sidebar.radio(
    "WORKSPACE",
    ["Upload & Predict", "Image Analysis Dashboard", "About"],
)

st.markdown(
    '<div class="top-banner">🛡️ <b>AI IMAGE DETECTION</b> '
    '&nbsp; | &nbsp; Multi-scale analysis · Explainable visual evidence</div>',
    unsafe_allow_html=True,
)


# -------------------------------------------------------------------
# SESSION STATE
# -------------------------------------------------------------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "latest_prediction" not in st.session_state:
    st.session_state.latest_prediction = None


# -------------------------------------------------------------------
# LOAD SAVED DETECTOR
# -------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading detection system...")
def get_detector():
    from src.prediction import Detector
    return Detector(ROOT)


# -------------------------------------------------------------------
# CONVERSION HELPERS
# -------------------------------------------------------------------

def to_numpy(value):
    """Convert a tensor/array-like value to a NumPy array."""
    if value is None:
        return None
    try:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
        return np.asarray(value)
    except Exception:
        return None


def to_pil_image(value, fallback_bytes=None):
    """Convert PIL, NumPy or tensor image data to a displayable RGB image."""
    if isinstance(value, Image.Image):
        return value.convert("RGB")

    array = to_numpy(value)
    try:
        if array is None or array.size == 0:
            raise ValueError("Image data is empty")

        if array.ndim == 4:
            if array.shape[0] == 1:
                array = array[0]
            else:
                raise ValueError(f"Unsupported image batch shape: {array.shape}")

        if array.ndim == 2:
            array = np.repeat(array[:, :, None], 3, axis=2)

        if array.ndim != 3:
            raise ValueError(f"Unsupported image dimensions: {array.shape}")

        if (
            array.shape[0] in (1, 3, 4)
            and array.shape[-1] not in (1, 3, 4)
        ):
            array = np.transpose(array, (1, 2, 0))

        if array.shape[-1] == 1:
            array = np.repeat(array, 3, axis=2)
        elif array.shape[-1] == 4:
            array = array[:, :, :3]
        elif array.shape[-1] != 3:
            raise ValueError(f"Unsupported image channel count: {array.shape}")

        if np.issubdtype(array.dtype, np.floating):
            array = np.nan_to_num(
                array, nan=0.0, posinf=255.0, neginf=0.0
            )
            low = float(array.min())
            high = float(array.max())
            if low >= 0.0 and high <= 1.0:
                array = array * 255.0
            elif low >= -1.0 and high <= 1.0:
                array = (array + 1.0) * 127.5
            array = np.clip(array, 0, 255).astype(np.uint8)
        else:
            array = np.clip(array, 0, 255).astype(np.uint8)

        return Image.fromarray(array, mode="RGB")

    except Exception:
        if fallback_bytes is not None:
            return Image.open(BytesIO(fallback_bytes)).convert("RGB")
        raise


def normalise_name(value):
    """Normalise class names to make harmless naming variations match."""
    name = "".join(ch.lower() for ch in str(value) if ch.isalnum())
    aliases = {
        "aimixed": "aieditedmixed",
        "aimixedimage": "aieditedmixed",
    }
    return aliases.get(name, name)


def safe_float(value, default=0.0):
    """Safely convert a scalar or a class-keyed dictionary value to float."""
    if isinstance(value, dict):
        for key in ("probability", "prob", "confidence", "score", "value"):
            if key in value:
                return safe_float(value[key], default)
        numeric = [
            safe_float(v, default)
            for v in value.values()
            if isinstance(v, (int, float, np.number))
        ]
        return max(numeric) if numeric else default

    if isinstance(value, (list, tuple, np.ndarray)):
        arr = to_numpy(value)
        if arr is not None and arr.size == 1:
            return safe_float(arr.reshape(-1)[0], default)
        return default

    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return default


def get_probabilities(raw):
    """Return probabilities in the exact order of CLASS_NAMES."""
    if isinstance(raw, dict):
        lookup = {normalise_name(k): v for k, v in raw.items()}
        values = [
            safe_float(lookup.get(normalise_name(class_name), 0.0))
            for class_name in CLASS_NAMES
        ]
        if not any(values):
            values = [safe_float(v) for v in raw.values()]
    else:
        arr = to_numpy(raw)
        values = [] if arr is None else arr.reshape(-1).tolist()

    values = [safe_float(v) for v in values[: len(CLASS_NAMES)]]
    values += [0.0] * (len(CLASS_NAMES) - len(values))
    return values


def probabilities_as_percent(raw):
    values = get_probabilities(raw)
    if values and max(values) <= 1.000001:
        return [v * 100.0 for v in values]
    return values


def get_confidence(result):
    raw = result.get("confidence", 0.0)
    label = normalise_name(result.get("label", ""))

    if isinstance(raw, dict):
        lookup = {normalise_name(k): v for k, v in raw.items()}
        if label in lookup:
            confidence = safe_float(lookup[label])
        else:
            probs = get_probabilities(result.get("probs", []))
            confidence = max(probs) if probs else 0.0
    else:
        confidence = safe_float(raw)

    if 0.0 <= confidence <= 1.0:
        confidence *= 100.0
    return max(0.0, min(confidence, 100.0))


def class_colour(label):
    colours = {
        "REAL": "#238636",
        "AI-SYNTHETIC": "#c0392b",
        "AI-EDITED/MIXED": "#d68910",
        "AI-MIXED": "#d68910",
        "UNCERTAIN": "#6c757d",
    }
    return colours.get(str(label), "#6c757d")


def safe_explanation(result):
    explanation = result.get("explanation", [])
    if isinstance(explanation, str):
        return [explanation]
    if isinstance(explanation, (list, tuple)):
        return [str(item) for item in explanation]
    return []


def get_overlay(base_image, heatmap, boxes=None):
    """Create an explanation overlay, returning None if it cannot be drawn."""
    if heatmap is None:
        return None
    try:
        overlay = X.overlay_heat(base_image, heatmap)
        if boxes:
            overlay = X.draw_boxes(overlay, boxes)
        return to_pil_image(overlay)
    except Exception:
        try:
            raw_base = np.asarray(base_image)
            overlay = X.overlay_heat(raw_base, heatmap)
            if boxes:
                overlay = X.draw_boxes(overlay, boxes)
            return to_pil_image(overlay)
        except Exception:
            return None


# -------------------------------------------------------------------
# IMAGE ANALYSIS PROCESS DIAGRAM
# -------------------------------------------------------------------

def show_process_diagram():
    st.subheader("How Does Image Detection Work?")

    steps = [
        ("1. Upload", "Choose an image"),
        ("2. Prepare", "Image preprocessing"),
        ("3. Analyse", "Examine image patterns"),
        ("4. Predict", "Estimate class probabilities"),
        ("5. Explain", "Show visual evidence"),
    ]

    cols = st.columns(5)
    for col, (heading, description) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div style="border:1px solid #8888;padding:13px 6px;
                    border-radius:10px;text-align:center;min-height:85px;">
                    <b>{heading}</b><br><small>{description}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(
        "The system prepares the image, analyses its patterns, predicts a class, "
        "and displays visual evidence for that image."
    )


# -------------------------------------------------------------------
# DATASET-LEVEL EVALUATION
# -------------------------------------------------------------------

def render_dataset_metrics():
    metrics_path = P(cfg, "results") / "reports" / "metrics.json"
    st.subheader("Model Performance on Held-Out Test Images")
    st.caption(
        "These are dataset-level evaluation scores from labelled test images. "
        "They are not accuracy/precision/recall/F1 scores for the single image above."
    )
    if not metrics_path.exists():
        st.info("Saved evaluation metrics were not found. Run the project's evaluation script to create results/reports/metrics.json.")
        return
    try:
        import json
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        rows = []
        for split_name in ("test_seen_generators", "test_unseen_generators"):
            split = metrics.get(split_name, {})
            score = split.get("proposed_3class", {})
            if score:
                rows.append({
                    "Test set": split_name.replace("test_", "").replace("_", " ").title(),
                    "Accuracy": score.get("accuracy"),
                    "Macro precision": score.get("macro_precision"),
                    "Macro recall": score.get("macro_recall"),
                    "Macro F1": score.get("macro_f1"),
                })
        if not rows:
            st.info("The metrics file does not contain the expected 3-class test scores.")
            return
        df = pd.DataFrame(rows).set_index("Test set")
        st.dataframe(df.style.format("{:.3f}"), use_container_width=True)
        st.bar_chart(df)
        st.caption("Higher values are better. Macro scores give equal weight to each class.")
    except Exception as exc:
        st.warning(f"Could not read saved model evaluation metrics: {exc}")


# -------------------------------------------------------------------
# INDIVIDUAL IMAGE REPORT
# -------------------------------------------------------------------

def render_image_report(record):
    result = record["result"]
    label = str(result.get("label", "UNKNOWN"))
    confidence = get_confidence(result)
    probabilities = probabilities_as_percent(result.get("probs", []))

    source_image = Image.open(BytesIO(record["image_bytes"])).convert("RGB")
    image = to_pil_image(result.get("image"), record["image_bytes"])

    st.subheader("Prediction")
    st.markdown(
        f"""
        <div style="background:{class_colour(label)};padding:16px;
            border-radius:10px;color:white;text-align:center;
            font-size:27px;font-weight:bold;">
            {label}
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Confidence", f"{confidence:.2f}%")
    c2.metric("Processing Time", f"{safe_float(result.get('time_s')):.2f} sec")
    c3.metric("Image Size", f"{image.width} × {image.height}")

    st.caption(
        "Confidence shows how strongly the model favours its selected class. "
        "It is not a guarantee that the image is genuine or that the prediction is correct."
    )

    st.markdown("**Analysis flow**")
    flow_cols = st.columns(5)
    flow_steps = [
        ("1 · Upload", "Your image"),
        ("2 · Prepare", "Resize / tiles"),
        ("3 · Analyse", "Global + local patterns"),
        ("4 · Predict", "3 class scores"),
        ("5 · Explain", "Heatmap + patch map"),
    ]
    for col, (heading, detail) in zip(flow_cols, flow_steps):
        with col:
            st.markdown(
                f"<div style='border:1px solid #477080;border-radius:10px;padding:10px;text-align:center;min-height:78px'>"
                f"<b>{heading}</b><br><small>{detail}</small></div>",
                unsafe_allow_html=True,
            )

    st.divider()

    st.subheader("Uploaded Image and Class Probabilities")
    left, right = st.columns([1, 1])
    with left:
        st.image(
            source_image,
            caption=f"Original uploaded file: {record['filename']}",
            use_container_width=True,
        )
        st.caption("This is the exact image file selected by you.")

    with right:
        probability_df = pd.DataFrame(
            {"Probability (%)": probabilities}, index=CLASS_NAMES
        )
        st.bar_chart(probability_df)
        st.dataframe(
            probability_df.style.format("{:.2f}%"),
            use_container_width=True,
        )
        st.caption(
            "This chart shows the probabilities assigned to REAL, AI-SYNTHETIC "
            "and AI-MIXED for this uploaded image."
        )

    st.divider()

    st.subheader("Why Did the System Give This Result?")
    top_index = int(np.argmax(probabilities)) if probabilities else 0
    top_class = CLASS_NAMES[top_index] if probabilities else str(result.get("top_class", "UNKNOWN"))
    top_probability = probabilities[top_index] if probabilities else confidence
    threshold = safe_float(result.get("threshold", 0.5), 0.5) * 100.0
    second_probability = sorted(probabilities, reverse=True)[1] if len(probabilities) > 1 else 0.0
    gap = top_probability - second_probability

    st.markdown("**In simple English:**")
    if result.get("uncertain", False) or label == "UNCERTAIN":
        st.warning(
            f"The model's strongest guess is **{top_class}** ({top_probability:.1f}%). "
            f"That score is below the {threshold:.1f}% confidence rule, so the system "
            "does not make a firm decision and shows **UNCERTAIN** instead."
        )
    else:
        st.info(
            f"The model selected **{label}** because it received the highest class score "
            f"({top_probability:.1f}%). This is a model estimate, not proof."
        )

    if probabilities:
        st.markdown(
            f"The next strongest class is **{CLASS_NAMES[int(np.argsort(probabilities)[-2])]} ** "
            f"at {second_probability:.1f}%. The difference between the top two scores is "
            f"{gap:.1f} percentage points. A small gap means the model found the classes "
            "hard to separate."
        )

    st.markdown(
        "**What the image evidence means:** Grad-CAM highlights areas used by the "
        "global real-versus-AI analysis. The patch map highlights local areas with "
        "AI-like patterns. These highlights can support review, but they do not prove "
        "that those pixels were edited."
    )
    st.caption(
        "Important: confidence is not accuracy. Accuracy, precision, recall and F1 "
        "need known correct labels for a group of test images; they cannot be calculated "
        "for one uploaded image when its true label is unknown."
    )

    st.divider()

    st.subheader("Visual Evidence — Generated From Your Uploaded Image")
    st.info(
        f"Source file: {record['filename']} | "
        f"Original size: {source_image.width} × {source_image.height}px | "
        f"Analysed size: {image.width} × {image.height}px"
    )
    a, b, c, dcol = st.columns(4)

    with a:
        st.image(
            source_image,
            caption="1. Original uploaded image",
            use_container_width=True,
        )
        st.caption("Unmodified image selected by you.")

    with b:
        st.image(
            image,
            caption="2. Image representation analysed by the model",
            use_container_width=True,
        )
        st.caption(
            "This is the image array returned by the detector. "
            "It may be resized for analysis when the source image is too small."
        )

    with c:
        gradcam_overlay = get_overlay(image, result.get("gradcam"))
        if gradcam_overlay is not None:
            st.image(
                gradcam_overlay,
                caption="3. Grad-CAM on the analysed image",
                use_container_width=True,
            )
            st.caption(
                "Highlights areas influencing the global REAL-versus-AI analysis."
            )
        else:
            st.info("Grad-CAM evidence is unavailable for this image.")

    with dcol:
        label_is_mixed = label in ("AI-EDITED/MIXED", "AI-MIXED")
        boxes = result.get("boxes", []) if label_is_mixed else []
        patch_overlay = get_overlay(
            image, result.get("patch_map"), boxes=boxes
        )
        if patch_overlay is not None:
            st.image(
                patch_overlay,
                caption="4. Local patch evidence on the analysed image",
                use_container_width=True,
            )
            st.caption(
                "Brighter areas indicate patch-level AI-like evidence. "
                "Red boxes are candidate regions only when available for an AI-MIXED result."
            )
        else:
            st.info("Local patch evidence is unavailable for this image.")

    st.caption(
        "Visual explanations show model evidence. They do not prove that a specific "
        "part of the image was edited."
    )

    st.divider()

    st.subheader("Image Tile Analysis — This Uploaded Image Only")
    st.caption(
        f"Each tile below comes from the analysed representation of {record['filename']}; "
        "these are not training-dataset examples."
    )
    tiles = result.get("tiles", [])

    if tiles:
        tile_rows = []
        curve_rows = []
        tile_labels = []

        for index, tile in enumerate(tiles, start=1):
            tile_values = probabilities_as_percent(tile.get("probs", []))
            if tile_values:
                predicted_class = CLASS_NAMES[int(np.argmax(tile_values))]
            else:
                predicted_class = "Unavailable"

            tile_labels.append(predicted_class)

            row = {
                "Tile": index,
                "X position": tile.get("x", "N/A"),
                "Y position": tile.get("y", "N/A"),
                "Predicted class": predicted_class,
            }

            curve_row = {"Tile": index}

            for class_name, value in zip(CLASS_NAMES, tile_values):
                row[class_name] = round(value, 2)
                curve_row[class_name] = value

            tile_rows.append(row)
            curve_rows.append(curve_row)

        st.metric("Analysed Tiles", len(tiles))
        st.dataframe(
            pd.DataFrame(tile_rows),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Each row represents a smaller region of this uploaded image. "
            "Probabilities show the model's output for that tile."
        )

        if curve_rows:
            st.subheader("Tile-wise Probability Curve")
            curve_df = pd.DataFrame(curve_rows).set_index("Tile")
            st.line_chart(curve_df)
            st.caption(
                "This curve shows how the class probabilities change from one "
                "image tile to another. It describes this image only."
            )

        st.subheader("Tile Prediction Frequency")
        tile_counts = pd.Series(tile_labels).value_counts()
        st.bar_chart(pd.DataFrame({"Number of tiles": tile_counts}))
        st.caption(
            "This chart counts the predicted labels among the tiles of this image."
        )

    else:
        st.info("Individual tile predictions were not returned for this image.")

    st.divider()

    # ----------------------------------------------------------------
    # PATCH-MAP HISTOGRAM - FIXED POSITIVE Y-AXIS
    # ----------------------------------------------------------------

    st.subheader("Local Patch Evidence Histogram — This Uploaded Image Only")
    st.caption(
        f"Histogram values are calculated from the patch map for {record['filename']}, "
        "not from the training dataset."
    )

    patch_array = to_numpy(result.get("patch_map"))

    if patch_array is not None and patch_array.size:
        patch_array = np.asarray(patch_array, dtype=float)
        patch_array = patch_array[np.isfinite(patch_array)]

        if patch_array.size:
            low = float(patch_array.min())
            high = float(patch_array.max())

            if high > low:
                normalised = (patch_array - low) / (high - low)
            else:
                normalised = np.zeros_like(patch_array)

            counts, _ = np.histogram(
                normalised, bins=np.linspace(0.0, 1.0, 6)
            )

            bin_labels = [
                "0.0–0.2",
                "0.2–0.4",
                "0.4–0.6",
                "0.6–0.8",
                "0.8–1.0",
            ]

            # Use Matplotlib instead of Streamlit's automatic bar-chart axis.
            # This explicitly keeps the count axis at zero or above.
            import matplotlib.pyplot as plt
            from matplotlib.ticker import MaxNLocator

            fig, ax = plt.subplots(figsize=(8, 4))

            ax.bar(
                bin_labels,
                counts,
                width=0.65,
            )

            ax.set_xlabel("Patch Evidence Strength")
            ax.set_ylabel("Number of Patch Values")
            ax.set_title("Local Patch Evidence Distribution")

            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(axis="y", linestyle="--", alpha=0.25)

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            histogram_df = pd.DataFrame(
                {"Number of patch values": counts},
                index=bin_labels,
            )

            st.dataframe(
                histogram_df,
                use_container_width=True,
            )

            st.caption(
                "This histogram groups the patch-map values for this image by "
                "relative evidence strength. The vertical axis shows non-negative "
                "patch counts. It is not a training-dataset histogram."
            )
        else:
            st.info("No valid patch-map values were returned.")
    else:
        st.info("A patch evidence histogram is unavailable for this image.")

    st.divider()

    st.subheader("Image Pattern Analysis")
    spectral = result.get("spectral", {})

    if isinstance(spectral, dict) and spectral:
        rows = []

        for key, value in spectral.items():
            if isinstance(value, dict):
                for nested_key, nested_value in value.items():
                    rows.append({
                        "Measurement": f"{key} - {nested_key}",
                        "Value": str(nested_value),
                    })
            else:
                rows.append({"Measurement": str(key), "Value": str(value)})

        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "These measurements describe frequency-related image patterns and noise. "
            "They provide supporting information and do not decide the prediction alone."
        )
    else:
        st.info("Additional image pattern measurements are unavailable.")

    scale = result.get("scale_contribution", {})

    if isinstance(scale, dict) and scale:
        st.subheader("Multi-scale Image Information")
        st.dataframe(
            pd.DataFrame([
                {"Measurement": str(k), "Value": str(v)}
                for k, v in scale.items()
            ]),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "These values show additional measurements from different image representations."
        )

    st.divider()
    st.caption(
        f"Image: {record['filename']} | Analysed at: {record['time']}"
    )


# -------------------------------------------------------------------
# IMAGE ANALYSIS DASHBOARD
# -------------------------------------------------------------------

if page == "Image Analysis Dashboard":
    st.title("Individual Image Analysis Dashboard")
    st.write(
        "View the prediction, confidence, visual evidence and detailed report "
        "for your uploaded image."
    )

    history = st.session_state.prediction_history
    latest = st.session_state.latest_prediction or (
        history[0] if history else None
    )

    if latest is None:
        st.info(
            "No prediction is available. Open Upload & Predict, upload an image "
            "and click Predict."
        )
    else:
        st.subheader("Latest Image Report")
        render_image_report(latest)
        st.divider()
        render_dataset_metrics()

        if len(history) > 1:
            st.divider()
            st.header("Previous Image Reports")

            selected_index = st.selectbox(
                "Select a previously uploaded image",
                options=list(range(len(history))),
                format_func=lambda i: (
                    f"{history[i]['filename']} | {history[i]['label']} | "
                    f"{history[i]['time']}"
                ),
                key="previous_image_selection",
            )

            if selected_index != 0:
                st.divider()
                st.subheader("Selected Image Report")
                render_image_report(history[selected_index])


# -------------------------------------------------------------------
# UPLOAD AND PREDICT PAGE
# -------------------------------------------------------------------

elif page == "Upload & Predict":
    st.title("AI-Synthesized Image Detection")
    st.write(
        "Upload an image to analyse whether it contains REAL, AI-SYNTHETIC "
        "or AI-EDITED/MIXED patterns."
    )
    st.caption(
        "The application uses the saved model. Uploading an image does not retrain it."
    )

    model_file = P(cfg, "models") / "final_model" / "pipeline.json"

    if not model_file.exists():
        st.error(f"Trained model file not found: {model_file}")
        st.stop()

    show_process_diagram()
    st.divider()
    st.subheader("Upload Your Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"],
        key="uploaded_image",
    )

    image_to_predict = None

    if uploaded_file is not None:
        try:
            image_to_predict = Image.open(
                BytesIO(uploaded_file.getvalue())
            ).convert("RGB")

            if image_to_predict.width * image_to_predict.height > 100_000_000:
                raise ValueError("Please upload an image under 100 megapixels.")

            if min(image_to_predict.size) < 8:
                raise ValueError("The uploaded image is too small to analyse.")

            st.image(
                image_to_predict,
                caption="Selected Image",
                width=450,
            )

        except Exception as error:
            st.error(f"Could not read image: {error}")
            image_to_predict = None

    if st.button(
        "Predict Image",
        type="primary",
        disabled=(image_to_predict is None),
    ):
        try:
            with st.spinner("Analysing your image..."):
                detector = get_detector()
                result = detector.predict(image_to_predict)

            image_buffer = BytesIO()
            image_to_predict.save(image_buffer, format="PNG")
            image_bytes = image_buffer.getvalue()

            record = {
                "filename": uploaded_file.name,
                "time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                "label": str(result.get("label", "UNKNOWN")),
                "confidence": get_confidence(result),
                "processing_time": safe_float(result.get("time_s")),
                "image_bytes": image_bytes,
                "result": result,
            }

            st.session_state.prediction_history.insert(0, record)
            st.session_state.prediction_history = (
                st.session_state.prediction_history[:10]
            )
            st.session_state.latest_prediction = record

            st.success("Image analysis completed successfully.")
            st.metric("Predicted Class", record["label"])
            st.metric("Confidence", f"{record['confidence']:.2f}%")
            st.info(
                "Open Image Analysis Dashboard to view the full report, "
                "visual explanations, tile curve and histogram."
            )

        except Exception as error:
            st.error(f"Prediction failed: {type(error).__name__}: {error}")
            st.code(traceback.format_exc())

    latest = st.session_state.latest_prediction
    if latest is not None:
        st.divider()
        st.subheader("Latest Prediction")
        st.caption(f"{latest['filename']} · {latest['time']}")
        latest_result = latest["result"]
        latest_probs = probabilities_as_percent(latest_result.get("probs", []))
        cc1, cc2 = st.columns(2)
        cc1.metric("Result", latest["label"])
        cc2.metric("Confidence", f"{latest['confidence']:.1f}%")
        if latest_probs:
            st.bar_chart(pd.DataFrame({"Probability (%)": latest_probs}, index=CLASS_NAMES))
            top_i = int(np.argmax(latest_probs))
            top_name = CLASS_NAMES[top_i]
            if latest_result.get("uncertain", False):
                st.warning(
                    f"The strongest model guess is {top_name} ({latest_probs[top_i]:.1f}%), "
                    f"but it is below the {safe_float(latest_result.get('threshold', 0.5))*100:.1f}% "
                    "confidence rule. The system therefore reports UNCERTAIN."
                )
            else:
                st.info(f"The model selected {latest['label']} because it had the highest score.")
        st.info("Open **Image Analysis Dashboard** for the full explanation, original image, heatmaps, tile charts and patch histogram.")


# -------------------------------------------------------------------
# ABOUT PAGE
# -------------------------------------------------------------------

else:
    st.title("About This Application")
    st.markdown(
        """
        ### AI-Synthesized Image Detection

        This application analyses uploaded images for patterns associated
        with real and AI-generated imagery.

        ### Prediction labels
        - **REAL:** The model classifies the image as real.
        - **AI-SYNTHETIC:** The model classifies the image as AI-generated.
        - **AI-EDITED/MIXED:** The model identifies patterns associated with
          a mixture of real and AI-related image content.
        - **UNCERTAIN:** The model does not have enough confidence for a
          reliable class prediction.

        ### Visual explanations
        All prediction visuals, tile charts and patch histograms are generated from
        the image uploaded in the current browser session. They are not training images.
        - **Grad-CAM:** Highlights areas influencing the global REAL-versus-AI analysis.
        - **Local patch map:** Shows AI-like patterns across smaller image regions.
        - **Red boxes:** Show candidate regions when an AI-MIXED prediction has
          candidate boxes available.

        ### Limitations
        Visual evidence is not proof of editing or exact pixel-level localisation.
        This application does not verify identity documents, certificates,
        personal information or official document authenticity. It is not intended
        for medical diagnosis.

        The application uses saved model files and does not retrain the model
        when an image is uploaded.
        """
    )
