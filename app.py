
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

page = st.sidebar.radio(
    "Navigation",
    ["Upload & Predict", "Image Analysis Dashboard", "About"],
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

        # Remove a single-image batch dimension.
        if array.ndim == 4:
            if array.shape[0] == 1:
                array = array[0]
            else:
                raise ValueError(f"Unsupported image batch shape: {array.shape}")

        # Convert grayscale to RGB.
        if array.ndim == 2:
            array = np.repeat(array[:, :, None], 3, axis=2)

        if array.ndim != 3:
            raise ValueError(f"Unsupported image dimensions: {array.shape}")

        # Convert channel-first [C,H,W] to channel-last [H,W,C].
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
# INDIVIDUAL IMAGE REPORT
# -------------------------------------------------------------------

def render_image_report(record):
    result = record["result"]
    label = str(result.get("label", "UNKNOWN"))
    confidence = get_confidence(result)
    probabilities = probabilities_as_percent(result.get("probs", []))

    # Always convert model image output (PIL, NumPy or tensor) to PIL.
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

    st.divider()

    # Uploaded image and class probabilities.
    st.subheader("Uploaded Image and Class Probabilities")
    left, right = st.columns([1, 1])
    with left:
        st.image(image, caption=record["filename"], use_container_width=True)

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

    # Prediction explanation.
    st.subheader("Why Did the System Give This Result?")
    if result.get("uncertain", False):
        st.warning(
            "The model's result is below its selected confidence threshold. "
            "Please interpret this prediction cautiously."
        )

    explanations = safe_explanation(result)
    if explanations:
        for line in explanations:
            st.markdown(line)
    else:
        st.info("No additional written explanation was returned for this image.")

    st.divider()

    # Visual evidence.
    st.subheader("Visual Evidence")
    a, b, c = st.columns(3)

    with a:
        st.image(image, caption="Original Image", use_container_width=True)
        st.caption("The image selected and uploaded by the user.")

    with b:
        gradcam_overlay = get_overlay(image, result.get("gradcam"))
        if gradcam_overlay is not None:
            st.image(
                gradcam_overlay,
                caption="Grad-CAM Explanation",
                use_container_width=True,
            )
            st.caption(
                "Highlights areas that influenced the global REAL-versus-AI analysis."
            )
        else:
            st.info("Grad-CAM evidence is unavailable for this image.")

    with c:
        label_is_mixed = label in ("AI-EDITED/MIXED", "AI-MIXED")
        boxes = result.get("boxes", []) if label_is_mixed else []
        patch_overlay = get_overlay(
            image, result.get("patch_map"), boxes=boxes
        )
        if patch_overlay is not None:
            st.image(
                patch_overlay,
                caption="Local Patch Evidence",
                use_container_width=True,
            )
            st.caption(
                "Brighter areas indicate stronger patch-level evidence. "
                "Red boxes mark candidate regions when available for an AI-MIXED result."
            )
        else:
            st.info("Local patch evidence is unavailable for this image.")

    st.caption(
        "Visual explanations show model evidence. They do not prove that a specific "
        "part of the image was edited."
    )

    st.divider()

    # Tile-wise analysis and curve.
    st.subheader("Image Tile Analysis")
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

    # Patch-map histogram.
    st.subheader("Local Patch Evidence Histogram")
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

            histogram_df = pd.DataFrame(
                {"Number of patch values": counts},
                index=["0.0–0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–1.0"],
            )

            st.bar_chart(histogram_df)
            st.caption(
                "This histogram groups the patch-map values for this image by "
                "relative evidence strength. It is not a training-dataset histogram."
            )
        else:
            st.info("No valid patch-map values were returned.")
    else:
        st.info("A patch evidence histogram is unavailable for this image.")

    st.divider()

    # Image pattern measurements.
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

    if not history:
        st.info(
            "No prediction is available. Open Upload & Predict, upload an image "
            "and click Predict."
        )
    else:
        st.subheader("Latest Image Report")
        render_image_report(history[0])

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

            # Keep the latest 10 predictions in this browser session.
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
