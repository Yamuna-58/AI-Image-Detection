"""Streamlit demo: streamlit run app.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.utils import load_config, P, CLASS_NAMES
from src import explainability as X

st.set_page_config(page_title="AI Image Detection", layout="wide")
cfg = load_config(ROOT)

page = st.sidebar.radio(
    "Page",
    ["Detect an image", "Evaluation dashboard", "About"]
)


@st.cache_resource(show_spinner="Loading trained models...")
def get_detector():
    from src.prediction import Detector
    return Detector(ROOT)


def show_fallback_metrics():
    st.info(
        "The saved evaluation report is not included in this deployment. "
        "The figures below are from the previously recorded local evaluation."
    )

    summary = pd.DataFrame([
        {
            "Evaluation": "Seen generators",
            "Samples": 201,
            "Accuracy": "63.68%",
            "Macro F1": "0.6320",
            "Macro AUC": "0.8426",
        },
        {
            "Evaluation": "Unseen generator test",
            "Samples": 133,
            "Accuracy": "53.38%",
            "Macro F1": "0.5359",
            "Macro AUC": "0.7432",
        },
    ])

    st.subheader("Model performance")
    st.dataframe(summary, hide_index=True, use_container_width=True)

    st.subheader("Unseen-generator confusion matrix")

    labels = ["REAL", "AI-SYNTHETIC", "AI-MIXED"]

    cm = np.array([
        [31, 18, 26],
        [5, 20, 4],
        [6, 3, 20],
    ], dtype=int)

    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual {name}" for name in labels],
        columns=[f"Predicted {name}" for name in labels],
    )

    st.dataframe(
        cm_df.style.background_gradient(cmap="YlOrRd").format("{:.0f}"),
        use_container_width=True,
    )

    st.caption(
        "Rows are actual classes; columns are predicted classes. "
        "Darker cells indicate larger counts."
    )

    st.subheader("Class-wise performance (unseen-generator test)")

    tp = np.diag(cm).astype(float)
    predicted_count = cm.sum(axis=0)
    actual_count = cm.sum(axis=1)

    precision = np.divide(
        tp, predicted_count,
        out=np.zeros_like(tp),
        where=predicted_count != 0
    )

    recall = np.divide(
        tp, actual_count,
        out=np.zeros_like(tp),
        where=actual_count != 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) != 0
    )

    per_class = pd.DataFrame(
        {
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "Support": actual_count.astype(int),
        },
        index=labels,
    )

    st.dataframe(
        per_class.style.format({
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1-score": "{:.4f}",
            "Support": "{:.0f}",
        }),
        use_container_width=True,
    )

    st.caption(
        "Class-wise precision, recall and F1 are calculated directly from "
        "the recorded unseen-generator confusion matrix. These are recorded "
        "test results, not live measurements. The held-out generator test "
        "does not establish performance across all image domains."
    )


if page == "Detect an image":

    st.title("AI-Synthesized Image Detection")

    st.caption(
        "Classifies an image as REAL, AI-SYNTHETIC or AI-EDITED/MIXED. "
        "The app uses saved trained models; it does not retrain them."
    )

    model_file = P(cfg, "models") / "final_model" / "pipeline.json"

    if not model_file.exists():
        st.error(
            "Trained model files were not found. "
            "Please check the deployment models folder."
        )
        st.stop()

    up = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"]
    )

    if up is not None:

        try:
            im = Image.open(up)
            im.load()

            if im.width * im.height > 100_000_000:
                raise ValueError(
                    "Please upload an image under 100 megapixels."
                )

            if min(im.size) < 8:
                raise ValueError("The image is too small to analyse.")

            im = im.convert("RGB")

        except Exception as e:
            st.error(f"Could not read this image: {e}")
            st.stop()

        st.image(im, caption="Uploaded image", width=360)

        if st.button("Predict", type="primary"):

            try:
                with st.spinner("Analysing image..."):
                    detector = get_detector()
                    r = detector.predict(im)

            except Exception as e:
                st.error(
                    f"Prediction failed: {type(e).__name__}: {e}"
                )
                st.stop()

            img = r["image"]

            colours = {
                "REAL": "#1b8a3a",
                "AI-SYNTHETIC": "#c0392b",
                "AI-EDITED/MIXED": "#d68910",
                "UNCERTAIN": "#6c757d",
            }

            colour = colours.get(r["label"], "#6c757d")

            st.markdown(
                f"""
                <div style="
                    padding:14px;
                    border-radius:10px;
                    background:{colour};
                    color:white;
                    font-size:26px;
                    font-weight:700;
                    text-align:center">
                    {r["label"]}
                </div>
                """,
                unsafe_allow_html=True,
            )

            c1, c2, c3 = st.columns(3)

            c1.metric("Prediction", r["label"])
            c2.metric("Confidence", f"{r['confidence'] * 100:.1f}%")
            c3.metric(
                "Processing time",
                f"{r['time_s']:.2f} seconds"
            )

            st.caption(
                "Prediction head: "
                f"**{detector.bundle.meta.get('prediction_head', 'global')}**. "
                "This is the selected classification model."
            )

            if r["uncertain"]:
                st.warning(
                    f"The highest class probability is below the "
                    f"validation-selected threshold ({r['threshold']:.2f}). "
                    f"The most likely class is **{r['top_class']}**, "
                    "but the system cannot make a confident prediction."
                )

            st.subheader("Class probabilities")

            probability_df = pd.DataFrame(
                {"Probability": r["probs"]},
                index=CLASS_NAMES
            )

            st.bar_chart(probability_df)

            st.subheader("Visual explanations")

            a, b, c = st.columns(3)

            a.image(
                img,
                caption="Original image analysed by the model",
                use_container_width=True
            )

            if r["gradcam"] is not None:

                gradcam_image = X.overlay_heat(img, r["gradcam"])

                b.image(
                    gradcam_image,
                    caption=(
                        "Grad-CAM: areas influencing the global "
                        "REAL-vs-AI analysis"
                    ),
                    use_container_width=True
                )

            else:
                b.info("Grad-CAM explanation is unavailable.")

            # Local patch evidence is separate from the final classifier.
            patch_image = X.overlay_heat(img, r["patch_map"])

            # Draw boxes only for an AI-EDITED/MIXED prediction.
            boxes = (
                r.get("boxes", [])
                if r["label"] == "AI-EDITED/MIXED"
                else []
            )

            if boxes:
                patch_image = X.draw_boxes(patch_image, boxes)

            c.image(
                patch_image,
                caption=(
                    "Patch-level AI-like evidence"
                    + (
                        " — red boxes show candidate regions"
                        if boxes else ""
                    )
                ),
                use_container_width=True
            )

            st.caption(
                "Important: The patch map shows AI-like patterns detected "
                "within image patches. It is not a pixel-exact edit mask and "
                "does not prove that a particular area was modified. "
                "Grad-CAM explains a separate global REAL-vs-AI analysis."
            )

            if r["label"] != "AI-EDITED/MIXED":
                st.caption(
                    "No red candidate-region boxes are displayed because "
                    "the final prediction is not AI-EDITED/MIXED."
                )

            st.subheader("Why this prediction?")

            for line in r.get("explanation", []):
                st.markdown("- " + str(line))

            with st.expander("Additional model observations"):

                st.markdown("**Global fingerprint measurements**")

                st.json({
                    k: round(float(v), 5)
                    for k, v in r["spectral"].items()
                })

                st.markdown("**Multi-scale contribution measurements**")

                st.json({
                    k: round(float(v), 4)
                    for k, v in r["scale_contribution"].items()
                })

            with st.expander("Probabilities for individual image tiles"):

                if r["tiles"]:

                    tile_data = [
                        {
                            "x": t["x"],
                            "y": t["y"],
                            **dict(zip(
                                CLASS_NAMES,
                                np.round(t["probs"], 3)
                            ))
                        }
                        for t in r["tiles"]
                    ]

                    st.dataframe(
                        pd.DataFrame(tile_data),
                        use_container_width=True
                    )

                else:
                    st.info(
                        "No individual tile results are available."
                    )


elif page == "Evaluation dashboard":

    st.title("Model Evaluation Dashboard")

    metrics_path = (
        P(cfg, "results") / "reports" / "metrics.json"
    )

    if not metrics_path.exists():
        show_fallback_metrics()
        st.stop()

    try:
        with open(metrics_path, encoding="utf-8") as f:
            metrics = json.load(f)

    except Exception as e:
        st.error(f"Could not read the evaluation report: {e}")
        show_fallback_metrics()
        st.stop()

    st.write(
        f"Backbone weights: "
        f"**{metrics.get('backbone_weights', 'Not recorded')}**"
    )

    st.write(
        f"Uncertainty threshold: "
        f"**{metrics.get('uncertainty_threshold', 'Not recorded')}**"
    )

    test_names = [
        k for k in metrics
        if k.startswith("test_")
    ]

    if not test_names:
        st.info(
            "No test evaluation sections were found in the report."
        )
        st.stop()

    for name in test_names:

        section = metrics[name]
        proposed = section.get("proposed_3class")

        st.header(name.replace("_", " ").title())

        if proposed:

            cols = st.columns(5)

            for col, (label, key) in zip(cols, [
                ("Accuracy", "accuracy"),
                ("Macro precision", "macro_precision"),
                ("Macro recall", "macro_recall"),
                ("Macro F1", "macro_f1"),
                ("Macro AUC", "macro_auc_ovr"),
            ]):

                value = proposed.get(key)

                col.metric(
                    label,
                    "n/a" if value is None else f"{value:.3f}"
                )

            if proposed.get("per_class"):

                st.subheader("Per-class performance")

                st.dataframe(
                    pd.DataFrame(proposed["per_class"]).T,
                    use_container_width=True
                )

        st.markdown(
            f"**Selected prediction head:** "
            f"`{section.get('prediction_head', 'Not recorded')}`"
        )

        head_rows = {}

        for key, label in [
            ("global_only_3class", "Global-only"),
            ("fusion_head_3class", "Global + local fusion"),
        ]:

            if key in section:

                head = section[key]

                head_rows[label] = {
                    "Accuracy": head.get("accuracy"),
                    "Macro F1": head.get("macro_f1"),
                    "Macro AUC": head.get("macro_auc_ovr"),
                }

        if head_rows:

            st.subheader("Prediction head comparison")

            st.dataframe(
                pd.DataFrame(head_rows).T,
                use_container_width=True
            )

        g1, g2 = st.columns(2)

        cm_path = (
            P(cfg, "results")
            / "confusion_matrix"
            / f"cm_{name}.png"
        )

        roc_path = (
            P(cfg, "results")
            / "graphs"
            / f"roc_{name}.png"
        )

        if cm_path.exists():
            g1.image(
                str(cm_path),
                caption="Confusion matrix"
            )

        if roc_path.exists():
            g2.image(
                str(roc_path),
                caption="ROC curve"
            )

        for tag, data in section.get("binary", {}).items():

            st.markdown(f"**Binary comparison — {tag}**")

            st.dataframe(
                pd.DataFrame(data).T,
                use_container_width=True
            )

        if section.get("localisation"):

            st.markdown("**Localisation evaluation**")
            st.json(section["localisation"])

        if section.get("timing"):

            st.markdown("**Processing time**")
            st.json(section["timing"])

        generator_path = (
            P(cfg, "results")
            / "reports"
            / f"per_generator_{name}.csv"
        )

        if generator_path.exists():

            st.subheader("Per-generator results")

            st.dataframe(
                pd.read_csv(generator_path),
                use_container_width=True
            )

    for filename in [
        "baseline_vs_proposed_f1.png",
        "learning_curve.png",
        "pretrain_curves.png"
    ]:

        graph_path = P(cfg, "results") / "graphs" / filename

        if graph_path.exists():
            st.image(str(graph_path), caption=filename)

    if "healthcare_separate" in metrics:

        st.header("Separate healthcare experiment")
        st.json(metrics["healthcare_separate"])

    if "robustness_seen_test" in metrics:

        st.header("Robustness evaluation")

        st.dataframe(
            pd.DataFrame(metrics["robustness_seen_test"]).T,
            use_container_width=True
        )


else:

    st.title("About this project")

    st.markdown("""
    ### AI-Synthesized Image Detection

    This project explores the detection of real and AI-generated images
    using multi-scale image features and explainable AI techniques.

    ### What the application does

    - **REAL:** The model classifies the image as real.
    - **AI-SYNTHETIC:** The model classifies the image as AI-generated.
    - **AI-EDITED/MIXED:** The model classifies the image as containing
      mixed real and AI-related content.
    - **UNCERTAIN:** The model does not have enough confidence to make
      a reliable class prediction.

    ### Explanation methods

    - **Grad-CAM:** Highlights image areas influencing the global
      REAL-vs-AI analysis.
    - **Patch evidence map:** Displays AI-like patterns detected
      across image patches.
    - **Red boxes:** Display candidate regions only when the final
      prediction is AI-EDITED/MIXED and candidate boxes are available.

    ### Important limitations

    The highlighted regions are model evidence, not proof of editing
    or exact pixel-level localisation. Performance can vary across
    image sources, generators, compression methods and image types.

    The model has been evaluated on the available project datasets.
    It has not been established as reliable for every image domain
    or for medical diagnosis.

    ### Technology

    Python, PyTorch, ResNet101, Scikit-learn, OpenCV and Streamlit.

    This application loads saved model files. It does not train the
    model when a user uploads an image.
    """)