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
page = st.sidebar.radio("Page", ["Detect an image", "Evaluation dashboard", "About"])


@st.cache_resource(show_spinner="Loading trained models...")
def get_detector():
    from src.prediction import Detector
    return Detector(ROOT)


if page == "Detect an image":
    st.title("Robust cross-domain detection of AI-synthesised imagery")
    st.caption("REAL / AI-SYNTHETIC / AI-EDITED-MIXED, with multi-scale analysis and explanations. Uses saved models - nothing is retrained.")
    if not (P(cfg, "models") / "final_model" / "pipeline.json").exists():
        st.error("No trained model found in models/. Run the training steps in README.md first.")
        st.stop()

    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"])
    if up is not None:
        try:
            im = Image.open(up)
            im.load()
            if im.width * im.height > 100_000_000:
                raise ValueError(f"image is {im.width}x{im.height} px; please upload one under 100 megapixels")
            if min(im.size) < 8:
                raise ValueError(f"image is only {im.width}x{im.height} px - too small to analyse")
            im = im.convert("RGB")
        except Exception as e:
            st.error(f"Could not read this image: {e}")
            st.stop()

        st.image(im, caption="Uploaded image", width=360)
        if st.button("Predict", type="primary"):
            try:
                with st.spinner("Analysing..."):
                    detector = get_detector()
                    r = detector.predict(im)
            except Exception as e:
                st.error(f"Prediction failed: {type(e).__name__}: {e}")
                st.stop()

            img = r["image"]
            colour = {
                "REAL": "#1b8a3a",
                "AI-SYNTHETIC": "#c0392b",
                "AI-EDITED/MIXED": "#d68910",
                "UNCERTAIN": "#6c757d",
            }[r["label"]]
            st.markdown(
                f"<div style='padding:14px;border-radius:10px;background:{colour};color:white;font-size:26px;font-weight:700;text-align:center'>{r['label']}</div>",
                unsafe_allow_html=True,
            )
            c1, c2, c3 = st.columns(3)
            c1.metric("Prediction", r["label"])
            c2.metric("Confidence", f"{r['confidence'] * 100:.1f}%")
            c3.metric("Processing time", f"{r['time_s']:.2f} s")
            st.caption(f"Prediction head in use: **{detector.bundle.meta.get('prediction_head', 'fusion')}** (class probabilities come from this head; chosen on validation data).")
            if r["uncertain"]:
                st.warning(
                    f"Confidence is below the validation-chosen threshold ({r['threshold']:.2f}); "
                    f"the most likely class would be **{r['top_class']}**, but the result is reported as UNCERTAIN."
                )

            st.subheader("Class probabilities")
            st.bar_chart(pd.DataFrame({"probability": r["probs"]}))
            a, b, c = st.columns(3)
            a.image(img, caption="Original image (analysed region)", use_container_width=True)
            if r["gradcam"] is not None:
                a2 = X.overlay_heat(img, r["gradcam"])
                b.image(a2, caption="Grad-CAM of the global REAL-vs-AI probe (explains the GLOBAL branch, not the final 3-class decision)", use_container_width=True)
            else:
                b.info("Grad-CAM unavailable.")

            hm = X.overlay_heat(img, r["patch_map"])
            if r["boxes"]:
                hm = X.draw_boxes(hm, r["boxes"])
            c.image(
                hm,
                caption="Local patch-artifact evidence map" + (" + suspicious regions (red)" if r["boxes"] else ""),
                use_container_width=True,
            )
            if r["label"] != "AI-EDITED/MIXED":
                st.caption("Red boxes are drawn only for AI-EDITED/MIXED predictions. Heat maps show model evidence at patch resolution (96 px), not pixel-exact masks.")

            st.subheader("Why this prediction?")
            for line in r["explanation"]:
                st.markdown("- " + line)

            with st.expander("Global fingerprint observations (measured)"):
                st.json({k: round(v, 5) for k, v in r["spectral"].items()})
                st.json({k: round(v, 4) for k, v in r["scale_contribution"].items()})
            with st.expander("Per-tile probabilities"):
                st.dataframe(
                    pd.DataFrame([
                        {"x": t["x"], "y": t["y"], **dict(zip(CLASS_NAMES, np.round(t["probs"], 3)))}
                        for t in r["tiles"]
                    ])
                )

elif page == "Evaluation dashboard":
    st.title("Model evaluation dashboard")
    mp = P(cfg, "results") / "reports" / "metrics.json"
    if not mp.exists():
        st.info("Run `python evaluation/evaluate.py` first.")
        st.stop()

    with open(mp, encoding="utf-8") as f:
        M = json.load(f)
    st.write(f"Backbone weights: **{M['backbone_weights']}**, uncertainty threshold **{M['uncertainty_threshold']}**")

    for name in [k for k in M if k.startswith("test_")]:
        p = M[name]["proposed_3class"]
        st.header(name.replace("_", " "))
        cols = st.columns(5)
        for col, (lbl, key) in zip(cols, [
            ("Accuracy", "accuracy"),
            ("Macro precision", "macro_precision"),
            ("Macro recall", "macro_recall"),
            ("Macro F1", "macro_f1"),
            ("Macro AUC", "macro_auc_ovr"),
        ]):
            col.metric(lbl, "n/a" if p[key] is None else f"{p[key]:.3f}")
        st.dataframe(pd.DataFrame(p["per_class"]).T)

        st.markdown(f"**Selected prediction head:** `{M[name].get('prediction_head', 'unknown')}`")
        st.markdown("**Independent head comparison**")
        head_rows = {}
        for key, label in [
            ("global_only_3class", "Global-only"),
            ("fusion_head_3class", "Global + local fusion"),
        ]:
            if key in M[name]:
                h = M[name][key]
                head_rows[label] = {
                    "Accuracy": h["accuracy"],
                    "Macro F1": h["macro_f1"],
                    "Macro AUC": h["macro_auc_ovr"],
                }
        if head_rows:
            st.dataframe(pd.DataFrame(head_rows).T)

        g1, g2 = st.columns(2)
        cm = P(cfg, "results") / "confusion_matrix" / f"cm_{name}.png"
        roc = P(cfg, "results") / "graphs" / f"roc_{name}.png"
        if cm.exists():
            g1.image(str(cm))
        if roc.exists():
            g2.image(str(roc))

        for tag, d in M[name].get("binary", {}).items():
            st.markdown(f"**Binary comparison - {tag}**")
            st.dataframe(pd.DataFrame(d).T)
        if M[name].get("localisation"):
            st.write("Localisation:", M[name]["localisation"])
        st.write("Timing:", M[name]["timing"])
        pg = P(cfg, "results") / "reports" / f"per_generator_{name}.csv"
        if pg.exists():
            st.markdown("**Per-generator results**")
            st.dataframe(pd.read_csv(pg))

    for filename in ["baseline_vs_proposed_f1.png", "learning_curve.png", "pretrain_curves.png"]:
        fp = P(cfg, "results") / "graphs" / filename
        if fp.exists():
            st.image(str(fp), caption=filename)
    if "healthcare_separate" in M:
        st.header("Healthcare (separate)")
        st.json(M["healthcare_separate"])
    if "robustness_seen_test" in M:
        st.header("Robustness")
        st.dataframe(pd.DataFrame(M["robustness_seen_test"]).T)

else:
    st.title("About")
    readme = ROOT / "README.md"
    st.markdown(readme.read_text(encoding="utf-8") if readme.exists() else "See README.md")
