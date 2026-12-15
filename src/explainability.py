
"""Simple explanations and visual evidence for AI image detection."""
from __future__ import annotations

import cv2
import numpy as np
from .utils import FINE, MID, GLOBAL, CLASS_NAMES


# ------------------------------- Grad-CAM

def gradcam(extractor, view_arr, probe, sign=1.0):
    torch = extractor.torch
    x = extractor.to_tensor([view_arr]).requires_grad_(True)

    with torch.enable_grad():
        l2, l3, l4 = extractor.maps(x)
        f = extractor.gap_concat(l2, l3, l4, torch)[0]

        w = torch.tensor(
            probe["w"], dtype=torch.float32, device=f.device
        )
        mu = torch.tensor(
            probe["mean"], dtype=torch.float32, device=f.device
        )

        score = sign * (((f - mu) * w).sum() + float(probe["b"]))
        g3, g4 = torch.autograd.grad(score, [l3, l4])

    cams = []

    for A, G in ((l3, g3), (l4, g4)):
        c = torch.relu(
            (G.mean((2, 3), keepdim=True) * A).sum(1)
        )[0].detach().cpu().numpy()

        c = cv2.resize(
            c,
            (view_arr.shape[1], view_arr.shape[0]),
            interpolation=cv2.INTER_CUBIC
        )

        c = np.clip(c, 0, None)
        c = c / (c.max() + 1e-8)
        cams.append(c)

    cam = 0.5 * (cams[0] + cams[1])
    cam = cam / (cam.max() + 1e-8)

    return cam, float(score.detach().cpu())


def scale_contribution(feat_native, probe):
    c = (feat_native - probe["mean"]) * probe["w"]

    return {
        "fine (layer2)": float(c[FINE].sum()),
        "mid (layer3)": float(c[MID].sum()),
        "global (layer4)": float(c[GLOBAL].sum())
    }


# ------------------------------- Image statistics

def spectral_stats(img: np.ndarray) -> dict:
    g = cv2.cvtColor(
        img, cv2.COLOR_RGB2GRAY
    ).astype(np.float32)

    F = np.abs(
        np.fft.fftshift(np.fft.fft2(g - g.mean()))
    ) ** 2

    h, w = g.shape
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(
        yy - h / 2, xx - w / 2
    ) / (min(h, w) / 2)

    tot = F.sum() + 1e-9
    res = g - cv2.GaussianBlur(g, (0, 0), 1.5)

    return {
        "low_freq_energy": float(F[r < 0.15].sum() / tot),
        "mid_freq_energy": float(
            F[(r >= 0.15) & (r < 0.40)].sum() / tot
        ),
        "high_freq_energy": float(F[r >= 0.40].sum() / tot),
        "noise_residual_std": float(res.std())
    }


def spectral_reference(real_imgs):
    rows = [spectral_stats(i) for i in real_imgs]

    if not rows:
        return {}

    return {
        k: [
            float(np.percentile([r[k] for r in rows], q))
            for q in (5, 50, 95)
        ]
        for k in rows[0]
    }


def compare_to_reference(stats, ref):
    out = []

    names = {
        "low_freq_energy": "Low-frequency image pattern",
        "mid_freq_energy": "Mid-frequency image pattern",
        "high_freq_energy": "High-frequency image pattern",
        "noise_residual_std": "Image noise level"
    }

    for k, v in stats.items():
        if k not in ref:
            continue

        lo, med, hi = ref[k]

        pos = (
            "lower than" if v < lo
            else "higher than" if v > hi
            else "within"
        )

        out.append(
            f"{names.get(k, k)}: {pos} the usual range "
            "of REAL training images"
        )

    return out


# ------------------------------- Visual evidence

def overlay_heat(img, heat, alpha=0.5):
    """Overlay patch-level evidence while preserving uncovered image areas."""

    image = np.asarray(img).astype(np.uint8)
    heat = np.asarray(heat, dtype=np.float32)

    if heat.ndim != 2:
        raise ValueError("Heat map must be a 2D array.")

    if heat.shape != image.shape[:2]:
        heat = cv2.resize(
            heat,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_LINEAR
        )

    valid = np.isfinite(heat)

    if not valid.any():
        return image.copy()

    safe_heat = np.nan_to_num(
        heat, nan=0.0, posinf=0.0, neginf=0.0
    )
    safe_heat = np.clip(safe_heat, 0.0, 1.0)

    colour = cv2.applyColorMap(
        (safe_heat * 255).astype(np.uint8),
        cv2.COLORMAP_JET
    )[:, :, ::-1]

    result = image.astype(np.float32).copy()
    mask = valid.astype(np.float32)[..., None]

    result = (
        result * (1.0 - alpha * mask)
        + colour.astype(np.float32) * (alpha * mask)
    )

    return np.clip(result, 0, 255).astype(np.uint8)


def draw_boxes(img, boxes):
    """Draw red candidate-region rectangles on an RGB image."""

    out = np.asarray(img).copy()

    for x0, y0, x1, y1, p in boxes:
        cv2.rectangle(
            out,
            (int(x0), int(y0)),
            (int(x1), int(y1)),
            (255, 0, 0),
            2
        )

        cv2.putText(
            out,
            f"{p:.2f}",
            (int(x0) + 2, max(12, int(y0) - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 0, 0),
            1,
            cv2.LINE_AA
        )

    return out


# ------------------------------- Simple explanations

def build_explanation(
    label,
    probs,
    stats8,
    n_patches,
    n_suspicious,
    contrib,
    spec_obs,
    flags,
    boxes
):
    """Create explanations that match the actual model behaviour."""

    L = []

    L.append("HOW WAS THE IMAGE ANALYSED?")

    L.append(
        "The system examined the image using a global image classifier "
        "and a separate patch-level analysis. These provide different "
        "types of information."
    )

    L.append("PREDICTION PROBABILITIES")

    L.append(
        "REAL: {:.1f}% | AI-SYNTHETIC: {:.1f}% | "
        "AI-EDITED/MIXED: {:.1f}%".format(
            probs[0] * 100,
            probs[1] * 100,
            probs[2] * 100
        )
    )

    L.append("WHY THIS RESULT?")

    if label == "REAL":
        L.append(
            "The selected global classification model assigned the "
            "highest probability to REAL. This is a model prediction, "
            "not proof that the image is genuine."
        )

    elif label == "AI-SYNTHETIC":
        L.append(
            "The selected global classification model assigned the "
            "highest probability to AI-SYNTHETIC. The result is based "
            "on learned image patterns; it does not prove how the "
            "image was created."
        )

    elif label == "AI-EDITED/MIXED":
        L.append(
            "The selected global classification model assigned the "
            "highest probability to AI-EDITED/MIXED. This is a class "
            "prediction and does not confirm the exact location or "
            "method of image editing."
        )

        if boxes:
            L.append(
                f"The separate patch analysis produced {len(boxes)} "
                "candidate region box(es). These show areas with "
                "stronger patch-level AI-like evidence. They are "
                "not confirmed edited regions."
            )
        else:
            L.append(
                "No candidate-region boxes were produced by the "
                "patch analysis for this image."
            )

    elif label == "UNCERTAIN":
        L.append(
            "The highest class probability did not reach the "
            "validation-selected confidence threshold. The system "
            "therefore reports UNCERTAIN instead of making a "
            "confident class prediction."
        )

    else:
        L.append(
            "The system returned an unrecognised prediction label. "
            "Please check the model output."
        )

    L.append("PATCH-LEVEL ANALYSIS")

    L.append(
        f"The separate patch analysis examined {n_patches} image "
        f"patches. {n_suspicious} patches showed AI-like scores "
        "according to the configured patch threshold."
    )

    L.append(
        "Patch scores are supporting evidence only. They do not "
        "determine the final three-class prediction."
    )

    L.append("WHAT DO THE VISUALS SHOW?")

    L.append(
        "Original image: the uploaded image analysed by the system."
    )

    L.append(
        "Grad-CAM: highlights areas that influenced the global "
        "REAL-versus-AI analysis. It does not explain every part "
        "of the final three-class decision."
    )

    L.append(
        "Patch evidence map: displays AI-like scores from smaller "
        "image patches. Colours represent model scores, not confirmed "
        "edited pixels."
    )

    L.append(
        "Red boxes: candidate regions from the separate patch analysis. "
        "They are displayed only for an AI-EDITED/MIXED prediction "
        "when candidate boxes are available."
    )

    if spec_obs:
        L.append(
            "ADDITIONAL IMAGE MEASUREMENTS: "
            + "; ".join(spec_obs)
            + ". These measurements compare image patterns with "
            "the REAL training-image reference range. They are "
            "supporting observations and do not decide the prediction."
        )

    if flags:
        L.append("IMPORTANT NOTES:")
        L.extend(str(flag) for flag in flags)

    return L
