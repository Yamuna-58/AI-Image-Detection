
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
        w = torch.tensor(probe["w"], dtype=torch.float32, device=f.device)
        mu = torch.tensor(probe["mean"], dtype=torch.float32, device=f.device)
        score = sign * (((f - mu) * w).sum() + float(probe["b"]))
        g3, g4 = torch.autograd.grad(score, [l3, l4])

    cams = []
    for A, G in ((l3, g3), (l4, g4)):
        c = torch.relu(
            (G.mean((2, 3), keepdim=True) * A).sum(1)
        )[0].detach().cpu().numpy()
        c = cv2.resize(
            c, (view_arr.shape[1], view_arr.shape[0]),
            interpolation=cv2.INTER_CUBIC
        )
        c = np.clip(c, 0, None)
        c = c / (c.max() + 1e-8)
        cams.append(c)

    cam = 0.5 * (cams[0] + cams[1])
    return cam / (cam.max() + 1e-8), float(score.detach().cpu())


def scale_contribution(feat_native, probe):
    c = (feat_native - probe["mean"]) * probe["w"]
    return {
        "fine (layer2)": float(c[FINE].sum()),
        "mid (layer3)": float(c[MID].sum()),
        "global (layer4)": float(c[GLOBAL].sum())
    }


# ------------------------------- Image statistics
def spectral_stats(img: np.ndarray) -> dict:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    F = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) ** 2
    h, w = g.shape
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(yy - h / 2, xx - w / 2) / (min(h, w) / 2)
    tot = F.sum() + 1e-9
    res = g - cv2.GaussianBlur(g, (0, 0), 1.5)

    return {
        "low_freq_energy": float(F[r < 0.15].sum() / tot),
        "mid_freq_energy": float(F[(r >= 0.15) & (r < 0.40)].sum() / tot),
        "high_freq_energy": float(F[r >= 0.40].sum() / tot),
        "noise_residual_std": float(res.std())
    }


def spectral_reference(real_imgs):
    rows = [spectral_stats(i) for i in real_imgs]
    return {
        k: [
            float(np.percentile([r[k] for r in rows], q))
            for q in (5, 50, 95)
        ]
        for k in rows[0]
    }


def compare_to_reference(stats, ref):
    out = []
    for k, v in stats.items():
        if k not in ref:
            continue
        lo, med, hi = ref[k]
        pos = "lower than" if v < lo else (
            "higher than" if v > hi else "within"
        )
        names = {
            "low_freq_energy": "Low-frequency image pattern",
            "mid_freq_energy": "Mid-frequency image pattern",
            "high_freq_energy": "High-frequency image pattern",
            "noise_residual_std": "Image noise level"
        }
        out.append(
            f"{names.get(k, k)}: {pos} the usual range of REAL training images"
        )
    return out


# ------------------------------- Visual evidence
def overlay_heat(img, heat, alpha=0.5):
    h = np.nan_to_num(heat, nan=0.0)
    h = np.clip(h, 0, 1)
    color = cv2.applyColorMap(
        (h * 255).astype(np.uint8), cv2.COLORMAP_JET
    )[:, :, ::-1]
    mask = (
        (~np.isnan(heat)).astype(np.float32)[..., None]
        if np.isnan(heat).any() else 1.0
    )
    return np.clip(
        img * (1 - alpha * mask) + color * (alpha * mask),
        0, 255
    ).astype(np.uint8)


def draw_boxes(img, boxes):
    out = img.copy()
    for x0, y0, x1, y1, p in boxes:
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 0, 0), 2)
        cv2.putText(
            out, f"{p:.2f}", (x0 + 2, max(12, y0 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1,
            cv2.LINE_AA
        )
    return out


# ------------------------------- Simple explanations
def build_explanation(
    label, probs, stats8, n_patches, n_suspicious,
    contrib, spec_obs, flags, boxes
):
    from .multiscale_analysis import STAT_NAMES

    s = dict(zip(STAT_NAMES, stats8))
    L = []

    L.append("HOW DID THE SYSTEM CHECK THIS IMAGE?")
    L.append(
        "The system examined the complete image and smaller image sections "
        "to look for patterns commonly found in AI-generated images."
    )

    L.append("PREDICTION DETAILS")
    L.append(
        "REAL: {:.1f}% | AI-SYNTHETIC: {:.1f}% | "
        "AI-EDITED/MIXED: {:.1f}%".format(
            probs[0] * 100, probs[1] * 100, probs[2] * 100
        )
    )

    L.append(
        f"The system checked {n_patches} small image sections. "
        f"It found AI-like patterns in {n_suspicious} sections."
    )

    L.append("WHY THIS RESULT?")

    if label == "REAL":
        L.append(
            "The image is classified as REAL because the model found "
            "fewer strong AI-like patterns. This does not prove that "
            "the image is genuine."
        )

    elif label == "AI-SYNTHETIC":
        L.append(
            "The image is classified as AI-SYNTHETIC because the model "
            "found AI-like patterns across the image, rather than only "
            "in a few small areas."
        )

    elif label == "AI-EDITED/MIXED":
        L.append(
            "The image is classified as AI-EDITED/MIXED because the model "
            "found AI-like patterns in some areas of the image. Other "
            "areas show different patterns."
        )
        L.append(
            f"The red boxes mark {len(boxes)} areas where the model found "
            "stronger AI-related evidence. These areas are suggestions, "
            "not guaranteed edited regions."
        )

    else:
        L.append(
            "The model is not sufficiently sure about this image. "
            "Its overall prediction and the patterns found in smaller "
            "areas do not agree clearly. Please treat this result as "
            "UNCERTAIN instead of assuming the image is REAL or AI."
        )

    L.append("WHAT DO THE VISUALS MEAN?")
    L.append(
        "Original image: the image you uploaded."
    )
    L.append(
        "Grad-CAM: highlights image areas that influenced the global "
        "REAL-versus-AI analysis."
    )
    L.append(
        "Local patch map: highlights smaller areas where the system "
        "found AI-like patterns. Brighter areas indicate stronger "
        "model evidence, not proof of editing."
    )

    if spec_obs:
        L.append(
            "IMAGE PATTERN CHECK: " + "; ".join(spec_obs) +
            ". These measurements provide extra information and do not "
            "decide the result by themselves."
        )

    if flags:
        L.append("IMPORTANT NOTES:")
        L.extend(flags)

    return L
