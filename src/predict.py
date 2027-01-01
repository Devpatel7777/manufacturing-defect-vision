import threading
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from src.dataset import IMG_SIZE, SAMPLES_DIR, letterbox_square, preprocess_pil
from src.gradcam import GradCAM, render_visuals
from src.models import build_model

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
_CAM_LOCK = threading.Lock()


def load_bundle() -> tuple[dict, dict, list[dict]]:
    """Load trained PyTorch weights (Grad-CAM + OOD encoder), ONNX Runtime session, metrics, and manifest."""
    ckpt = torch.load(ARTIFACTS_DIR / "defect_model.pt", map_location="cpu", weights_only=True)
    model = build_model(ckpt["arch"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    onnx_path = ARTIFACTS_DIR / "defect_model.onnx"
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
    with torch.no_grad():
        _ = model(dummy)
    sess.run(None, {"image": dummy.numpy()})

    ood_path = ARTIFACTS_DIR / "ood_index.npz"
    ood_data = np.load(ood_path) if ood_path.exists() else None

    metrics = json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((SAMPLES_DIR / "manifest.json").read_text(encoding="utf-8"))
    bundle = {
        "arch": ckpt["arch"],
        "model": model,
        "onnx_session": sess,
        "threshold": float(ckpt["threshold"]),
        "reinspect_threshold": float(ckpt["reinspect_threshold"]),
        "onnx_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "ood_embs": ood_data["embeddings"].astype(np.float32) if ood_data is not None else None,
        "ood_sim_threshold": float(ood_data["sim_threshold"][0]) if ood_data is not None else 0.864,
        "ood_sat_threshold": float(ood_data["sat_threshold"][0]) if ood_data is not None else 38.0,
        "ood_white_threshold": float(ood_data["white_threshold"][0]) if ood_data is not None and "white_threshold" in ood_data else 0.45,
    }
    return bundle, metrics, manifest


def check_in_domain(pil_img: Image.Image, tensor: torch.Tensor, bundle: dict) -> dict:
    """Detect non-metal or synthetic document/UI uploads via kNN ResNet18 similarity, color saturation, and bright-bg ratio."""
    sat_mean = float(np.array(pil_img.convert("HSV"))[..., 1].mean())
    white_ratio = float((np.array(pil_img.convert("L")) >= 238).mean())
    white_limit = bundle.get("ood_white_threshold", 0.45)

    if bundle.get("ood_embs") is None:
        return {
            "in_domain": (sat_mean <= bundle["ood_sat_threshold"]) and (white_ratio <= white_limit),
            "ood_similarity": 1.0,
            "ood_sim_threshold": bundle["ood_sim_threshold"],
            "saturation_mean": round(sat_mean, 1),
            "ood_sat_threshold": bundle["ood_sat_threshold"],
            "white_bg_ratio": round(white_ratio, 4),
            "ood_white_threshold": white_limit,
        }

    emb = bundle["model"].encode(tensor)[0].numpy()
    sims = bundle["ood_embs"] @ emb
    knn_sim = float(np.sort(sims)[-3:].mean())
    in_domain = (
        (knn_sim >= bundle["ood_sim_threshold"])
        and (sat_mean <= bundle["ood_sat_threshold"])
        and (white_ratio <= white_limit)
    )
    return {
        "in_domain": in_domain,
        "ood_similarity": round(knn_sim, 4),
        "ood_sim_threshold": bundle["ood_sim_threshold"],
        "saturation_mean": round(sat_mean, 1),
        "ood_sat_threshold": bundle["ood_sat_threshold"],
        "white_bg_ratio": round(white_ratio, 4),
        "ood_white_threshold": white_limit,
    }


def _zone_label(peak_norm: list[float]) -> str:
    px, py = peak_norm
    horiz = "Left" if px < 0.33 else ("Right" if px > 0.67 else "Center")
    vert = "Upper" if py < 0.33 else ("Lower" if py > 0.67 else "Middle")
    return f"{vert}-{horiz}"


def _build_signals(
    prob: float,
    decision: str,
    reject_thr: float,
    reinspect_thr: float,
    hotspot: dict,
    gt_label: str | None,
    ood: dict,
) -> list[str]:
    if not ood["in_domain"]:
        reasons = []
        if ood["ood_similarity"] < ood["ood_sim_threshold"]:
            reasons.append(f"feature similarity {ood['ood_similarity']:.3f} < {ood['ood_sim_threshold']:.3f} cutoff")
        if ood["saturation_mean"] > ood["ood_sat_threshold"]:
            reasons.append(f"color saturation {ood['saturation_mean']:.1f} > {ood['ood_sat_threshold']:.1f} monochrome cutoff")
        if ood.get("white_bg_ratio", 0.0) > ood.get("ood_white_threshold", 0.45):
            reasons.append(f"bright UI/document background {ood['white_bg_ratio']:.2f} > {ood['ood_white_threshold']:.2f}")
        reason_str = " and ".join(reasons) or "distribution mismatch"
        return [
            f"Out-of-Domain Guardrail triggered ({reason_str}).",
            "Expected an industrial metal surface capture (Casting, Magnetic-Tile, or Commutator domain); raw classifier output withheld from triage.",
        ]

    signals = []
    pct = round(prob * 100.0, 1)
    if decision == "REJECT":
        signals.append(
            f"Defect score {pct}% exceeds calibrated QA reject cutoff ({reject_thr * 100:.1f}%) — quarantine metal part."
        )
        signals.append(
            f"Grad-CAM peak activation focused in {_zone_label(hotspot['peak_norm'])} zone "
            f"(normalized center x={hotspot['peak_norm'][0]:.2f}, y={hotspot['peak_norm'][1]:.2f})."
        )
    elif decision == "REINSPECT":
        signals.append(
            f"Borderline anomaly score {pct}% sits between review ({reinspect_thr * 100:.1f}%) and reject ({reject_thr * 100:.1f}%) bounds — route to optical scope."
        )
        signals.append(f"Primary surface focus detected near {_zone_label(hotspot['peak_norm'])} zone.")
    else:
        signals.append(
            f"Clean surface score ({pct}% defect risk) remains cleanly below review threshold ({reinspect_thr * 100:.1f}%)."
        )
        signals.append("No concentrated surface crack hotspot above Grad-CAM threshold.")

    signals.append(
        f"In-domain check passed (Top-3 similarity {ood['ood_similarity']:.3f} >= {ood['ood_sim_threshold']:.3f}, saturation {ood['saturation_mean']:.1f})."
    )
    if gt_label is not None:
        signals.append(f"Unseen held-out test annotation: {gt_label}.")
    return signals


def inspect_image(
    pil_img: Image.Image,
    bundle: dict,
    threshold_override: float | None = None,
    sample_meta: dict | None = None,
) -> dict:
    """Run OOD domain guardrail, ONNX scoring, and PyTorch Grad-CAM localization."""
    reject_thr = float(threshold_override) if threshold_override is not None else bundle["threshold"]
    # Keep reinspect strictly below reject_thr even when caller sends threshold < 0.25
    reinspect_thr = round(
        min(bundle["reinspect_threshold"], max(0.01, reject_thr - 0.15))
        if reject_thr > 0.16
        else max(0.01, reject_thr * 0.6),
        3,
    )

    tensor = preprocess_pil(pil_img).unsqueeze(0)
    ood = check_in_domain(pil_img, tensor, bundle)

    if not ood["in_domain"]:
        orig_img = letterbox_square(pil_img, size=IMG_SIZE)
        from src.gradcam import pil_to_png_b64
        orig_b64 = pil_to_png_b64(orig_img)
        hotspot = {"peak_norm": [0.5, 0.5], "bbox_norm": [0.0, 0.0, 0.0, 0.0]}
        return {
            "model": bundle["arch"],
            "runtime": "onnxruntime",
            "in_domain": False,
            "ood": ood,
            "decision": "OUT_OF_DOMAIN",
            "is_defective": False,
            "defect_probability": None,
            "defect_pct": None,
            "reject_threshold": round(reject_thr, 3),
            "reinspect_threshold": round(reinspect_thr, 3),
            "onnx_latency_ms": 0.0,
            "gradcam_latency_ms": 0.0,
            "torch_onnx_diff": 0.0,
            "hotspot": {
                "zone": "N/A",
                "peak_norm": hotspot["peak_norm"],
                "bbox_norm": hotspot["bbox_norm"],
            },
            "signals": _build_signals(0.0, "OUT_OF_DOMAIN", reject_thr, reinspect_thr, hotspot, None, ood),
            "sample_meta": sample_meta,
            "original_image_b64": orig_b64,
            "gradcam_overlay_b64": orig_b64,
        }

    t_onnx = time.perf_counter()
    logit_onnx = bundle["onnx_session"].run(None, {"image": tensor.numpy()})[0]
    onnx_ms = round((time.perf_counter() - t_onnx) * 1000.0, 2)
    prob_onnx = float(1.0 / (1.0 + np.exp(-float(logit_onnx.reshape(-1)[0]))))

    t_cam = time.perf_counter()
    with _CAM_LOCK:
        cam = GradCAM(bundle["model"], bundle["model"].gradcam_layer)
        try:
            prob_torch, cam_01 = cam.generate(tensor)
        finally:
            cam.remove()
    gradcam_ms = round((time.perf_counter() - t_cam) * 1000.0, 2)

    if prob_onnx >= reject_thr:
        decision = "REJECT"
        is_defective = True
    elif prob_onnx >= reinspect_thr:
        decision = "REINSPECT"
        is_defective = True
    else:
        decision = "PASS"
        is_defective = False

    orig_b64, overlay_b64, hotspot = render_visuals(pil_img, cam_01, decision)
    gt_label = sample_meta.get("ground_truth_label") if sample_meta else None

    return {
        "model": bundle["arch"],
        "runtime": "onnxruntime",
        "in_domain": ood["in_domain"],
        "ood": ood,
        "decision": decision,
        "is_defective": is_defective,
        "defect_probability": round(prob_onnx, 4),
        "defect_pct": round(prob_onnx * 100.0, 1),
        "reject_threshold": round(reject_thr, 3),
        "reinspect_threshold": round(reinspect_thr, 3),
        "onnx_latency_ms": onnx_ms,
        "gradcam_latency_ms": gradcam_ms,
        "torch_onnx_diff": round(abs(prob_torch - prob_onnx), 6),
        "hotspot": {
            "zone": _zone_label(hotspot["peak_norm"]),
            "peak_norm": hotspot["peak_norm"],
            "bbox_norm": hotspot["bbox_norm"],
        },
        "signals": _build_signals(prob_onnx, decision, reject_thr, reinspect_thr, hotspot, gt_label, ood),
        "sample_meta": sample_meta,
        "original_image_b64": orig_b64,
        "gradcam_overlay_b64": overlay_b64,
    }


def batch_score_samples(items: list[dict], bundle: dict, samples_dir: Path = SAMPLES_DIR) -> dict:
    """Fast ONNX-only batch quality screening across unseen test parts, sorted highest risk first."""
    rows = []
    for meta in items:
        img_path = samples_dir / meta["filename"]
        with Image.open(img_path) as im:
            tensor = preprocess_pil(im).unsqueeze(0).numpy()
        t0 = time.perf_counter()
        logit = bundle["onnx_session"].run(None, {"image": tensor})[0]
        onnx_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        prob = float(1.0 / (1.0 + np.exp(-float(logit.reshape(-1)[0]))))

        if prob >= bundle["threshold"]:
            decision = "REJECT"
        elif prob >= bundle["reinspect_threshold"]:
            decision = "REINSPECT"
        else:
            decision = "PASS"

        rows.append(
            {
                "sample_id": meta["sample_id"],
                "part_id": meta["part_id"],
                "ground_truth": meta["ground_truth_label"],
                "defect_probability": round(prob, 4),
                "defect_pct": round(prob * 100.0, 1),
                "decision": decision,
                "onnx_latency_ms": onnx_ms,
                "defect_pixels": meta.get("defect_pixels", 0),
            }
        )

    rows.sort(key=lambda r: r["defect_probability"], reverse=True)
    return {
        "count": len(rows),
        "rejected": sum(1 for r in rows if r["decision"] == "REJECT"),
        "reinspect": sum(1 for r in rows if r["decision"] == "REINSPECT"),
        "passed": sum(1 for r in rows if r["decision"] == "PASS"),
        "avg_onnx_ms": round(sum(r["onnx_latency_ms"] for r in rows) / max(1, len(rows)), 2),
        "results": rows,
    }
