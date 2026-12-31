import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from src.dataset import IMG_H, IMG_W, SAMPLES_DIR, preprocess_pil
from src.gradcam import GradCAM, render_visuals
from src.models import build_model

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"


def load_bundle() -> tuple[dict, dict, list[dict]]:
    """Load trained PyTorch weights (for Grad-CAM), ONNX Runtime session, metrics, and test manifest."""
    ckpt = torch.load(ARTIFACTS_DIR / "defect_model.pt", map_location="cpu", weights_only=True)
    model = build_model(ckpt["arch"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    onnx_path = ARTIFACTS_DIR / "defect_model.onnx"
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    # Warm up PyTorch & ONNX threadpools once at startup
    dummy = torch.zeros(1, 3, IMG_H, IMG_W, dtype=torch.float32)
    with torch.no_grad():
        _ = model(dummy)
    sess.run(None, {"image": dummy.numpy()})

    metrics = json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((SAMPLES_DIR / "manifest.json").read_text(encoding="utf-8"))
    bundle = {
        "arch": ckpt["arch"],
        "model": model,
        "onnx_session": sess,
        "threshold": float(ckpt["threshold"]),
        "reinspect_threshold": float(ckpt["reinspect_threshold"]),
        "onnx_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
    }
    return bundle, metrics, manifest


def _zone_label(peak_norm: list[float]) -> str:
    px, py = peak_norm
    horiz = "Left" if px < 0.33 else ("Right" if px > 0.67 else "Center")
    vert = "Upper" if py < 0.33 else ("Lower" if py > 0.67 else "Middle")
    return f"{vert}-{horiz}"


def _build_signals(prob: float, decision: str, reject_thr: float, reinspect_thr: float, hotspot: dict, gt_label: str | None) -> list[str]:
    signals = []
    pct = round(prob * 100.0, 1)
    if decision == "REJECT":
        signals.append(
            f"Defect score {pct}% exceeds calibrated QA reject cutoff ({reject_thr * 100:.1f}%) — quarantine commutator part."
        )
        signals.append(
            f"Grad-CAM peak activation focused in {_zone_label(hotspot['peak_norm'])} zone "
            f"(normalized center x={hotspot['peak_norm'][0]:.2f}, y={hotspot['peak_norm'][1]:.2f})."
        )
    elif decision == "REINSPECT":
        signals.append(
            f"Borderline anomaly score {pct}% sits between review ({reinspect_thr * 100:.1f}%) and reject ({reject_thr * 100:.1f}%) bounds — route to optical scope."
        )
        signals.append(
            f"Primary surface focus detected near {_zone_label(hotspot['peak_norm'])} zone."
        )
    else:
        signals.append(
            f"Clean surface score ({pct}% defect risk) remains cleanly below review threshold ({reinspect_thr * 100:.1f}%)."
        )
        signals.append("No concentrated surface crack hotspot above Grad-CAM threshold.")

    if gt_label is not None:
        signals.append(f"Unseen held-out test annotation: {gt_label}.")
    return signals


def inspect_image(
    pil_img: Image.Image,
    bundle: dict,
    threshold_override: float | None = None,
    sample_meta: dict | None = None,
) -> dict:
    """Run ONNX fast risk scoring + PyTorch Grad-CAM localization on one industrial surface image."""
    reject_thr = float(threshold_override) if threshold_override is not None else bundle["threshold"]
    reinspect_thr = round(max(0.10, min(reject_thr - 0.15, bundle["reinspect_threshold"])), 3)

    tensor = preprocess_pil(pil_img).unsqueeze(0)  # (1, 3, H, W)
    t_onnx = time.perf_counter()
    logit_onnx = bundle["onnx_session"].run(None, {"image": tensor.numpy()})[0]
    onnx_ms = round((time.perf_counter() - t_onnx) * 1000.0, 2)
    prob_onnx = float(1.0 / (1.0 + np.exp(-float(logit_onnx.reshape(-1)[0]))))

    t_cam = time.perf_counter()
    cam = GradCAM(bundle["model"], bundle["model"].gradcam_layer)
    try:
        prob_torch, cam_01 = cam.generate(tensor)
    finally:
        cam.remove()
    gradcam_ms = round((time.perf_counter() - t_cam) * 1000.0, 2)

    if prob_onnx >= reject_thr:
        decision = "REJECT"
    elif prob_onnx >= reinspect_thr:
        decision = "REINSPECT"
    else:
        decision = "PASS"

    orig_b64, overlay_b64, hotspot = render_visuals(pil_img, cam_01, decision)
    gt_label = sample_meta.get("ground_truth_label") if sample_meta else None

    return {
        "model": bundle["arch"],
        "runtime": "onnxruntime",
        "decision": decision,
        "is_defective": prob_onnx >= reinspect_thr,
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
        "signals": _build_signals(prob_onnx, decision, reject_thr, reinspect_thr, hotspot, gt_label),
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
