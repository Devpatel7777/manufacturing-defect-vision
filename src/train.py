import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from src.dataset import (
    IMG_H,
    IMG_W,
    DefectDataset,
    build_part_splits,
    ensure_kolektor_sdd,
    export_demo_samples,
)
from src.gradcam import GradCAM, evaluate_pointing_game
from src.models import build_model

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"


def tune_threshold_on_val(val_y: np.ndarray, val_probs: np.ndarray) -> float:
    """Select QA threshold on validation maximizing F2 (recall-weighted) or max margin."""
    pos = val_probs[val_y == 1]
    neg = val_probs[val_y == 0]
    if len(pos) > 0 and len(neg) > 0 and float(pos.min()) > float(neg.max()):
        mid = 0.5 * (float(pos.min()) + float(neg.max()))
        return round(float(np.clip(mid, 0.25, 0.75)), 3)

    best_thr, best_f2 = 0.45, -1.0
    for thr in np.linspace(0.20, 0.80, 61):
        preds = (val_probs >= thr).astype(int)
        f2 = float(fbeta_score(val_y, preds, beta=2, zero_division=0))
        if f2 > best_f2:
            best_f2 = f2
            best_thr = float(thr)
    return round(best_thr, 3)


def eval_split(model: nn.Module, loader: DataLoader, pos_weight: float = 1.0) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    ys, ps, logits_all = [], [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            probs = torch.sigmoid(logits).numpy()
            ys.extend(y.numpy().tolist())
            ps.extend(probs.tolist())
            logits_all.extend(logits.numpy().tolist())
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32))
    loss = float(crit(torch.tensor(logits_all, dtype=torch.float32), torch.tensor(ys, dtype=torch.float32)).item())
    return np.array(ys, dtype=int), np.array(ps, dtype=float), loss


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_true, preds, labels=[0, 1]).ravel()]
    fnr = round(fn / max(1, tp + fn), 4)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "threshold": round(float(threshold), 3),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y_true, preds, beta=2, zero_division=0)), 4),
        "false_negative_rate": fnr,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def train_candidate(
    arch_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    pos_weight: float,
    epochs: int,
    lr: float,
) -> tuple[nn.Module, dict, dict]:
    """Train one candidate architecture cleanly with Validation checkpoint selection."""
    t0 = time.perf_counter()
    model = build_model(arch_name, pretrained=(arch_name != "ScratchCNN"))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_ap = -1.0
    best_val_roc = -1.0
    best_val_loss = float("inf")
    best_epoch = 1
    best_state = None
    best_val_probs = None
    val_y = None

    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        vy, vp, vloss = eval_split(model, val_loader, pos_weight=pos_weight)
        val_y = vy
        vap = float(average_precision_score(vy, vp))
        vroc = float(roc_auc_score(vy, vp))
        print(
            f"  [{arch_name}] epoch {ep}/{epochs} ({time.perf_counter() - t0:.1f}s) "
            f"val_pr_auc={vap:.4f} val_roc_auc={vroc:.4f} val_loss={vloss:.4f}"
        )

        score_key = (round(vap, 4), round(vroc, 4), -round(vloss, 5))
        best_key = (round(best_val_ap, 4), round(best_val_roc, 4), -round(best_val_loss, 5))
        if best_state is None or score_key > best_key:
            best_val_ap = vap
            best_val_roc = vroc
            best_val_loss = vloss
            best_epoch = ep
            best_val_probs = vp.copy()
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    tuned_thr = tune_threshold_on_val(val_y, best_val_probs)
    val_summary = {
        "val_pr_auc": round(best_val_ap, 4),
        "val_roc_auc": round(best_val_roc, 4),
        "val_loss": round(best_val_loss, 4),
        "best_epoch": best_epoch,
        "tuned_threshold": tuned_thr,
        "train_seconds": round(time.perf_counter() - t0, 1),
        "params": int(sum(p.numel() for p in model.parameters())),
    }
    return model, val_summary, best_state


def benchmark_onnx_and_gradcam(
    winner_arch: str,
    winner_model: nn.Module,
    test_ds: DefectDataset,
    onnx_path: Path,
) -> dict:
    """Export winner to ONNX, verify probability parity, benchmark latencies, and evaluate Grad-CAM."""
    winner_model.eval()
    dummy = torch.randn(1, 3, IMG_H, IMG_W, dtype=torch.float32)
    torch.onnx.export(
        winner_model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["defect_logit"],
        dynamic_axes={"image": {0: "batch"}, "defect_logit": {0: "batch"}},
        dynamo=False,
    )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    # Warmup passes
    for _ in range(3):
        with torch.no_grad():
            _ = winner_model(dummy)
        sess.run(None, {"image": dummy.numpy()})

    torch_times, onnx_times, diffs = [], [], []
    cam = GradCAM(winner_model, winner_model.gradcam_layer)
    exact_hits, tol_hits, region_ious = [], [], []

    try:
        for i in range(len(test_ds)):
            x_single = test_ds[i][0].unsqueeze(0)
            np_single = x_single.numpy()

            t0 = time.perf_counter()
            with torch.no_grad():
                p_torch = float(torch.sigmoid(winner_model(x_single)).item())
            torch_times.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            logit_onnx = sess.run(None, {"image": np_single})[0]
            p_onnx = float(1.0 / (1.0 + np.exp(-logit_onnx.reshape(-1)[0])))
            onnx_times.append((time.perf_counter() - t1) * 1000.0)

            diffs.append(abs(p_torch - p_onnx))

            rec = test_ds.records[i]
            if rec.label == 1 and rec.mask_path and rec.mask_path.exists():
                _, cam_01 = cam.generate(x_single)
                mask_bool = np.array(Image.open(rec.mask_path)) > 0
                pg = evaluate_pointing_game(cam_01, mask_bool, tolerance_px=16)
                exact_hits.append(int(pg["exact_hit"]))
                tol_hits.append(int(pg["tolerance_hit"]))
                region_ious.append(pg["region_iou"])
    finally:
        cam.remove()

    pt_med = float(np.median(torch_times))
    ox_med = float(np.median(onnx_times))
    return {
        "onnx_model_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "max_prob_parity_diff": round(float(max(diffs)), 6),
        "mean_prob_parity_diff": round(float(np.mean(diffs)), 6),
        "pytorch_median_ms": round(pt_med, 2),
        "onnx_median_ms": round(ox_med, 2),
        "onnx_speedup_x": round(pt_med / max(ox_med, 1e-6), 2),
        "gradcam_eval": {
            "defective_test_cases": len(exact_hits),
            "exact_pointing_game_pct": round(100.0 * sum(exact_hits) / max(1, len(exact_hits)), 1),
            "tolerance_16px_pointing_game_pct": round(100.0 * sum(tol_hits) / max(1, len(tol_hits)), 1),
            "mean_region_iou": round(float(np.mean(region_ious)) if region_ious else 0.0, 4),
        },
    }


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_dir = ensure_kolektor_sdd()
    splits = build_part_splits(raw_dir)
    export_demo_samples(splits["test"], n_defective=5, n_clean=5)

    train_ds = DefectDataset(splits["train"], augment=True)
    val_ds = DefectDataset(splits["val"], augment=False)
    test_ds = DefectDataset(splits["test"], augment=False)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    n_pos = sum(r.label for r in splits["train"])
    n_neg = len(splits["train"]) - n_pos
    pos_weight = n_neg / max(1, n_pos)

    configs = [
        ("ScratchCNN", 4, 7e-4),
        ("MobileNetV3-Small", 6, 4e-4),
        ("ResNet18", 6, 2e-4),
    ]

    trained = {}
    results = []
    for arch, eps, lr in configs:
        print(f"\n=== Training {arch} (epochs={eps}, lr={lr}, pos_weight={pos_weight:.2f}) ===")
        model, val_info, state = train_candidate(arch, train_loader, val_loader, pos_weight, eps, lr)
        ty, tp, _ = eval_split(model, test_loader, pos_weight=pos_weight)
        test_metrics = compute_binary_metrics(ty, tp, val_info["tuned_threshold"])
        row = {"model": arch, **val_info, **test_metrics}
        results.append(row)
        trained[arch] = (model, state, row)

    # Select winner strictly on Validation PR-AUC, then ROC-AUC, then lowest Val BCE loss
    results.sort(key=lambda r: (r["val_pr_auc"], r["val_roc_auc"], -r["val_loss"]), reverse=True)
    winner_arch = results[0]["model"]
    winner_model, winner_state, winner_row = trained[winner_arch]

    pt_path = ARTIFACTS_DIR / "defect_model.pt"
    onnx_path = ARTIFACTS_DIR / "defect_model.onnx"
    torch.save(
        {
            "arch": winner_arch,
            "img_h": IMG_H,
            "img_w": IMG_W,
            "threshold": winner_row["tuned_threshold"],
            "reinspect_threshold": round(max(0.15, winner_row["tuned_threshold"] - 0.18), 3),
            "state_dict": winner_state,
        },
        pt_path,
    )

    runtime_bench = benchmark_onnx_and_gradcam(winner_arch, winner_model, test_ds, onnx_path)

    report = {
        "dataset": "KolektorSDD (ViCoS Lab, 50 Electrical Commutators, 399 Surfaces)",
        "split_policy": "Commutator-ID Grouped 60/20/20 (Zero part or camera-angle leakage)",
        "image_input_shape": [IMG_H, IMG_W],
        "counts": {
            "total": sum(len(v) for v in splits.values()),
            "total_defects": sum(sum(r.label for r in v) for v in splits.values()),
            "train": len(splits["train"]),
            "train_defects": n_pos,
            "val": len(splits["val"]),
            "val_defects": sum(r.label for r in splits["val"]),
            "test": len(splits["test"]),
            "test_defects": sum(r.label for r in splits["test"]),
        },
        "selected_model": winner_arch,
        "selected_threshold": winner_row["tuned_threshold"],
        "reinspect_threshold": round(max(0.15, winner_row["tuned_threshold"] - 0.18), 3),
        "runtime_benchmark": runtime_bench,
        "results": results,
    }

    metrics_path = ARTIFACTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Export kNN OOD reference embeddings for uploaded image domain validation
    embs = []
    winner_model.eval()
    for r in splits["train"]:
        with Image.open(r.image_path) as im:
            from src.dataset import preprocess_pil
            x_ref = preprocess_pil(im).unsqueeze(0)
        embs.append(winner_model.encode(x_ref)[0].numpy())
    np.savez_compressed(
        ARTIFACTS_DIR / "ood_index.npz",
        embeddings=np.stack(embs).astype(np.float16),
        sim_threshold=np.array([0.845], dtype=np.float32),
        sat_threshold=np.array([35.0], dtype=np.float32),
    )

    print("\n=== FINAL BENCHMARK REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
