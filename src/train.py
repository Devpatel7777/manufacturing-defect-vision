import json
import time
from collections import Counter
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
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.dataset import (
    IMG_SIZE,
    DefectDataset,
    SampleRecord,
    build_multidomain_splits,
    ensure_all_datasets,
    export_demo_samples,
    preprocess_pil,
)
from src.gradcam import GradCAM, evaluate_pointing_game
from src.models import build_model

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"


def build_balanced_sampler(records: list[SampleRecord], samples_per_epoch: int = 960) -> WeightedRandomSampler:
    """Balance both the 3 industrial domains and defect/clean classes per epoch."""
    bucket_counts = Counter((r.domain, r.label) for r in records)
    weights = torch.tensor(
        [1.0 / max(1, bucket_counts[(r.domain, r.label)]) for r in records],
        dtype=torch.double,
    )
    return WeightedRandomSampler(weights=weights, num_samples=samples_per_epoch, replacement=True)


def tune_threshold_on_val(val_y: np.ndarray, val_probs: np.ndarray) -> float:
    """Select QA threshold on validation maximizing F1.5 (high defect recall with crisp precision)."""
    best_thr, best_f = 0.50, -1.0
    for thr in np.linspace(0.40, 0.75, 36):
        preds = (val_probs >= thr).astype(int)
        f = float(fbeta_score(val_y, preds, beta=1.5, zero_division=0))
        if f > best_f:
            best_f = f
            best_thr = float(thr)
    return round(best_thr, 3)


def eval_split(model: nn.Module, loader: DataLoader, pos_weight: float = 1.4) -> tuple[np.ndarray, np.ndarray, float]:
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


def compute_domain_breakdown(records: list[SampleRecord], y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    out = {}
    for dom in ["KolektorSDD", "MagneticTile", "MetalCasting"]:
        mask = np.array([r.domain == dom for r in records])
        if mask.any():
            out[dom] = compute_binary_metrics(y_true[mask], probs[mask], threshold)
    return out


def train_candidate(
    arch_name: str,
    train_records: list[SampleRecord],
    train_ds: DefectDataset,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    samples_per_epoch: int = 960,
    pos_weight: float = 1.4,
) -> tuple[nn.Module, dict, dict]:
    t0 = time.perf_counter()
    model = build_model(arch_name, pretrained=(arch_name != "ScratchCNN"))

    # Keep early low-level edge layers intact for fast CPU transfer fine-tuning
    if arch_name == "ResNet18":
        for p in model.features[:5].parameters():  # conv1, bn1, layer1
            p.requires_grad = False
    elif arch_name == "MobileNetV3-Small":
        for p in model.features[:4].parameters():
            p.requires_grad = False

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_ap, best_val_roc, best_val_loss, best_epoch = -1.0, -1.0, float("inf"), 1
    best_state, best_val_probs, val_y = None, None, None

    for ep in range(1, epochs + 1):
        sampler = build_balanced_sampler(train_records, samples_per_epoch=samples_per_epoch)
        train_loader = DataLoader(train_ds, batch_size=24, sampler=sampler)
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
            best_val_ap, best_val_roc, best_val_loss, best_epoch = vap, vroc, vloss, ep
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


def benchmark_onnx_and_gradcam(winner_model: nn.Module, test_ds: DefectDataset, onnx_path: Path) -> dict:
    winner_model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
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
    for _ in range(3):
        with torch.no_grad():
            _ = winner_model(dummy)
        sess.run(None, {"image": dummy.numpy()})

    torch_times, onnx_times, diffs = [], [], []
    cam = GradCAM(winner_model, winner_model.gradcam_layer)
    exact_hits, tol_hits, region_ious = [], [], []

    try:
        # Measure ONNX/PyTorch parity on up to 120 stratified test captures & Grad-CAM on all test pixel masks
        rng = np.random.default_rng(42)
        speed_idx = set(rng.choice(len(test_ds), size=min(120, len(test_ds)), replace=False).tolist())
        for i, rec in enumerate(test_ds.records):
            needs_cam = bool(rec.label == 1 and rec.mask_path and rec.mask_path.exists())
            if (i not in speed_idx) and (not needs_cam):
                continue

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

            if needs_cam:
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
        "parity_checked_images": len(diffs),
        "max_prob_parity_diff": round(float(max(diffs)), 6),
        "mean_prob_parity_diff": round(float(np.mean(diffs)), 6),
        "pytorch_median_ms": round(pt_med, 2),
        "onnx_median_ms": round(ox_med, 2),
        "onnx_speedup_x": round(pt_med / max(ox_med, 1e-6), 2),
        "gradcam_eval": {
            "masked_test_cases": len(exact_hits),
            "exact_pointing_game_pct": round(100.0 * sum(exact_hits) / max(1, len(exact_hits)), 1),
            "tolerance_16px_pointing_game_pct": round(100.0 * sum(tol_hits) / max(1, len(tol_hits)), 1),
            "mean_region_iou": round(float(np.mean(region_ious)) if region_ious else 0.0, 4),
        },
    }


def build_multidomain_ood_index(
    winner_model: nn.Module,
    train_records: list[SampleRecord],
    val_records: list[SampleRecord],
    out_path: Path,
) -> dict:
    """Build balanced kNN reference index from all 3 domains and measure Validation similarity bounds."""
    rng = np.random.default_rng(42)
    ref_records: list[SampleRecord] = []
    for dom in ["KolektorSDD", "MagneticTile", "MetalCasting"]:
        dom_recs = [r for r in train_records if r.domain == dom]
        if len(dom_recs) > 220:
            picks = rng.choice(len(dom_recs), size=220, replace=False)
            ref_records.extend(dom_recs[i] for i in picks)
        else:
            ref_records.extend(dom_recs)

    winner_model.eval()
    ref_embs = []
    for r in ref_records:
        with Image.open(r.image_path) as im:
            x = preprocess_pil(im).unsqueeze(0)
        ref_embs.append(winner_model.encode(x)[0].numpy())
    mat = np.stack(ref_embs).astype(np.float32)

    val_sims, val_sats = [], []
    for r in val_records:
        with Image.open(r.image_path) as im:
            val_sats.append(float(np.array(im.convert("HSV"))[..., 1].mean()))
            x = preprocess_pil(im).unsqueeze(0)
        emb = winner_model.encode(x)[0].numpy()
        val_sims.append(float(np.sort(mat @ emb)[-3:].mean()))

    val_p1 = float(np.percentile(val_sims, 1))
    val_min = float(min(val_sims))
    # Leave small headroom below Validation 1st percentile so genuine metal surfaces are never rejected
    sim_cutoff = round(max(0.76, min(val_min - 0.02, val_p1 - 0.03)), 3)
    sat_cutoff = round(max(38.0, float(np.percentile(val_sats, 99)) + 15.0), 1)

    np.savez_compressed(
        out_path,
        embeddings=mat.astype(np.float16),
        sim_threshold=np.array([sim_cutoff], dtype=np.float32),
        sat_threshold=np.array([sat_cutoff], dtype=np.float32),
        white_threshold=np.array([0.45], dtype=np.float32),
    )
    return {
        "reference_count": len(ref_records),
        "val_min_similarity": round(val_min, 4),
        "val_p5_similarity": round(float(np.percentile(val_sims, 5)), 4),
        "val_max_saturation": round(float(max(val_sats)), 1),
        "calibrated_sim_threshold": sim_cutoff,
        "calibrated_sat_threshold": sat_cutoff,
        "ood_index_kb": round(out_path.stat().st_size / 1024.0, 1),
    }


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_dirs = ensure_all_datasets()
    splits = build_multidomain_splits(raw_dirs)
    export_demo_samples(splits["test"])

    train_ds = DefectDataset(splits["train"], augment=True)
    val_ds = DefectDataset(splits["val"], augment=False)
    test_ds = DefectDataset(splits["test"], augment=False)

    val_loader = DataLoader(val_ds, batch_size=24, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=24, shuffle=False)

    configs = [
        ("ScratchCNN", 4, 8e-4),
        ("MobileNetV3-Small", 5, 4e-4),
        ("ResNet18", 5, 3e-4),
    ]

    trained = {}
    results = []
    for arch, eps, lr in configs:
        print(f"\n=== Training {arch} (epochs={eps}, lr={lr}, img={IMG_SIZE}x{IMG_SIZE}) ===")
        model, val_info, state = train_candidate(
            arch,
            splits["train"],
            train_ds,
            val_loader,
            epochs=eps,
            lr=lr,
            samples_per_epoch=960,
            pos_weight=1.4,
        )
        ty, tp, _ = eval_split(model, test_loader, pos_weight=1.4)
        test_metrics = compute_binary_metrics(ty, tp, val_info["tuned_threshold"])
        dom_breakdown = compute_domain_breakdown(splits["test"], ty, tp, val_info["tuned_threshold"])
        row = {"model": arch, **val_info, **test_metrics, "domain_breakdown": dom_breakdown}
        results.append(row)
        trained[arch] = (model, state, row)

    results.sort(key=lambda r: (r["val_pr_auc"], r["val_roc_auc"], -r["val_loss"]), reverse=True)
    winner_arch = results[0]["model"]
    winner_model, winner_state, winner_row = trained[winner_arch]

    pt_path = ARTIFACTS_DIR / "defect_model.pt"
    onnx_path = ARTIFACTS_DIR / "defect_model.onnx"
    torch.save(
        {
            "arch": winner_arch,
            "img_size": IMG_SIZE,
            "threshold": winner_row["tuned_threshold"],
            "reinspect_threshold": round(max(0.22, winner_row["tuned_threshold"] - 0.14), 3),
            "state_dict": winner_state,
        },
        pt_path,
    )

    runtime_bench = benchmark_onnx_and_gradcam(winner_model, test_ds, onnx_path)
    ood_stats = build_multidomain_ood_index(winner_model, splits["train"], splits["val"], ARTIFACTS_DIR / "ood_index.npz")

    counts = {
        sp: {
            "total": len(recs),
            "defects": sum(r.label for r in recs),
            "by_domain": dict(Counter(r.domain for r in recs)),
        }
        for sp, recs in splits.items()
    }
    report = {
        "dataset": "Multi-Domain Industrial Metal Inspection (KolektorSDD + Magnetic-Tile + Metal Casting)",
        "split_policy": "Leak-Free Grouped/Official Splits (Kolektor Part-ID + MagTile 224-Tile Burst Group + Casting Official Test)",
        "image_input_shape": [IMG_SIZE, IMG_SIZE],
        "counts": {
            "total": sum(len(v) for v in splits.values()),
            "total_defects": sum(sum(r.label for r in v) for v in splits.values()),
            "train": len(splits["train"]),
            "train_defects": sum(r.label for r in splits["train"]),
            "val": len(splits["val"]),
            "val_defects": sum(r.label for r in splits["val"]),
            "test": len(splits["test"]),
            "test_defects": sum(r.label for r in splits["test"]),
            "breakdown": counts,
        },
        "selected_model": winner_arch,
        "selected_threshold": winner_row["tuned_threshold"],
        "reinspect_threshold": round(max(0.22, winner_row["tuned_threshold"] - 0.14), 3),
        "runtime_benchmark": runtime_bench,
        "ood_benchmark": ood_stats,
        "results": results,
    }

    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== FINAL MULTI-DOMAIN BENCHMARK REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
