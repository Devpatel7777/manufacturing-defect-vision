import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "data_cache" / "ksdd"
SAMPLES_DIR = BASE_DIR / "data" / "samples"
KSDD_URL = "https://data.vicos.si/datasets/KSDD/KolektorSDD.zip"

IMG_H = 512
IMG_W = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class SampleRecord:
    sample_id: str
    part_id: str
    split: str
    image_path: Path
    mask_path: Path | None
    label: int
    defect_pixels: int
    bbox_norm: list[float] | None


def ensure_kolektor_sdd(cache_dir: Path = CACHE_DIR) -> Path:
    """Download and extract official KolektorSDD academic archive if missing."""
    raw_dir = cache_dir / "raw"
    if (raw_dir / "kos01").exists():
        return raw_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "KolektorSDD.zip"
    if not zip_path.exists():
        urllib.request.urlretrieve(KSDD_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)
    return raw_dir


def extract_mask_stats(mask_path: Path | None) -> tuple[int, int, list[float] | None]:
    """Read ground-truth pixel defect mask to extract binary label, area, and normalized box."""
    if mask_path is None or not mask_path.exists():
        return 0, 0, None
    arr = np.array(Image.open(mask_path))
    ys, xs = np.where(arr > 0)
    if len(xs) == 0:
        return 0, 0, None
    h, w = arr.shape[:2]
    bbox = [
        round(float(xs.min() / w), 4),
        round(float(ys.min() / h), 4),
        round(float(xs.max() / w), 4),
        round(float(ys.max() / h), 4),
    ]
    return 1, int(len(xs)), bbox


def build_part_splits(raw_dir: Path) -> dict[str, list[SampleRecord]]:
    """Deterministic 60/20/20 group split by physical commutator ID (kos01..kos50)."""
    parts = sorted(p for p in raw_dir.iterdir() if p.is_dir() and p.name.startswith("kos"))
    if len(parts) < 50:
        raise RuntimeError(f"Expected 50 KolektorSDD commutator folders under {raw_dir}, found {len(parts)}")

    splits: dict[str, list[SampleRecord]] = {"train": [], "val": [], "test": []}
    for idx, part_dir in enumerate(parts):
        split = "train" if idx < 30 else ("val" if idx < 40 else "test")
        for img_path in sorted(part_dir.glob("*.jpg")):
            mask_path = img_path.with_name(f"{img_path.stem}_label.bmp")
            lbl, area, bbox = extract_mask_stats(mask_path)
            sid = f"{part_dir.name}_{img_path.stem}"
            splits[split].append(
                SampleRecord(
                    sample_id=sid,
                    part_id=part_dir.name,
                    split=split,
                    image_path=img_path,
                    mask_path=mask_path if mask_path.exists() else None,
                    label=lbl,
                    defect_pixels=area,
                    bbox_norm=bbox,
                )
            )
    return splits


def export_demo_samples(
    test_records: list[SampleRecord],
    samples_dir: Path = SAMPLES_DIR,
    n_defective: int = 5,
    n_clean: int = 5,
) -> Path:
    """Copy a compact set of unseen test commutators into data/samples for offline CI & live demo."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    for old in samples_dir.glob("*"):
        if old.is_file():
            old.unlink()

    defective = [r for r in test_records if r.label == 1]
    clean = [r for r in test_records if r.label == 0]
    # Pick diverse defect sizes (smallest hairline to largest crack) and clean samples across parts
    defective_sorted = sorted(defective, key=lambda r: r.defect_pixels)
    if len(defective_sorted) > n_defective:
        pick_idx = np.linspace(0, len(defective_sorted) - 1, n_defective, dtype=int)
        chosen_def = [defective_sorted[i] for i in pick_idx]
    else:
        chosen_def = defective_sorted[:n_defective]

    step_ok = max(1, len(clean) // max(1, n_clean))
    chosen_ok = clean[::step_ok][:n_clean]

    manifest = []
    for rec in chosen_def + chosen_ok:
        dst_img = samples_dir / f"{rec.sample_id}.jpg"
        shutil.copy2(rec.image_path, dst_img)
        mask_name = None
        if rec.mask_path and rec.mask_path.exists() and rec.label == 1:
            mask_name = f"{rec.sample_id}_mask.bmp"
            shutil.copy2(rec.mask_path, samples_dir / mask_name)
        manifest.append(
            {
                "sample_id": rec.sample_id,
                "part_id": rec.part_id,
                "split": rec.split,
                "filename": dst_img.name,
                "mask_filename": mask_name,
                "ground_truth_label": "DEFECTIVE" if rec.label == 1 else "OK",
                "is_defective": bool(rec.label == 1),
                "defect_pixels": rec.defect_pixels,
                "bbox_norm": rec.bbox_norm,
            }
        )

    manifest_path = samples_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def preprocess_pil(img: Image.Image) -> torch.Tensor:
    """Resize preserving Kolektor strip geometry (W=224, H=512) and normalize for CNN/ONNX."""
    rgb = img.convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
    tensor = TF.to_tensor(rgb)
    return TF.normalize(tensor, list(IMAGENET_MEAN), list(IMAGENET_STD))


class DefectDataset(Dataset):
    """In-memory PyTorch dataset for preprocessed strip classification."""

    def __init__(self, records: list[SampleRecord], augment: bool = False):
        self.records = records
        self.augment = augment
        self.images = [
            Image.open(r.image_path).convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
            for r in records
        ]
        self.labels = [float(r.label) for r in records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, float]:
        im = self.images[idx]
        if self.augment:
            if np.random.rand() < 0.5:
                im = TF.hflip(im)
            if np.random.rand() < 0.5:
                im = TF.vflip(im)
            if np.random.rand() < 0.5:
                im = TF.adjust_brightness(im, float(np.random.uniform(0.85, 1.15)))
                im = TF.adjust_contrast(im, float(np.random.uniform(0.85, 1.15)))
        t = TF.normalize(TF.to_tensor(im), list(IMAGENET_MEAN), list(IMAGENET_STD))
        return t, self.labels[idx]
