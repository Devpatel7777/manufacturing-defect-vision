import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "data_cache"
SAMPLES_DIR = BASE_DIR / "data" / "samples"

DATASET_URLS = {
    "ksdd": "https://data.vicos.si/datasets/KSDD/KolektorSDD.zip",
    "mag_tile": "https://github.com/abin24/Magnetic-tile-defect-datasets./archive/refs/heads/master.zip",
    "casting": "https://github.com/Mahdi-Kriaa/Casting_Defect_Detection/archive/refs/heads/master.zip",
}

IMG_SIZE = 320
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class SampleRecord:
    sample_id: str
    domain: str
    subtype: str
    part_id: str
    split: str
    image_path: Path
    mask_path: Path | None
    label: int
    defect_pixels: int
    bbox_norm: list[float] | None


def _ensure_zip_extracted(name: str, marker_glob: str, cache_dir: Path = CACHE_DIR) -> Path:
    ds_dir = cache_dir / name
    raw_dir = ds_dir / "raw"
    if raw_dir.exists() and any(raw_dir.rglob(marker_glob)):
        return raw_dir
    ds_dir.mkdir(parents=True, exist_ok=True)
    zip_path = ds_dir / f"{name}.zip"
    if not zip_path.exists():
        # Reuse old zip filename for KolektorSDD if already downloaded
        alt_zip = ds_dir / "KolektorSDD.zip"
        if name == "ksdd" and alt_zip.exists():
            zip_path = alt_zip
        else:
            urllib.request.urlretrieve(DATASET_URLS[name], zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)
    return raw_dir


def ensure_all_datasets(cache_dir: Path = CACHE_DIR) -> dict[str, Path]:
    """Download and cache all 3 real industrial defect datasets if missing."""
    return {
        "ksdd": _ensure_zip_extracted("ksdd", "*.jpg", cache_dir),
        "mag_tile": _ensure_zip_extracted("mag_tile", "*.jpg", cache_dir),
        "casting": _ensure_zip_extracted("casting", "*.jpeg", cache_dir),
    }


def extract_mask_stats(mask_path: Path | None) -> tuple[int, int, list[float] | None]:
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


def _stratified_70_15_15(items: list, rng: np.random.Generator) -> tuple[list, list, list]:
    idx = np.arange(len(items))
    rng.shuffle(idx)
    n_train = max(1, int(round(0.70 * len(items))))
    n_val = max(1, int(round(0.15 * len(items))))
    tr = [items[i] for i in idx[:n_train]]
    va = [items[i] for i in idx[n_train : n_train + n_val]]
    te = [items[i] for i in idx[n_train + n_val :]]
    return tr, va, te


def build_multidomain_splits(raw_dirs: dict[str, Path] | None = None, seed: int = 42) -> dict[str, list[SampleRecord]]:
    """Build deterministic leak-free Train / Val / Test splits across KolektorSDD, Magnetic-Tile & Casting."""
    if raw_dirs is None:
        raw_dirs = ensure_all_datasets()
    rng = np.random.default_rng(seed)
    splits: dict[str, list[SampleRecord]] = {"train": [], "val": [], "test": []}

    # 1. KolektorSDD (Commutator-ID grouped 60/20/20 split — zero same-part leakage)
    ksdd_parts = sorted(p for p in raw_dirs["ksdd"].rglob("kos*") if p.is_dir())
    for idx, part_dir in enumerate(ksdd_parts):
        sp = "train" if idx < 30 else ("val" if idx < 40 else "test")
        for img_path in sorted(part_dir.glob("*.jpg")):
            mask_path = img_path.with_name(f"{img_path.stem}_label.bmp")
            lbl, area, bbox = extract_mask_stats(mask_path)
            splits[sp].append(
                SampleRecord(
                    sample_id=f"ksdd_{part_dir.name}_{img_path.stem}",
                    domain="KolektorSDD",
                    subtype="Surface Crack" if lbl == 1 else "Clean Commutator",
                    part_id=part_dir.name,
                    split=sp,
                    image_path=img_path,
                    mask_path=mask_path if mask_path.exists() else None,
                    label=lbl,
                    defect_pixels=area,
                    bbox_norm=bbox,
                )
            )

    # 2. Magnetic-Tile Defects (5 defect classes vs MT_Free, leak-free grouped by 224 physical tile bursts)
    mt_root = next(p for p in raw_dirs["mag_tile"].iterdir() if p.is_dir())
    mt_classes = {
        "MT_Crack": ("Crack", 1),
        "MT_Break": ("Break", 1),
        "MT_Blowhole": ("Blowhole", 1),
        "MT_Fray": ("Fray", 1),
        "MT_Uneven": ("Uneven", 1),
        "MT_Free": ("Clean Tile", 0),
    }
    mt_items: list[tuple[int, int, str, str, int, Path, str]] = []
    for cls_dir_name, (subtype, lbl) in mt_classes.items():
        imgs_dir = mt_root / cls_dir_name / "Imgs"
        jpgs = sorted(
            imgs_dir.glob("*.jpg"),
            key=lambda p: (int(p.stem.split("_num_")[-1]), int(p.stem.split("_")[0].replace("exp", "")), p.stem),
        )
        gid, prev_n, prev_e = 0, None, None
        for img_path in jpgs:
            e = int(img_path.stem.split("_")[0].replace("exp", ""))
            n = int(img_path.stem.split("_num_")[-1])
            if prev_n is not None and (e <= prev_e or (n - prev_n) > 450):
                gid += 1
            mt_items.append((n, e, cls_dir_name, subtype, lbl, img_path, f"{cls_dir_name}_{gid}"))
            prev_n, prev_e = n, e

    # Merge any cross-class exposures of the same physical specimen (|num diff| <= 120) via Union-Find
    parent = {it[6]: it[6] for it in mt_items}

    def _find(gid_key: str) -> str:
        while parent[gid_key] != gid_key:
            parent[gid_key] = parent[parent[gid_key]]
            gid_key = parent[gid_key]
        return gid_key

    sorted_num = sorted(mt_items, key=lambda x: (x[0], x[1]))
    for idx in range(1, len(sorted_num)):
        n0, _, c0, _, _, _, g0 = sorted_num[idx - 1]
        n1, _, c1, _, _, _, g1 = sorted_num[idx]
        if c0 != c1 and (n1 - n0) <= 120:
            ra, rb = _find(g0), _find(g1)
            if ra != rb:
                parent[rb] = ra

    mt_groups: dict[str, list[tuple[int, int, str, str, int, Path, str]]] = {}
    for it in mt_items:
        mt_groups.setdefault(_find(it[6]), []).append(it)

    def_groups = [g for g in sorted(mt_groups) if any(x[4] == 1 for x in mt_groups[g])]
    free_groups = [g for g in sorted(mt_groups) if all(x[4] == 0 for x in mt_groups[g])]
    tr_d, va_d, te_d = _stratified_70_15_15(def_groups, rng)
    tr_f, va_f, te_f = _stratified_70_15_15(free_groups, rng)
    for sp, grp_keys in [("train", tr_d + tr_f), ("val", va_d + va_f), ("test", te_d + te_f)]:
        for gkey in grp_keys:
            for _, _, cls_dir_name, subtype, lbl, img_path, _ in mt_groups[gkey]:
                mask_p = img_path.with_suffix(".png")
                _, area, bbox = extract_mask_stats(mask_p) if lbl == 1 and mask_p.exists() else (0, 0, None)
                splits[sp].append(
                    SampleRecord(
                        sample_id=f"mt_{cls_dir_name.replace('MT_', '').lower()}_{img_path.stem[:14]}",
                        domain="MagneticTile",
                        subtype=subtype,
                        part_id=gkey,
                        split=sp,
                        image_path=img_path,
                        mask_path=mask_p if (lbl == 1 and mask_p.exists()) else None,
                        label=lbl,
                        defect_pixels=area,
                        bbox_norm=bbox,
                    )
                )

    # 3. Metal Casting Defects (official test_data held out untouched; train_data split 82/18 Train/Val)
    cast_root = next(p for p in raw_dirs["casting"].rglob("train_data")).parent
    for cls_name, subtype, lbl in [("def_front", "Casting Defect", 1), ("ok_front", "Clean Casting", 0)]:
        tr_all = sorted((cast_root / "train_data" / cls_name).glob("*.jpeg"))
        idx = np.arange(len(tr_all))
        rng.shuffle(idx)
        cut = int(round(0.82 * len(tr_all)))
        groups = [
            ("train", [tr_all[i] for i in idx[:cut]]),
            ("val", [tr_all[i] for i in idx[cut:]]),
            ("test", sorted((cast_root / "test_data" / cls_name).glob("*.jpeg"))),
        ]
        for sp, files in groups:
            for img_path in files:
                splits[sp].append(
                    SampleRecord(
                        sample_id=f"cast_{img_path.stem[:18]}",
                        domain="MetalCasting",
                        subtype=subtype,
                        part_id=img_path.stem[:14],
                        split=sp,
                        image_path=img_path,
                        mask_path=None,
                        label=lbl,
                        defect_pixels=0,
                        bbox_norm=None,
                    )
                )

    return splits


def export_demo_samples(test_records: list[SampleRecord], samples_dir: Path = SAMPLES_DIR) -> Path:
    """Save 12 diverse unseen test surfaces across all 3 industrial domains for offline CI & UI."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    for old in samples_dir.glob("*"):
        if old.is_file():
            old.unlink()

    chosen: list[SampleRecord] = []
    for dom in ["MetalCasting", "MagneticTile", "KolektorSDD"]:
        dom_recs = [r for r in test_records if r.domain == dom]
        defs = sorted((r for r in dom_recs if r.label == 1), key=lambda r: r.defect_pixels, reverse=True)
        oks = [r for r in dom_recs if r.label == 0]
        if dom == "MagneticTile":
            # Prefer visible crack & blowhole defects first
            cracks = [r for r in defs if r.subtype in {"Crack", "Break"}]
            chosen.extend((cracks + defs)[:2])
        else:
            chosen.extend(defs[:2])
        chosen.extend(oks[:2])

    manifest = []
    for rec in chosen:
        ext = rec.image_path.suffix.lower()
        dst_img = samples_dir / f"{rec.sample_id}{ext}"
        shutil.copy2(rec.image_path, dst_img)
        mask_name = None
        if rec.mask_path and rec.mask_path.exists() and rec.label == 1:
            mask_name = f"{rec.sample_id}_mask{rec.mask_path.suffix.lower()}"
            shutil.copy2(rec.mask_path, samples_dir / mask_name)
        manifest.append(
            {
                "sample_id": rec.sample_id,
                "domain": rec.domain,
                "subtype": rec.subtype,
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


def letterbox_square(img: Image.Image, size: int = IMG_SIZE, fill: tuple[int, int, int] = (20, 20, 20)) -> Image.Image:
    """Resize preserving true aspect ratio (no squishing) and pad centered into square canvas."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    w, h = rgb.size
    scale = size / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = rgb.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def letterbox_mask(mask_bool: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Apply identical aspect-preserving letterbox transform to ground-truth segmentation mask."""
    h, w = mask_bool.shape[:2]
    scale = size / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    pil_m = Image.fromarray((mask_bool.astype(np.uint8) * 255), mode="L").resize((nw, nh), Image.NEAREST)
    canvas = Image.new("L", (size, size), 0)
    canvas.paste(pil_m, ((size - nw) // 2, (size - nh) // 2))
    return np.array(canvas) > 0


def preprocess_pil(img: Image.Image, size: int = IMG_SIZE) -> torch.Tensor:
    """Aspect-preserving 320x320 letterbox resize and ImageNet normalization for CNN/ONNX."""
    sq = letterbox_square(img, size=size)
    tensor = TF.to_tensor(sq)
    return TF.normalize(tensor, list(IMAGENET_MEAN), list(IMAGENET_STD))


class DefectDataset(Dataset):
    """On-demand image loader with domain-safe geometric and photometric augmentations."""

    def __init__(self, records: list[SampleRecord], augment: bool = False):
        self.records = records
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, float]:
        rec = self.records[idx]
        with Image.open(rec.image_path) as raw_im:
            im = letterbox_square(raw_im, size=IMG_SIZE)

        if self.augment:
            if np.random.rand() < 0.5:
                im = TF.hflip(im)
            if np.random.rand() < 0.5:
                im = TF.vflip(im)
            if np.random.rand() < 0.5:
                k = int(np.random.choice([90, 180, 270]))
                im = TF.rotate(im, k)
            if np.random.rand() < 0.6:
                im = TF.adjust_brightness(im, float(np.random.uniform(0.78, 1.22)))
                im = TF.adjust_contrast(im, float(np.random.uniform(0.78, 1.28)))
            if np.random.rand() < 0.3:
                im = TF.adjust_gamma(im, float(np.random.uniform(0.85, 1.18)))

        t = TF.normalize(TF.to_tensor(im), list(IMAGENET_MEAN), list(IMAGENET_STD))
        return t, float(rec.label)
