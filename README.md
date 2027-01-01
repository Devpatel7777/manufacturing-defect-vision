<div align="center">

# Multi-Domain Manufacturing Defect Detection & Grad-CAM Inspection Service

**A PyTorch Transfer Learning + Grad-CAM + ONNX Runtime industrial inspection system trained across 3 real factory datasets (`3,043` images) that detects surface cracks, localizes defect hotspots, blocks out-of-domain uploads, and runs in ~25 ms per image.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-22.66_ms-005CED?style=flat)
![FastAPI](https://img.shields.io/badge/FastAPI-Docker_7860-009688?style=flat&logo=fastapi&logoColor=white)

</div>

---

## 1. Real-World Problem & Multi-Domain Upgrade

Industrial quality inspection models trained on a **single fixed camera texture** overfit badly when exposed to curved parts, varied metal grain, or studio reflection changes. Similarly, squishing wide/square parts into tall aspect ratios distorts circular defect geometry.

**How This System Solves Both Problems:**
- **Multi-Domain Real Factory Corpus (`3,043` Images):** Combines **3 public real-world manufacturing datasets** — **Metal Casting Impellers** (`1,300` circular machined parts), **Magnetic-Tile Surface Defects** (`1,344` dark specular tiles grouped into `224` independent physical tiles across Crack, Break, Blowhole, Fray, Uneven, Free), and **KolektorSDD Electrical Commutators** (`399` brushed-metal strips across 50 physical parts) — using domain + class-balanced batch sampling and leak-free part-grouped splits (`1,934` Train / `457` Val / `652` Test).
- **Aspect-Preserving `320 × 320` Letterbox + Dual Pooling:** Scales every image preserving native aspect ratio inside a padded `320 × 320` frame (never squishing round flanges or cropping strip ends) and replaces standard Global Average Pooling with **`[AdaptiveAvgPool2d, AdaptiveMaxPool2d]`** to detect fine hairline cracks alongside coarse fractures.
- **Fast ONNX Inference + Quantitative Grad-CAM + Tri-Gate OOD Guardrail:** Serves production decisions (`PASS / REINSPECT / REJECT`) via **ONNX Runtime** (`22.66 ms` median CPU latency, **`2.34x` speedup**), overlays **Grad-CAM** localization heatmaps (`80.6%` ±16 px Pointing Game accuracy, `45.8%` exact pixel hit across `72` ground-truth pixel masks), and blocks off-domain uploads (`OUT_OF_DOMAIN`) using `ResNet18` Top-3 kNN cosine similarity (`>= 0.878`), HSV saturation (`<= 38.0`), and bright document/UI background checks (`<= 0.45`).

---

## 2. Live Inspection Console Preview

![Manufacturing Defect Inspection Console](screenshots/inspection.png)

---

## 3. System Architecture

```mermaid
flowchart LR
    A["Factory Part Image<br/>Casting / MagTile / Strip"] --> B["1. Aspect-Preserving Letterbox<br/>Pad & Scale to 320 × 320"]
    B --> C["2. Tri-Gate OOD Guardrail<br/>kNN Cosine + HSV Sat + White-BG"]
    C -- "Off-Domain" --> O["OUT_OF_DOMAIN<br/>Score Withheld Safely"]
    C -- "In-Domain Metal" --> D["3. ONNX Runtime Inference<br/>ResNet18 Dual-Pool (22.66 ms)"]
    C -- "In-Domain Metal" --> E["4. PyTorch Grad-CAM<br/>layer4[-1] Heatmap + BBox"]
    D --> F["FastAPI Console & /inspect API"]
    E --> F
```

---

## 4. Measured Multi-Domain Benchmark (`652` Leak-Free Unseen Test Surfaces)

All models were selected strictly on Validation (`457` images across non-overlapping parts/tiles) without peeking at Test (`652` unseen surfaces across `MetalCasting`, `MagneticTile` 34 held-out tiles, and `KolektorSDD` 10 held-out parts):

### A. Architecture Comparison
| Model | Params | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Cutoff | Precision | Recall | Test F1 | FNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet18** *(Selected)* | `11.18M` | **0.9794** | **0.9912** | **0.9902** | `0.53` | **97.3%** | **94.1%** (`285/303`) | **0.9564** | **5.9%** |
| MobileNetV3-Small | `0.93M` | 0.8982 | 0.9418 | 0.9368 | `0.54` | 79.9% | 88.1% (`267/303`) | 0.8383 | 11.9% |
| ScratchCNN *(Baseline)* | `0.22M` | 0.7361 | 0.8090 | 0.7851 | `0.62` | 72.8% | 69.6% (`211/303`) | 0.7116 | 30.4% |

### B. Selected `ResNet18` Per-Domain Test Breakdown (`Threshold = 0.53`)
| Industrial Dataset | Unseen Test Size | Test PR-AUC | Test ROC-AUC | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **KolektorSDD** *(10 Commutators)* | `80` (`10` defects) | **1.0000** | **1.0000** | **100.0%** | **100.0%** (`10/10`) | **1.0000** |
| **MetalCasting** *(Circular Flanges)* | `378` (`231` defects) | **0.9992** | **0.9986** | `99.6%` | **98.7%** (`228/231`) | `0.9913` |
| **MagneticTile** *(34 Held-Out Tiles)* | `194` (`62` defects) | **0.9083** | **0.9249** | `87.0%` | `75.8%` (`47/62`) | `0.8103` |

### C. ONNX Runtime, Quantitative Grad-CAM & OOD Guardrail
- **ONNX Runtime Performance:** `42.63 MB` graph, `22.66 ms` ONNX vs `53.12 ms` PyTorch CPU median latency (**`2.34x` speedup**), `7e-06` max probability diff across `181` parity-checked images.
- **Grad-CAM Pointing Game (`72` masked unseen test defects):** **`80.6%` (`±16 px` tolerance)**, `45.8%` exact pixel hit, `0.3127` Mean Region IoU.
- **OOD Guardrail (`artifacts/ood_index.npz`, `1.18 MB`, `660` ref vectors):** `100%` of `457` validation surfaces clear `>= 0.878` similarity (`min = 0.8977`) and `<= 38.0` saturation (`max = 0.0`); flags portraits, animals, food, PCBs, and white UI screenshots cleanly as `OUT_OF_DOMAIN`.

> **Honest Scope Note:** Built from three open academic/industrial vision datasets (**KolektorSDD**, **Magnetic-Tile Surface Defects**, **Metal Casting**). While multi-domain training extends detection well across machined/cast steel and magnetic tiles, non-metallic domains (textiles, printed circuit boards with green solder masks, colorful consumer packaging) remain outside scope and are flagged by the OOD guardrail.

---

## 5. Repository Structure

```text
manufacturing-defect-vision/
├── .github/workflows/ci.yml    # Automated pytest CI verifying API, OOD guardrail & ONNX parity
├── app/main.py                 # FastAPI endpoints (/inspect, /batch-inspect, /samples, /metrics, /health)
├── src/
│   ├── dataset.py              # Multi-domain dataset cache, leak-free splits & 320x320 letterbox preprocess
│   ├── models.py               # ScratchCNN vs Dual-Pool Transfer Learning (MobileNetV3 / ResNet18)
│   ├── gradcam.py              # PyTorch Grad-CAM hook engine + letterbox Pointing Game & overlay renderer
│   ├── train.py                # 3-model comparison, Val F1.5 cutoff, ONNX export & OOD calibration
│   └── predict.py              # Tri-gate OOD guardrail + ONNX Runtime scoring + Grad-CAM generation
├── artifacts/
│   ├── defect_model.onnx       # Exported ONNX graph (42.63 MB)
│   ├── defect_model.pt         # PyTorch weights & calibrated QA cutoffs (42.71 MB)
│   ├── ood_index.npz           # Balanced multi-domain train embeddings (660x1024) & OOD cutoffs
│   └── metrics.json            # Per-model, per-domain, ONNX & Grad-CAM evaluation report
├── data/samples/               # 12 held-out unseen test captures & masks across all 3 factory domains
├── tests/test_vision.py        # FastAPI, multipart JPG/PNG upload, OOD, batch sort & ONNX parity tests
├── web/index.html              # Light Swiss Industrial QA Console UI
├── Dockerfile                  # Container / Hugging Face Spaces runtime (port 7860)
└── requirements.txt
```

---

## 6. Run Locally

```bash
pip install -r requirements.txt

# 1. Run tests & launch web console (http://127.0.0.1:7860)
pytest -v
uvicorn app.main:app --host 0.0.0.0 --port 7860

# 2. (Optional) Re-download all 3 datasets & retrain full pipeline
python -m src.train
```

---

*Built by [Dev Patel](https://dev-7-patel-portfolio.vercel.app/) · [GitHub](https://github.com/Devpatel7777)*
