<div align="center">

# Manufacturing Defect Detection & Grad-CAM Inspection Service

**A PyTorch Transfer Learning + Grad-CAM + ONNX Runtime quality inspection service that detects micro-cracks on industrial metal surfaces, highlights the exact defect zone, and serves sub-30 ms decisions through a FastAPI console.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-25.56_ms-005CED?style=flat)
![FastAPI](https://img.shields.io/badge/FastAPI-Docker_7860-009688?style=flat&logo=fastapi&logoColor=white)

</div>

---

## 1. Real-World Problem & Solution

Manual visual quality inspection on high-speed manufacturing lines is slow and fatigue-prone — missing thin surface cracks (`< 1%` of part area) leads to defective electrical commutators reaching assembly. Conversely, rigid threshold tuning triggers false rejects and wastes usable stock.

**How This System Solves It:**
- **Aspect-Preserving Micro-Crack Representation:** Native `500 × 1240` KolektorSDD metal strips are resized to **`512 × 224`** (`H × W`) instead of square `224 × 224`, preserving hairline crack geometry across tall part captures.
- **Dual Avg + Max Spatial Pooling:** Replaces standard Global Average Pooling (`AvgPool`) with **`[AdaptiveAvgPool2d, AdaptiveMaxPool2d]`** so sparse localized crack activations are never diluted across healthy background pixels.
- **Imbalance Handling Without Leakage:** Trained on **Commutator-ID Grouped 60/20/20 splits** (`kos01..kos30` Train, `kos31..kos40` Validation, `kos41..kos50` Test — zero same-part camera overlap) with `pos_weight = 6.97` (`BCEWithLogitsLoss`) and Validation cutoff selection prioritizing low False Negatives.
- **Fast ONNX Scoring + Visual Explainability (`Grad-CAM`) & OOD Guardrail:** Production triage (`PASS / REINSPECT / REJECT`) executes on **ONNX Runtime** (`25.56 ms` median CPU latency, **`2.52x` faster** than eager PyTorch), paired with on-demand **Grad-CAM** overlays and an embedding similarity + saturation **Out-of-Domain Guardrail** (`OUT_OF_DOMAIN`) to reject non-commutator uploads safely.

---

## 2. Live Inspection Console Preview

![Manufacturing Defect Inspection Console](screenshots/inspection.png)

---

## 3. System Pipeline

```mermaid
flowchart LR
    A["Commutator Capture<br/>500 × 1240 Strip"] --> B["1. Aspect Preprocess<br/>Resize 224 × 512 + ImageNet Norm"]
    B --> C["2. ONNX Runtime Inference<br/>ResNet18 Dual Avg+Max Pool (25.56 ms)"]
    C --> D["3. QA Triage Cutoff<br/>PASS / REINSPECT / REJECT"]
    B --> E["4. PyTorch Grad-CAM<br/>layer4[-1] Saliency + Hotspot BBox"]
    D --> F["FastAPI Console & /inspect API"]
    E --> F
```

---

## 4. Measured Benchmark Results (`KolektorSDD`)

Evaluated strictly on **80 unseen test surfaces across 10 held-out physical commutators (`kos41..kos50`)** after Validation-only model selection (`Val PR-AUC` & `Val Loss`):

### A. Architecture Comparison (`60/20/20` Part-Grouped Split)
| Model | Params | Val PR-AUC | Val Loss | Test PR-AUC | Test ROC-AUC | Precision | Recall | Test F1 | Escape Rate (FNR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet18** *(Selected)* | `11.18M` | **1.0000** | **0.1497** | **0.9667** | **0.9929** | **100.0%** | **90.0%** (`9/10`) | **0.9474** | **10.0%** (`1/10`) |
| ScratchCNN *(Baseline)* | `0.22M` | 1.0000 | 0.4107 | 0.8943 | 0.9729 | 66.7% | 80.0% (`8/10`) | 0.7273 | 20.0% (`2/10`) |
| MobileNetV3-Small | `0.93M` | 0.8516 | 0.9449 | 0.7299 | 0.8557 | 60.0% | 60.0% (`6/10`) | 0.6000 | 40.0% (`4/10`) |

### B. ONNX Runtime & Quantitative Grad-CAM Localization
Measured across all `80` unseen test captures and `10` ground-truth defective test masks (`*_label.bmp`):
- **ONNX Artifact Size:** `42.63 MB` (`artifacts/defect_model.onnx`)
- **PyTorch vs ONNX Probability Parity:** `0.000005` max diff (`0.0` mean diff)
- **Median CPU Latency:** `25.56 ms` (ONNX Runtime) vs `64.35 ms` (PyTorch FP32) — **`2.52x` speedup**
- **Grad-CAM Pointing Game (`±16 px` tolerance):** **`100.0%` (`10/10` test defects localized)** | Exact pixel hit: `40.0%` | Mean Region IoU: `0.4576` *(vs `0.1261` for `ScratchCNN`)*
- **Out-of-Domain Upload Guardrail:** `ResNet18` Top-3 kNN cosine similarity (`>= 0.845`) + HSV saturation check (`<= 35.0`) against `239` training captures (`artifacts/ood_index.npz`) accepts `100%` of `160` unseen Val + Test commutators (`min sim = 0.8534`, `max sat = 0.0`) while flagging unrelated portraits, animals, UI screenshots, and colorful surfaces (`0.62 – 0.83`) as `OUT_OF_DOMAIN`.

### C. Honest Failure Analysis
- Among the 10 committed unseen test samples (`data/samples/`), the four moderate-to-large cracks (`3,665` to `6,457` pixels) score `100.0%` defect risk (`REJECT`) and all five clean parts score `0.0% – 6.5%` (`PASS`).
- The single False Negative (`kos46_Part7`, a very thin `1,583 px` hairline crack) scores `7.8%` — ranked strictly above all five clean test samples, showing clean ranking separation while highlighting why multi-tile high-resolution cropping (`500 × 500` patches) is the next engineering step for ultra-fine `< 1,600 px` cracks.

> **Dataset Attribution & Scope:** Uses the public academic **KolektorSDD** benchmark (`ViCoS Lab, University of Ljubljana`). Only `10` held-out test captures (`data/samples/`) and trained artifacts (`artifacts/`) are tracked in Git; `src/dataset.py` automatically downloads and caches the full `97.11 MB` dataset into `data_cache/` during retraining.

---

## 5. Repository Structure

```text
manufacturing-defect-vision/
├── .github/workflows/ci.yml    # Automated pytest CI checking FastAPI, Grad-CAM & ONNX parity
├── app/main.py                 # FastAPI endpoints (/inspect, /batch-inspect, /samples, /metrics, /health)
├── src/
│   ├── dataset.py              # KolektorSDD downloader, 60/20/20 part-grouped splits & preprocessing
│   ├── models.py               # ScratchCNN vs Dual-Pool Transfer Learning (MobileNetV3 / ResNet18)
│   ├── gradcam.py              # Pure PyTorch Grad-CAM hook engine + Pointing Game & overlay renderer
│   ├── train.py                # 3-model comparison, Val cutoff tuning, ONNX export & benchmark report
│   └── predict.py              # ONNX Runtime scoring + Grad-CAM visual generation
├── artifacts/
│   ├── defect_model.onnx       # Exported ONNX graph (42.63 MB)
│   ├── defect_model.pt         # PyTorch weights & calibrated QA thresholds for Grad-CAM
│   ├── ood_index.npz           # Normalized train embeddings (239×1024) & OOD cutoffs
│   └── metrics.json            # Full validation/test evaluation & ONNX/Grad-CAM telemetry
├── data/samples/               # 10 held-out unseen test commutator captures & masks + manifest.json
├── tests/test_vision.py        # End-to-end API, image validation, batch sorting & ONNX parity tests
├── web/index.html              # Light Swiss Industrial QA Console UI
├── Dockerfile                  # Hugging Face Spaces / container runtime (port 7860)
└── requirements.txt
```

---

## 6. Run Locally

```bash
pip install -r requirements.txt

# 1. Run tests & start inspection console (http://127.0.0.1:7860)
pytest -v
uvicorn app.main:app --host 0.0.0.0 --port 7860

# 2. (Optional) Re-download KolektorSDD & re-run full 3-model training + ONNX benchmark
python -m src.train
```

---

*Built by [Dev Patel](https://dev-7-patel-portfolio.vercel.app/) · [GitHub](https://github.com/Devpatel7777)*
