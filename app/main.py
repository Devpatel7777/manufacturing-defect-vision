import io
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from src.dataset import SAMPLES_DIR
from src.predict import batch_score_samples, inspect_image, load_bundle

BASE_DIR = Path(__file__).resolve().parent.parent
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

bundle, metrics, manifest = load_bundle()
SAMPLE_INDEX = {item["sample_id"]: item for item in manifest}

app = FastAPI(
    title="Manufacturing Defect Inspection API",
    description="Transfer-learning surface defect screening with PyTorch Grad-CAM localization and ONNX Runtime inference.",
    version="1.0.0",
)


class BatchInspectRequest(BaseModel):
    sample_ids: list[str] | None = Field(default=None, max_length=20)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(BASE_DIR / "web" / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": bundle["arch"],
        "runtime": "ONNX Runtime + PyTorch Grad-CAM",
        "reject_threshold": bundle["threshold"],
        "reinspect_threshold": bundle["reinspect_threshold"],
        "onnx_model_mb": bundle["onnx_mb"],
    }


@app.get("/metrics")
def get_metrics():
    return metrics


@app.get("/samples")
def get_samples():
    return {"count": len(manifest), "samples": manifest}


@app.get("/samples/{sample_id}/image")
def get_sample_image(sample_id: str, download: bool = Query(default=False)):
    meta = SAMPLE_INDEX.get(sample_id)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found")
    img_file = SAMPLES_DIR / meta["filename"]
    mtype = "image/png" if img_file.suffix.lower() == ".png" else "image/jpeg"
    headers = {"Content-Disposition": f'attachment; filename="{meta["filename"]}"'} if download else None
    return FileResponse(img_file, media_type=mtype, headers=headers)


@app.post("/inspect")
def inspect_surface(
    file: UploadFile | None = File(default=None),
    sample_id: str | None = Form(default=None),
    sample_query: str | None = Query(default=None, alias="sample_id"),
    threshold: float | None = Form(default=None, ge=0.05, le=0.95),
):
    sid = sample_id or sample_query
    if file is not None:
        raw = file.file.read(MAX_UPLOAD_BYTES + 1)
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Image exceeds 10 MB upload limit")
        try:
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
                pil_img = im.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail="Invalid image file; upload JPG or PNG") from exc
        return inspect_image(pil_img, bundle, threshold_override=threshold, sample_meta=None)

    if sid:
        meta = SAMPLE_INDEX.get(sid)
        if not meta:
            raise HTTPException(status_code=404, detail=f"Sample '{sid}' not found")
        with Image.open(SAMPLES_DIR / meta["filename"]) as im:
            pil_img = im.convert("RGB")
        return inspect_image(pil_img, bundle, threshold_override=threshold, sample_meta=meta)

    raise HTTPException(status_code=422, detail="Provide either an image upload (`file`) or a `sample_id`")


@app.post("/batch-inspect")
def batch_inspect(payload: BatchInspectRequest):
    if payload.sample_ids is None:
        selected = manifest
    else:
        if len(payload.sample_ids) == 0:
            raise HTTPException(status_code=422, detail="sample_ids must contain at least 1 ID or omit for all")
        selected = []
        for sid in payload.sample_ids:
            meta = SAMPLE_INDEX.get(sid)
            if not meta:
                raise HTTPException(status_code=404, detail=f"Sample '{sid}' not found")
            selected.append(meta)
    return batch_score_samples(selected, bundle)
