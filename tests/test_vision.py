import io

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from src.dataset import SAMPLES_DIR

client = TestClient(app)


def test_health_metrics_and_samples():
    page = client.get("/")
    assert page.status_code == 200
    assert "Manufacturing Defect Inspection Console" in page.text

    assert client.get("/favicon.ico").status_code == 204

    health = client.get("/health")
    assert health.status_code == 200
    h = health.json()
    assert h["status"] == "ok"
    assert h["runtime"] == "ONNX Runtime + PyTorch Grad-CAM"

    m = client.get("/metrics").json()
    assert len(m["results"]) == 3
    assert m["selected_model"] in {r["model"] for r in m["results"]}
    assert m["runtime_benchmark"]["max_prob_parity_diff"] < 1e-3

    s = client.get("/samples")
    assert s.status_code == 200
    samples = s.json()["samples"]
    assert len(samples) == 10
    assert any(item["is_defective"] for item in samples)
    assert any(not item["is_defective"] for item in samples)


def test_sample_inspection_separates_defect_and_clean_with_gradcam():
    samples = client.get("/samples").json()["samples"]
    defective_samples = sorted((s for s in samples if s["is_defective"]), key=lambda s: s["defect_pixels"], reverse=True)
    primary_defect = defective_samples[0]
    clean_sample = next(s for s in samples if not s["is_defective"])

    res_def = client.post("/inspect", data={"sample_id": primary_defect["sample_id"]})
    assert res_def.status_code == 200
    body_def = res_def.json()
    assert body_def["decision"] in {"REJECT", "REINSPECT"}
    assert body_def["defect_probability"] > 0.5
    assert body_def["torch_onnx_diff"] < 1e-3
    assert len(body_def["gradcam_overlay_b64"]) > 100
    assert len(body_def["original_image_b64"]) > 100

    res_ok = client.post("/inspect", data={"sample_id": clean_sample["sample_id"]})
    assert res_ok.status_code == 200
    body_ok = res_ok.json()
    assert body_ok["decision"] == "PASS"
    assert body_ok["defect_probability"] < 0.5

    # Even the smallest hairline crack sample must score without error and output valid Grad-CAM visuals
    subtle_defect = defective_samples[-1]
    res_sub = client.post("/inspect", data={"sample_id": subtle_defect["sample_id"]})
    assert res_sub.status_code == 200
    assert len(res_sub.json()["gradcam_overlay_b64"]) > 100


def test_multipart_upload_and_bad_input_handling():
    samples = client.get("/samples").json()["samples"]
    defective_meta = max((s for s in samples if s["is_defective"]), key=lambda s: s["defect_pixels"])
    img_path = SAMPLES_DIR / defective_meta["filename"]

    with open(img_path, "rb") as f:
        ok = client.post("/inspect", files={"file": (defective_meta["filename"], f, "image/jpeg")})
    assert ok.status_code == 200
    body_ok = ok.json()
    assert body_ok["in_domain"] is True
    assert body_ok["decision"] == "REJECT"
    assert body_ok["ood"]["ood_similarity"] >= 0.845
    assert "gradcam_overlay_b64" in body_ok

    dl = client.get(f"/samples/{defective_meta['sample_id']}/image?download=1")
    assert dl.status_code == 200
    assert "attachment;" in dl.headers.get("content-disposition", "")

    # Corrupt non-image bytes must return HTTP 400
    bad = client.post("/inspect", files={"file": ("broken.jpg", b"not-a-valid-image", "image/jpeg")})
    assert bad.status_code == 400

    # Uniform or off-domain RGB imagery must trigger OUT_OF_DOMAIN guardrail safely
    buf = io.BytesIO()
    Image.new("RGB", (200, 400), color=(30, 175, 85)).save(buf, format="PNG")
    buf.seek(0)
    ood_res = client.post("/inspect", files={"file": ("pcb_green.png", buf.read(), "image/png")})
    assert ood_res.status_code == 200
    ood_body = ood_res.json()
    assert ood_body["in_domain"] is False
    assert ood_body["decision"] == "OUT_OF_DOMAIN"


def test_batch_inspect_sorts_highest_risk_first():
    res = client.post("/batch-inspect", json={})
    assert res.status_code == 200
    body = res.json()
    assert body["count"] == 10
    probs = [r["defect_probability"] for r in body["results"]]
    assert probs == sorted(probs, reverse=True)
    assert body["rejected"] >= 1
    assert body["passed"] >= 1
