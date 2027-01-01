import base64
import io

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.dataset import IMG_SIZE, letterbox_square


class GradCAM:
    """Computes normalized spatial Grad-CAM saliency maps wrt the defect logit."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._fwd_handle = target_layer.register_forward_hook(self._on_forward)

    def _on_forward(self, _mod, _inp, output):
        self.activations = output.detach()
        if output.requires_grad:
            output.register_hook(self._on_tensor_grad)

    def _on_tensor_grad(self, grad):
        self.gradients = grad.detach()

    def remove(self):
        self._fwd_handle.remove()

    def generate(self, input_tensor: torch.Tensor) -> tuple[float, np.ndarray]:
        """Run forward+backward pass for a (1, 3, H, W) tensor and return (prob, cam_01)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        x = input_tensor.clone().detach().requires_grad_(True)
        logit = self.model(x)
        prob = float(torch.sigmoid(logit).item())
        logit.sum().backward()

        acts = self.activations[0]  # (C, h, w)
        grads = self.gradients[0]  # (C, h, w)
        weights = grads.mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)
        cam = torch.relu((weights * acts).sum(dim=0)).cpu().numpy()

        cmax = float(cam.max())
        if cmax > 1e-8:
            cam = (cam - float(cam.min())) / (cmax - float(cam.min()) + 1e-8)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)

        h, w = input_tensor.shape[2], input_tensor.shape[3]
        cam_resized = cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        cam_resized = np.clip(cam_resized, 0.0, 1.0)
        return prob, cam_resized


def evaluate_pointing_game(cam_01: np.ndarray, mask_bool: np.ndarray, tolerance_px: int = 16) -> dict:
    """Measure whether peak Grad-CAM hotspot hits the letterboxed ground-truth defect mask."""
    from src.dataset import letterbox_mask

    h, w = cam_01.shape
    mask_u8 = letterbox_mask(mask_bool, size=w) if mask_bool.shape != (h, w) else mask_bool

    py, px = np.unravel_index(np.argmax(cam_01), cam_01.shape)
    exact_hit = bool(mask_u8[py, px])

    kernel = np.ones((2 * tolerance_px + 1, 2 * tolerance_px + 1), np.uint8)
    dilated = cv2.dilate(mask_u8.astype(np.uint8), kernel) > 0
    tol_hit = bool(dilated[py, px])

    hot = cam_01 >= 0.5
    union = int(np.logical_or(hot, dilated).sum())
    region_iou = float(np.logical_and(hot, dilated).sum() / union) if union > 0 else 0.0
    return {
        "peak_xy": [int(px), int(py)],
        "exact_hit": exact_hit,
        "tolerance_hit": tol_hit,
        "region_iou": round(region_iou, 4),
    }


def extract_hotspot_box(cam_01: np.ndarray, active_thresh: float = 0.55) -> dict:
    """Return normalized hotspot coordinates and bounding box of peak Grad-CAM activation."""
    h, w = cam_01.shape
    py_idx, px_idx = np.unravel_index(np.argmax(cam_01), cam_01.shape)
    px, py = int(px_idx), int(py_idx)
    ys, xs = np.where(cam_01 >= active_thresh)
    if len(xs) == 0:
        x1, x2 = max(0, px - 18), min(w - 1, px + 18)
        y1, y2 = max(0, py - 18), min(h - 1, py + 18)
    else:
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
    return {
        "peak_x": px,
        "peak_y": py,
        "peak_norm": [round(float(px / w), 3), round(float(py / h), 3)],
        "bbox_norm": [round(float(x1 / w), 3), round(float(y1 / h), 3), round(float(x2 / w), 3), round(float(y2 / h), 3)],
        "bbox_px": [x1, y1, x2, y2],
    }


def pil_to_png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_visuals(
    pil_img: Image.Image,
    cam_01: np.ndarray,
    decision: str,
    target_size: tuple[int, int] = (IMG_SIZE, IMG_SIZE),
) -> tuple[str, str, dict]:
    """Return (original_b64, gradcam_overlay_b64, hotspot_dict) preserving true aspect via letterbox."""
    w, h = target_size
    resized = letterbox_square(pil_img, size=w)
    rgb = np.array(resized)

    if cam_01.shape != (h, w):
        cam = cv2.resize(cam_01, (w, h), interpolation=cv2.INTER_CUBIC)
    else:
        cam = cam_01

    cam_u8 = np.uint8(np.clip(cam, 0.0, 1.0) * 255)
    heat_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    # Emphasize high activation regions while keeping background metal texture clearly visible
    alpha = 0.15 + 0.50 * np.clip(cam, 0.0, 1.0)[..., None]
    blend = np.clip((1.0 - alpha) * rgb + alpha * heat_rgb, 0, 255).astype(np.uint8)

    hotspot = extract_hotspot_box(cam)
    if decision in ("REJECT", "REINSPECT"):
        x1, y1, x2, y2 = hotspot["bbox_px"]
        color = (220, 38, 38) if decision == "REJECT" else (217, 119, 6)
        cv2.rectangle(blend, (x1, y1), (x2, y2), color, 2)

    orig_b64 = pil_to_png_b64(resized)
    overlay_b64 = pil_to_png_b64(Image.fromarray(blend))
    return orig_b64, overlay_b64, hotspot
