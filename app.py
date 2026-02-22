import base64
import os
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from flask import Flask, render_template, request


app = Flask(__name__)


@dataclass
class DetectionResult:
    snack_mask: Optional[np.ndarray]
    snack_center: Optional[tuple[int, int]]
    snack_radius_px: Optional[float]
    print_mask: Optional[np.ndarray]
    print_center: Optional[tuple[int, int]]
    debug_notes: list[str]


class Sam3Segmenter:
    def __init__(self) -> None:
        self.enabled = os.environ.get("SAM3_ENABLED", "1") == "1"
        self.device = os.environ.get("SAM3_DEVICE", "cuda")
        self.confidence = float(os.environ.get("SAM3_CONFIDENCE", "0.45"))
        self._processor = None
        self._error = None

    def _lazy_load(self) -> bool:
        if not self.enabled:
            self._error = "SAM3 disabled by SAM3_ENABLED=0"
            return False
        if self._processor is not None:
            return True
        if self._error is not None:
            return False

        try:
            from sam3 import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor

            model = build_sam3_image_model(
                device=self.device,
                load_from_HF=True,
                compile=False,
            )
            self._processor = Sam3Processor(
                model=model,
                device=self.device,
                confidence_threshold=self.confidence,
            )
            return True
        except Exception as exc:  # pragma: no cover
            self._error = str(exc)
            return False

    @property
    def last_error(self) -> Optional[str]:
        return self._error

    def segment_largest_mask(self, image_bgr: np.ndarray, text_prompt: str) -> Optional[np.ndarray]:
        if not text_prompt.strip():
            return None
        if not self._lazy_load():
            return None

        from PIL import Image

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)

        try:
            state = self._processor.set_image(pil_image)
            state = self._processor.set_text_prompt(text_prompt, state)
            masks = state.get("masks")
            if masks is None:
                return None

            masks_np = masks.detach().cpu().numpy()
            if masks_np.ndim == 4:
                masks_np = masks_np[:, 0, :, :]

            best_mask = None
            best_area = 0
            for m in masks_np:
                m8 = (m > 0).astype(np.uint8) * 255
                area = int(np.count_nonzero(m8))
                if area > best_area:
                    best_area = area
                    best_mask = m8
            return best_mask
        except Exception as exc:  # pragma: no cover
            self._error = f"SAM3 inference failed: {exc}"
            return None


sam3_segmenter = Sam3Segmenter()


def centroid_from_mask(mask: np.ndarray) -> Optional[tuple[int, int]]:
    moments = cv2.moments(mask)
    if moments["m00"] <= 0:
        return None
    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])
    return (cx, cy)


def largest_contour_mask(mask: np.ndarray, min_area: int = 200) -> Optional[np.ndarray]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < min_area:
        return None

    out = np.zeros_like(mask)
    cv2.drawContours(out, [contour], -1, 255, thickness=-1)
    return out


def fallback_snack_mask(image_bgr: np.ndarray) -> Optional[np.ndarray]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, th_inv = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    m1 = largest_contour_mask(th)
    m2 = largest_contour_mask(th_inv)

    a1 = int(np.count_nonzero(m1)) if m1 is not None else 0
    a2 = int(np.count_nonzero(m2)) if m2 is not None else 0
    return m1 if a1 >= a2 else m2


def fallback_print_mask(image_bgr: np.ndarray, snack_mask: np.ndarray) -> Optional[np.ndarray]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    masked = cv2.bitwise_and(blur, blur, mask=snack_mask)
    _, dark = cv2.threshold(masked, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel, iterations=1)
    dark = cv2.bitwise_and(dark, dark, mask=snack_mask)

    snack_area = max(1, int(np.count_nonzero(snack_mask)))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_area = 0
    for c in contours:
        area = cv2.contourArea(c)
        if area < 150:
            continue
        if area > snack_area * 0.75:
            continue
        if area > best_area:
            best_area = area
            best = c

    if best is None:
        return None

    out = np.zeros_like(dark)
    cv2.drawContours(out, [best], -1, 255, thickness=-1)
    return out


def mask_circle_radius(mask: np.ndarray) -> Optional[float]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    (_, _), radius = cv2.minEnclosingCircle(contour)
    return float(radius)


def detect_centers(
    image_bgr: np.ndarray,
    snack_prompt: str,
    print_prompt: str,
    use_sam3: bool,
) -> DetectionResult:
    notes: list[str] = []

    snack_mask = None
    if use_sam3:
        snack_mask = sam3_segmenter.segment_largest_mask(image_bgr, snack_prompt)
        if snack_mask is None:
            notes.append("SAM3 snack segmentation failed, fallback to OpenCV.")
            if sam3_segmenter.last_error:
                notes.append(f"SAM3 detail: {sam3_segmenter.last_error}")

    if snack_mask is None:
        snack_mask = fallback_snack_mask(image_bgr)

    snack_center = centroid_from_mask(snack_mask) if snack_mask is not None else None
    snack_radius_px = mask_circle_radius(snack_mask) if snack_mask is not None else None

    print_mask = None
    if use_sam3:
        print_mask = sam3_segmenter.segment_largest_mask(image_bgr, print_prompt)
        if print_mask is None:
            notes.append("SAM3 print segmentation failed, fallback to OpenCV.")
            if sam3_segmenter.last_error:
                notes.append(f"SAM3 detail: {sam3_segmenter.last_error}")

    if print_mask is None and snack_mask is not None:
        print_mask = fallback_print_mask(image_bgr, snack_mask)

    print_center = centroid_from_mask(print_mask) if print_mask is not None else None

    return DetectionResult(
        snack_mask=snack_mask,
        snack_center=snack_center,
        snack_radius_px=snack_radius_px,
        print_mask=print_mask,
        print_center=print_center,
        debug_notes=notes,
    )


def draw_overlay(image_bgr: np.ndarray, result: DetectionResult) -> np.ndarray:
    canvas = image_bgr.copy()

    if result.snack_mask is not None:
        green = np.zeros_like(canvas)
        green[:, :, 1] = result.snack_mask
        canvas = cv2.addWeighted(canvas, 1.0, green, 0.2, 0)

    if result.print_mask is not None:
        red = np.zeros_like(canvas)
        red[:, :, 2] = result.print_mask
        canvas = cv2.addWeighted(canvas, 1.0, red, 0.3, 0)

    if result.snack_center is not None:
        cv2.circle(canvas, result.snack_center, 6, (0, 255, 0), -1)

    if result.print_center is not None:
        cv2.circle(canvas, result.print_center, 6, (0, 0, 255), -1)

    if result.snack_center is not None and result.print_center is not None:
        cv2.arrowedLine(canvas, result.snack_center, result.print_center, (255, 255, 0), 2, tipLength=0.08)

    return canvas


def to_data_uri_png(image_bgr: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Failed to encode image")
    b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render_home(
    error: Optional[str] = None,
    overlay_uri: Optional[str] = None,
    dx: Optional[int] = None,
    dy: Optional[int] = None,
    dist_px: Optional[float] = None,
    dist_mm: Optional[float] = None,
    notes: Optional[list[str]] = None,
    use_sam3: bool = True,
):
    return render_template(
        "index.html",
        error=error,
        overlay_uri=overlay_uri,
        dx=dx,
        dy=dy,
        dist_px=dist_px,
        dist_mm=dist_mm,
        notes=notes or [],
        use_sam3=use_sam3,
    )


@app.get("/")
def index():
    return render_home()


@app.post("/analyze")
def analyze():
    uploaded = request.files.get("image")
    if uploaded is None or uploaded.filename == "":
        return render_home(error="Please select an image file.")

    try:
        file_bytes = np.frombuffer(uploaded.read(), np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if image is None:
            return render_home(error="Could not decode image.")

        snack_prompt = request.form.get("snack_prompt", "round cookie")
        print_prompt = request.form.get("print_prompt", "printed logo")
        use_sam3 = request.form.get("use_sam3") == "on"

        snack_diameter_mm = request.form.get("snack_diameter_mm", "").strip()
        diameter_mm = float(snack_diameter_mm) if snack_diameter_mm else None

        result = detect_centers(
            image_bgr=image,
            snack_prompt=snack_prompt,
            print_prompt=print_prompt,
            use_sam3=use_sam3,
        )

        if result.snack_center is None:
            return render_home(error="Snack center could not be detected.", notes=result.debug_notes, use_sam3=use_sam3)
        if result.print_center is None:
            return render_home(error="Print center could not be detected.", notes=result.debug_notes, use_sam3=use_sam3)

        dx = result.print_center[0] - result.snack_center[0]
        dy = result.print_center[1] - result.snack_center[1]
        dist_px = float(np.hypot(dx, dy))

        dist_mm = None
        if diameter_mm and result.snack_radius_px and result.snack_radius_px > 0:
            snack_diameter_px = result.snack_radius_px * 2.0
            mm_per_px = diameter_mm / snack_diameter_px
            dist_mm = dist_px * mm_per_px

        overlay = draw_overlay(image, result)
        overlay_uri = to_data_uri_png(overlay)

        return render_home(
            overlay_uri=overlay_uri,
            dx=dx,
            dy=dy,
            dist_px=dist_px,
            dist_mm=dist_mm,
            notes=result.debug_notes,
            use_sam3=use_sam3,
        )
    except Exception as exc:  # pragma: no cover
        return render_home(error=f"Analysis failed: {exc}")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True)
