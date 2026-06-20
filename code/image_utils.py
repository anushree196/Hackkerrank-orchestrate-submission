"""
Image normalization utilities.

Key design decisions (all validated against the actual dataset):
- Never trust file extensions — ~7% of this dataset's images are AVIF or WebP
  disguised as .jpg. We detect real format from magic bytes via Pillow.
- AVIF requires pillow-avif-plugin or pillow-heif; standard Pillow will throw.
- All images are converted to RGB JPEG before any API call (Gemini/Groq
  accept JPEG/PNG, not AVIF).
- Images are resized so the longest edge ≤ IMAGE_MAX_EDGE_PX (default 1280px)
  before encoding — reduces tokens, latency, and file-size rejection risk.
- Cheap quality heuristics (blur variance, mean luminance) are computed here
  as numeric hints for the prompt, NOT as hard decisions.
"""

import io
import logging
import os
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from PIL import Image

# Register AVIF support — pillow-avif-plugin or pillow-heif, whichever is installed
try:
    import pillow_avif  # noqa: F401  (pillow-avif-plugin)
except ImportError:
    pass
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

from config import IMAGE_MAX_EDGE_PX, IMAGE_JPEG_QUALITY

logger = logging.getLogger(__name__)


@dataclass
class ImageResult:
    path: str
    ok: bool
    jpeg_bytes: Optional[bytes] = None
    original_format: Optional[str] = None   # 'JPEG', 'PNG', 'AVIF', 'WEBP', etc.
    width: Optional[int] = None
    height: Optional[int] = None
    file_size_bytes: Optional[int] = None
    converted: bool = False          # True when format was not natively JPEG
    resized: bool = False            # True when longest edge was reduced
    # Quality heuristics (None if image could not be decoded)
    blur_variance: Optional[float] = None     # Laplacian variance; lower = blurrier
    mean_luminance: Optional[float] = None    # 0–255; lower = darker
    quality_hints: list = field(default_factory=list)  # human-readable hint strings
    error: Optional[str] = None


def normalize_image(path: str) -> ImageResult:
    """
    Load an image from disk, detect its real format, convert and resize as needed,
    compute quality heuristics, and return a ready-to-send JPEG as bytes.
    """
    if not os.path.exists(path):
        return ImageResult(path=path, ok=False, error=f"File not found: {path}")

    file_size = os.path.getsize(path)

    try:
        img = Image.open(path)
        img.load()  # Force decode so format detection is reliable
        original_format = img.format or "UNKNOWN"
    except Exception as exc:
        return ImageResult(path=path, ok=False, file_size_bytes=file_size,
                           error=f"Pillow could not open: {exc}")

    orig_w, orig_h = img.size

    # Convert to RGB (drops alpha, normalises palette/CMYK)
    if img.mode != "RGB":
        img = img.convert("RGB")

    converted = original_format not in ("JPEG",)

    # Resize if needed
    max_edge = max(orig_w, orig_h)
    if max_edge > IMAGE_MAX_EDGE_PX:
        scale = IMAGE_MAX_EDGE_PX / max_edge
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)
        resized = True
    else:
        resized = False

    # Encode to JPEG bytes
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=IMAGE_JPEG_QUALITY)
    jpeg_bytes = buf.getvalue()

    # Quality heuristics via OpenCV
    np_img = np.array(img)
    gray = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)
    blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_luminance = float(gray.mean())

    hints = []
    if blur_variance < 50:
        hints.append("blurry_image")
    if mean_luminance < 40:
        hints.append("low_light_or_glare")
    if converted:
        hints.append(f"format_converted_from_{original_format.lower()}")

    return ImageResult(
        path=path,
        ok=True,
        jpeg_bytes=jpeg_bytes,
        original_format=original_format,
        width=orig_w,
        height=orig_h,
        file_size_bytes=file_size,
        converted=converted,
        resized=resized,
        blur_variance=round(blur_variance, 2),
        mean_luminance=round(mean_luminance, 2),
        quality_hints=hints,
    )
