"""Stage 4: Diagram isolation — crop and trim diagram images."""

import io
import logging

from PIL import Image

from osti_segment.models.internal import BoundingBox

logger = logging.getLogger(__name__)


def crop_diagram(
    page_image: bytes,
    diagram_bbox: BoundingBox,
    padding: int = 5,
) -> tuple[bytes, int, int]:
    """Crop a diagram region from a page image.

    Args:
        page_image: Full page PNG bytes.
        diagram_bbox: Bounding box of the diagram region (pixels).
        padding: Extra padding around the crop in pixels.

    Returns:
        Tuple of (cropped PNG bytes, width, height).
        Returns (empty bytes, 0, 0) if crop is too small.
    """
    try:
        img = Image.open(io.BytesIO(page_image))
    except Exception as e:
        logger.warning(f"Failed to open page image: {e}")
        return b"", 0, 0

    img_w, img_h = img.size

    # Clamp bbox to image bounds with padding
    x0 = max(0, int(diagram_bbox.x0) - padding)
    y0 = max(0, int(diagram_bbox.y0) - padding)
    x1 = min(img_w, int(diagram_bbox.x1) + padding)
    y1 = min(img_h, int(diagram_bbox.y1) + padding)

    # Validate crop dimensions
    crop_w = x1 - x0
    crop_h = y1 - y0
    if crop_w < 10 or crop_h < 10:
        logger.warning(
            f"Crop too small: {crop_w}x{crop_h}px, skipping"
        )
        return b"", 0, 0

    cropped = img.crop((x0, y0, x1, y1))

    # Convert to PNG bytes
    buf = io.BytesIO()
    cropped.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    return png_bytes, cropped.width, cropped.height
