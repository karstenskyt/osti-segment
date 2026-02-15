"""Detect bright rectangular text boxes in diagram crops using image processing.

Uses binary thresholding, morphological erosion (to remove thin bright
artifacts like pitch markings and net lines), and connected-component
analysis to find solid bright rectangles with dark borders.
"""

from __future__ import annotations

import io
from collections import deque
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


@dataclass
class DetectedTextBox:
    """A detected text box region in diagram-crop pixel space."""

    x0: int
    y0: int
    x1: int
    y1: int


def _erode_mask(mask_img: Image.Image, radius: int = 3) -> Image.Image:
    """Erode a binary (0/255) PIL image using MinFilter.

    Removes bright features thinner than *radius* pixels in any direction.
    """
    size = 2 * radius + 1
    return mask_img.filter(ImageFilter.MinFilter(size))


def _find_components(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Find connected-component bounding boxes on a binary mask.

    Uses BFS flood-fill. Returns list of (x0, y0, x1, y1) bounding boxes.
    """
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    boxes: list[tuple[int, int, int, int]] = []

    for start_y in range(h):
        for start_x in range(w):
            if visited[start_y, start_x] or not mask[start_y, start_x]:
                continue

            # BFS flood fill
            min_x, min_y = start_x, start_y
            max_x, max_y = start_x, start_y
            queue = deque()
            queue.append((start_y, start_x))
            visited[start_y, start_x] = True

            while queue:
                cy, cx = queue.popleft()
                min_x = min(min_x, cx)
                min_y = min(min_y, cy)
                max_x = max(max_x, cx)
                max_y = max(max_y, cy)

                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and mask[ny, nx]:
                        visited[ny, nx] = True
                        queue.append((ny, nx))

            boxes.append((min_x, min_y, max_x + 1, max_y + 1))

    return boxes


def detect_text_boxes(
    diagram_image: bytes,
    min_box_w: int = 150,
    min_box_h: int = 80,
    max_area_fraction: float = 0.7,
) -> list[DetectedTextBox]:
    """Detect bright rectangular text boxes in a diagram crop.

    Algorithm:
    1. Convert to grayscale, threshold at brightness > 220.
    2. Erode with 7px kernel to remove thin bright artifacts (pitch lines, net).
    3. Downsample 4x for fast connected-component analysis.
    4. Find connected components via BFS flood-fill.
    5. Scale bounding boxes back to original resolution.
    6. Validate: min size, max area, interior brightness, border darkness.

    Args:
        diagram_image: PNG bytes of the diagram crop.
        min_box_w: Minimum box width in pixels.
        min_box_h: Minimum box height in pixels.
        max_area_fraction: Maximum fraction of total diagram area a box may cover.

    Returns:
        Validated text boxes sorted by y0 (top to bottom).
    """
    img_gray = Image.open(io.BytesIO(diagram_image)).convert("L")
    img_w, img_h = img_gray.size
    total_area = img_w * img_h

    if total_area == 0:
        return []

    arr = np.array(img_gray, dtype=np.float32)

    # Step 1: Binary threshold — bright pixels
    mask_img = img_gray.point(lambda p: 255 if p > 220 else 0)

    # Step 2: Erode to remove thin bright lines (pitch markings, net, banner text)
    eroded = _erode_mask(mask_img, radius=3)

    # Step 3: Downsample for faster connected-component analysis
    scale = 4
    small_w = max(1, img_w // scale)
    small_h = max(1, img_h // scale)
    small = eroded.resize((small_w, small_h), Image.NEAREST)
    small_mask = np.array(small) > 128

    # Step 4: Find connected components
    component_boxes = _find_components(small_mask)

    # Step 5: Scale bounding boxes back to original resolution
    candidates: list[DetectedTextBox] = []
    for sx0, sy0, sx1, sy1 in component_boxes:
        candidates.append(DetectedTextBox(
            x0=sx0 * scale,
            y0=sy0 * scale,
            x1=min(sx1 * scale, img_w),
            y1=min(sy1 * scale, img_h),
        ))

    # Step 6: Validate candidates
    validated: list[DetectedTextBox] = []
    for box in candidates:
        w = box.x1 - box.x0
        h = box.y1 - box.y0
        area = w * h

        # Minimum size
        if w < min_box_w or h < min_box_h:
            continue

        # Maximum area fraction
        if area / total_area >= max_area_fraction:
            continue

        # Interior mean brightness > 190 (on original grayscale image)
        # Slightly below 200 because black text inside the box lowers the mean.
        interior = arr[box.y0 : box.y1, box.x0 : box.x1]
        if interior.size == 0 or interior.mean() <= 190:
            continue

        # Border check: ring around box should be darker (< 160 mean).
        # Use 10px ring to account for erosion + downscale shifting the
        # component boundary inward from the actual text box edge.
        ring = 10
        border_slices = []
        # Top edge
        if box.y0 >= ring:
            border_slices.append(arr[box.y0 - ring : box.y0, box.x0 : box.x1])
        # Bottom edge
        if box.y1 + ring <= img_h:
            border_slices.append(arr[box.y1 : box.y1 + ring, box.x0 : box.x1])
        # Left edge
        if box.x0 >= ring:
            border_slices.append(arr[box.y0 : box.y1, box.x0 - ring : box.x0])
        # Right edge
        if box.x1 + ring <= img_w:
            border_slices.append(arr[box.y0 : box.y1, box.x1 : box.x1 + ring])

        if not border_slices:
            continue

        border_pixels = np.concatenate([s.flatten() for s in border_slices])
        if border_pixels.size == 0:
            continue

        if border_pixels.mean() >= 160:
            continue

        validated.append(box)

    # Remove nested boxes: if box A is fully contained within box B, drop A
    deduplicated: list[DetectedTextBox] = []
    for i, a in enumerate(validated):
        contained = False
        for j, b in enumerate(validated):
            if i == j:
                continue
            if b.x0 <= a.x0 and b.y0 <= a.y0 and b.x1 >= a.x1 and b.y1 >= a.y1:
                contained = True
                break
        if not contained:
            deduplicated.append(a)

    # Sort by y0 (top to bottom)
    deduplicated.sort(key=lambda b: b.y0)
    return deduplicated
